// Independently written gr8 paged sparse MLA + indexer. No inference-engine code.
#include "attn.h"
#include "replay.h"
#include "../g6nr.h"
#include "../g6mx.h"
#include "../h2d.h"
#include "../knobs-rs/gr8_knobs.h"
#include "kvfmt.h"
#include "kv4_dispatch.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <float.h>
#include <limits.h>
#include <algorithm>
#include <cmath>
#include <type_traits>
// profile hook (g6m4 GR8_DEC_EVPROF / GR8_DEC_PROF): called between the decode attention kernels with the stage just ended
extern "C" { void (*g6_attn_mark)(int stage,void* stream)=nullptr; }
#define AMARK(k) do{if(g6_attn_mark)g6_attn_mark((k),(void*)stream);}while(0)
namespace ga {
constexpr int TOP=2048, PART=8;
#if G6_KV4
static int& kv4_fold(){static int v=knob::kv4_fold()?1:0;return v;}
static int& kv4_tc(){static int v=knob::kv4_tc()?1:0;return v;}
#if GR8_KV4_TEST
static unsigned long long kv4_test_fwht_calls=0;
#define KV4_COUNT_ROTATE() (++ga::kv4_test_fwht_calls)
#else
#define KV4_COUNT_ROTATE() ((void)0)
#endif
#endif
constexpr int KV_BYTES=g6kv::ROW, IDX_BYTES=g6kv::IDX_ROW;
using half=__half; using bf16=__nv_bfloat16;
// The old C ABI remains unchanged. Static launches fold this resolver away;
// replay launches retain capacity strides but read live bounds from device RAM.
struct ReplayInput { G6Attn fixed; const G6AttnStepCell* cell; };
#ifdef DEC_S2
struct DeviceAttn : G6Attn { int live_context; bool active; int ibase; };
#else
struct DeviceAttn : G6Attn { int live_context; bool active; };
#endif
__device__ __forceinline__ DeviceAttn resolve(G6Attn fixed) {
    DeviceAttn a; static_cast<G6Attn&>(a)=fixed;
    a.live_context=fixed.context; a.active=true;
#ifdef DEC_S2
    a.ibase=0;
#endif
    return a;
}
__device__ __forceinline__ DeviceAttn resolve(ReplayInput input) {
    DeviceAttn a=resolve(input.fixed);
#if defined(G6_CP) && G6_CP
    a.live_context=input.cell->context; if(!a.cp_nr)a.page_count=input.cell->page_count;   // CP: physical pages are fixed
#else
    a.live_context=input.cell->context; a.page_count=input.cell->page_count;
#endif
    a.table_size=input.cell->table_size; a.reuse_rows=input.cell->reuse_rows;
    a.active=input.cell->valid!=0; return a;
}
#ifdef DEC_S2
// Batched step (cell->rows): the row's own session table / bounds. Every KV access of a row (append, indexer keys, scores,
// context) calls this once r is known, so one launch serves rows of different sessions. CP: page_count is the rank's
// physical page count (fixed). ibase is not read: index keys sit on the block table's pages, as the latent does.
__device__ __forceinline__ void for_row(DeviceAttn&,const G6Attn&,int){}
__device__ __forceinline__ void for_row(DeviceAttn& a,const ReplayInput& in,int r){
    const G6AttnRow* rows=in.cell->rows;if(!rows)return;
    const G6AttnRow x=rows[r];
    a.block_table=x.table;a.live_context=x.context;a.table_size=x.table_size;a.ibase=x.ibase;
#if defined(G6_CP) && G6_CP
    if(!a.cp_nr)a.page_count=x.page_count;
#else
    a.page_count=x.page_count;
#endif
}
#define FOR_ROW(a,in,r) ga::for_row(a,in,r)
#else
#define FOR_ROW(a,in,r)
#endif
__global__ void validate_replay(G6Attn fixed,G6AttnStepCell* cell) {
    const int t=threadIdx.x;
    if(t==0)*fixed.error=0;
    __syncthreads();
#if defined(G6_CP) && G6_CP
    const bool bounds=cell->context>0&&cell->context<=fixed.context&&
        (fixed.cp_nr||(cell->page_count>0&&cell->page_count<=fixed.page_count))&&
#else
    const bool bounds=cell->context>0&&cell->context<=fixed.context&&
        cell->page_count>0&&cell->page_count<=fixed.page_count&&
#endif
        cell->table_size>0&&cell->table_size<=fixed.table_size&&
        ((int64_t)cell->context+fixed.page_size-1)/fixed.page_size<=cell->table_size&&
        (fixed.reuse_indices?(cell->reuse_rows>0&&cell->reuse_rows<=fixed.reuse_rows&&
         (fixed.reuse_row_map||cell->reuse_rows>=fixed.rows)):cell->reuse_rows==0);
    if(!bounds){if(t==0)*fixed.error=32;}
    else for(int row=t;row<fixed.rows;row+=blockDim.x){
        const int pos=fixed.positions[row];
        int ctx=cell->context,pages=cell->page_count,sess=0;const int* table=fixed.block_table;
#ifdef DEC_S2
        if(cell->rows){   // batched step: this row's session (bounds as the cell's, per row; positions distinct within a session)
            const G6AttnRow x=cell->rows[row];
            const bool ok=x.table&&x.context>0&&x.context<=fixed.context&&
#if defined(G6_CP) && G6_CP
                (fixed.cp_nr||(x.page_count>0&&x.page_count<=fixed.page_count))&&
#else
                x.page_count>0&&x.page_count<=fixed.page_count&&
#endif
                x.table_size>0&&x.table_size<=fixed.table_size&&((int64_t)x.context+fixed.page_size-1)/fixed.page_size<=x.table_size;
            if(!ok){atomicOr(fixed.error,32u);continue;}
            ctx=x.context;pages=x.page_count;sess=x.sess;table=x.table;
        }
#endif
        if(pos<0||pos>=ctx)atomicOr(fixed.error,1u);
        else{
            const int pg=table[pos/fixed.page_size];
#if defined(G6_CP) && G6_CP
            if(!(fixed.cp_nr&&pg==G6_CP_REMOTE)&&(pg<0||pg>=(fixed.cp_nr?fixed.page_count:pages)))atomicOr(fixed.error,2u);   // CP: physical bound
#else
            if(pg<0||pg>=pages)atomicOr(fixed.error,2u);
#endif
        }
#ifdef DEC_S2
        if(cell->rows){for(int j=0;j<row;j++)if(pos==fixed.positions[j]&&cell->rows[j].sess==sess)atomicOr(fixed.error,1u);}
        else
#endif
        for(int j=0;j<row;j++)if(pos==fixed.positions[j])atomicOr(fixed.error,1u);
        if(fixed.reuse_indices&&fixed.reuse_row_map){
            const int src=fixed.reuse_row_map[row];
            if(src<0||src>=cell->reuse_rows)atomicOr(fixed.error,8u);
        }
    }
    __syncthreads();if(t==0)cell->valid=*fixed.error==0;
}

__device__ float bfloat(const void* p,int64_t i){return __bfloat162float(((const bf16*)p)[i]);}
__device__ float hfloat(const void* p,int64_t i){return __half2float(((const half*)p)[i]);}
__device__ float e4(uint8_t x){__nv_fp8_e4m3 a;a.__x=x;return (float)a;}
__device__ uint8_t q4(float x){return __nv_fp8_e4m3(x).__x;}
__device__ void error(const G6Attn& a,unsigned code){atomicOr(a.error,code);}
// UK / UV weights (attn.h). F8 (a.uks / a.uvs set, #50): E4M3 + block scale rounded to the BF16 the BF16 loader stores, so
// the same values; else BF16. The decode kernels take F8 as a template parameter (launches pick it by a.uks), so their
// BF16 instantiations are the code without the FP8 form.
__device__ __forceinline__ float kvb8(uint8_t b,float s){return __bfloat162float(__float2bfloat16_rn(e4(b)*s));}
// UK of head h, latent channel d < 512, q_nope channel k < 192 (the transposed [h][512][192] layout)
template<bool F8>
__device__ __forceinline__ float wuk(const G6Attn& a,int h,int d,int k){
    const int64_t i=((int64_t)h*512+d)*192+k;
    if constexpr(F8)return kvb8(((const uint8_t*)a.uk)[i],a.uks[((int64_t)h*4+(d>>7))*192+k]);
    else return bfloat(a.uk,i);
}
// UV of head h, value channel e < 256, latent channel k < 512 ([h][256][512])
template<bool F8>
__device__ __forceinline__ float wuv(const G6Attn& a,int h,int e,int k){
    const int64_t i=((int64_t)h*256+e)*512+k;
    if constexpr(F8)return kvb8(((const uint8_t*)a.uv)[i],a.uvs[((int64_t)h*256+e)*4+(k>>7)]);
    else return bfloat(a.uv,i);
}
#if defined(G6_CP) && G6_CP
// CP: the rank that scores key pos (indexer and split-K partial); every key is scored by exactly one rank
__device__ __forceinline__ bool cp_mine(const G6Attn& a,int pos){return !a.cp_nr||(pos/a.page_size)%a.cp_nr==a.cp_rank;}
// CP: rows whose page is stored elsewhere append nothing here (its owner appends it)
__device__ __forceinline__ bool cp_remote(const G6Attn& a,int pos){return a.cp_nr&&pos>=0&&pos/a.page_size<a.table_size&&a.block_table[pos/a.page_size]==G6_CP_REMOTE;}
#define CP_MINE(a,pos) ga::cp_mine(a,pos)
#define CP_REMOTE_ROW(a,pos) if(ga::cp_remote(a,pos))return;
#else
#define CP_MINE(a,pos) true
#define CP_REMOTE_ROW(a,pos)
#endif
__device__ void cs(int pos,int j,float& c,float& s){
    double sd,cd;sincos((double)pos*exp((-2.*j/64)*log(8000000.)),&sd,&cd);c=(float)cd;s=(float)sd;
}
#if PF_ROPE2
// PF_ROPE2: {cos,sin} from the PF_QOROPE table (bit-equal to cs for pos < cap), set at QO create; cs beyond cap or before
__device__ const float2* g_rope=nullptr;__device__ int g_rope_cap=0;
__device__ __forceinline__ void cs_t(int pos,int j,float& c,float& s){
    const float2* t=g_rope;if(t&&pos>=0&&pos<g_rope_cap){const float2 v=t[pos*32+j];c=v.x;s=v.y;}else cs(pos,j,c,s);
}
#define RCS cs_t
#else
#define RCS cs
#endif
__device__ float warp_sum(float x){for(int o=16;o;o>>=1)x+=__shfl_xor_sync(0xffffffff,x,o);return x;}
__device__ float warp_max(float x){for(int o=16;o;o>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,o));return x;}
__device__ int page(const DeviceAttn& a,int pos){
    if(pos<0 || pos>=a.live_context || pos/a.page_size>=a.table_size){error(a,1);return -1;}
    int p=a.block_table[pos/a.page_size];if(p<0||p>=a.page_count){error(a,2);return -1;}return p;
}
// page() for reads: a released page of the rows tier (page_count .. page_count + rt_vpages - 1) is valid too. Writes
// keep page(): a row is only appended to a page that is still local.
__device__ __forceinline__ int page_rd(const DeviceAttn& a,int pos){
    if(pos<0 || pos>=a.live_context || pos/a.page_size>=a.table_size){error(a,1);return -1;}
    int p=a.block_table[pos/a.page_size];
    if(p<0||p>=a.page_count+(a.rt_page?a.rt_vpages:0)){error(a,2);return -1;}return p;
}
// page()'s checks and errors; a page flagged remote reads its row from the group's resident slot when it has one. A
// released page has no local row to fall back on: no slot is error 0x40000 (the resolve had no room).
__device__ const uint8_t* kv_at(const DeviceAttn& a,int pos){
    int p=page_rd(a,pos);if(p<0)return nullptr;
    const int64_t row=(int64_t)p*a.page_size+pos%a.page_size;
    if(a.rt_page&&a.rt_page[p]){const int s=a.rt_table[row];if(s>=0)return a.rt_rows+(int64_t)s*a.rt_stride;}
    if(p>=a.page_count){error(a,0x40000);return nullptr;}
    return (const uint8_t*)a.mla_cache+row*KV_BYTES;
}
#if defined(G6_CP) && G6_CP
// CP: index keys are stored as the latent: on the pages of the block table (the replicated prefix, then this rank's
// pages past R), so a rank holds exactly the keys it scores (CP_MINE). The staged prefill view reads every key from the
// staging pool (runtime/prefill.cuh cp_pf_enter), or through index_table (S2 below R: the run's own table).
__device__ __forceinline__ int ipage(const DeviceAttn& a,int pos){
    if(a.index_table){if(pos<0||pos>=a.live_context||pos/a.page_size>=a.table_size){error(a,1);return -1;}
        const int p=a.index_table[pos/a.page_size];if(p<0||p>=a.page_count){error(a,2);return -1;}return p;}
    return page_rd(a,pos);
}
#else
__device__ __forceinline__ int ipage(const DeviceAttn& a,int pos){return page_rd(a,pos);}
#endif
// a released page's index keys stay on this rank, in the rows tier's arena (rt_ix)
__device__ const uint8_t* ik_at(const DeviceAttn& a,int pos,float& scale){
    int p=ipage(a,pos);if(p<0){scale=0;return nullptr;}
    const uint8_t* base=p<a.page_count?(const uint8_t*)a.index_cache+(int64_t)p*a.page_size*IDX_BYTES:
        a.rt_ix?a.rt_ix+(int64_t)(p-a.page_count)*a.page_size*IDX_BYTES:nullptr;
    if(!base){error(a,0x40000);scale=0;return nullptr;}
    scale=((const float*)(base+a.page_size*128))[pos%a.page_size];return base+(pos%a.page_size)*128;
}
// x[k] = element lane + 32 k of a 512-vector held by one warp -> H x, unscaled (Sylvester order: bits 0-4 are the lane,
// bits 5-8 are k). Every lane of the warp must call it. Also in an FP8 build: the remote rows' INT4 records (rt.cuh).
__device__ __forceinline__ void fwht16(float (&x)[16],int lane){
    #pragma unroll
    for(int h=1;h<16;h<<=1){
        #pragma unroll
        for(int k=0;k<16;k++)if(!(k&h)){const float a=x[k],b=x[k|h];x[k]=a+b;x[k|h]=a-b;}}
    #pragma unroll
    for(int o=1;o<32;o<<=1){
        #pragma unroll
        for(int k=0;k<16;k++){const float y=__shfl_xor_sync(0xffffffff,x[k],o);x[k]=(lane&o)?y-x[k]:x[k]+y;}}
}
constexpr float HSCALE=0.04419417382415922f;   // 1/sqrt(512): H is orthonormal, so H^-1 = H
// the INT4 row's quantizer, one 32-dim group, a dim a lane: s := the group's FP16 scale amax / 7, returns the lane's
// code q + 8, q in -7..7
__device__ __forceinline__ int kv4_code(float x,half& s){
    s=__float2half_rn(warp_max(fabsf(x))*(1.f/7.f));const float sf=__half2float(s);
    return (sf>0.f?(int)fminf(fmaxf(rintf(x/sf),-7.f),7.f):0)+8;
}
// the FP8 row's scale of one 128-dim group
__device__ __forceinline__ float fp8_scale(float amax){return fmaxf(amax/448.f,FLT_MIN);}
#if G6_KV4
__device__ float latent(const uint8_t* v,int d){return (float)(((v[d>>1]>>((d&1)*4))&15)-8)*__half2float(((const half*)(v+g6kv::SCALE_OFF))[d>>5]);}
// rows of 512 floats := H x (decode: the absorbed query before scores, the context before value_project). Warp per row.
__global__ void fwht_rows(float* p,int rows){
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x&31;if(row>=rows)return;
    float* r=p+(int64_t)row*512;float x[16];
    #pragma unroll
    for(int k=0;k<16;k++)x[k]=r[lane+32*k];
    fwht16(x,lane);
    #pragma unroll
    for(int k=0;k<16;k++)r[lane+32*k]=x[k]*HSCALE;
}
// Rotate in the ordinary basis, then store the score kernel's lane-contiguous vectors.
__global__ void fwht_rows_qt(float* p,int rows){
    __shared__ float sm[8][528];
    const int w=threadIdx.x>>5,row=blockIdx.x*8+w,lane=threadIdx.x&31;
    if(row>=rows)return;
    float* r=p+(int64_t)row*512;float x[16];
    #pragma unroll
    for(int k=0;k<16;k++)x[k]=r[lane+32*k];
    fwht16(x,lane);
    #pragma unroll
    for(int k=0;k<16;k++)sm[w][lane+33*k]=x[k]*HSCALE;
    __syncwarp();
    const int m=lane>>1,b=lane&1;
    #pragma unroll
    for(int c=0;c<4;c++){
        const int base=33*m+16*b+4*c;
        const float v0=sm[w][base],v1=sm[w][base+1],v2=sm[w][base+2],v3=sm[w][base+3];
        if((((uintptr_t)r)&15u)==0u)reinterpret_cast<float4*>(r)[c*32+lane]=make_float4(v0,v1,v2,v3);
        else{const int o=(c*32+lane)*4;r[o]=v0;r[o+1]=v1;r[o+2]=v2;r[o+3]=v3;}
    }
}
#define KV4_ROTATE_Q(p,rows,qt,st) do{if(!ga::kv4_fold()&&(rows)>0){KV4_COUNT_ROTATE();if(qt)ga::fwht_rows_qt<<<((rows)+7)/8,256,0,(st)>>>((p),(rows));else ga::fwht_rows<<<((rows)+7)/8,256,0,(st)>>>((p),(rows));}}while(0)
#define KV4_ROTATE(p,rows,st) do{if(!ga::kv4_fold()&&(rows)>0){KV4_COUNT_ROTATE();ga::fwht_rows<<<((rows)+7)/8,256,0,(st)>>>((p),(rows));}}while(0)
#else
__device__ float latent(const uint8_t* v,int d){return e4(v[d])*((const float*)(v+512))[d/128];}
#define KV4_ROTATE(p,rows,st) do{}while(0)
#define KV4_ROTATE_Q(p,rows,qt,st) do{(void)(qt);}while(0)
#endif

// The bodies of append_kv / append_index / prep_index / reuse take their row (and head, thread, shared slot) as arguments so
// attn_front (GR8_ATTN_FRONT) can run them in one launch; the kernels below call them with the launch indices.
template<class Input>
__device__ __forceinline__ void append_kv_row(Input input,int row){
    auto a=resolve(input);if(!a.active)return;
    int t=threadIdx.x,pos=a.positions[row];FOR_ROW(a,input,row);CP_REMOTE_ROW(a,pos)int pg=page(a,pos);if(pg<0)return;
#if G6_KV4
    __shared__ float v[512],sums[8],sc[4];
    float ss=0;
    for(int d=t;d<512;d+=256){float x=hfloat(a.kv_a,(int64_t)row*576+d);v[d]=x;ss=fmaf(x,x,ss);}
    ss=warp_sum(ss);if((t&31)==0)sums[t/32]=ss;__syncthreads();
    float total=0;for(int j=0;j<8;j++)total+=sums[j];float inv=rsqrtf(total/512+1e-5f);
    for(int d=t;d<512;d+=256)v[d]*=inv*bfloat(a.kv_norm,d);__syncthreads();
    // H x (warp 0), then INT4 per 32 dims with an FP16 scale amax / 7 (warp w: groups 2w and 2w + 1)
    __shared__ uint8_t code[512];
    if(t<32){float x[16];
        #pragma unroll
        for(int k=0;k<16;k++)x[k]=v[t+32*k];
        fwht16(x,t);
        #pragma unroll
        for(int k=0;k<16;k++)v[t+32*k]=x[k]*HSCALE;}
    __syncthreads();
    uint8_t* dst=(uint8_t*)a.mla_cache+((int64_t)pg*a.page_size+pos%a.page_size)*KV_BYTES;
    {const int w=t>>5,l=t&31;
     for(int g=2*w;g<2*w+2;g++){const float x=v[g*32+l];if(!isfinite(x))error(a,4);
        half s;code[g*32+l]=(uint8_t)kv4_code(x,s);
        if(l==0)((half*)(dst+g6kv::SCALE_OFF))[g]=s;}}
    __syncthreads();
    dst[t]=(uint8_t)(code[2*t]|(code[2*t+1]<<4));
#else
    // Reg-cached parallel-warp FP8 append (Suite 11 Part 2: 0-ULP exact, -0.10ms/78L, eliminates v[512] smem & 1 barrier)
    __shared__ float sums[8],mx0[8],mx1[8],sc[4];
    const int warp=t>>5,lane=t&31;
    const float x0=hfloat(a.kv_a,(int64_t)row*576+t);
    const float x1=hfloat(a.kv_a,(int64_t)row*576+t+256);
    float ss=warp_sum(fmaf(x1,x1,fmaf(x0,x0,0.f)));
    if(lane==0)sums[warp]=ss;
    __syncthreads();
    float total=0;
    #pragma unroll
    for(int j=0;j<8;j++)total+=sums[j];
    const float inv=rsqrtf(total/512+1e-5f);
    const float v0=x0*(inv*bfloat(a.kv_norm,t));
    const float v1=x1*(inv*bfloat(a.kv_norm,t+256));
    const float w0=warp_max(fabsf(v0)),w1=warp_max(fabsf(v1));
    if(lane==0){mx0[warp]=w0;mx1[warp]=w1;}
    __syncthreads();
    if(t<4){
        const float* arr=(t<2)?mx0:mx1;
        const int o=(t&1)*4;
        sc[t]=fp8_scale(fmaxf(fmaxf(arr[o],arr[o+1]),fmaxf(arr[o+2],arr[o+3])));
    }
    __syncthreads();
    uint8_t* dst=(uint8_t*)a.mla_cache+((int64_t)pg*a.page_size+pos%a.page_size)*KV_BYTES;
    if(!isfinite(v0)||!isfinite(v1))error(a,4);
    dst[t]=q4(v0/sc[t>>7]);
    dst[t+256]=q4(v1/sc[2+(t>>7)]);
    if(t<4)((float*)(dst+512))[t]=sc[t];
#endif
    if(t<32){float c,s;RCS(pos,t,c,s);float x=hfloat(a.kv_a,(int64_t)row*576+512+2*t),y=hfloat(a.kv_a,(int64_t)row*576+513+2*t);
        ((bf16*)(dst+g6kv::ROPE_OFF))[2*t]=__float2bfloat16_rn(x*c-y*s);((bf16*)(dst+g6kv::ROPE_OFF))[2*t+1]=__float2bfloat16_rn(y*c+x*s);}
}
template<class Input>
__global__ void append_kv(Input input){append_kv_row(input,blockIdx.x);}
// NH shared slots (hf < NH): attn_front runs two copies of a row in one block, each on its own slot
template<int NH,class Input>
__device__ __forceinline__ void append_index_row(Input input,int r,int t,int hf){
    auto a=resolve(input);if(!a.active)return;
    int pos=a.positions[r];FOR_ROW(a,input,r);CP_REMOTE_ROW(a,pos)int pg=ipage(a,pos);if(pg<0)return;   // CP: the page's owner appends it, as append_kv
    if(pg>=a.page_count){error(a,2);return;}   // a released page (rows tier) is never written
    __shared__ float v_[NH][128],sum_[NH][4],scale_[NH];float* v=v_[hf];float* sum=sum_[hf];float& scale=scale_[hf];
    float x=hfloat(a.index_k,(int64_t)r*128+t),s=warp_sum(x);if((t&31)==0)sum[t/32]=s;__syncthreads();
    float mean=(sum[0]+sum[1]+sum[2]+sum[3])/128;
    float dx=x-mean;float ss=warp_sum(dx*dx);__syncthreads();if((t&31)==0)sum[t/32]=ss;__syncthreads();
    v[t]=dx*rsqrtf((sum[0]+sum[1]+sum[2]+sum[3])/128+1e-6f)*bfloat(a.index_norm,t)+bfloat(a.index_bias,t);__syncthreads();
    if(t<32){float c,s;RCS(pos,t,c,s);float a=v[2*t],b=v[2*t+1];v[2*t]=a*c-b*s;v[2*t+1]=b*c+a*s;}__syncthreads();
    float mx=warp_max(fabsf(v[t]));if((t&31)==0)sum[t/32]=mx;__syncthreads();
    if(t==0)scale=exp2f(ceilf(log2f(fmaxf(fmaxf(fmaxf(sum[0],sum[1]),fmaxf(sum[2],sum[3])),1e-4f)/448.f)));__syncthreads();
    uint8_t* base=(uint8_t*)a.index_cache+(int64_t)pg*a.page_size*IDX_BYTES;
    if(!isfinite(v[t]))error(a,4);base[(pos%a.page_size)*128+t]=q4(v[t]/scale);
    if(t==0)((float*)(base+a.page_size*128))[pos%a.page_size]=scale;
}
template<class Input>
__global__ void append_index(Input input){append_index_row<1>(input,blockIdx.x,threadIdx.x,0);}
template<int NH,class Input>
__device__ __forceinline__ void prep_index_row(Input input,int start,half* q,float* w,int row,int h,int t,int hf){
    auto a=resolve(input);if(!a.active)return;
    int r=start+row;__shared__ float v_[NH][128],maxima_[NH][4],scale_[NH];float* v=v_[hf];float* maxima=maxima_[hf];float& scale=scale_[hf];
    v[t]=hfloat(a.index_q,((int64_t)r*32+h)*128+t);__syncthreads();
    if(t<32){float c,s;RCS(a.positions[r],t,c,s);float x=v[2*t],y=v[2*t+1];v[2*t]=x*c-y*s;v[2*t+1]=y*c+x*s;}__syncthreads();
    float mx=warp_max(fabsf(v[t]));if((t&31)==0)maxima[t/32]=mx;__syncthreads();
    if(t==0){float am=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));scale=exp2f(ceilf(log2f(fmaxf(am,1e-10f)/448.f)));
        w[row*32+h]=hfloat(a.index_weight,(int64_t)r*32+h)*scale*(1.f/64.f);}
    __syncthreads();q[((int64_t)row*32+h)*128+t]=__float2half_rn(e4(q4(v[t]/scale)));
}
template<class Input>
__global__ void prep_index(Input input,int start,half* q,float* w){prep_index_row<1>(input,start,q,w,blockIdx.x,blockIdx.y,threadIdx.x,0);}
// Four warps: two 16-head tiles x two 16-key tiles; no approximate candidate reduction.
// VEC=1 (GR8_IDX_VEC=1): when page_size >= 32 and the tile is this CP rank's, the tile's
// 32 keys are one contiguous 4 KB run of one page -> 16 B vector loads + fp8x2 -> half2 (index_scores_m's load). Same fp16
// key values (every e4m3 value is exact in fp16), same scales, same arithmetic below -> scores/ids/selection bit-identical (diff 0 every row). Otherwise (VEC=0, small pages, foreign tile) the scalar byte loop, unchanged.
template<int VEC=0,class Input>
__global__ void index_scores(Input input,int start,const half* q,const float* weights,float* scores,int* ids){
    auto a=resolve(input);if(!a.active)return;
    using namespace nvcuda;
    int row=blockIdx.y,r=start+row,t0=blockIdx.x*32,t=threadIdx.x,warp=t/32;FOR_ROW(a,input,r);
    __shared__ __align__(32) half key[32*128];
    __shared__ __align__(32) float products[32*32];
    __shared__ float scales[32];
    if(t0>a.positions[r]){if(t<32&&t0+t<a.context){scores[(int64_t)row*a.context+t0+t]=-INFINITY;ids[(int64_t)row*a.context+t0+t]=t0+t;}return;}
    if(VEC&&a.page_size>=32&&CP_MINE(a,t0)){
        const int live=min(32,a.live_context-t0);float scale=0;const uint8_t* src=live>0?ik_at(a,t0,scale):nullptr;
        if(t<32)scales[t]=src&&t<live?((const float*)(src-(t0%a.page_size)*128+a.page_size*128))[t0%a.page_size+t]:0.f;
        #pragma unroll
        for(int u=0;u<2;u++){const int i=t+u*128,col=i/8;   // 256 x 16 B
            uint4 v=src&&col<live?((const uint4*)src)[i]:make_uint4(0,0,0,0);const uint16_t* c=(const uint16_t*)&v;
            __half2* dst=(__half2*)key+i*8;
            #pragma unroll
            for(int k=0;k<8;k++)dst[k]=__half2(__nv_cvt_fp8x2_to_halfraw2(c[k],__NV_E4M3));}
    }else
    for(int i=t;i<32*128;i+=128){int col=i/128,dim=i%128,pos=t0+col;float scale=0;const uint8_t* src=pos<a.live_context&&CP_MINE(a,pos)?ik_at(a,pos,scale):nullptr;
        key[i]=__float2half_rn(src?e4(src[dim]):0);if(dim==0)scales[col]=scale;}
    __syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> A;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> B;
    wmma::fragment<wmma::accumulator,16,16,16,float> C;wmma::fill_fragment(C,0.f);
    int hs=(warp/2)*16,ts=(warp%2)*16;
    for(int k=0;k<128;k+=16){wmma::load_matrix_sync(A,q+((int64_t)row*32+hs)*128+k,128);wmma::load_matrix_sync(B,key+ts*128+k,128);wmma::mma_sync(C,A,B,C);}
    wmma::store_matrix_sync(products+hs*32+ts,C,32,wmma::mem_row_major);__syncthreads();
    if(t<32&&t0+t<a.context){float score=0;for(int h=0;h<32;h++)score+=fmaxf(products[h*32+t],0.f)*weights[row*32+h];score*=scales[t];
        int pos=t0+t;if(pos>a.positions[r]||!CP_MINE(a,pos))score=-INFINITY;else if(!isfinite(score)){error(a,4);score=-INFINITY;}
        scores[(int64_t)row*a.context+pos]=score;ids[(int64_t)row*a.context+pos]=pos;}
}
__global__ void offsets(int* p,int count,int context){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<=count)p[i]=i*context;}
template<class Input>
__global__ void top_from_sort(Input input,int start,const float* scores,const int* ids){
    auto a=resolve(input);if(!a.active)return;
    int row=blockIdx.x,r=start+row;for(int j=threadIdx.x;j<TOP;j+=256){int v=-1;
        if(j<a.context){int id=ids[(int64_t)row*a.context+j];float score=scores[(int64_t)row*a.context+j];if(isfinite(score)&&id>=0&&id<=a.positions[r])v=id;}
        a.indices[(int64_t)r*TOP+j]=v;}
}
#include "select.cuh"
template<class Input>
__device__ __forceinline__ void reuse_row(Input input,int start,int row){
    auto a=resolve(input);if(!a.active)return;int r=start+row;int src=a.reuse_row_map?a.reuse_row_map[r]:r;
    if(src<0||src>=a.reuse_rows){error(a,8);for(int j=threadIdx.x;j<TOP;j+=256)a.indices[(int64_t)r*TOP+j]=-1;return;}
    for(int j=threadIdx.x;j<TOP;j+=256)a.indices[(int64_t)r*TOP+j]=a.reuse_indices[(int64_t)src*TOP+j];
}
template<class Input>
__global__ void reuse(Input input,int start){reuse_row(input,start,blockIdx.x);}
// GR8_ATTN_POSIDX (use_posidx, E1): a full-index call whose capacity is <= TOP selects every key with a finite indexer
// score, i.e. every key at a position <= the row's own, so the indexer only sets the slots' order (the fp32 order of
// normalize and context). The positional index lists the row's keys in position order instead: slot j = key j for
// j <= the row's position, -1 after (the selector's padding). No indexer query, scores or selection.
template<class Input>
__device__ __forceinline__ void pos_index_row(Input input,int start,int row){
    auto a=resolve(input);if(!a.active)return;const int r=start+row;FOR_ROW(a,input,r);
    const int p=min(a.positions[r],a.live_context-1);
    for(int j=threadIdx.x;j<TOP;j+=blockDim.x)a.indices[(int64_t)r*TOP+j]=j<=p?j:-1;
}
template<class Input>
__global__ void pos_index(Input input,int start){pos_index_row(input,start,blockIdx.x);}
// GR8_ATTN_FRONT=1 (attn_front_on; g6_attn_replay_run with one query tile): the step's front kernels in one launch of
// 256-thread blocks: [0, n) append_kv rows; then a full-index layer's append_index rows, one per block, the row run twice
// (threads 0-127 and 128-255, each on its own shared slot: the same bytes stored twice, the same error bits), and its
// prep_index rows two heads per block (threads 0-127 head 2y, 128-255 head 2y + 1); or a shared layer's reuse rows. Each
// body is the kernel's own. They touch disjoint buffers (the MLA cache row; the index cache row; w.iq / w.weights from
// index_q, index_weight and positions; the indices from reuse_indices), so no block reads what another writes and the
// bytes are those of the separate launches. grid n * (index ? 18 : 2), block 256.
template<class Input>
__global__ void __launch_bounds__(256) attn_front(Input input,int n,half* iq,float* iw){
    const int b=blockIdx.x,t=threadIdx.x;
    if(b<n){append_kv_row(input,b);return;}
    if(!iq){reuse_row(input,0,b-n);return;}
    if(b<2*n){append_index_row<2>(input,b-n,t&127,t>>7);return;}
    const int k=b-2*n;prep_index_row<2>(input,0,iq,iw,k/16,2*(k%16)+(t>>7),t&127,t>>7);
}
// GR8_ATTN_POSIDX (use_posidx) on a full-index layer: attn_front with its prep_index rows replaced by the pos_index rows,
// one per block (they write only the indices). grid n * 3, block 256.
template<class Input>
__global__ void __launch_bounds__(256) attn_front_pos(Input input,int n){
    const int b=blockIdx.x,t=threadIdx.x;
    if(b<n){append_kv_row(input,b);return;}
    if(b<2*n){append_index_row<2>(input,b-n,t&127,t>>7);return;}
    pos_index_row(input,0,b-2*n);
}
template<bool F8=false,class Input>
__global__ void absorb(Input input,int start,float* q,float* rope){
    auto a=resolve(input);if(!a.active)return;
    int row=blockIdx.z,r=start+row,h=blockIdx.y,d=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(d<512){float sum=0;for(int k=lane;k<192;k+=32)sum=fmaf(hfloat(a.q_b,((int64_t)r*a.heads+h)*256+k),wuk<F8>(a,h,d,k),sum);
        sum=warp_sum(sum);if(lane==0)q[((int64_t)row*a.heads+h)*512+d]=sum;}
    if(blockIdx.x==0&&threadIdx.x<32){float c,s;RCS(a.positions[r],threadIdx.x,c,s);int j=threadIdx.x;
        float x=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+192+2*j),y=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+193+2*j);
        rope[((int64_t)row*a.heads+h)*64+2*j]=x*c-y*s;rope[((int64_t)row*a.heads+h)*64+2*j+1]=y*c+x*s;}
}
template<class Input>
__global__ void mla_scores(Input input,int start,const float* q,const float* rope,float* score){
    auto a=resolve(input);if(!a.active)return;
    int row=blockIdx.z,r=start+row,h=blockIdx.y,j=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,t=threadIdx.x;FOR_ROW(a,input,r);
    __shared__ float qr[512],rp[64];for(int d=t;d<512;d+=256)qr[d]=q[((int64_t)row*a.heads+h)*512+d];if(t<64)rp[t]=rope[((int64_t)row*a.heads+h)*64+t];__syncthreads();
    int id=a.indices[(int64_t)r*TOP+j];const uint8_t* v=(id>=0&&id<=a.positions[r]&&CP_MINE(a,id))?kv_at(a,id):nullptr;float sum=0;
    if(v){for(int d=lane;d<512;d+=32)sum=fmaf(qr[d],latent(v,d),sum);for(int d=lane;d<64;d+=32)sum=fmaf(rp[d],__bfloat162float(((const bf16*)(v+g6kv::ROPE_OFF))[d]),sum);}
    sum=warp_sum(sum);if(lane==0)score[((int64_t)row*a.heads+h)*TOP+j]=v?sum*(1.f/16):-INFINITY;
}
template<class Input>
__global__ void __launch_bounds__(256) normalize(Input input,float* scores){
    auto a=resolve(input);if(!a.active)return;
    static_assert(TOP%256==0,"normalize: TOP multiple of 256");
    constexpr int NTK=TOP/256;
    int i=blockIdx.x,t=threadIdx.x;float* p=scores+(int64_t)i*TOP;__shared__ float tmp[8],mx,den;
    float x[NTK],m=-INFINITY;
    #pragma unroll
    for(int k=0;k<NTK;k++){const float v=p[t+k*256];x[k]=v;m=fmaxf(m,v);}
    m=warp_max(m);if((t&31)==0)tmp[t/32]=m;__syncthreads();
    if(t==0){mx=-INFINITY;for(int j=0;j<8;j++)mx=fmaxf(mx,tmp[j]);}__syncthreads();
    const float mval=mx;const bool mfin=isfinite(mval);
    float s=0;
    #pragma unroll
    for(int k=0;k<NTK;k++){const float v=(mfin&&x[k]!=-INFINITY)?expf(x[k]-mval):0.f;x[k]=v;s+=v;}
    s=warp_sum(s);if((t&31)==0)tmp[t/32]=s;__syncthreads();
    if(t==0){den=0;for(int j=0;j<8;j++)den+=tmp[j];if(den==0)error(a,16);}__syncthreads();
    const float dval=den;const bool dpos=dval>0.f;
    #pragma unroll
    for(int k=0;k<NTK;k++)p[t+k*256]=(dpos&&x[k]!=0.f)?x[k]/dval:0.f;
}
// r2v41 Suite 16: active-partition softmax normalize for a.context <= TOP && !rt_page && !reuse_row_map && ctx3.
// Slots >= nact*256 have id == -1 (scores == -inf) and context_pk3 never reads probs for dead slots.
// Breaks the M=48 L2 spill cliff (-5.25 ms @ M=48, -0.83 ms @ M=32, -0.24 ms @ M=16; REG:28 STACK:0, 0-ULP).
template<class Input>
__global__ void __launch_bounds__(256) normalize_act(Input input,int start,float* scores){
    auto a=resolve(input);if(!a.active)return;
    static_assert(TOP%256==0,"normalize_act: TOP multiple of 256");
    constexpr int NTK=TOP/256;
    const int i=blockIdx.x,t=threadIdx.x;
    const int r=start+i/a.heads;
    const int pos=a.positions[r];
    const int nact=pos>=0?min(NTK,pos/256+1):0;
    float* p=scores+(int64_t)i*TOP;
    __shared__ float tmp[8],mx,den;
    float x[NTK],m=-INFINITY;
    #pragma unroll
    for(int k=0;k<NTK;k++){if(k<nact){const float v=p[t+k*256];x[k]=v;m=fmaxf(m,v);}else x[k]=-INFINITY;}
    m=warp_max(m);if((t&31)==0)tmp[t/32]=m;__syncthreads();
    if(t==0){mx=-INFINITY;for(int j=0;j<8;j++)mx=fmaxf(mx,tmp[j]);}__syncthreads();
    const float mval=mx;const bool mfin=isfinite(mval);
    float s=0;
    #pragma unroll
    for(int k=0;k<NTK;k++){if(k<nact){const float v=(mfin&&x[k]!=-INFINITY)?expf(x[k]-mval):0.f;x[k]=v;s+=v;}}
    s=warp_sum(s);if((t&31)==0)tmp[t/32]=s;__syncthreads();
    if(t==0){den=0;for(int j=0;j<8;j++)den+=tmp[j];if(den==0)error(a,16);}__syncthreads();
    const float dval=den;const bool dpos=dval>0.f;
    #pragma unroll
    for(int k=0;k<NTK;k++){if(k<nact)p[t+k*256]=(dpos&&x[k]!=0.f)?x[k]/dval:0.f;}
}
template<class Input>
__global__ void context_parts(Input input,int start,const float* probs,float* parts){
    auto a=resolve(input);if(!a.active)return;
    int row=blockIdx.z,r=start+row,h=blockIdx.y,part=blockIdx.x,t=threadIdx.x;float lo=0,hi=0;FOR_ROW(a,input,r);
    const float* p=probs+((int64_t)row*a.heads+h)*TOP;
    // One lookup per selected position/CTA instead of per output thread/position.
    // Keep the original 8 partials and each partial's 256-FMA order unchanged.
    __shared__ uintptr_t rows[TOP/PART];
    __shared__ float probability[TOP/PART],scales[(TOP/PART)*4];
    const int slot=part*(TOP/PART)+t,id=a.indices[(int64_t)r*TOP+slot];
    const float prob=p[slot];const uint8_t* src=nullptr;
    if(id>=0&&id<=a.positions[r]&&prob!=0)src=kv_at(a,id);
    rows[t]=(uintptr_t)src;probability[t]=prob;
#if G6_KV4
    __syncthreads();
    #pragma unroll 4
    for(int j=0;j<TOP/PART;j++){
        const uint8_t* v=(const uint8_t*)rows[j];if(!v)continue;
        float weight=probability[j];
        lo=fmaf(weight,latent(v,t),lo);
        hi=fmaf(weight,latent(v,t+256),hi);
    }
#else
    if(src)for(int g=0;g<4;g++)scales[t*4+g]=((const float*)(src+512))[g];
    __syncthreads();
    #pragma unroll 4
    for(int j=0;j<TOP/PART;j++){
        const uint8_t* v=(const uint8_t*)rows[j];if(!v)continue;
        float weight=probability[j];
        lo=fmaf(weight,e4(v[t])*scales[j*4+(t>>7)],lo);
        hi=fmaf(weight,e4(v[t+256])*scales[j*4+2+(t>>7)],hi);
    }
#endif
    float* dst=parts+(((int64_t)row*a.heads+h)*PART+part)*512;dst[t]=lo;dst[t+256]=hi;
}
// P = TOP/SP partials (GR8_ATTN_CTX3_SP, run_body: 16 or 32), summed in partition order
struct Kv4RotSmem { float v[512]; };
struct Kv4NoSmem { float v[1]; };
template<class Input,int P=PART,bool ROT=false>
__global__ void __launch_bounds__(256) merge_parts(Input input,const float* parts,float* out){
    __shared__ typename std::conditional<ROT,Kv4RotSmem,Kv4NoSmem>::type sm;
    auto a=resolve(input);if(!a.active)return;
    const int rowhead=blockIdx.x,t=threadIdx.x;
    for(int d=t;d<512;d+=256){float s=0;for(int part=0;part<P;part++)s+=parts[((int64_t)rowhead*P+part)*512+d];
        if constexpr(!ROT)out[(int64_t)rowhead*512+d]=s;else sm.v[d]=s;}
    if constexpr(ROT){
        __syncthreads();
        if(t<32){float x[16];
            #pragma unroll
            for(int k=0;k<16;k++)x[k]=sm.v[t+32*k];
            fwht16(x,t);
            #pragma unroll
            for(int k=0;k<16;k++)out[(int64_t)rowhead*512+t+32*k]=x[k]*HSCALE;
        }
    }
}
// r2v40 Suite 15a: 128-thread float4 merge_parts (0-ULP, same part=0..P-1 order).
// When ACT=true (a.context <= TOP && !rt_page && !reuse_row_map), every slot > positions[r] is -1 so parts >= nact
// are +0.0f; skipping them + canonicalizing -0.0f -> +0.0f when nact < P is bit-identical and avoids the L2 spill cliff.
template<class Input,int P=PART,bool ACT=false>
__global__ void __launch_bounds__(128) merge_parts_v4(Input input,int start,const float* __restrict__ parts,float* __restrict__ out){
    auto a=resolve(input);if(!a.active)return;
    const int rh=blockIdx.x,t=threadIdx.x;
    float4 s=make_float4(0.f,0.f,0.f,0.f);
    const float4* p4=reinterpret_cast<const float4*>(parts+((int64_t)rh*P)*512)+t;
    if constexpr(ACT){
        const int r=start+rh/a.heads;
        const int pos=a.positions[r];
        const int nact=pos>=0?min(P,pos/(TOP/P)+1):0;
        for(int p=0;p<nact;p++){
            const float4 v=__ldg(p4+p*128);
            s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
        }
        if(nact<P){s.x+=0.f;s.y+=0.f;s.z+=0.f;s.w+=0.f;}
    }else{
        #pragma unroll
        for(int p=0;p<P;p++){
            const float4 v=__ldg(p4+p*128);
            s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
        }
    }
    reinterpret_cast<float4*>(out+(int64_t)rh*512)[t]=s;
}
template<bool F8=false,class Input>
__global__ void value_project(Input input,int start,const float* context){
    auto a=resolve(input);if(!a.active)return;
    int row=blockIdx.z,r=start+row,h=blockIdx.y,d=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;float sum=0;
    for(int k=lane;k<512;k+=32)sum=fmaf(context[((int64_t)row*a.heads+h)*512+k],wuv<F8>(a,h,d,k),sum);
    sum=warp_sum(sum);if(lane==0)((half*)a.output)[((int64_t)r*a.heads+h)*256+d]=__float2half_rn(sum);
}
// DEC_AVP: absorb / value_project for all rows of a call in one launch. Grid has no row axis:
// each warp loads its whole lane-strided weight row (k = lane + 32m) into registers once, then per row runs the same
// fmaf chain over the same k order, the same warp_sum, and lane 0 stores, so every q / rope / output byte matches the
// per-row kernels. The inputs of the rows (q_b, context) are staged in shared memory as bit copies.
constexpr int AVP_ROWS=8;   // rows staged at a time (smem 16 KB in value_project_m); a launch takes any row count
// n may exceed AVP_ROWS: the rows are staged AVP_ROWS at a time and the weight row stays in registers
template<bool F8=false,class Input>
__global__ void absorb_m(Input input,int start,int n,float* q,float* rope){
    auto a=resolve(input);if(!a.active)return;
    int h=blockIdx.y,d=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,t=threadIdx.x;
    __shared__ float qb[AVP_ROWS][192];
    float u[6];
    #pragma unroll
    for(int m=0;m<6;m++)u[m]=wuk<F8>(a,h,d,lane+32*m);
    for(int c=0;c<n;c+=AVP_ROWS){const int nc=min(AVP_ROWS,n-c);
        if(c)__syncthreads();
        for(int i=t;i<nc*192;i+=256){int row=i/192,k=i%192;qb[row][k]=hfloat(a.q_b,((int64_t)(start+c+row)*a.heads+h)*256+k);}
        __syncthreads();
        for(int row=0;row<nc;row++){float sum=0;
            #pragma unroll
            for(int m=0;m<6;m++)sum=fmaf(qb[row][lane+32*m],u[m],sum);
            sum=warp_sum(sum);if(lane==0)q[((int64_t)(c+row)*a.heads+h)*512+d]=sum;}}
    if(blockIdx.x==0&&threadIdx.x<32)for(int row=0;row<n;row++){int r=start+row;float c,s;RCS(a.positions[r],threadIdx.x,c,s);int j=threadIdx.x;
        float x=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+192+2*j),y=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+193+2*j);
        rope[((int64_t)row*a.heads+h)*64+2*j]=x*c-y*s;rope[((int64_t)row*a.heads+h)*64+2*j+1]=y*c+x*s;}
}
template<bool F8=false,class Input>
__global__ void __launch_bounds__(256) value_project_m(Input input,int start,int n,const float* context){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,warp=threadIdx.x>>5,d=blockIdx.x*8+warp,lane=threadIdx.x&31,t=threadIdx.x;
    __shared__ __align__(16) float ctx[AVP_ROWS][512];
    __shared__ __align__(16) half out_s[AVP_ROWS][8];
    float u[16];
    if constexpr(F8){
        const int64_t base=((int64_t)h*256+d)*512+lane;
        const uint8_t* up=(const uint8_t*)a.uv+base;
        const float* sp=a.uvs+((int64_t)h*256+d)*4;
        float sv[4];
        if((((uintptr_t)sp)&15u)==0u){const float4 sc=*(const float4*)sp;sv[0]=sc.x;sv[1]=sc.y;sv[2]=sc.z;sv[3]=sc.w;}
        else{sv[0]=sp[0];sv[1]=sp[1];sv[2]=sp[2];sv[3]=sp[3];}
        #pragma unroll
        for(int m=0;m<16;m++)u[m]=kvb8(up[32*m],sv[m>>2]);
    }else{
        #pragma unroll
        for(int m=0;m<16;m++)u[m]=wuv<false>(a,h,d,lane+32*m);
    }
    const bool ctx_al16=(((uintptr_t)context)&15u)==0u;
    const bool out_al16=(((uintptr_t)a.output)&15u)==0u;
    for(int c=0;c<n;c+=AVP_ROWS){const int nc=min(AVP_ROWS,n-c);
        if(c)__syncthreads();
        if(ctx_al16){
            for(int i=t;i<nc*128;i+=256){const int row=i>>7,k4=(i&127)<<2;
                *(float4*)&ctx[row][k4]=*(const float4*)(context+((int64_t)(c+row)*a.heads+h)*512+k4);}
        }else{
            for(int i=t;i<nc*512;i+=256){const int row=i>>9,k=i&511;ctx[row][k]=context[((int64_t)(c+row)*a.heads+h)*512+k];}
        }
        __syncthreads();
        for(int row=0;row<nc;row++){float sum=0;
            #pragma unroll
            for(int m=0;m<16;m++)sum=fmaf(ctx[row][lane+32*m],u[m],sum);
            sum=warp_sum(sum);if(lane==0)out_s[row][warp]=__float2half_rn(sum);}
        __syncthreads();
        if(out_al16){
            if(t<nc)*(uint4*)((half*)a.output+((int64_t)(start+c+t)*a.heads+h)*256+blockIdx.x*8)=*(const uint4*)&out_s[t][0];
        }else if(t<nc*8){
            const int row=t>>3,w0=t&7;
            ((half*)a.output)[((int64_t)(start+c+row)*a.heads+h)*256+blockIdx.x*8+w0]=out_s[row][w0];
        }
    }
}
// value_project_m2<R,MINB,F8>: 0-ULP multi-output value_project_m (R outputs/warp, grid (32/R, heads), block 256).
// Identical fmaf chain (m=0..15), warp_sum, and __float2half_rn per (row, h, d) -> bit-exact with value_project_m,
// while cutting context smem reloads & CTA launches by R (Suite 14b GB10: -0.63ms@M4..-2.42ms@M16..-7.34ms@M48).
template<int R,int MINB,bool F8=false,class Input>
__global__ void __launch_bounds__(256,MINB) value_project_m2(Input input,int start,int n,const float* context){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,warp=threadIdx.x>>5,d0=blockIdx.x*8*R+warp,lane=threadIdx.x&31,t=threadIdx.x;
    __shared__ __align__(16) float ctx[AVP_ROWS][512];
    __shared__ __align__(16) half out_s[AVP_ROWS][8*R];
    float u[R][16];
    if constexpr(F8){
        #pragma unroll
        for(int r=0;r<R;r++){
            const int d=d0+8*r;
            const uint8_t* up=(const uint8_t*)a.uv+((int64_t)h*256+d)*512+lane;
            const float* sp=a.uvs+((int64_t)h*256+d)*4;
            float sv[4];
            if((((uintptr_t)sp)&15u)==0u){const float4 sc=*(const float4*)sp;sv[0]=sc.x;sv[1]=sc.y;sv[2]=sc.z;sv[3]=sc.w;}
            else{sv[0]=sp[0];sv[1]=sp[1];sv[2]=sp[2];sv[3]=sp[3];}
            #pragma unroll
            for(int m=0;m<16;m++)u[r][m]=kvb8(__ldg(up+32*m),sv[m>>2]);
        }
    }else{
        #pragma unroll
        for(int r=0;r<R;r++){
            const int d=d0+8*r;
            #pragma unroll
            for(int m=0;m<16;m++)u[r][m]=wuv<false>(a,h,d,lane+32*m);
        }
    }
    const bool ctx_al16=(((uintptr_t)context)&15u)==0u;
    const bool out_al16=(((uintptr_t)a.output)&15u)==0u;
    for(int c=0;c<n;c+=AVP_ROWS){const int nc=min(AVP_ROWS,n-c);
        if(c)__syncthreads();
        if(ctx_al16){
            for(int i=t;i<nc*128;i+=256){const int row=i>>7,k4=(i&127)<<2;
                *(float4*)&ctx[row][k4]=*(const float4*)(context+((int64_t)(c+row)*a.heads+h)*512+k4);}
        }else{
            for(int i=t;i<nc*512;i+=256){const int row=i>>9,k=i&511;ctx[row][k]=context[((int64_t)(c+row)*a.heads+h)*512+k];}
        }
        __syncthreads();
        for(int row=0;row<nc;row++){
            float s[R];
            #pragma unroll
            for(int r=0;r<R;r++){
                float sum=0;
                #pragma unroll
                for(int m=0;m<16;m++)sum=fmaf(ctx[row][lane+32*m],u[r][m],sum);
                s[r]=sum;
            }
            #pragma unroll
            for(int r=0;r<R;r++)s[r]=warp_sum(s[r]);
            if(lane==0){
                #pragma unroll
                for(int r=0;r<R;r++)out_s[row][8*r+warp]=__float2half_rn(s[r]);
            }
        }
        __syncthreads();
        if(out_al16){
            if(t<nc*R){
                const int row=t/R,seg=t%R;
                *(uint4*)((half*)a.output+((int64_t)(start+c+row)*a.heads+h)*256+blockIdx.x*8*R+seg*8)=*(const uint4*)&out_s[row][seg*8];
            }
        }else{
            for(int i=t;i<nc*8*R;i+=256){
                const int row=i/(8*R),j=i%(8*R);
                ((half*)a.output)[((int64_t)(start+c+row)*a.heads+h)*256+blockIdx.x*8*R+j]=out_s[row][j];
            }
        }
    }
}
// absorb_m2<R,QT>: absorb_m with R outputs per warp and the q_b rows staged in one round trip.
// Warp w of block x owns d = 8R x + w + 8i (i < R): its R lane-strided weight rows are loaded first (6R loads in flight);
// a chunk of <= AVP_ROWS q_b rows is staged with 16 B loads, each half converted by __half2float (= hfloat; absorb_m's
// loop was one 2 B load and store per round trip); per row each of the R sums is absorb_m's: the same fmaf chain over
// k = lane + 32m, m = 0..5, from 0, the same warp_sum, lane 0 stores. Rope: the last block column (no weights), warp w
// rows w, w + 8, ..: absorb_m's formula and stores (absorb_m ran every row in block 0). QT (GR8_ATTN_QT, attn_qt): q and
// rope stored lane-transposed for scores_sc<S,TR,true> (decode-small.cuh): q of (row, head) at float (c*32 + l)*4 + e
// for d = l + 32(4c + e), rope at l*2 + k for j = l + 32k; the same values. Needs q_b 16 B aligned (dispatch).
// Launched with R = 1, QT = true only (launch_absorb_m2, under GR8_ATTN_QT).
// grid (64/R + 1, heads), block 256; registers capped for one wave (R <= 4: 6 blocks / SM, 64/R + 1 blocks per head; R = 8: 3).
template<int R,bool QT,bool F8=false,class Input>
__global__ void __launch_bounds__(256,R==8?3:(R==4?4:6)) absorb_m2(Input input,int start,int n,float* q,float* rope){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,w=threadIdx.x/32,lane=threadIdx.x%32,t=threadIdx.x;
    if(blockIdx.x==gridDim.x-1){
        for(int row=w;row<n;row+=8){int r=start+row;float c,s;RCS(a.positions[r],lane,c,s);int j=lane;
            float x=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+192+2*j),y=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+193+2*j);
            float* o=rope+((int64_t)row*a.heads+h)*64;
            if(QT){o[(2*j%32)*2+2*j/32]=x*c-y*s;o[((2*j+1)%32)*2+(2*j+1)/32]=y*c+x*s;}
            else{o[2*j]=x*c-y*s;o[2*j+1]=y*c+x*s;}}
        return;}
    const int d0=blockIdx.x*8*R+w;
    __shared__ __align__(16) float qb[AVP_ROWS][192];
    float u[R][6];
    if constexpr(F8 && 8*R<=128){
        // All d0+8*i (i=0..R-1) share identical d>>7 group -> hoist 6 uks loads (Suite 11 Part 3: 0-ULP exact)
        const float* sp=a.uks+((int64_t)h*4+(d0>>7))*192+lane;
        float sc[6];
        #pragma unroll
        for(int m=0;m<6;m++)sc[m]=__ldg(sp+32*m);
        #pragma unroll
        for(int i=0;i<R;i++){
            const uint8_t* up=((const uint8_t*)a.uk)+((int64_t)h*512+d0+8*i)*192+lane;
            #pragma unroll
            for(int m=0;m<6;m++)u[i][m]=kvb8(__ldg(up+32*m),sc[m]);
        }
    }else{
        #pragma unroll
        for(int i=0;i<R;i++)
            #pragma unroll
            for(int m=0;m<6;m++)u[i][m]=wuk<F8>(a,h,d0+8*i,lane+32*m);
    }
    for(int c=0;c<n;c+=AVP_ROWS){const int nc=min(AVP_ROWS,n-c);
        if(c)__syncthreads();
        if(t<nc*24){const int row=t/24,k=(t%24)*8;   // 24 x 16 B per row, nc*24 <= 192 threads
            const uint4 v=*(const uint4*)((const half*)a.q_b+((int64_t)(start+c+row)*a.heads+h)*256+k);const half* hv=(const half*)&v;
            #pragma unroll
            for(int e=0;e<8;e++)qb[row][k+e]=__half2float(hv[e]);}
        __syncthreads();
        for(int row=0;row<nc;row++){float s[R];
            #pragma unroll
            for(int i=0;i<R;i++){float sum=0;
                #pragma unroll
                for(int m=0;m<6;m++)sum=fmaf(qb[row][lane+32*m],u[i][m],sum);
                s[i]=sum;}
            #pragma unroll
            for(int i=0;i<R;i++)s[i]=warp_sum(s[i]);
            if(lane==0){float* o=q+((int64_t)(c+row)*a.heads+h)*512;
                #pragma unroll
                for(int i=0;i<R;i++){const int d=d0+8*i;if(QT)o[((d>>7)*32+(d&31))*4+((d>>5)&3)]=s[i];else o[d]=s[i];}}}}
}
// GR8_AVP1=1 (default off; tp3-avp-onelaunch): one launch for any n, weights in registers, rows staged AVP_STAGE at a time.
constexpr int AVP_STAGE=8;
template<bool F8=false,class Input>
__global__ void absorb_m1(Input input,int start,int n,float* q,float* rope){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,d=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,t=threadIdx.x;
    __shared__ float qb[AVP_STAGE][192];
    {const int m=min(AVP_STAGE,n);
     for(int i=t;i<m*192;i+=256){int row=i/192,k=i%192;qb[row][k]=hfloat(a.q_b,((int64_t)(start+row)*a.heads+h)*256+k);}}
    float u[6];
    #pragma unroll
    for(int m=0;m<6;m++)u[m]=wuk<F8>(a,h,d,lane+32*m);
    for(int r0=0;r0<n;r0+=AVP_STAGE){const int m=min(AVP_STAGE,n-r0);
        if(r0){__syncthreads();
            for(int i=t;i<m*192;i+=256){int row=i/192,k=i%192;qb[row][k]=hfloat(a.q_b,((int64_t)(start+r0+row)*a.heads+h)*256+k);}}
        __syncthreads();
        for(int row=0;row<m;row++){float sum=0;
            #pragma unroll
            for(int k=0;k<6;k++)sum=fmaf(qb[row][lane+32*k],u[k],sum);
            sum=warp_sum(sum);if(lane==0)q[((int64_t)(r0+row)*a.heads+h)*512+d]=sum;}
    }
    if(threadIdx.x<32)for(int row=blockIdx.x;row<n;row+=gridDim.x){int r=start+row;float c,s;RCS(a.positions[r],threadIdx.x,c,s);int j=threadIdx.x;
        float x=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+192+2*j),y=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+193+2*j);
        rope[((int64_t)row*a.heads+h)*64+2*j]=x*c-y*s;rope[((int64_t)row*a.heads+h)*64+2*j+1]=y*c+x*s;}
}
template<bool F8=false,class Input>
__global__ void value_project_m1(Input input,int start,int n,const float* context){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,d=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,t=threadIdx.x;
    __shared__ __align__(16) float ctx[AVP_STAGE][512];
    {const int m=min(AVP_STAGE,n);
     for(int i=t;i<m*128;i+=256){int row=i/128,k=(i%128)*4;*(float4*)&ctx[row][k]=*(const float4*)&context[((int64_t)row*a.heads+h)*512+k];}}
    float u[16];
    #pragma unroll
    for(int m=0;m<16;m++)u[m]=wuv<F8>(a,h,d,lane+32*m);
    for(int r0=0;r0<n;r0+=AVP_STAGE){const int m=min(AVP_STAGE,n-r0);
        if(r0){__syncthreads();
            for(int i=t;i<m*128;i+=256){int row=i/128,k=(i%128)*4;*(float4*)&ctx[row][k]=*(const float4*)&context[((int64_t)(r0+row)*a.heads+h)*512+k];}}
        __syncthreads();
        float out[AVP_STAGE];
        if(m==AVP_STAGE){
            #pragma unroll
            for(int row=0;row<AVP_STAGE;row++){float sum=0;
                #pragma unroll
                for(int k=0;k<16;k++)sum=fmaf(ctx[row][lane+32*k],u[k],sum);out[row]=sum;}
            #pragma unroll
            for(int row=0;row<AVP_STAGE;row++)out[row]=warp_sum(out[row]);
        }else{
            #pragma unroll
            for(int row=0;row<AVP_STAGE;row++)if(row<m){float sum=0;
                #pragma unroll
                for(int k=0;k<16;k++)sum=fmaf(ctx[row][lane+32*k],u[k],sum);out[row]=warp_sum(sum);}
        }
        if(lane==0){
            #pragma unroll
            for(int row=0;row<AVP_STAGE;row++)if(row<m)((half*)a.output)[((int64_t)(start+r0+row)*a.heads+h)*256+d]=__float2half_rn(out[row]);}
    }
}
// Host-side, read once (first decode call precedes graph capture). Tests may assign it.
static int& avp1_on(){static int v=knob::avp1();return v;}
// GR8_ATTN_CTX2 (default 0 = off; decode-small.cuh): replaces context_parts_heads on its own calls. 1 / 2 = context_parts_heads
// with 32 / 64 gathered pairs per batch, 3 / 4 = context_pk with 16 / 32 (two batches in flight): bit-identical parts.
// FP8 KV only. Host-side, read once (before graph capture); tests may assign it.
static int& attn_ctx2(){static int v=[]{
#if G6_KV4
    return 0;
#else
    return int(knob::attn_ctx2());
#endif
    }();return v;}
// GR8_ATTN_CTX3 (default 0 = off; decode-small.cuh context_pk3): replaces context_parts_heads / GR8_ATTN_CTX2 on their calls.
// 1 / 2 = PB 16 / 32 gathered pairs per batch over D = 256 dims per CTA, 3 / 4 = the same over D = 512. GR8_ATTN_CTX3_HG =
// 2 / 4 / 8 forces the head group (default: 4 up to 4 rows, then 8, as context_parts_heads). Bit-identical parts. FP8 KV only.
// GR8_ATTN_SEL2=<CH> (8 / 16 / 32 / 64, default 0 = off; select.cuh rank_selected): the decode selector's final sort as a
// rank by count over CH CTAs per row. GR8_IDX_GRP=<G> (1..64, default 0 = off; idx31.cuh index_scores_g): the decode
// per-row indexer reads each key tile once for up to G rows of one session. Both bit-identical, decode run_body only.
// Host-side, read once (before graph capture); tests may assign them.
static int& attn_ctx3(){static int v=[]{
#if G6_KV4
    return 0;
#else
    return int(knob::attn_ctx3());
#endif
    }();return v;}
static int& attn_ctx3_hg(){static int v=int(knob::attn_ctx3_hg());return v;}
static int& attn_sel2(){static int v=int(knob::attn_sel2());return v;}
static int& attn_idx_grp(){static int v=int(knob::idx_grp());return v;}
// Round 3 (default 0 = off, bit-identical, host-side, read once before graph capture; tests may assign them):
// GR8_ATTN_QT=1 (run_body, use_qt: absorb_m2 above stores q / rope lane-transposed and scores_sc reads them with 16 B loads;
// FP8 KV only), GR8_ATTN_FRONT=1 (g6_attn_replay_run: attn_front).
static int& attn_qt(){static int v=[]{
#if G6_KV4
    return 0;
#else
    return knob::attn_qt()?1:0;
#endif
    }();return v;}
static int& attn_avp_tc(){static int v=int(knob::attn_avp_tc());return v;}
static bool use_absorb_tc(int n){const int m=attn_avp_tc();return (m==1&&n>=4)||(m==2&&n>=17)||(m==3&&n>=4);}
static bool use_vproj_tc(int n){const int m=attn_avp_tc();return (m==1&&n>=6)||(m==2&&n>=17)||(m==4&&n>=6);}
// Read once before graph capture; mutable for in-process parity tests.
static int& kv4_sc(){static int v=[]{
#if G6_KV4
    return int(knob::kv4_sc());
#else
    return 0;
#endif
    }();return v;}
static int& kv4_sc_tr(){static int v=[]{
#if G6_KV4
    return int(knob::kv4_sc_tr());
#else
    return 2;
#endif
    }();return v;}
static int& kv4_qt_on(){static int v=[]{
#if G6_KV4
    return knob::kv4_qt()?1:0;
#else
    return 0;
#endif
    }();return v;}
static int& kv4_ctx(){static int v=[]{
#if G6_KV4
    return int(knob::kv4_ctx());
#else
    return 0;
#endif
    }();return v;}
static int& kv4_fuse_rot(){static int v=[]{
#if G6_KV4
    return knob::kv4_fuse_rot()?1:0;
#else
    return 0;
#endif
    }();return v;}
static int& attn_front_on(){static int v=knob::attn_front();return v;}
// Round 10 (E1: deterministic fp-order changes, default 0 = off; host-side, read once, before the bindings size their
// scratch and before graph capture; in the S2 runtime signature, g6m4; tests may assign them, before sizing the scratch):
// GR8_ATTN_CTX3_SP=64 / 128 (decode-small.cuh ctx_sp): run_body's context_pk3 calls over partitions of 64 / 128 slots (32 /
// 16 partials, merge_parts over them in order) instead of 256 (8): 4x / 2x the CTAs, each a 4x / 2x shorter slot chain.
// FP8 KV only. GR8_ATTN_POSIDX=1 (use_posidx): a full-index call of capacity <= TOP (the decode buckets up to 2048) takes
// the positional index (pos_index) instead of prep_index + index_scores + the selector; larger capacities, shared layers
// and the CP entry points are unchanged.
static int& attn_ctx3_sp(){static int v=[]{
#if G6_KV4
    return 0;
#else
    return int(knob::attn_ctx3_sp());
#endif
    }();return v;}
static int& attn_posidx(){static int v=knob::attn_posidx();return v;}
static bool use_posidx(const G6Attn& a){return attn_posidx()&&!a.reuse_indices&&a.context<=TOP;}
static bool al16(const void* p){return ((uintptr_t)p&15)==0;}
struct Work {
    float *q,*rope,*weights,*si,*so,*prob,*parts,*context;
    half* iq;int *ii,*io,*offsets;uint64_t* selected;SelectionState* selection;int* histogram;void* temp;size_t temp_bytes,total;
};
static bool valid(const G6Attn& a){return a.rows>0&&(a.heads==g6nr::HMIN||a.heads==g6nr::HMAX)&&a.context>0&&a.page_size>0&&!(a.page_size&(a.page_size-1))&&a.page_count>0&&a.table_size>0&&a.query_tile>0&&a.query_tile<=64&&a.context<=INT_MAX/a.query_tile;}
static Work workspace(const G6Attn& a,void* base){
    Work w{};size_t n=0;const size_t R=std::min(a.rows,a.query_tile),H=a.heads,T=a.context;
    auto alloc=[&](size_t bytes){size_t old=n;n=(n+bytes+255)&~size_t(255);return (void*)((uintptr_t)base+old);};
    w.q=(float*)alloc(R*H*512*4);w.rope=(float*)alloc(R*H*64*4);w.iq=(half*)alloc(R*32*128*2);w.weights=(float*)alloc(R*32*4);
#ifdef SEL32
    // select_index never sorts past 32768 here: so holds only threshold_compact32's bins, and io, offsets and the CUB
    // temp are unused
    w.si=(float*)alloc(R*T*4);w.so=(float*)alloc(R*((T+RADIX_CHUNK-1)/RADIX_CHUNK)*256*4);w.ii=(int*)alloc(R*T*4);
#else
    w.si=(float*)alloc(R*T*4);w.so=(float*)alloc(R*T*4);w.ii=(int*)alloc(R*T*4);w.io=(int*)alloc(R*T*4);w.offsets=(int*)alloc((R+1)*4);
#endif
    w.selected=(uint64_t*)alloc(R*TOP*8);w.selection=(SelectionState*)alloc(R*sizeof(SelectionState));
    w.histogram=(int*)alloc(R*((std::min(T,size_t(32768))+RADIX_CHUNK-1)/RADIX_CHUNK)*256*4);
    w.prob=(float*)alloc(R*H*TOP*4);w.parts=(float*)alloc(R*H*(attn_ctx3_sp()?TOP/attn_ctx3_sp():PART)*512*4);w.context=(float*)alloc(R*H*512*4);
#ifdef SEL32
    w.total=n;return w;
#endif
    size_t b=0;cudaError_t e=cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr,b,w.si,w.so,w.ii,w.io,(int)(R*T),(int)R,w.offsets,w.offsets+1);
    if(e!=cudaSuccess)return Work{};
    // The last query tile can contain one row even when the workspace has R>1.
    size_t single=0;e=cub::DeviceRadixSort::SortPairsDescending(nullptr,single,w.si,w.so,w.ii,w.io,(int)T);
    if(e!=cudaSuccess)return Work{};b=std::max(b,single);w.temp_bytes=b;w.temp=alloc(b);w.total=n;return w;
}
#include "kv4.cuh"
#include "decode-small.cuh"
static bool kv4_qt_active(){
#if G6_KV4
    return g6kv4_dispatch::qt_enable(kv4_tc()!=0, kv4_fold()!=0, kv4_qt_on()!=0, attn_heads()!=0, kv4_sc());
#else
    return false;
#endif
}
static bool kv4_fuse_rot_active(){
#if G6_KV4
    return g6kv4_dispatch::fuse_rot_enable(kv4_fold()!=0, kv4_fuse_rot());
#else
    return false;
#endif
}

#include "rt.cuh"
template<class Input>
// fused0: w.histogram already holds pass 0's counts (gp::index_scores_rg8_clean), so pass 0 runs only its update.
static void threshold_compact(const G6Attn& a,Input input,Work& w,int count,cudaStream_t stream,bool fused0=false){
    const int chunks=(a.context+RADIX_CHUNK-1)/RADIX_CHUNK;
    for(int pass=0;pass<6;pass++){
        if(!(fused0&&pass==0))radix_histogram<<<dim3(chunks,count),256,0,stream>>>(input,w.si,w.selection,w.histogram,pass);
        radix_update<<<count,256,0,stream>>>(input,w.selection,w.histogram,w.selected,pass);
    }
    radix_compact<<<dim3(chunks,count),256,0,stream>>>(input,w.si,w.selection,w.selected);
}
#ifdef SEL32
template<class Input>   // context > 32768: the histogram lives in w.so (R*chunks*1 KB, workspace)
static void threshold_compact32(const G6Attn& a,Input input,Work& w,int count,cudaStream_t stream){
    const int chunks=(a.context+RADIX_CHUNK-1)/RADIX_CHUNK;int* bins=(int*)w.so;
    for(int pass=0;pass<8;pass++){
        radix_histogram32<<<dim3(chunks,count),256,0,stream>>>(input,w.si,w.selection,bins,pass);
        radix_update32<<<count,256,0,stream>>>(input,w.selection,bins,w.selected,pass);
    }
    radix_compact32<<<dim3(chunks,count),256,0,stream>>>(input,w.si,w.selection,w.selected);
}
#endif
static void threshold_compact(const G6Attn& a,Work& w,int count,cudaStream_t stream){threshold_compact(a,a,w,count,stream);}
// rank = GR8_ATTN_SEL2 (attn_sel2, decode run_body): rank_selected<MODE> with rank CTAs per row in place of the sort
template<int MODE,class Input>
static void launch_rank_selected(int rank,Input input,int start,const float* scores,const uint64_t* selected,int count,cudaStream_t st){
    switch(rank){
        case 8:rank_selected<MODE,8><<<dim3(8,count),256,0,st>>>(input,start,scores,selected);break;
        case 32:rank_selected<MODE,32><<<dim3(32,count),256,0,st>>>(input,start,scores,selected);break;
        case 64:rank_selected<MODE,64><<<dim3(64,count),256,0,st>>>(input,start,scores,selected);break;
        default:rank_selected<MODE,16><<<dim3(16,count),256,0,st>>>(input,start,scores,selected);break;}
}
template<class Input>
static cudaError_t select_index(const G6Attn& a,Input input,Work& w,int start,int count,cudaStream_t stream,int rank=0,bool fused0=false){
    if(fused0&&(a.context<=TOP||a.context>32768))return cudaErrorInvalidValue;   // fused pass 0 exists only for threshold_compact
    if(a.context<=TOP){
        if(rank)launch_rank_selected<0>(rank,input,start,w.si,w.selected,count,stream);
        else sort_selected<false><<<count,256,0,stream>>>(input,start,w.si,w.selected);
        return cudaGetLastError();}
    if(a.context<=32768){
        threshold_compact(a,input,w,count,stream,fused0);
        if(rank)launch_rank_selected<1>(rank,input,start,w.si,w.selected,count,stream);
        else sort_selected<true><<<count,256,0,stream>>>(input,start,w.si,w.selected);
        return cudaGetLastError();
    }
#ifdef SEL32
    threshold_compact32(a,input,w,count,stream);
    if(rank)launch_rank_selected<2>(rank,input,start,w.si,w.selected,count,stream);
    else sort_selected32<<<count,256,0,stream>>>(input,start,w.selected);
    return cudaGetLastError();
#endif
    cudaError_t e;
    // Both CUB sorts are stable: equal scores retain increasing input token ID.
    if(count==1)e=cub::DeviceRadixSort::SortPairsDescending(w.temp,w.temp_bytes,w.si,w.so,w.ii,w.io,a.context,0,32,stream);
    else{
        offsets<<<(count+1+127)/128,128,0,stream>>>(w.offsets,count,a.context);
        e=cub::DeviceSegmentedRadixSort::SortPairsDescending(w.temp,w.temp_bytes,w.si,w.so,w.ii,w.io,count*a.context,count,w.offsets,w.offsets+1,0,32,stream);
    }
    if(e!=cudaSuccess)return e;top_from_sort<<<count,256,0,stream>>>(input,start,w.so,w.io);return cudaGetLastError();
}
static cudaError_t select_index(const G6Attn& a,Work& w,int start,int count,cudaStream_t stream){return select_index(a,a,w,start,count,stream);}
#include "idx31.cuh"
#if defined(DEC_IDX31) && DEC_IDX31
#ifndef SEL32
#error "DEC_IDX31 needs SEL32 (index_scores_m writes no ids; only the full sort reads them)"
#endif
// DEC_IDX31: decode-sized query tiles (<= IDX31_ROWS rows) score with shared keys (index_scores_m) when all rows share
// one sequence; S2 batched steps use session-grouped index_scores_g (sharing each key tile across up to G same-session
// rows and skipping remote CP tiles). Both solo and S2 batched steps use live-context-bounded 1-launch select_index31
// (decsel2) for context > TOP.
constexpr int IDX31_ROWS=8;
static bool s2_batched_step(const G6Attn& a){
#ifdef DEC_S2
    return a.s2_batched!=0;
#else
    (void)a;return false;
#endif
}
static bool idx31_ok(const G6Attn& a,int n){
    if(s2_batched_step(a))return false;
    return n<=IDX31_ROWS;
}
template<class Input>
static void launch_index_scores31(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st,bool write_tail=true){
    if(idx31_ok(a,n))launch_index_scores_m(a,input,w,start,n,st,write_tail);
    else if(attn_idx_grp()||s2_batched_step(a)){
        const int G=attn_idx_grp()?attn_idx_grp():16;
        launch_index_scores_g(a,input,w,start,n,G,st,/*write_ids=*/false,write_tail);
    }else launch_index_scores(a,input,w,start,n,st);
}
template<class Input>
static cudaError_t select_index_dec(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st,int rank=0,uint64_t* cand_out=nullptr){
    return select_index31(a,input,w,start,n,st,rank,cand_out);
}
[[maybe_unused]] static bool idx_keys_shared(const G6Attn& a,int n){return idx31_ok(a,n);}   // index_scores_m: keys read once per step
#define LAUNCH_INDEX_SCORES launch_index_scores31
#define SELECT_INDEX select_index_dec
#else
static bool s2_batched_step(const G6Attn& a){
#ifdef DEC_S2
    return a.s2_batched!=0;
#else
    (void)a;return false;
#endif
}
#define LAUNCH_INDEX_SCORES launch_index_scores
#define SELECT_INDEX select_index
static bool idx_keys_shared(const G6Attn&,int){return false;}
#endif
template<class Input>
static cudaError_t make_index(const G6Attn& a,Input input,Work& w,int start,int count,cudaStream_t stream,float* diagnostic){
    prep_index<<<dim3(count,32),128,0,stream>>>(input,start,w.iq,w.weights);
    LAUNCH_INDEX_SCORES(a,input,w,start,count,stream);
    if(diagnostic)return cudaMemcpyAsync(diagnostic+(int64_t)start*a.context,w.si,(size_t)count*a.context*4,cudaMemcpyDeviceToDevice,stream);
    return SELECT_INDEX(a,input,w,start,count,stream);
}
static cudaError_t make_index(const G6Attn& a,Work& w,int start,int count,cudaStream_t stream,float* diagnostic){return make_index(a,a,w,start,count,stream,diagnostic);}
template<class Input>   // the per-row kernels, F8 by the binding's UK / UV form
static void launch_absorb(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uks)absorb<true><<<dim3(64,a.heads,n),256,0,st>>>(input,start,w.q,w.rope);else absorb<<<dim3(64,a.heads,n),256,0,st>>>(input,start,w.q,w.rope);}

// r2v45: Blackwell/Ampere FP16 Tensor-Core decode MLA absorb & value_project for FP8 UK/UV (GR8_ATTN_AVP_TC=1).
// Suite 19 GB10 SM121a: absorb 1.81-2.75x (rel_rms=2e-5), vproj 1.49-2.08x (rel_rms=8e-5), STACK:0 across 78 layers!
__device__ __forceinline__ float avp_warp_max(float v){
    #pragma unroll
    for(int o=16;o>0;o>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,o));
    return v;
}
__device__ __forceinline__ __half2 avp_fp8x2_to_half2(uint16_t u){
    __nv_fp8x2_e4m3 f2;
    memcpy(&f2,&u,sizeof f2);
    return static_cast<__half2>(f2);
}
__device__ __forceinline__ void avp_mma_f16(float& d0,float& d1,float& d2,float& d3,
                                            uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
                                            uint32_t b0,uint32_t b1){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;
#endif
}

// grid dim3(4 + 1, a.heads), block 256 (8 warps, D_PER_CTA=128 = 16 cols/warp, K_TILE=32 = all 256 threads load uint4).
// Handles up to NB*16 rows from `start` (q / rope are relative to `start`, matching absorb_m2).
template<int NB,bool QT,class Input>
__global__ void __launch_bounds__(256,2) absorb_tc_f16(Input input,int start,int n,float* q,float* rope){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    if(blockIdx.x==gridDim.x-1){
        for(int row=warp;row<n;row+=8){
            const int r=start+row;float c,s;RCS(a.positions[r],lane,c,s);const int j=lane;
            const float x=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+192+2*j);
            const float y=hfloat(a.q_b,((int64_t)r*a.heads+h)*256+193+2*j);
            float* o=rope+((int64_t)row*a.heads+h)*64;
            if constexpr(QT){o[(2*j%32)*2+2*j/32]=x*c-y*s;o[((2*j+1)%32)*2+(2*j+1)/32]=y*c+x*s;}
            else{o[2*j]=x*c-y*s;o[2*j+1]=y*c+x*s;}
        }
        return;
    }
    const int d_grp=blockIdx.x; // 0..3 -> shares identical uks[h, d_grp, 0..191]
    const int d_cta=d_grp*128;
    const int g=lane>>2,t=lane&3;

    __shared__ __align__(16) __half s_qb[NB*16][192];
    __shared__ float s_qsc[NB*16];
    __shared__ float s_uks[192];
    __shared__ __align__(16) uint8_t s_uk[128][32];

    if(tid<192)s_uks[tid]=__ldg(a.uks+((int64_t)h*4+d_grp)*192+tid);
    __syncthreads();

    for(int row=warp;row<NB*16;row+=8){
        if(row<n){
            const __half* qr=(const __half*)a.q_b+((int64_t)(start+row)*a.heads+h)*256;
            float v[6];float amax=0.f;
            #pragma unroll
            for(int m=0;m<6;++m){
                const int k=lane+32*m;
                v[m]=__half2float(__ldg(qr+k))*s_uks[k];
                amax=fmaxf(amax,fabsf(v[m]));
            }
            amax=avp_warp_max(amax);
            const float sc=(amax>1e-30f)?(amax*(1.f/4096.f)):0.f;
            const float inv=(amax>1e-30f)?(4096.f/amax):0.f;
            if(lane==0)s_qsc[row]=sc;
            #pragma unroll
            for(int m=0;m<6;++m)s_qb[row][lane+32*m]=__float2half_rn(v[m]*inv);
        }else{
            if(lane==0)s_qsc[row]=0.f;
            #pragma unroll
            for(int m=0;m<6;++m)s_qb[row][lane+32*m]=__float2half_rn(0.f);
        }
    }
    __syncthreads();

    float oc[NB][2][4];
    #pragma unroll
    for(int b=0;b<NB;++b)
        #pragma unroll
        for(int nt=0;nt<2;++nt)oc[b][nt][0]=oc[b][nt][1]=oc[b][nt][2]=oc[b][nt][3]=0.f;

    const uint8_t* uk_cta=(const uint8_t*)a.uk+((int64_t)h*512+d_cta)*192;
    const int ld_r=tid>>1,ld_c=(tid&1)<<4;
    for(int k0=0;k0<192;k0+=32){
        *reinterpret_cast<uint4*>(s_uk[ld_r]+ld_c)=*reinterpret_cast<const uint4*>(uk_cta+(size_t)ld_r*192+k0+ld_c);
        __syncthreads();
        #pragma unroll
        for(int ks=0;ks<32;ks+=16){
            #pragma unroll
            for(int nt=0;nt<2;++nt){
                const int dl=(warp*2+nt)*8+g;
                const uint16_t u0=*reinterpret_cast<const uint16_t*>(s_uk[dl]+ks+2*t);
                const uint16_t u1=*reinterpret_cast<const uint16_t*>(s_uk[dl]+ks+2*t+8);
                const __half2 h0=avp_fp8x2_to_half2(u0),h1=avp_fp8x2_to_half2(u1);
                const uint32_t b0=*reinterpret_cast<const uint32_t*>(&h0);
                const uint32_t b1=*reinterpret_cast<const uint32_t*>(&h1);
                #pragma unroll
                for(int b=0;b<NB;++b){
                    const uint32_t* alo=reinterpret_cast<const uint32_t*>(s_qb[b*16+g]+k0+ks);
                    const uint32_t* ahi=reinterpret_cast<const uint32_t*>(s_qb[b*16+g+8]+k0+ks);
                    avp_mma_f16(oc[b][nt][0],oc[b][nt][1],oc[b][nt][2],oc[b][nt][3],
                                alo[t],ahi[t],alo[t+4],ahi[t+4],b0,b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for(int b=0;b<NB;++b){
        const int r0=b*16+g,r1=r0+8;
        const float sc0=s_qsc[r0],sc1=s_qsc[r1];
        float* o0=(r0<n)?(q+((int64_t)r0*a.heads+h)*512):nullptr;
        float* o1=(r1<n)?(q+((int64_t)r1*a.heads+h)*512):nullptr;
        #pragma unroll
        for(int nt=0;nt<2;++nt){
            const int d0=d_cta+(warp*2+nt)*8+2*t,d1=d0+1;
            if constexpr(QT){
                const int i0=((d0>>7)*32+(d0&31))*4+((d0>>5)&3);
                const int i1=((d1>>7)*32+(d1&31))*4+((d1>>5)&3);
                if(o0){o0[i0]=oc[b][nt][0]*sc0;o0[i1]=oc[b][nt][1]*sc0;}
                if(o1){o1[i0]=oc[b][nt][2]*sc1;o1[i1]=oc[b][nt][3]*sc1;}
            }else{
                if(o0){o0[d0]=oc[b][nt][0]*sc0;o0[d1]=oc[b][nt][1]*sc0;}
                if(o1){o1[d0]=oc[b][nt][2]*sc1;o1[d1]=oc[b][nt][3]*sc1;}
            }
        }
    }
}

// grid dim3(2, a.heads), block 256 (8 warps, D_PER_CTA=128 = 16 cols/warp, K_TILE=32 = all 256 threads load uint4).
// context is relative to `start`, a.output is indexed by `start + row` (matching value_project_m2).
template<int NB,class Input>
__global__ void __launch_bounds__(256,2) vproj_tc_f16(Input input,int start,int n,const float* context){
    auto a=resolve(input);if(!a.active)return;
    const int h=blockIdx.y,d_cta=blockIdx.x*128;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const int g=lane>>2,t=lane&3;

    __shared__ __align__(16) __half s_ctx[NB*16][128];
    __shared__ float s_csc[NB*16];
    __shared__ __align__(16) uint8_t s_uv[128][32];

    float sv0[2][4],sv1[2][4];
    #pragma unroll
    for(int nt=0;nt<2;++nt){
        const int d0=d_cta+(warp*2+nt)*8+2*t;
        const float* p0=a.uvs+((int64_t)h*256+d0)*4;
        const float* p1=p0+4;
        if((((uintptr_t)p0)&15u)==0u){
            const float4 s0=*(const float4*)p0,s1=*(const float4*)p1;
            sv0[nt][0]=s0.x;sv0[nt][1]=s0.y;sv0[nt][2]=s0.z;sv0[nt][3]=s0.w;
            sv1[nt][0]=s1.x;sv1[nt][1]=s1.y;sv1[nt][2]=s1.z;sv1[nt][3]=s1.w;
        }else{
            for(int k=0;k<4;++k){sv0[nt][k]=p0[k];sv1[nt][k]=p1[k];}
        }
    }

    float tot[NB][2][4];
    #pragma unroll
    for(int b=0;b<NB;++b)
        #pragma unroll
        for(int nt=0;nt<2;++nt)tot[b][nt][0]=tot[b][nt][1]=tot[b][nt][2]=tot[b][nt][3]=0.f;

    const uint8_t* uv_cta=(const uint8_t*)a.uv+((int64_t)h*256+d_cta)*512;
    const int ld_r=tid>>1,ld_c=(tid&1)<<4;
    for(int kb=0;kb<4;++kb){
        const int kbase=kb*128;
        for(int row=warp;row<NB*16;row+=8){
            if(row<n){
                const float* cr=context+((int64_t)row*a.heads+h)*512+kbase;
                const float4 v=*reinterpret_cast<const float4*>(cr+lane*4);
                float amax=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
                amax=avp_warp_max(amax);
                const float sc=(amax>1e-30f)?(amax*(1.f/4096.f)):0.f;
                const float inv=(amax>1e-30f)?(4096.f/amax):0.f;
                if(lane==0)s_csc[row]=sc;
                __half2* dst=reinterpret_cast<__half2*>(s_ctx[row]+lane*4);
                dst[0]=__floats2half2_rn(v.x*inv,v.y*inv);
                dst[1]=__floats2half2_rn(v.z*inv,v.w*inv);
            }else{
                if(lane==0)s_csc[row]=0.f;
                *reinterpret_cast<uint2*>(s_ctx[row]+lane*4)=make_uint2(0u,0u);
            }
        }
        __syncthreads();

        float blk[NB][2][4];
        #pragma unroll
        for(int b=0;b<NB;++b)
            #pragma unroll
            for(int nt=0;nt<2;++nt)blk[b][nt][0]=blk[b][nt][1]=blk[b][nt][2]=blk[b][nt][3]=0.f;

        for(int kk=0;kk<128;kk+=32){
            *reinterpret_cast<uint4*>(s_uv[ld_r]+ld_c)=*reinterpret_cast<const uint4*>(uv_cta+(size_t)ld_r*512+kbase+kk+ld_c);
            __syncthreads();
            #pragma unroll
            for(int ks=0;ks<32;ks+=16){
                #pragma unroll
                for(int nt=0;nt<2;++nt){
                    const int dl=(warp*2+nt)*8+g;
                    const uint16_t u0=*reinterpret_cast<const uint16_t*>(s_uv[dl]+ks+2*t);
                    const uint16_t u1=*reinterpret_cast<const uint16_t*>(s_uv[dl]+ks+2*t+8);
                    const __half2 h0=avp_fp8x2_to_half2(u0),h1=avp_fp8x2_to_half2(u1);
                    const uint32_t b0=*reinterpret_cast<const uint32_t*>(&h0);
                    const uint32_t b1=*reinterpret_cast<const uint32_t*>(&h1);
                    #pragma unroll
                    for(int b=0;b<NB;++b){
                        const uint32_t* alo=reinterpret_cast<const uint32_t*>(s_ctx[b*16+g]+kk+ks);
                        const uint32_t* ahi=reinterpret_cast<const uint32_t*>(s_ctx[b*16+g+8]+kk+ks);
                        avp_mma_f16(blk[b][nt][0],blk[b][nt][1],blk[b][nt][2],blk[b][nt][3],
                                    alo[t],ahi[t],alo[t+4],ahi[t+4],b0,b1);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for(int b=0;b<NB;++b){
            const float sc0=s_csc[b*16+g],sc1=s_csc[b*16+g+8];
            #pragma unroll
            for(int nt=0;nt<2;++nt){
                tot[b][nt][0]=fmaf(blk[b][nt][0],sc0*sv0[nt][kb],tot[b][nt][0]);
                tot[b][nt][1]=fmaf(blk[b][nt][1],sc0*sv1[nt][kb],tot[b][nt][1]);
                tot[b][nt][2]=fmaf(blk[b][nt][2],sc1*sv0[nt][kb],tot[b][nt][2]);
                tot[b][nt][3]=fmaf(blk[b][nt][3],sc1*sv1[nt][kb],tot[b][nt][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for(int b=0;b<NB;++b){
        const int r0=b*16+g,r1=r0+8;
        #pragma unroll
        for(int nt=0;nt<2;++nt){
            const int d0=d_cta+(warp*2+nt)*8+2*t;
            if(r0<n)*reinterpret_cast<__half2*>((__half*)a.output+((int64_t)(start+r0)*a.heads+h)*256+d0)=__floats2half2_rn(tot[b][nt][0],tot[b][nt][1]);
            if(r1<n)*reinterpret_cast<__half2*>((__half*)a.output+((int64_t)(start+r1)*a.heads+h)*256+d0)=__floats2half2_rn(tot[b][nt][2],tot[b][nt][3]);
        }
    }
}

template<bool QT,class Input>
static void launch_absorb_tc_chunks(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    for(int off=0;off<n;off+=48){
        const int m=std::min(48,n-off);
        float* q_off=w.q+(size_t)off*a.heads*512;
        float* r_off=w.rope+(size_t)off*a.heads*64;
        if(m<=16)     absorb_tc_f16<1,QT><<<dim3(4+1,a.heads),256,0,st>>>(input,start+off,m,q_off,r_off);
        else if(m<=32)absorb_tc_f16<2,QT><<<dim3(4+1,a.heads),256,0,st>>>(input,start+off,m,q_off,r_off);
        else          absorb_tc_f16<3,QT><<<dim3(4+1,a.heads),256,0,st>>>(input,start+off,m,q_off,r_off);
    }
}
template<class Input>
static void launch_vproj_tc_chunks(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    for(int off=0;off<n;off+=48){
        const int m=std::min(48,n-off);
        const float* c_off=w.context+(size_t)off*a.heads*512;
        if(m<=16)     vproj_tc_f16<1><<<dim3(2,a.heads),256,0,st>>>(input,start+off,m,c_off);
        else if(m<=32)vproj_tc_f16<2><<<dim3(2,a.heads),256,0,st>>>(input,start+off,m,c_off);
        else          vproj_tc_f16<3><<<dim3(2,a.heads),256,0,st>>>(input,start+off,m,c_off);
    }
}
template<class Input>
static void launch_value_project(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uvs)value_project<true><<<dim3(32,a.heads,n),256,0,st>>>(input,start,w.context);else value_project<<<dim3(32,a.heads,n),256,0,st>>>(input,start,w.context);}
template<class Input>   // DEC_AVP launches (tests call these regardless of the build flag)
static void launch_absorb_m(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uks){
        if(use_absorb_tc(n)&&al16(a.uk)){launch_absorb_tc_chunks<false>(a,input,w,start,n,st);return;}
        absorb_m<true><<<dim3(64,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);
    }else absorb_m<<<dim3(64,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);}
template<class Input>
static void launch_value_project_m(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uvs){
        if(use_vproj_tc(n)&&al16(a.uv)&&al16(w.context)&&al16(a.output)){launch_vproj_tc_chunks(a,input,w,start,n,st);return;}
        if(n<=2)value_project_m2<2,3,true><<<dim3(16,a.heads),256,0,st>>>(input,start,n,w.context);
        else value_project_m2<4,2,true><<<dim3(8,a.heads),256,0,st>>>(input,start,n,w.context);
    }else value_project_m<<<dim3(32,a.heads),256,0,st>>>(input,start,n,w.context);}
template<class Input>   // GR8_ATTN_QT (tests call it regardless of the build flag); q_b 16 B aligned
static void launch_absorb_m2(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uks){
        if(use_absorb_tc(n)&&al16(a.uk)){launch_absorb_tc_chunks<true>(a,input,w,start,n,st);return;}
        if(n>=8)absorb_m2<8,true,true><<<dim3(64/8+1,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);
        else absorb_m2<4,true,true><<<dim3(64/4+1,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);
    }
    else absorb_m2<1,true><<<dim3(64+1,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);
}
#if defined(DEC_AVP) && DEC_AVP
// absorb / value_project of n rows from row `start`: one _m launch for n <= AVP_ROWS; under DEC_S2 (up to G6_MX rows per step) chunks of
// AVP_ROWS rows, each chunk on its own slice of the row-relative buffers (q, rope, context), so every row's bytes are the _m kernels'.
// Otherwise (n > AVP_ROWS, no DEC_S2) false: the caller runs the per-row kernel.
// qt (run_body, use_qt): absorb_m2 with the lane-transposed q / rope that its scores launch reads
template<class Input>
static bool launch_absorb_rows(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st,bool qt=false){
    if(qt)launch_absorb_m2(a,input,w,start,n,st);
    else launch_absorb_m(a,input,w,start,n,st);
    return true;
}
template<class Input>
static bool launch_value_project_rows(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    launch_value_project_m(a,input,w,start,n,st);
    return true;
}
#endif
template<class Input>
static void launch_absorb_m1(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uks)absorb_m1<true><<<dim3(64,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);else absorb_m1<<<dim3(64,a.heads),256,0,st>>>(input,start,n,w.q,w.rope);}
template<class Input>
static void launch_value_project_m1(const G6Attn& a,Input input,Work& w,int start,int n,cudaStream_t st){
    if(a.uvs)value_project_m1<true><<<dim3(32,a.heads),256,0,st>>>(input,start,n,w.context);else value_project_m1<<<dim3(32,a.heads),256,0,st>>>(input,start,n,w.context);}
// GR8_ATTN_QT (attn_qt): run_body's absorb stores q / rope lane-transposed exactly when its scores launch reads them so:
// launch_mla_scores' scores_sc branch with S = 2 / 4 (no FLIP, no P11), absorb_m2 (DEC_AVP without GR8_AVP1), q_b, the
// scratch q / rope and the KV rows 16 B aligned. The CP paths never pass qt.
static bool use_qt(const G6Attn& a,const Work& w,int n){
#if defined(DEC_AVP) && DEC_AVP
    return attn_qt()&&!avp1_on()&&!use_attn_flip(a,n)&&attn_heads()&&!attn_p11()&&(attn_sc2()==2||attn_sc2()==4)&&sc2_heads_ok(a)&&
        al16(a.q_b)&&al16(w.q)&&al16(w.rope)&&al16(a.mla_cache);
#else
    (void)a;(void)w;(void)n;return false;
#endif
}
// front: attn_front already ran the first query tile's reuse / prep_index (g6_attn_replay_run, rows <= query_tile)
template<class Input>
static cudaError_t run_body(const G6Attn& a,Input input,Work& w,cudaStream_t stream,bool front=false){
    cudaError_t e;const bool pos=use_posidx(a);
    for(int start=0;start<a.rows;start+=a.query_tile){int n=std::min(a.rows-start,a.query_tile);const bool fr=front&&start==0;
        if(a.reuse_indices){AMARK(1);if(!fr)ga::reuse<<<n,256,0,stream>>>(input,start);}
        else if(pos){if(!fr)ga::pos_index<<<n,256,0,stream>>>(input,start);AMARK(1);}
        else{if(!fr)prep_index<<<dim3(n,32),128,0,stream>>>(input,start,w.iq,w.weights);
#if defined(DEC_IDX31) && DEC_IDX31
            launch_index_scores31(a,input,w,start,n,stream,/*write_tail=*/a.context<=TOP);
            AMARK(1);
            e=select_index_dec(a,input,w,start,n,stream,attn_sel2());if(e!=cudaSuccess)return e;
#elif defined(SEL32)
            const bool dec_fast=a.context>TOP;
            if(attn_idx_grp()||s2_batched_step(a))launch_index_scores_g(a,input,w,start,n,attn_idx_grp()?attn_idx_grp():16,stream,/*write_ids=*/false,/*write_tail=*/!dec_fast);
            else LAUNCH_INDEX_SCORES(a,input,w,start,n,stream);
            AMARK(1);
            e=dec_fast?decsel2::launch(a,input,w,start,n,nullptr,stream):SELECT_INDEX(a,input,w,start,n,stream,attn_sel2());if(e!=cudaSuccess)return e;
#else
            if(attn_idx_grp()&&!idx_keys_shared(a,n))launch_index_scores_g(a,input,w,start,n,attn_idx_grp(),stream);
            else LAUNCH_INDEX_SCORES(a,input,w,start,n,stream);
            AMARK(1);
            e=SELECT_INDEX(a,input,w,start,n,stream,attn_sel2());if(e!=cudaSuccess)return e;
#endif
        }
        AMARK(2);
        const bool qt=use_qt(a,w,n);
#if defined(DEC_AVP) && DEC_AVP
        if(avp1_on())launch_absorb_m1(a,input,w,start,n,stream);else if(launch_absorb_rows(a,input,w,start,n,stream,qt)){}else
#endif
        ga::launch_absorb(a,input,w,start,n,stream);
        const bool kv4_qt=kv4_qt_active();
        KV4_ROTATE_Q(w.q,n*a.heads,kv4_qt,stream);
        AMARK(3);
        ga::launch_mla_scores(a,input,w,start,n,stream,G6_KV4?kv4_qt:qt);
        AMARK(4);
        const bool mact=a.context<=TOP&&!a.rt_page&&!a.reuse_row_map;
        if(mact&&!use_attn_flip(a,n)&&attn_heads()&&!attn_p11()&&use_ctx3(a))
            ga::normalize_act<<<n*a.heads,256,0,stream>>>(input,start,w.prob);
        else
            ga::normalize<<<n*a.heads,256,0,stream>>>(input,w.prob);
        AMARK(5);
        const int sp=ctx_sp(a,n);
        ga::launch_context_parts(a,input,w,start,n,stream,sp);
        AMARK(6);
#if G6_KV4
        if(kv4_fuse_rot_active())ga::merge_parts<Input,PART,true><<<n*a.heads,256,0,stream>>>(input,w.parts,w.context);
        else
#endif
        {
        if(sp==64){if(mact)ga::merge_parts_v4<Input,TOP/64,true><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);else ga::merge_parts_v4<Input,TOP/64,false><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);}
        else if(sp==128){if(mact)ga::merge_parts_v4<Input,TOP/128,true><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);else ga::merge_parts_v4<Input,TOP/128,false><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);}
        else{if(mact)ga::merge_parts_v4<Input,PART,true><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);else ga::merge_parts_v4<Input,PART,false><<<n*a.heads,128,0,stream>>>(input,start,w.parts,w.context);}
        KV4_ROTATE(w.context,n*a.heads,stream);
        }
        AMARK(7);
#if defined(DEC_AVP) && DEC_AVP
        if(avp1_on())launch_value_project_m1(a,input,w,start,n,stream);else if(launch_value_project_rows(a,input,w,start,n,stream)){}else
#endif
        ga::launch_value_project(a,input,w,start,n,stream);
        AMARK(8);
    }return cudaGetLastError();
}
#if defined(G6_CP) && G6_CP
// ---- context-parallel decode. Candidate key = the selector's own order:
// ordered_score (select.cuh: CUB float order, -0 == +0, nonfinite -> 0) << 32 | (0xffffffff - pos); 0 = no candidate.
// Keys are unique (every key is scored by exactly one rank), so descending key order is a total order.
__device__ __forceinline__ uint64_t cp_key(float score,int pos){
    const uint32_t k=ordered_score(score);return k?((uint64_t)k<<32)|(0xffffffffu-(uint32_t)pos):0;
}
// my local top-2048 (a.indices of rows start.., descending) + the scores the indexer wrote (w.si) -> my candidate list
template<class Input>
__global__ void cp_cand_pack(Input input,int start,const float* scores,uint64_t* cand){
    auto a=resolve(input);if(!a.active)return;
    const int row=blockIdx.x,r=start+row;
    for(int j=threadIdx.x;j<TOP;j+=256){const int id=a.indices[(int64_t)r*TOP+j];
        cand[(int64_t)r*TOP+j]=id>=0?cp_key(scores[(int64_t)row*a.context+id],id):0;}
}
// exact merge of cp_nr descending candidate lists [s][rows][TOP]: an entry's output rank = its index in its own list +
// the number of larger keys in every other list (binary search). Ranks < TOP are written; the rest of the row is -1.
template<class Input>
__global__ void cp_merge(Input input,int start,const uint64_t* cand){
    auto a=resolve(input);if(!a.active)return;
    const int row=blockIdx.x,r=start+row,t=threadIdx.x,nr=a.cp_nr;
    int* out=a.indices+(int64_t)r*TOP;
    for(int j=t;j<TOP;j+=256)out[j]=-1;
    __syncthreads();
    for(int s=0;s<nr;s++){const uint64_t* L=cand+((int64_t)s*a.rows+r)*TOP;
        for(int j=t;j<TOP;j+=256){const uint64_t k=L[j];if(!k)continue;int rank=j;
            for(int o=0;o<nr&&rank<TOP;o++){if(o==s)continue;const uint64_t* O=cand+((int64_t)o*a.rows+r)*TOP;
                int lo=0,hi=TOP;while(lo<hi){const int mid=(lo+hi)>>1;if(O[mid]>k)lo=mid+1;else hi=mid;}   // count of keys > k
                rank+=lo;}
            if(rank<TOP)out[rank]=int(0xffffffffu-uint32_t(k));}}
}
// unnormalized softmax of one head group's scores over my keys: p = exp(s - m) in place, m, l per (row, head).
// Same reduction structure as normalize; a row-head with no key of mine gives m = -inf, p = 0, l = 0 (no error).
template<class Input>
__global__ void cp_softmax(Input input,float* scores,float* m_out,float* l_out){
    auto a=resolve(input);if(!a.active)return;
    int i=blockIdx.x,t=threadIdx.x;float* p=scores+(int64_t)i*TOP;__shared__ float tmp[8],mx,den;
    float m=-INFINITY;for(int j=t;j<TOP;j+=256)m=fmaxf(m,p[j]);m=warp_max(m);if((t&31)==0)tmp[t/32]=m;__syncthreads();
    if(t==0){mx=-INFINITY;for(int j=0;j<8;j++)mx=fmaxf(mx,tmp[j]);}__syncthreads();
    float s=0;for(int j=t;j<TOP;j+=256){float v=isfinite(mx)?expf(p[j]-mx):0;p[j]=v;s+=v;}s=warp_sum(s);if((t&31)==0)tmp[t/32]=s;__syncthreads();
    if(t==0){den=0;for(int j=0;j<8;j++)den+=tmp[j];m_out[i]=mx;l_out[i]=den;}
}
// GR8_CP_ONECHAIN (cp_groups_body): merge_parts over a call of G head groups of gh heads (a.heads = G gh), each group's
// (row, head) written into its own partial block as cp_group_body writes it: (row, head h) of the call is (row, h % gh) of
// group g = h / gh, block g at part + g gblk = c [n][gh][512], m [n][gh], l [n][gh]; m / l come from cp_softmax's
// [n x heads] outputs ml (m) and ml + n heads (l). The sum is merge_parts' (parts 0..P-1 in order).
template<class Input,int P>
__global__ void merge_parts_g(Input input,const float* parts,const float* ml,float* part,int gh,int64_t gblk){
    auto a=resolve(input);if(!a.active)return;
    const int rowhead=blockIdx.x,t=threadIdx.x,row=rowhead/a.heads,h=rowhead%a.heads,j=row*gh+h%gh;
    const int64_t nb=(int64_t)a.rows*gh;float* b=part+(int64_t)(h/gh)*gblk;
    for(int d=t;d<512;d+=256){float s=0;for(int part=0;part<P;part++)s+=parts[((int64_t)rowhead*P+part)*512+d];b[(int64_t)j*512+d]=s;}
    if(t==0){const int64_t nh=(int64_t)a.rows*a.heads;b[nb*512+j]=ml[rowhead];b[nb*513+j]=ml[nh+rowhead];}
}
// LSE merge of my head group's partials in shard order 0..cp_nr-1: M = max m_s, w_s = exp(m_s - M), L = sum w_s l_s,
// ctx = (sum w_s c_s) / L. part_all: [s] blocks of c [n][H][512], m [n][H], l [n][H] (n = a.rows); block stride rounded
// up to 4 floats (16 B; NR=6 head groups of 10/11 heads make n*H*514 odd x 2)
template<class Input,bool ROT=false>
__global__ void __launch_bounds__(256) cp_lse(Input input,const float* part_all,float* context){
    __shared__ typename std::conditional<ROT,Kv4RotSmem,Kv4NoSmem>::type sm;
    auto a=resolve(input);if(!a.active)return;
    const int i=blockIdx.x,t=threadIdx.x,nh=a.rows*a.heads;const int64_t blk=((int64_t)nh*514+3)&~(int64_t)3;
    float M=-INFINITY;for(int sh=0;sh<a.cp_nr;sh++)M=fmaxf(M,part_all[sh*blk+(int64_t)nh*512+i]);
    float w[8],L=0;
    for(int sh=0;sh<a.cp_nr;sh++){const float m=part_all[sh*blk+(int64_t)nh*512+i];w[sh]=isfinite(m)?expf(m-M):0.f;
        L=fmaf(w[sh],part_all[sh*blk+(int64_t)nh*513+i],L);}
    if(t==0&&!(L>0))error(a,16);
    for(int d=t;d<512;d+=256){float c=0;for(int sh=0;sh<a.cp_nr;sh++)c=fmaf(w[sh],part_all[sh*blk+(int64_t)i*512+d],c);
        const float y=L>0?c/L:0.f;
        if constexpr(!ROT)context[(int64_t)i*512+d]=y;else sm.v[d]=y;}
    if constexpr(ROT){
        __syncthreads();
        if(t<32){float x[16];
            #pragma unroll
            for(int k=0;k<16;k++)x[k]=sm.v[t+32*k];
            fwht16(x,t);
            #pragma unroll
            for(int k=0;k<16;k++)context[(int64_t)i*512+t+32*k]=x[k]*HSCALE;
        }
    }
}
template<class Input>
static cudaError_t cp_front_body(const G6Attn& a,Input input,Work& w,cudaStream_t stream){
    const int n=a.rows;
#if defined(DEC_AVP) && DEC_AVP
    if(avp1_on())launch_absorb_m1(a,input,w,0,n,stream);else if(launch_absorb_rows(a,input,w,0,n,stream)){}else
#endif
    ga::launch_absorb(a,input,w,0,n,stream);
    KV4_ROTATE_Q(w.q,n*a.heads,kv4_qt_active(),stream);
    return cudaGetLastError();
}
template<class Input>
static cudaError_t cp_index_body(const G6Attn& a,Input input,Work& w,uint64_t* cand,cudaStream_t stream){
    const int n=a.rows;
    if(a.reuse_indices){ga::reuse<<<n,256,0,stream>>>(input,0);return cudaGetLastError();}
    uint64_t* mine=cand+(int64_t)a.cp_rank*a.rows*TOP;
#if defined(DEC_CHUNKSEL) && DEC_CHUNKSEL
    // J5 select paths (make_index): <= 32768 scores in w.si; > 32768 one row: scores in w.s1 (1 x T); > 32768 several
    // rows: chunked, the last chunk_merge leaves the merged keys (chunk_key == cp_key) in w.carry
    cudaError_t e=make_index(a,input,w,0,n,stream,nullptr);if(e!=cudaSuccess)return e;
    if(a.rt_group)rt_resolve<<<1,1024,0,stream>>>(input,n);
    if(a.context>32768&&n>1){cudaError_t c=cudaMemcpyAsync(mine,w.carry,(size_t)n*TOP*8,cudaMemcpyDeviceToDevice,stream);return c!=cudaSuccess?c:cudaGetLastError();}
    cp_cand_pack<<<n,256,0,stream>>>(input,0,a.context>32768?w.s1:w.si,mine);
#else
    prep_index<<<dim3(n,32),128,0,stream>>>(input,0,w.iq,w.weights);
#if defined(DEC_IDX31) && DEC_IDX31
    const bool fused_cp=a.context>TOP;
    launch_index_scores31(a,input,w,0,n,stream,/*write_tail=*/!fused_cp);
    cudaError_t e=select_index_dec(a,input,w,0,n,stream,attn_sel2(),fused_cp?mine:nullptr);if(e!=cudaSuccess)return e;
    // remote rows: my local list holds every key of mine the merge can keep, so the fetch runs under the all-gather
    if(a.rt_group)rt_resolve<<<1,1024,0,stream>>>(input,n);
    if(!fused_cp)cp_cand_pack<<<n,256,0,stream>>>(input,0,w.si,mine);
#elif defined(SEL32)
    const bool fused_cp=a.context>TOP;
    if(attn_idx_grp()||s2_batched_step(a))launch_index_scores_g(a,input,w,0,n,attn_idx_grp()?attn_idx_grp():16,stream,/*write_ids=*/false,/*write_tail=*/!fused_cp);
    else LAUNCH_INDEX_SCORES(a,input,w,0,n,stream);
    cudaError_t e=fused_cp?decsel2::launch(a,input,w,0,n,mine,stream):SELECT_INDEX(a,input,w,0,n,stream,attn_sel2());if(e!=cudaSuccess)return e;
    if(a.rt_group)rt_resolve<<<1,1024,0,stream>>>(input,n);
    if(!fused_cp)cp_cand_pack<<<n,256,0,stream>>>(input,0,w.si,mine);
#else
    if(attn_idx_grp()&&!idx_keys_shared(a,n))launch_index_scores_g(a,input,w,0,n,attn_idx_grp(),stream);
    else LAUNCH_INDEX_SCORES(a,input,w,0,n,stream);
    cudaError_t e=SELECT_INDEX(a,input,w,0,n,stream,attn_sel2());if(e!=cudaSuccess)return e;
    // remote rows: my local list holds every key of mine the merge can keep, so the fetch runs under the all-gather
    if(a.rt_group)rt_resolve<<<1,1024,0,stream>>>(input,n);
    cp_cand_pack<<<n,256,0,stream>>>(input,0,w.si,mine);
#endif
#endif
    return cudaGetLastError();
}
template<class Input>
static cudaError_t cp_group_body(const G6Attn& a,Input input,Work w,const float* q,const float* rope,float* part,cudaStream_t stream){
    const int n=a.rows,nh=n*a.heads;
    w.q=const_cast<float*>(q);w.rope=const_cast<float*>(rope);
    launch_mla_scores(a,input,w,0,n,stream,kv4_qt_active());
    cp_softmax<<<nh,256,0,stream>>>(input,w.prob,part+(int64_t)nh*512,part+(int64_t)nh*513);
    launch_context_parts(a,input,w,0,n,stream);
    merge_parts<<<nh,256,0,stream>>>(input,w.parts,part);
    return cudaGetLastError();
}
// GR8_CP_ONECHAIN: cp_group_body over G head groups at once (a.heads = G gh; q / rope [n][G gh][512] / [64], the groups'
// heads side by side), each group's partial into its block (merge_parts_g). The scores / context kernels index every
// (row, head) by row * a.heads + h and batch heads in groups of 16 (scores) or 2..16 (context), which divide gh
// (g6_attn_cp_groups_ok), so each head runs the H-head call's kernel with its operands in the same order: the same bits.
// w: prob [n heads][TOP], parts [n heads][P][512], ml [2][n heads] (g6_attn_cp_groups_bytes).
template<class Input>
static cudaError_t cp_groups_body(const G6Attn& a,Input input,Work w,float* ml,const float* q,const float* rope,float* part,int gh,
                                  int64_t gblk,cudaStream_t stream){
    const int n=a.rows,nh=n*a.heads;
    w.q=const_cast<float*>(q);w.rope=const_cast<float*>(rope);
    launch_mla_scores(a,input,w,0,n,stream,kv4_qt_active());
    cp_softmax<<<nh,256,0,stream>>>(input,w.prob,ml,ml+nh);
    launch_context_parts(a,input,w,0,n,stream);
    merge_parts_g<Input,PART><<<nh,256,0,stream>>>(input,w.parts,ml,part,gh,gblk);
    return cudaGetLastError();
}
template<class Input>
static cudaError_t cp_finish_body(const G6Attn& a,Input input,Work& w,const float* part_all,cudaStream_t stream){
    const int n=a.rows;
#if G6_KV4
    if(kv4_fuse_rot_active())cp_lse<Input,true><<<n*a.heads,256,0,stream>>>(input,part_all,w.context);
    else
#endif
    {
        cp_lse<<<n*a.heads,256,0,stream>>>(input,part_all,w.context);
        KV4_ROTATE(w.context,n*a.heads,stream);
    }
#if defined(DEC_AVP) && DEC_AVP
    if(avp1_on())launch_value_project_m1(a,input,w,0,n,stream);else if(launch_value_project_rows(a,input,w,0,n,stream)){}else
#endif
    ga::launch_value_project(a,input,w,0,n,stream);
    return cudaGetLastError();
}
static bool cp_ok(const G6Attn* a){return a&&valid(*a)&&a->cp_nr>=2&&a->cp_nr<=8&&a->cp_rank>=0&&a->cp_rank<a->cp_nr&&a->rows<=a->query_tile;}
#endif
}
extern "C" size_t g6a_scratch_bytes(const G6Attn* a){if(!a||!ga::valid(*a))return 0;return ga::workspace(*a,nullptr).total;}
extern "C" int g6a_ctx_sp(void){return ga::attn_ctx3_sp();}
extern "C" int g6a_posidx(void){return ga::attn_posidx();}
extern "C" int g6a_posidx_takes(const G6Attn* a){return a&&ga::use_posidx(*a)?1:0;}
extern "C" int g6a_append(const G6Attn* a,void* s){
    if(!a||!ga::valid(*a)||!a->kv_a||!a->kv_norm||!a->mla_cache||!a->positions||!a->block_table||!a->error)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;ga::append_kv<<<a->rows,256,0,stream>>>(*a);
    if(!a->reuse_indices){if(!a->index_k||!a->index_norm||!a->index_bias||!a->index_cache)return (int)cudaErrorInvalidValue;ga::append_index<<<a->rows,128,0,stream>>>(*a);}
    return (int)cudaGetLastError();
}
extern "C" int g6a_index_scores(const G6Attn* a,void* scratch,size_t bytes,float* scores,void* s){
    if(!a||!ga::valid(*a)||!scratch||!scores)return (int)cudaErrorInvalidValue;auto w=ga::workspace(*a,scratch);if(!w.total||bytes<w.total)return (int)cudaErrorInvalidValue;
    for(int start=0;start<a->rows;start+=a->query_tile){auto e=ga::make_index(*a,w,start,std::min(a->rows-start,a->query_tile),(cudaStream_t)s,scores);if(e!=cudaSuccess)return (int)e;}return (int)cudaGetLastError();
}
extern "C" int g6a_run(const G6Attn* a_in,void* scratch,size_t bytes,void* s){
#if defined(G6_CP) && G6_CP
    // a CP binding at context <= R (every page replicated, physical == logical on the prefix): today's replicated path
    G6Attn rep;if(a_in){rep=*a_in;rep.cp_nr=0;rep.cp_rank=0;}const G6Attn* a=a_in?&rep:nullptr;
#else
    const G6Attn* a=a_in;
#endif
    if(!a||!ga::valid(*a)||!scratch||!a->q_b||!a->uk||!a->uv||!a->indices||!a->output)return (int)cudaErrorInvalidValue;
    if(!a->reuse_indices&&(!a->index_q||!a->index_weight))return (int)cudaErrorInvalidValue;
    if(a->reuse_row_map&&a->reuse_indices==a->indices)return (int)cudaErrorInvalidValue;
    auto w=ga::workspace(*a,scratch);if(!w.total||bytes<w.total)return (int)cudaErrorInvalidValue;auto e=(cudaError_t)g6a_append(a,s);if(e!=cudaSuccess)return (int)e;
    return (int)ga::run_body(*a,*a,w,(cudaStream_t)s);
}
extern "C" int g6a_replay_run(const G6AttnReplay* r,void* s){
    if(!r||!r->cell)return (int)cudaErrorInvalidValue;
#if defined(G6_CP) && G6_CP
    G6Attn rep=r->fixed;rep.cp_nr=0;rep.cp_rank=0;const G6Attn& a=rep;   // CP binding below R: replicated, as g6_attn_run
#else
    const G6Attn& a=r->fixed;
#endif
    if(!ga::valid(a)||!r->scratch||!a.q_b||!a.uk||!a.uv||!a.indices||!a.output||
       !a.kv_a||!a.kv_norm||!a.mla_cache||!a.positions||!a.block_table||!a.error)
        return (int)cudaErrorInvalidValue;
    if(!a.reuse_indices&&(!a.index_q||!a.index_weight||!a.index_k||!a.index_norm||!a.index_bias||!a.index_cache))return (int)cudaErrorInvalidValue;
    if(a.reuse_row_map&&a.reuse_indices==a.indices)return (int)cudaErrorInvalidValue;
    auto w=ga::workspace(a,r->scratch);
    if(!w.total||r->scratch_bytes<w.total)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    ga::validate_replay<<<1,256,0,stream>>>(a,r->cell);
    ga::ReplayInput input{a,r->cell};
    const bool front=ga::attn_front_on()&&a.rows<=a.query_tile;   // GR8_ATTN_FRONT: one query tile
    if(front&&ga::use_posidx(a))ga::attn_front_pos<<<a.rows*3,256,0,stream>>>(input,a.rows);
    else if(front)ga::attn_front<<<a.rows*(a.reuse_indices?2:18),256,0,stream>>>(input,a.rows,a.reuse_indices?nullptr:w.iq,w.weights);
    else{ga::append_kv<<<a.rows,256,0,stream>>>(input);
        if(!a.reuse_indices)ga::append_index<<<a.rows,128,0,stream>>>(input);}
    AMARK(0);
    return (int)ga::run_body(a,input,w,stream,front);
}
extern "C" int g6a_replay_append(const G6AttnReplay* r,int n_rows,void* s){
    if(!r||!r->cell||n_rows<=0)return (int)cudaErrorInvalidValue;
#if defined(G6_CP) && G6_CP
    G6Attn rep=r->fixed;rep.cp_nr=0;rep.cp_rank=0;const G6Attn& a=rep;
#else
    const G6Attn& a=r->fixed;
#endif
    if(!ga::valid(a)||n_rows>a.rows||!a.kv_a||!a.kv_norm||!a.mla_cache||!a.positions||!a.block_table||!a.error)
        return (int)cudaErrorInvalidValue;
    if(!a.reuse_indices&&(!a.index_k||!a.index_norm||!a.index_bias||!a.index_cache))return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    ga::validate_replay<<<1,256,0,stream>>>(a,r->cell);
    ga::ReplayInput input{a,r->cell};
    ga::append_kv<<<n_rows,256,0,stream>>>(input);
    if(!a.reuse_indices)ga::append_index<<<n_rows,128,0,stream>>>(input);
    return (int)cudaGetLastError();
}

#include "prefill.cuh"
#include "prefill-qo-bind.cuh"

// The decode RoPE table (ga::cs_t) for boots without QO attention, where g6_attn_qo_create never builds it: the same
// {cos, sin} per (pos, j) from ga::cs (rope_table), so decode output is unchanged and absorb skips the FP64 sincos.
extern "C" int g6a_rope_init(int cap,void* s){
#if PF_QOROPE && PF_ROPE2
    cudaStream_t st=(cudaStream_t)s;float2* t=nullptr;
    cudaError_t e=cudaMalloc(&t,(size_t)cap*32*sizeof(float2));if(e!=cudaSuccess)return (int)e;
    gqi::rope_table<<<(cap*32+255)/256,256,0,st>>>(t,cap*32);
    const float2* tc=t;void *at=nullptr,*ac=nullptr;
    e=cudaGetSymbolAddress(&at,ga::g_rope);if(e==cudaSuccess)e=cudaGetSymbolAddress(&ac,ga::g_rope_cap);
    if(e==cudaSuccess)e=g6h2d::copy(at,&tc,sizeof tc,st);if(e==cudaSuccess)e=g6h2d::copy(ac,&cap,sizeof cap,st);
    return (int)(e!=cudaSuccess?e:cudaGetLastError());
#else
    (void)cap;(void)s;return 0;
#endif
}

#if defined(G6_CP) && G6_CP
// ---- CP entry points (attn.h). Graph form (cell) mirrors g6_attn_replay_run: validation + appends in the front stage.
template<class F>
static int cp_call(const G6Attn* a,const G6AttnStepCell* cell,void* scratch,size_t bytes,F body){
    if(!ga::cp_ok(a)||!scratch)return (int)cudaErrorInvalidValue;
    auto w=ga::workspace(*a,scratch);if(!w.total||bytes<w.total)return (int)cudaErrorInvalidValue;
    if(cell){ga::ReplayInput in{*a,cell};return (int)body(in,w);}
    return (int)body(*a,w);
}
extern "C" int g6a_cp_front(const G6Attn* a,const G6AttnStepCell* cell,void* scratch,size_t bytes,void* s){
    if(!a||!a->q_b||!a->uk||!a->kv_a||!a->kv_norm||!a->mla_cache||!a->positions||!a->block_table||!a->error||!a->indices)return (int)cudaErrorInvalidValue;
    if(!a->reuse_indices&&(!a->index_q||!a->index_weight||!a->index_k||!a->index_norm||!a->index_bias||!a->index_cache))return (int)cudaErrorInvalidValue;
    if(a->reuse_row_map&&a->reuse_indices==a->indices)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    return cp_call(a,cell,scratch,bytes,[&](auto in,ga::Work& w){
        if(cell)ga::validate_replay<<<1,256,0,stream>>>(*a,const_cast<G6AttnStepCell*>(cell));
        ga::append_kv<<<a->rows,256,0,stream>>>(in);
        if(!a->reuse_indices)ga::append_index<<<a->rows,128,0,stream>>>(in);
        return ga::cp_front_body(*a,in,w,stream);});
}
extern "C" int g6a_cp_index(const G6Attn* a,const G6AttnStepCell* cell,void* scratch,size_t bytes,uint64_t* cand_all,void* s){
    if(!a||(!a->reuse_indices&&!cand_all))return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    return cp_call(a,cell,scratch,bytes,[&](auto in,ga::Work& w){return ga::cp_index_body(*a,in,w,cand_all,stream);});
}
extern "C" int g6a_cp_merge_index(const G6Attn* a,const G6AttnStepCell* cell,const uint64_t* cand_all,void* s){
    if(!ga::cp_ok(a)||!cand_all||a->reuse_indices)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    if(a->rt_group)ga::rt_wait<<<1,32,0,stream>>>(a->rt_group,a->error);   // every scores launch of the layer follows
#if !G6_KV4
    if(a->rt_group&&a->rt_int4)ga::rt_unpack<<<64,256,0,stream>>>(a->rt_group);
#endif
    if(cell)ga::cp_merge<<<a->rows,256,0,stream>>>(ga::ReplayInput{*a,cell},0,cand_all);
    else ga::cp_merge<<<a->rows,256,0,stream>>>(*a,0,cand_all);
    return (int)cudaGetLastError();
}
extern "C" int g6a_cp_group(const G6Attn* a,const G6AttnStepCell* cell,void* scratch,size_t bytes,const float* q,const float* rope,float* part,void* s){
    if(!a||!a->indices||!a->mla_cache||!a->block_table||!q||!rope||!part)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    return cp_call(a,cell,scratch,bytes,[&](auto in,ga::Work& w){return ga::cp_group_body(*a,in,w,q,rope,part,stream);});
}
extern "C" int g6a_cp_finish(const G6Attn* a,const G6AttnStepCell* cell,void* scratch,size_t bytes,const float* part_all,void* s){
    if(!a||!a->uv||!a->output||!part_all)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    return cp_call(a,cell,scratch,bytes,[&](auto in,ga::Work& w){return ga::cp_finish_body(*a,in,w,part_all,stream);});
}
extern "C" int g6a_cp_groups_ok(int gh){return gh>0&&gh%16==0&&ga::attn_flip_min()<0;}
// prob, parts, ml of cp_groups_body, each 256-B aligned
static size_t cp_groups_at(int heads,int rows,int k){
    const size_t nh=(size_t)heads*rows,b[3]={nh*ga::TOP*4,nh*ga::PART*512*4,nh*2*4};
    size_t o=0;for(int i=0;i<k;i++)o+=(b[i]+255)&~size_t(255);return o;
}
extern "C" size_t g6a_cp_groups_bytes(int heads,int rows){return heads>0&&rows>0?cp_groups_at(heads,rows,3):0;}
extern "C" int g6a_cp_groups(const G6Attn* a,const G6AttnStepCell* cell,void* buf,size_t bytes,const float* q,const float* rope,
                                 float* part,int gh,int64_t gblk,void* s){
    if(!a||!a->indices||!a->mla_cache||!a->block_table||!buf||!q||!rope||!part||!g6a_cp_groups_ok(gh)||a->heads%gh||
       a->heads/gh>7)return (int)cudaErrorInvalidValue;
    G6Attn one=*a;one.heads=gh;   // the call's shape is that of each group's call
    if(!ga::cp_ok(&one)||bytes<g6a_cp_groups_bytes(a->heads,a->rows)||gblk<(int64_t)a->rows*gh*514)return (int)cudaErrorInvalidValue;
    cudaStream_t stream=(cudaStream_t)s;
    ga::Work w{};char* b=(char*)buf;
    w.prob=(float*)(b+cp_groups_at(a->heads,a->rows,0));w.parts=(float*)(b+cp_groups_at(a->heads,a->rows,1));
    float* ml=(float*)(b+cp_groups_at(a->heads,a->rows,2));
    if(cell)return (int)ga::cp_groups_body(*a,ga::ReplayInput{*a,cell},w,ml,q,rope,part,gh,gblk,stream);
    return (int)ga::cp_groups_body(*a,*a,w,ml,q,rope,part,gh,gblk,stream);
}
extern "C" int g6a_cp_qabs(const G6Attn* a,void* scratch,const float** q,const float** rope){
    if(!ga::cp_ok(a)||!scratch||!q||!rope)return (int)cudaErrorInvalidValue;
    auto w=ga::workspace(*a,scratch);if(!w.total)return (int)cudaErrorInvalidValue;
    *q=w.q;*rope=w.rope;return 0;
}
#endif
extern "C" int g6a_rt_pack_int4(const void* src,size_t ss,void* dst,size_t ds,int n,void* s){
#if G6_KV4
    (void)src;(void)ss;(void)dst;(void)ds;(void)n;(void)s;return (int)cudaErrorNotSupported;
#else
    if(n<=0)return 0;
    ga::rt_convert<true><<<(n+7)/8,256,0,(cudaStream_t)s>>>((const uint8_t*)src,ss,(uint8_t*)dst,ds,n);return (int)cudaGetLastError();
#endif
}
extern "C" int g6a_rt_unpack_int4(const void* src,size_t ss,void* dst,size_t ds,int n,void* s){
#if G6_KV4
    (void)src;(void)ss;(void)dst;(void)ds;(void)n;(void)s;return (int)cudaErrorNotSupported;
#else
    if(n<=0)return 0;
    ga::rt_convert<false><<<(n+7)/8,256,0,(cudaStream_t)s>>>((const uint8_t*)src,ss,(uint8_t*)dst,ds,n);return (int)cudaGetLastError();
#endif
}

#if GR8_KV4_TEST && G6_KV4
extern "C" void g6_kv4_test_set(int fold,int tc){ga::kv4_fold()=fold;ga::kv4_tc()=tc;}
extern "C" unsigned long long g6_kv4_test_fwht_count(int reset){auto n=ga::kv4_test_fwht_calls;if(reset)ga::kv4_test_fwht_calls=0;return n;}
extern "C" int g6_kv4_test_scores(G6Attn a,int start,int n,const float* q,const float* rope,float* prob,int tc,cudaStream_t st){
 if(tc)ga::kv4::scores_tc16<<<dim3(ga::TOP/64,(a.heads+15)/16,n),128,0,st>>>(a,start,q,rope,prob);
 else ga::kv4::scores_heads<16><<<dim3(ga::TOP/8,(a.heads+15)/16,n),256,0,st>>>(a,start,q,rope,prob);
 return (int)cudaGetLastError();
}
extern "C" int g6_kv4_test_parts(G6Attn a,int start,int n,const float* prob,float* parts,int tc,cudaStream_t st){
 if(tc)ga::kv4::context_parts_tc16<<<dim3(ga::PART*2,(a.heads+15)/16,n),128,0,st>>>(a,start,prob,parts);
 else if(n>=5)ga::kv4::context_parts_heads<8><<<dim3(ga::PART*2,(a.heads+7)/8,n),128,0,st>>>(a,start,prob,parts);
 else ga::kv4::context_parts_heads<4><<<dim3(ga::PART*2,(a.heads+3)/4,n),128,0,st>>>(a,start,prob,parts);
 return (int)cudaGetLastError();
}
extern "C" int g6_kv4_test_rotate(float* p,int rows,cudaStream_t st){KV4_ROTATE(p,rows,st);return (int)cudaGetLastError();}
#endif
