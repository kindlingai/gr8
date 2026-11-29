#pragma once
// Native FP8 E4M3 tensor-core prefill attention (SM121a / Hopper+ mma.m16n8k32), gated by GR8_PF_ATTN_FP8=1.
// Inspiration credit: Arlo Gilbert.
//
// Layout inside existing key table (1,152 B/token -> 645 B/token used, zero extra GPU allocation):
//   table8[T][640]  : 512 B E4M3 latent (1 per-key scale) + 128 B FP16 RoPE (exact long-context precision)
//   kscale1[T]      : float per-key latent scale (amax / 448)
//   bad[T]          : uint8_t non-finite flag (only used by paged non-QO path; QO reuses G6AttnQo::bad)
//
// Occupancy & math:
//   - 2 CTAs/SM on GB10 SM121a (47,024 B smem <= 50,688 B, 256 threads, <=128 regs, 0 B spills).
//   - Unified bank-conflict-free swizzle swz_row(r) = (r & 7) ^ ((r & 8) >> 2) works for both contiguous
//     QK^T rows (ldsm4) and interleaved PV rows (ldsm4t + __byte_perm 0x6420/0x7531).
//   - Single-scale PV: folds k_scale[j] into softmax weights P[h, j] = exp(s - m) * k_scale[j] before
//     quantizing P to E4M3 once inside online softmax (zero inner-loop V rescaling).
//   - Supports both row-major QO layout (HEAD_MAJOR=false, prefill-qo-bind.cuh) and head-major layout
//     (HEAD_MAJOR=true, prefill.cuh sparse path).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace gqfp8 {

constexpr int HEADS = 32;
constexpr int KEYS = 32;
constexpr int HALF = 16;
constexpr int LATENT = 512;
constexpr int ROPE = 64;
constexpr int WIDTH = 576;
constexpr int VALUE = 512;
constexpr int TOP = 2048;
constexpr int THREADS = 256;
constexpr int KROW_BYTES = 640;           // 512 B E4M3 latent + 128 B FP16 RoPE
constexpr int KCHUNKS16 = KROW_BYTES / 16; // 40

struct TableView {
    uint8_t* table8;
    float* kscale;
    uint8_t* bad;
};

__host__ __device__ __forceinline__ TableView table_view(void* base, int cap) {
    const size_t t8_bytes = ((size_t)cap * KROW_BYTES + 255) & ~size_t(255);
    const size_t sc_bytes = ((size_t)cap * sizeof(float) + 255) & ~size_t(255);
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    return TableView{p, reinterpret_cast<float*>(p + t8_bytes), p + t8_bytes + sc_bytes};
}

struct Args {
    const __half* __restrict__ q;
    const uint8_t* __restrict__ table8;   // [T, 640]
    const float* __restrict__ kscale;     // [T]
    const uint8_t* __restrict__ bad;      // [T]
    const int* __restrict__ ids;          // [rows, 2048]
    const int* __restrict__ positions;    // [rows]
    __half* __restrict__ context;         // [rows, heads, 512] or [heads, q_stride_r, 512]
    unsigned* error;
    int rows, heads, tokens, q_stride_r;
};

__device__ __forceinline__ uint32_t saddr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ int swz_row(int r) {
    return (r & 7) ^ ((r & 8) >> 2);
}
__device__ __forceinline__ uint32_t sw_key(int slot, int r, int ch) {
    return uint32_t((slot * HALF + r) * KCHUNKS16 + (ch ^ swz_row(r))) * 16u;
}
__device__ __forceinline__ uint32_t sw_qe4(int h, int ch) {
    return uint32_t(h * 32 + (ch ^ (h & 7))) * 16u;
}
__device__ __forceinline__ uint32_t sw_qrope(int h, int ch) {
    return uint32_t(h * 8 + (ch ^ (h & 7))) * 16u;
}

__device__ __forceinline__ void mma16832_e4(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_f16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16.trans {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait0()  { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

__device__ __forceinline__ uint32_t f2_e4m3x2(float a, float b) {
    uint32_t r;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t; }" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ uint32_t f4_e4m3x4(float a, float b, float c, float d) {
    return f2_e4m3x2(a, b) | (f2_e4m3x2(c, d) << 16);
}
__device__ __forceinline__ uint8_t f1_e4m3(float a) {
    return (uint8_t)(f2_e4m3x2(a, 0.f) & 0xffu);
}
__device__ __forceinline__ void e4m3_scale_params(float am, float& pre, float& inv, float& sc) {
    if (am > 0.f && isfinite(am)) {
        if (am < 1e-30f) {
            const float am_s = am * 1e20f;
            const float s = am * (1.f / 448.f);
            if (s > 0.f && am_s > 0.f) {
                pre = 1e20f;
                inv = 448.f / am_s;
                sc = s;
                return;
            }
        } else {
            pre = 1.f;
            inv = 448.f / am;
            sc = am * (1.f / 448.f);
            return;
        }
    }
    pre = 0.f; inv = 0.f; sc = 0.f;
}

// ============================================================================
// Prepass kernels: KV cache record -> [512 B E4M3 | 128 B FP16 RoPE] + kscale + bad
// ============================================================================
#if G6_KV4
template<bool FOLD>
__device__ __forceinline__ void encode_kv4_row(
    const uint8_t* __restrict__ p, uint8_t* __restrict__ dst,
    float* __restrict__ kscale_out, uint8_t* __restrict__ bad_out,
    uint8_t (&sm_q)[256], __half (&sm_sc)[16], uint8_t (&sm_out)[512], int lane)
{
    if (!p) {
        reinterpret_cast<uint4*>(dst)[lane] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint32_t*>(dst + 512)[lane] = 0u;
        if (lane == 0) { *kscale_out = 0.f; *bad_out = 0; }
        return;
    }
    reinterpret_cast<uint2*>(sm_q)[lane] = reinterpret_cast<const uint2*>(p)[lane];
    if (lane < 16) sm_sc[lane] = reinterpret_cast<const __half*>(p + g6kv::SCALE_OFF)[lane];
    __syncwarp();

    float x[16];
    const int byte_off = lane >> 1;
    const int nib_sh = (lane & 1) * 4;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint8_t b = sm_q[byte_off + 16 * k];
        x[k] = (float)(((b >> nib_sh) & 15) - 8) * __half2float(sm_sc[k]);
    }
    if constexpr (!FOLD) ga::fwht16(x, lane);

    bool nf = false;
    float am = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float v = FOLD ? x[k] : (x[k] * ga::HSCALE);
        x[k] = v;
        nf |= !isfinite(__half2float(__float2half_rn(v)));
        am = fmaxf(am, fabsf(v));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float pre, inv, sc;
    e4m3_scale_params(am, pre, inv, sc);

    #pragma unroll
    for (int k = 0; k < 16; ++k) sm_out[lane + 32 * k] = f1_e4m3((x[k] * pre) * inv);
    __syncwarp();

    reinterpret_cast<uint4*>(dst)[lane] = reinterpret_cast<const uint4*>(sm_out)[lane];
    if (lane == 0) *kscale_out = sc;

    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(p + g6kv::ROPE_OFF)[lane];
    const __half h0 = __float2half_rn(__bfloat162float(b2.x));
    const __half h1 = __float2half_rn(__bfloat162float(b2.y));
    nf |= !isfinite(__half2float(h0)) | !isfinite(__half2float(h1));
    reinterpret_cast<__half2*>(dst + 512)[lane] = __halves2half2(h0, h1);

    nf = __any_sync(0xffffffffu, nf);
    if (lane == 0) *bad_out = (uint8_t)nf;
}

template<bool FOLD>
__global__ void __launch_bounds__(256) prepass_kv4(
    const uint8_t* __restrict__ records, uint8_t* __restrict__ table8,
    float* __restrict__ kscale, uint8_t* __restrict__ bad, int tokens)
{
    __shared__ uint8_t sm_q[8][256];
    __shared__ __half sm_sc[8][16];
    __shared__ uint8_t sm_out[8][512];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key = blockIdx.x * 8 + w;
    if (key >= tokens) return;
    encode_kv4_row<FOLD>(records + (int64_t)key * g6kv::ROW,
                         table8 + (int64_t)key * KROW_BYTES,
                         kscale + key, bad + key,
                         sm_q[w], sm_sc[w], sm_out[w], lane);
}

template<bool FOLD, bool EXPAND_IKEY>
__global__ void __launch_bounds__(256) expand_paged_kv4(
    G6Attn fixed, uint8_t* __restrict__ table8, float* __restrict__ kscale, uint8_t* __restrict__ bad,
    __half* __restrict__ ikey, float* __restrict__ iscales, int pos0, int count)
{
    __shared__ uint8_t sm_q[8][256];
    __shared__ __half sm_sc[8][16];
    __shared__ uint8_t sm_out[8][512];
    auto a = ga::resolve(fixed);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = pos0 + blockIdx.x * 8 + w;
    if (pos >= count) return;
    const uint8_t* v = pos < a.context ? ga::kv_at(a, pos) : nullptr;
    encode_kv4_row<FOLD>(v, table8 + (int64_t)pos * KROW_BYTES,
                         kscale + pos, bad + pos,
                         sm_q[w], sm_sc[w], sm_out[w], lane);
    if (lane == 0 && bad[pos] && a.error) atomicOr(a.error, 4u);
    if constexpr (EXPAND_IKEY) {
        if (!a.reuse_indices) {
            float s = 0.f;
            const uint8_t* k = pos < a.context ? ga::ik_at(a, pos, s) : nullptr;
            uint2 out_v = make_uint2(0, 0);
            if (k) {
                const uint32_t raw = reinterpret_cast<const uint32_t*>(k)[lane];
                const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw & 0xffffu), __NV_E4M3));
                const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw >> 16), __NV_E4M3));
                out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
                out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
            }
            reinterpret_cast<uint2*>(ikey + (int64_t)pos * 128)[lane] = out_v;
            if (lane == 0) iscales[pos] = s;
        }
    }
}
#else
__device__ __forceinline__ void encode_fp8_row(
    const uint8_t* __restrict__ p, uint8_t* __restrict__ dst,
    float* __restrict__ kscale_out, uint8_t* __restrict__ bad_out, int lane)
{
    if (!p) {
        reinterpret_cast<uint4*>(dst)[lane] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint32_t*>(dst + 512)[lane] = 0u;
        if (lane == 0) { *kscale_out = 0.f; *bad_out = 0; }
        return;
    }
    const float* sc4 = reinterpret_cast<const float*>(p + 512);
    float f[16];
    float am = 0.f;
    bool nf = false;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float s = sc4[blk];
        const uint32_t raw = reinterpret_cast<const uint32_t*>(p + blk * 128)[lane];
        const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw & 0xffffu), __NV_E4M3));
        const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw >> 16), __NV_E4M3));
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        f[blk * 4 + 0] = f0.x * s; f[blk * 4 + 1] = f0.y * s;
        f[blk * 4 + 2] = f1.x * s; f[blk * 4 + 3] = f1.y * s;
        nf |= !isfinite(__half2float(__float2half_rn(f[blk * 4 + 0]))) |
              !isfinite(__half2float(__float2half_rn(f[blk * 4 + 1]))) |
              !isfinite(__half2float(__float2half_rn(f[blk * 4 + 2]))) |
              !isfinite(__half2float(__float2half_rn(f[blk * 4 + 3])));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f[blk * 4 + 0]), fabsf(f[blk * 4 + 1])),
                             fmaxf(fabsf(f[blk * 4 + 2]), fabsf(f[blk * 4 + 3]))));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float pre, inv, sc;
    e4m3_scale_params(am, pre, inv, sc);
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        reinterpret_cast<uint32_t*>(dst + blk * 128)[lane] =
            f4_e4m3x4((f[blk * 4 + 0] * pre) * inv, (f[blk * 4 + 1] * pre) * inv,
                      (f[blk * 4 + 2] * pre) * inv, (f[blk * 4 + 3] * pre) * inv);
    }
    if (lane == 0) *kscale_out = sc;
    const __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(p + 528)[lane];
    const __half h0 = __float2half_rn(__bfloat162float(b2.x));
    const __half h1 = __float2half_rn(__bfloat162float(b2.y));
    nf |= !isfinite(__half2float(h0)) | !isfinite(__half2float(h1));
    reinterpret_cast<__half2*>(dst + 512)[lane] = __halves2half2(h0, h1);
    nf = __any_sync(0xffffffffu, nf);
    if (lane == 0) *bad_out = (uint8_t)nf;
}

__global__ void __launch_bounds__(256) prepass_fp8(
    const uint8_t* __restrict__ records, uint8_t* __restrict__ table8,
    float* __restrict__ kscale, uint8_t* __restrict__ bad, int tokens)
{
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int key = blockIdx.x * 8 + w;
    if (key >= tokens) return;
    encode_fp8_row(records + (int64_t)key * 656,
                   table8 + (int64_t)key * KROW_BYTES,
                   kscale + key, bad + key, lane);
}

template<bool EXPAND_IKEY>
__global__ void __launch_bounds__(256) expand_paged_fp8(
    G6Attn fixed, uint8_t* __restrict__ table8, float* __restrict__ kscale, uint8_t* __restrict__ bad,
    __half* __restrict__ ikey, float* __restrict__ iscales, int pos0, int count)
{
    auto a = ga::resolve(fixed);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = pos0 + blockIdx.x * 8 + w;
    if (pos >= count) return;
    const uint8_t* v = pos < a.context ? ga::kv_at(a, pos) : nullptr;
    encode_fp8_row(v, table8 + (int64_t)pos * KROW_BYTES, kscale + pos, bad + pos, lane);
    if (lane == 0 && bad[pos] && a.error) atomicOr(a.error, 4u);
    if constexpr (EXPAND_IKEY) {
        if (!a.reuse_indices) {
            float s = 0.f;
            const uint8_t* k = pos < a.context ? ga::ik_at(a, pos, s) : nullptr;
            uint2 out_v = make_uint2(0, 0);
            if (k) {
                const uint32_t raw = reinterpret_cast<const uint32_t*>(k)[lane];
                const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw & 0xffffu), __NV_E4M3));
                const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw >> 16), __NV_E4M3));
                out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
                out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
            }
            reinterpret_cast<uint2*>(ikey + (int64_t)pos * 128)[lane] = out_v;
            if (lane == 0) iscales[pos] = s;
        }
    }
}
#endif

// ============================================================================
// Core FP8 attention: 2 CTAs/SM, 47,024 B smem (no union -> 1 fewer barrier/chunk!), 0 spills
// ============================================================================
struct alignas(16) Shared {
    uint8_t q_e4[HEADS * LATENT];             // 16,384 B
    __half  q_rope[HEADS * ROPE];             //  4,096 B
    uint8_t key[2 * HALF * KROW_BYTES];       // 20,480 B
    float   score[HEADS * KEYS];              //  4,096 B
    uint8_t p_e4[HEADS * KEYS];               //  1,024 B
    float   pscale[HEADS];                    //    128 B
    float   alpha[HEADS];                     //    128 B
    float   q_scale[HEADS];                   //    128 B
    float   rmax[HEADS], rsum[HEADS];         //    256 B
    float   k_scale[KEYS];                    //    128 B
    int     kid[KEYS];                        //    128 B
    int     last[8], end;                     //     36 B
};
static_assert(sizeof(Shared) <= 50688, "gqfp8::Shared must fit 2 CTAs/SM on SM121a");

template<bool HEAD_MAJOR>
__global__ __launch_bounds__(THREADS, 2) void core_fp8(Args a) {
    extern __shared__ __align__(16) unsigned char storage[];
    Shared& s = *reinterpret_cast<Shared*>(storage);
    const int groups = (a.heads + 31) / 32;
    const int row = blockIdx.x / groups, h0 = (blockIdx.x % groups) * 32;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, g = l >> 2, c = l & 3;
    const int hm = (w >> 2) * 16, kb = (w & 3) * 8;
    const int position = a.positions[row];
    unsigned err = 0;

    auto q_row_ptr = [&](int h) -> const __half* {
        if constexpr (HEAD_MAJOR) return a.q + ((int64_t)h * a.q_stride_r + row) * WIDTH;
        else return a.q + ((int64_t)row * a.heads + h) * WIDTH;
    };
    auto ctx_row_ptr = [&](int h) -> __half* {
        if constexpr (HEAD_MAJOR) return a.context + ((int64_t)h * a.q_stride_r + row) * VALUE;
        else return a.context + ((int64_t)row * a.heads + h) * VALUE;
    };

    for (int hh = w; hh < HEADS; hh += 8) {
        const bool valid_h = (h0 + hh < a.heads);
        const __half* q_src = valid_h ? q_row_ptr(h0 + hh) : nullptr;
        float f[16];
        float am = 0.f;
        bool nf = false;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            float2 f0 = make_float2(0.f, 0.f), f1 = make_float2(0.f, 0.f);
            if (valid_h) {
                const uint2 raw = *reinterpret_cast<const uint2*>(q_src + blk * 128 + l * 4);
                f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                nf |= !isfinite(f0.x) | !isfinite(f0.y) | !isfinite(f1.x) | !isfinite(f1.y);
            }
            f[blk * 4 + 0] = f0.x; f[blk * 4 + 1] = f0.y;
            f[blk * 4 + 2] = f1.x; f[blk * 4 + 3] = f1.y;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        float qpre, inv, qsc;
        e4m3_scale_params(am, qpre, inv, qsc);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            *reinterpret_cast<uint32_t*>(s.q_e4 + sw_qe4(hh, blk * 8 + (l >> 2)) + (l & 3) * 4u) =
                f4_e4m3x4((f[blk * 4] * qpre) * inv, (f[blk * 4 + 1] * qpre) * inv,
                          (f[blk * 4 + 2] * qpre) * inv, (f[blk * 4 + 3] * qpre) * inv);
        }
        if (l == 0) { s.q_scale[hh] = qsc; s.rmax[hh] = -INFINITY; s.rsum[hh] = 0.f; }
        uint32_t r = 0u;
        if (valid_h) {
            r = reinterpret_cast<const uint32_t*>(q_src + 512)[l];
            const float2 rf = __half22float2(*reinterpret_cast<const __half2*>(&r));
            nf |= !isfinite(rf.x) | !isfinite(rf.y);
        }
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(s.q_rope) + sw_qrope(hh, l >> 2) + (l & 3) * 4u) = r;
        if (__any_sync(0xffffffffu, nf)) err |= 4u;
    }

    int end = 0;
    for (int j = t; j < TOP; j += THREADS) {
        const int id = a.ids[(int64_t)row * TOP + j];
        if (id >= 0 && id < a.tokens && id <= position) end = max(end, j + 1);
    }
    for (int d = 16; d; d >>= 1) end = max(end, __shfl_down_sync(0xffffffffu, end, d));
    if (l == 0) s.last[w] = end;
    __syncthreads();
    if (t == 0) {
        s.end = 0;
        for (int j = 0; j < 8; ++j) s.end = max(s.end, s.last[j]);
        if (!s.end) err |= 16u;
    }
    __syncthreads();

    const int chunks = (s.end + KEYS - 1) / KEYS;
    const int* rid = a.ids + (int64_t)row * TOP;

    auto issue32 = [&](int cidx) {
        if (cidx < chunks) {
            const int base = cidx * KEYS;
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                const int i = t + THREADS * r;
                const int key = i / KCHUNKS16, ch = i % KCHUNKS16;
                const int id = __ldg(rid + base + key);
                const bool ok = id >= 0 && id < a.tokens && id <= position;
                cp16(saddr(s.key) + sw_key(key >> 4, key & 15, ch),
                     a.table8 + (int64_t)(ok ? id : 0) * KROW_BYTES + ch * 16,
                     ok ? 16 : 0);
            }
            if (t < KEYS) {
                const int id = __ldg(rid + base + t);
                const bool ok = id >= 0 && id < a.tokens && id <= position;
                s.kid[t] = id;
                s.k_scale[t] = ok ? __ldg(a.kscale + id) : 0.f;
                if (ok && __ldg(a.bad + id)) err |= 4u;
            }
        }
        cp_commit();
    };
    issue32(0);

    float acc_e[8][4], acc_o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int z = 0; z < 4; ++z) { acc_e[n][z] = 0.f; acc_o[n][z] = 0.f; }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        cp_wait0();
        __syncthreads();

        {
            const int arow = (l & 7) + ((l >> 3) & 1) * 8;
            const int m8 = l & 7;
            const uint32_t q_row_base = saddr(s.q_e4) + (hm + arow) * 512u;
            const uint32_t q_lch_bit = (l >> 4) & 1;
            const uint32_t qr_row_base = saddr(s.q_rope) + (hm + arow) * 128u;
            const int k_r = (kb & 15) + m8;
            const int k_swz = swz_row(k_r);
            const uint32_t k_row_base = saddr(s.key) + (((kb < 16) ? 0 : 1) * HALF + k_r) * KROW_BYTES;
            const int k_sub = l >> 3;

            float lsc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int ch0 = kk * 4;
                uint32_t b[4], q0[4], q1[4];
                ldsm4(b,  k_row_base + uint32_t((ch0 + k_sub) ^ k_swz) * 16u);
                ldsm4(q0, q_row_base + uint32_t((ch0 + q_lch_bit) ^ m8) * 16u);
                ldsm4(q1, q_row_base + uint32_t((ch0 + 2 + q_lch_bit) ^ m8) * 16u);
                mma16832_e4(lsc, q0[0], q0[1], q0[2], q0[3], b[0], b[1]);
                mma16832_e4(lsc, q1[0], q1[1], q1[2], q1[3], b[2], b[3]);
            }
            const float ql_s = s.q_scale[hm + g], qh_s = s.q_scale[hm + g + 8];
            const float ks0 = s.k_scale[kb + 2 * c], ks1 = s.k_scale[kb + 2 * c + 1];
            float score[4] = {lsc[0] * ql_s * ks0, lsc[1] * ql_s * ks1, lsc[2] * qh_s * ks0, lsc[3] * qh_s * ks1};
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int ch_k = 32 + kk * 4, ch_q = kk * 4;
                uint32_t b[4], q0[4], q1[4];
                ldsm4(b,  k_row_base  + uint32_t((ch_k + k_sub) ^ k_swz) * 16u);
                ldsm4(q0, qr_row_base + uint32_t((ch_q + q_lch_bit) ^ m8) * 16u);
                ldsm4(q1, qr_row_base + uint32_t((ch_q + 2 + q_lch_bit) ^ m8) * 16u);
                mma16816_f16(score, q0[0], q0[1], q0[2], q0[3], b[0], b[1]);
                mma16816_f16(score, q1[0], q1[1], q1[2], q1[3], b[2], b[3]);
            }
            *reinterpret_cast<float2*>(s.score + (hm + g) * KEYS + kb + 2 * c)     = make_float2(score[0] * (1.f / 16.f), score[1] * (1.f / 16.f));
            *reinterpret_cast<float2*>(s.score + (hm + g + 8) * KEYS + kb + 2 * c) = make_float2(score[2] * (1.f / 16.f), score[3] * (1.f / 16.f));
        }
        __syncthreads();

        {
            const int sh = t >> 3, j0 = (t & 7) * 4;
            float x[4], local_max = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = j0 + j, id = s.kid[jj];
                const bool ok = id >= 0 && id < a.tokens && id <= position;
                const float sc_v = ok ? s.score[sh * KEYS + jj] : -INFINITY;
                if (ok && (h0 + sh < a.heads) && !isfinite(sc_v)) err |= 4u;
                x[j] = sc_v;
                local_max = fmaxf(local_max, x[j]);
            }
            for (int d = 4; d; d >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d, 8));
            const float rmax = s.rmax[sh];
            const float next_max = fmaxf(rmax, local_max);
            const float alpha = isfinite(rmax) ? expf(rmax - next_max) : 0.f;
            float partial = 0.f, ps[4], pmax = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = isfinite(x[j]) ? expf(x[j] - next_max) : 0.f;
                partial += e;
                ps[j] = e * s.k_scale[j0 + j];
                pmax = fmaxf(pmax, ps[j]);
            }
            for (int d = 4; d; d >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, d, 8);
                pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, d, 8));
            }
            float ppre, inv_p, psc;
            e4m3_scale_params(pmax, ppre, inv_p, psc);
            *reinterpret_cast<uint32_t*>(s.p_e4 + sh * KEYS + j0) =
                f4_e4m3x4((ps[0] * ppre) * inv_p, (ps[1] * ppre) * inv_p,
                          (ps[2] * ppre) * inv_p, (ps[3] * ppre) * inv_p);
            if ((t & 7) == 0) {
                s.rsum[sh] = s.rsum[sh] * alpha + partial;
                s.rmax[sh] = next_max;
                s.alpha[sh] = alpha;
                s.pscale[sh] = psc;
            }
        }
        __syncthreads();

        {
            const float al = s.alpha[hm + g], ah = s.alpha[hm + g + 8];
            const float ps_lo = s.pscale[hm + g], ps_hi = s.pscale[hm + g + 8];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc_e[n][0] *= al; acc_e[n][1] *= al; acc_e[n][2] *= ah; acc_e[n][3] *= ah;
                acc_o[n][0] *= al; acc_o[n][1] *= al; acc_o[n][2] *= ah; acc_o[n][3] *= ah;
            }
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s.p_e4 + (hm + g) * KEYS + 4 * c);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s.p_e4 + (hm + g + 8) * KEYS + 4 * c);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s.p_e4 + (hm + g) * KEYS + 16 + 4 * c);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s.p_e4 + (hm + g + 8) * KEYS + 16 + 4 * c);
            const int pv_slot = l >> 4;
            const int pv_r = ((l & 6) << 1) + ((l >> 3) & 1) * 2 + (l & 1);
            const int pv_swz = swz_row(pv_r);
            const uint32_t pv_row_base = saddr(s.key) + (pv_slot * HALF + pv_r) * KROW_BYTES;
            const int blk_v = w & 3;

            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t r[4];
                ldsm4t(r, pv_row_base + uint32_t((blk_v * 8 + n) ^ pv_swz) * 16u);
                float ct[4] = {0.f, 0.f, 0.f, 0.f};
                mma16832_e4(ct, a0, a1, a2, a3, __byte_perm(r[0], r[1], 0x6420u), __byte_perm(r[2], r[3], 0x6420u));
                acc_e[n][0] = fmaf(ct[0], ps_lo, acc_e[n][0]);
                acc_e[n][1] = fmaf(ct[1], ps_lo, acc_e[n][1]);
                acc_e[n][2] = fmaf(ct[2], ps_hi, acc_e[n][2]);
                acc_e[n][3] = fmaf(ct[3], ps_hi, acc_e[n][3]);
                ct[0] = ct[1] = ct[2] = ct[3] = 0.f;
                mma16832_e4(ct, a0, a1, a2, a3, __byte_perm(r[0], r[1], 0x7531u), __byte_perm(r[2], r[3], 0x7531u));
                acc_o[n][0] = fmaf(ct[0], ps_lo, acc_o[n][0]);
                acc_o[n][1] = fmaf(ct[1], ps_lo, acc_o[n][1]);
                acc_o[n][2] = fmaf(ct[2], ps_hi, acc_o[n][2]);
                acc_o[n][3] = fmaf(ct[3], ps_hi, acc_o[n][3]);
            }
        }

        __syncthreads();
        issue32(chunk + 1);
    }

    const float den_lo = s.end ? s.rsum[hm + g] : 0.f;
    const float den_hi = s.end ? s.rsum[hm + g + 8] : 0.f;
    const float inv_den_lo = den_lo > 0.f ? (1.f / den_lo) : 0.f;
    const float inv_den_hi = den_hi > 0.f ? (1.f / den_hi) : 0.f;
    const int h_lo = h0 + hm + g, h_hi = h0 + hm + g + 8;
    const int blk_v = w & 3;
    __half* out_lo = (h_lo < a.heads) ? ctx_row_ptr(h_lo) : nullptr;
    __half* out_hi = (h_hi < a.heads) ? ctx_row_ptr(h_hi) : nullptr;

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int d = blk_v * 128 + n * 16 + 4 * c;
        if (out_lo) {
            const __half2 p0 = __floats2half2_rn(acc_e[n][0] * inv_den_lo, acc_o[n][0] * inv_den_lo);
            const __half2 p1 = __floats2half2_rn(acc_e[n][1] * inv_den_lo, acc_o[n][1] * inv_den_lo);
            if (!isfinite(__half2float(p0.x)) || !isfinite(__half2float(p0.y)) ||
                !isfinite(__half2float(p1.x)) || !isfinite(__half2float(p1.y))) err |= 4u;
            *reinterpret_cast<uint2*>(out_lo + d) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
        }
        if (out_hi) {
            const __half2 p0 = __floats2half2_rn(acc_e[n][2] * inv_den_hi, acc_o[n][2] * inv_den_hi);
            const __half2 p1 = __floats2half2_rn(acc_e[n][3] * inv_den_hi, acc_o[n][3] * inv_den_hi);
            if (!isfinite(__half2float(p0.x)) || !isfinite(__half2float(p0.y)) ||
                !isfinite(__half2float(p1.x)) || !isfinite(__half2float(p1.y))) err |= 4u;
            *reinterpret_cast<uint2*>(out_hi + d) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
        }
    }
    if (err && a.error) atomicOr(a.error, err);
}

template<bool HEAD_MAJOR>
inline cudaError_t configure() {
    return cudaFuncSetAttribute(core_fp8<HEAD_MAJOR>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared));
}

template<bool HEAD_MAJOR>
inline cudaError_t run(const Args& a, cudaStream_t st) {
    if (a.rows <= 0 || a.heads <= 0) return cudaSuccess;
    static const cudaError_t cfg = configure<HEAD_MAJOR>();
    if (cfg != cudaSuccess) return cfg;
    const int groups = (a.heads + 31) / 32;
    core_fp8<HEAD_MAJOR><<<a.rows * groups, THREADS, sizeof(Shared), st>>>(a);
    return cudaGetLastError();
}

} // namespace gqfp8
