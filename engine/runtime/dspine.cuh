// DSpine B=16 block-causal drafter with Adjacent Causal Injection (DSpineCodeBridge) and
// algebraically exact parallel TP=4 Last-Write Refinement (arXiv 2609.36173).
//
// Runs standalone or IN TANDEM with DFlash2 (dflash.cuh) and MTP on the shared drafter fabric (fabf),
// sharing target residual taps (feat [16][NT][HID]) and prompt prefill taps (pf_feat [WIN][NT][HID]).
//
// Pack format: engine/loader-rs/src/dspine.rs ("g6dspine-v1", ~925 MiB/rank on TP=4 MXFP8):
//   D.meta, D.fc.gv, D.hidden_norm, D.norm,
//   per layer j = 0..L-1: D<j>.{in_norm,post_norm,q_norm,k_norm,q.gv,kv.gv,o.gv,gu.gv,down.gv,read.gv,write.gv},
//   bridge: D.br.{gq,gp,prev,gate_bias,w_last,codebook} (BF16).
//
// Collectives on fabf (NC = 2*L + 3 = 15):
//   0            fc all-gather ([16][NFR] fp32)
//   1 + 2j       layer j attention o_proj all-reduce ([16][HID] bf16)
//   2 + 2j       layer j MLP down_proj all-reduce ([16][HID] bf16)
//   2L + 1 (13)  backbone top-16 candidates per draft row ([15][16] Cand)
//   2L + 2 (14)  exact last-write refinement per-rank score partials ([225][16] fp32 = 14,400 B)
#pragma once
#include <mma.h>
#include "dflash.cuh"
#include "../kernels/head2.cuh"

namespace g6rt
{
namespace dsp
{
constexpr int B = 16, K = B - 1;
constexpr int BF_H = 32, BF = 64;               // fast 64-row prompt fill (2x32 halves, 12/15 fabf collectives)
constexpr int L = geom::DFL_L, L_MAX = 8, NT = geom::DFL_NT;
constexpr int HD = 128, NH = geom::DFL_NH, NKV = 8, INTER = 12288;
constexpr bool OK_NR = NKV % g6nr::NR == 0;
constexpr int NHR = OK_NR ? NH / g6nr::NR : NH;
constexpr int NKR = OK_NR ? NKV / g6nr::NR : NKV;
constexpr int NIR = OK_NR ? INTER / g6nr::NR : INTER;
constexpr int NFR = OK_NR ? HID / g6nr::NR : HID;
constexpr int RING = 4096, WIN = 2048;
constexpr int CODE_C = 1024, CODE_R = 512, TOPK = 16;
constexpr int GS = dfl::GS, NG = dfl::NG, CPO = dfl::CPO;
constexpr int N_PREDS = 1 + (K - 1) * TOPK;     // 1 + 14*16 = 225 (s, pred) pairs
constexpr int NC = 2 * L + 3;                   // 15 collectives (default L=6)
constexpr int NPH = NC + 1;                     // 16 phases
constexpr int NC_MAX = 2 * L_MAX + 3;           // 19 collectives (supports up to L=8)
constexpr int SPLIT = 16;
constexpr float FEAT_SCALE = dfl::FEAT_SCALE;   // 1 / 64 (exact power of two)
constexpr float CODE_SCALE = 32.f;              // sqrt(1024) = 32 (exact)
constexpr unsigned ERR = 0x65000000u;           // DSpine fabric wait error word
constexpr int SMAX = 8;                         // max concurrent sessions in batched DSpine (BS = min(16, MB / S))
constexpr int MB = g6mx::MX >= 48 ? 48 : 32;    // batched row count tracking G6_MX (32 or 48; S * BS <= MB)
constexpr int KB_MAX = (MB / 16) * K;           // max draft rows (30 for MB=32, 45 for MB=48: S=3 BS=16 -> 45)
constexpr int N_PREDS_B = (MB / 16) * N_PREDS;  // max (draft_row, pred) pairs (450 for MB=32, 675 for MB=48)
enum { C_ROWS, C_POS0, C_Q0, C_LO, C_RING, C_N };
}   // namespace dsp

struct DspIn
{
    u64 step;
    int ctx_rows;
    int ctx_pos0;
    int q0;
    int lo;
    int tok0;
    int query;
    glue::SampleRow srow[dsp::B];
    int ring;
};
static_assert(sizeof(DspIn) % 4 == 0, "DspIn word-aligned");

struct DspBatchIn
{
    u64 step;
    int S;
    int bs;
    int query;
    int ctx_rows[dsp::SMAX];
    int src_row0[dsp::SMAX];
    int ctx_pos0[dsp::SMAX];
    int q0[dsp::SMAX];
    int lo[dsp::SMAX];
    int tok0[dsp::SMAX];
    int ring[dsp::SMAX];
    glue::SampleRow srow[dsp::MB];
};
static_assert(sizeof(DspBatchIn) % 4 == 0, "DspBatchIn word-aligned");

struct DspBatchOut
{
    int tok[dsp::SMAX * dsp::B];
    float lp[dsp::SMAX * dsp::B];
};

struct DspOut
{
    int tok[dsp::B];
    float lp[dsp::B];
};

struct DspLayer
{
    bind::Gv kvc, kvc_fill, q, kv, o, gu, down;
    bind::Gv ac, mc;
    bind::Gv read, write;
    const __nv_bfloat16 *abase = nullptr, *mbase = nullptr;
    const __nv_bfloat16 *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct DspBatchLayer
{
    bind::Gv kvc, q, kv, o, gu, down;
    bind::Gv ac, mc;
    bind::Gv read, write;
};

struct DspBatch
{
    bool on = false;
    const DspBatchIn* in = nullptr;
    DspBatchOut* out = nullptr;
    int* meta = nullptr;                 // [5]: S, bs, n_draft, n_preds, ctx_n
    int *ctx_src = nullptr, *ctx_pos = nullptr, *ctx_ring = nullptr;
    int *tok = nullptr, *qpos = nullptr, *row_ring = nullptr, *row_q0 = nullptr, *row_lo = nullptr, *row_loc = nullptr;
    uint8_t *is_anchor = nullptr, *row_valid = nullptr;
    glue::SampleRow* srow = nullptr;
    int *d_row = nullptr, *d_is_first = nullptr, *d_tok0 = nullptr, *d_pred0 = nullptr;
    int *p_didx = nullptr, *p_k = nullptr;
    bind::Gv fc;
    DspBatchLayer ly[dsp::L_MAX];
    __half* feat_c = nullptr;
    u32 *xf_feat = nullptr, *xb_feat = nullptr;
    float* fco = nullptr;
    __half* ctxn = nullptr;
    u32 *xf_ctxn = nullptr, *xb_ctxn = nullptr;
    __half* kvc = nullptr;
    float *resid = nullptr, *pre_inj = nullptr, *rms_buf = nullptr, *norm2_pre = nullptr;
    __half *x = nullptr, *x_br = nullptr, *xc = nullptr;
    u32 *xf_x = nullptr, *xb_x = nullptr, *xf_xc = nullptr, *xb_xc = nullptr;
    float *dlt_a = nullptr, *dlt_m = nullptr;
    __half *q = nullptr, *kvq = nullptr, *ao = nullptr;
    float *qf = nullptr, *apart = nullptr;
    u32 *xf_ao = nullptr, *xb_ao = nullptr;
    uint16_t* part = nullptr;
    __half *guo = nullptr, *act = nullptr;
    u32 *xf_act = nullptr, *xb_act = nullptr;
    float *br_read = nullptr, *br_feat = nullptr, *br_delta = nullptr;
    __half* br_gm = nullptr;
    u32 *xf_br = nullptr, *xb_br = nullptr;
    bind::Head head;
    u32* xf_head = nullptr;
    float* hlog = nullptr;
    int* cand_id = nullptr;
    float *cand_l = nullptr, *lse_tail = nullptr;
    float *wt_pre = nullptr, *wt_part = nullptr, *gq_recv = nullptr;
    float *ref_m = nullptr, *ref_gm = nullptr, *ref_inv_rms = nullptr;
    int *ref_own_sk = nullptr, *ref_n_own = nullptr;
    float *ref_base_dot = nullptr, *ref_v_own = nullptr, *ref_u_part = nullptr;
};

struct Dsp
{
    int rank = -1;
    bool refine = true;
    bool has_conv = false;
    float full_lp = 0.f;
    float lp_temp = 1.f;
    float disagree_pen = 1.f;
    float bb_blend = 0.f;
    float ent_w = 0.f, markov_w = 0.f;
    float dp_temp = 0.f;
    float dp_gamma = 1.f;
    int mask_id = 0;
    float theta = 1e6f, eps = 1e-5f, br_eps = 1e-6f;
    int tlayer[dsp::NT] = {};
    g6::FabricDev f{};
    u64* stepp = nullptr;
    unsigned* tickets = nullptr;         // [NC]
    const DspIn* in = nullptr;
    DspOut* out = nullptr;
    u64* agree_d = nullptr;           // E6: 16B device scratch for cross-rank draft+K hash
    u64* agree_h = nullptr;           // E6: 16B pinned host staging for cross-rank draft+K hash
    int* cell = nullptr;                 // [C_N]
    int *tok = nullptr, *qpos = nullptr; // [B]
    glue::SampleRow* srow = nullptr;     // [B]
    // weights
    bind::Gv fc;
    bind::Gv fc_fill[2];
    int nl = dsp::L;
    int fill_b = dsp::B;
    bool l2pf_on = false;
    std::vector<l2pf::Plan> l2p;
    cudaStream_t ref_st = nullptr;
    cudaEvent_t ref_fork = nullptr, ref_join = nullptr;
    DspLayer ly[dsp::L_MAX];
    const __nv_bfloat16 *hnorm = nullptr, *norm = nullptr, *emb = nullptr;
    const __nv_bfloat16 *br_gq = nullptr, *br_gp = nullptr, *br_prev = nullptr;
    const __nv_bfloat16 *br_gb = nullptr, *br_wlast = nullptr, *br_cb = nullptr;
    // target lm_head raw tensor info (for exact refinement candidate projection)
    const uint8_t* lm_head_p = nullptr;
    const float* lm_head_rscale = nullptr;
    int lm_head_codec = bind::MXFP8;
    // optional DSPINE_HEAD2=1: single-pass split-K=3 2-bit screen (reuses D.d.dh2) + exact MXFP8 rescore
    bool head2_on = false;
    const uint4* h2_codes = nullptr;
    const __half2* h2_scales = nullptr;
    float* h2_part = nullptr;    // [3][K][vn]
    int* h2_cand = nullptr;      // [K][head2::SL]
    float* h2_cl = nullptr;      // [K][head2::SL]
    float2* h2_lse = nullptr;    // [K] (mx_2bit, sum_non_sl_exp) for exact full_lp lse_tail
    int h2_grid = 0;
    const int* emb_rows = nullptr;       // dsptest: small embedding table override
    // shared or owned feature buffers
    __half* feat = nullptr;              // [B][NT][HID] fp16 (shared with Dfl::feat when tandem)
    __half* pf_feat = nullptr;           // [WIN][NT][HID] fp16 (shared with Dfl::pf_feat when tandem)
    bool owns_feat = true, owns_pf = false;
    bool fuse_wait = false;
    bool use_tc = true;
    const u64* pre_in = nullptr;
    int pf_lo = 0, pf_hi = 0;
    // activation / scratch buffers
    u32 *xf_feat = nullptr, *xb_feat = nullptr;
    float* fco = nullptr;                // [B][NFR]
    __half* ctxn = nullptr;              // [B][HID]
    u32 *xf_ctxn = nullptr, *xb_ctxn = nullptr;
    __half* kvc = nullptr;               // [L][B][2*NKR*HD]
    // fast BF=64 double-half pipelined prompt-fill scratch (allocated only when fill_b == BF; ~6.9 MiB total)
    __half* feat_fill = nullptr;         // [BF_H][NT][HID]
    u32 *xf_feat_fill = nullptr, *xb_feat_fill = nullptr;
    float* fco_fill = nullptr;           // [BF][NFR]
    __half* ctxn_fill = nullptr;         // [BF_H][HID]
    u32 *xf_ctxn_fill = nullptr, *xb_ctxn_fill = nullptr;
    __half* kvc_fill = nullptr;          // [L][BF_H][2*NKR*HD]
    __half *kring = nullptr, *vring = nullptr; // [L][NKR][RING][HD]
    float* resid = nullptr;              // [B][HID]
    float* pre_inj = nullptr;            // [B][HID] saved pre-injection state of layer L-1
    float* rms_buf = nullptr;            // [B] rms(pre_inj) of current layer (persists from L-1 for refine)
    float* norm2_pre = nullptr;          // [B] exact ||pre_inj||^2 of layer L-1
    __half *x = nullptr, *x_br = nullptr;// [B][HID]
    u32 *xf_x = nullptr, *xb_x = nullptr;
    __half* xc = nullptr;
    u32 *xf_xc = nullptr, *xb_xc = nullptr;
    float *dlt_a = nullptr, *dlt_m = nullptr;
    __half *q = nullptr, *kvq = nullptr; // [B][NHR*HD], [B][2*NKR*HD]
    float* qf = nullptr;                 // [B][NHR][HD]
    float* apart = nullptr;              // [NHR][SPLIT][B][HD + 4]
    __half* ao = nullptr;                // [B][NHR*HD]
    u32 *xf_ao = nullptr, *xb_ao = nullptr;
    uint16_t* part = nullptr;            // [B][HID] BF16 partial staging
    __half *guo = nullptr, *act = nullptr; // [B][2*NIR], [B][NIR]
    u32 *xf_act = nullptr, *xb_act = nullptr;
    // bridge scratch
    float* br_read = nullptr;            // [B][CODE_C]
    float* br_feat = nullptr;            // [B][CODE_C] (after layer L-1: holds recv_last)
    __half* br_gm = nullptr;             // [B][CODE_R]
    u32 *xf_br = nullptr, *xb_br = nullptr;
    float* br_delta = nullptr;           // [B][HID]
    // exact last-write refinement buffers
    float* g_wlast = nullptr;            // [CODE_R][CODE_R] = W_last^T @ W_last (precomputed once)
    __nv_bfloat16* g_wlast_bf = nullptr; // [CODE_R][CODE_R] BF16 copy for WMMA k_ref_gm
    int* cand_id = nullptr;              // [K][TOPK] global top-16 candidate ids
    float* cand_l = nullptr;             // [K][TOPK] backbone top-16 logits
    float* lse_tail = nullptr;           // [K] exact non-top16 full-vocab log-sum-exp (when full_lp > 0)
    float* wt_pre = nullptr;             // [K][CODE_R] = W_last^T @ pre_inj[1..15]
    float* gq_recv = nullptr;            // [K][CODE_R] = G_q @ recv_last[1..15] + b
    float* ref_m = nullptr;              // [N_PREDS][CODE_R] exact bridge messages
    float* ref_inv_rms = nullptr;        // [N_PREDS] exact rsqrt(mean(h_ref^2) + eps)
    float* wt_part = nullptr;            // [16][K][CODE_R] split-H partials for wt_pre
    float* ref_gm = nullptr;             // [N_PREDS][CODE_R] G @ ref_m
    int* ref_own_sk = nullptr;           // [K * TOPK] owned (s,k) indices on this rank
    int* ref_n_own = nullptr;            // [1] number of owned candidates on this rank
    float* ref_base_dot = nullptr;       // [K * TOPK] <pre_inj, v_k> for owned candidates
    float* ref_v_own = nullptr;          // [K * TOPK][HID] dequantized norm_w * lm_head rows
    float* ref_u_part = nullptr;         // [4][K * TOPK][CODE_R] split-H partials for u_k = W_last^T v_k
    // head
    bind::Head head;
    u32* xf_head = nullptr;
    float* hlog = nullptr;               // [B][vn]
    int vlo = 0, vn = 0, nc = 0;
    int* tok_out = nullptr;
    float* lp = nullptr;
    unsigned* topp_miss = nullptr;
    int nrings = 1;
    int conc_max = 0;
    size_t ring_lstride = 0;
    DspBatch b{};
};

namespace dspk
{
using namespace dsp;

struct InArgs { const uint32_t* in; u64* stepp; int* cell; int* tok; int* qpos; glue::SampleRow* srow; int mask_id; };
__global__ void __launch_bounds__(32) k_in_pre(const u64* in, u64* stepp)
{
    if (threadIdx.x == 0) *stepp = glue::ld_acquire_sys(in);
}

__global__ void __launch_bounds__(128) k_in(InArgs a)
{
    __shared__ DspIn sh;
    const int t = threadIdx.x;
    for (int i = t; i < (int)(sizeof(DspIn) / 4); i += 128) reinterpret_cast<uint32_t*>(&sh)[i] = __ldcv(a.in + i);
    __syncthreads();
    if (t == 0)
    {
        *a.stepp = sh.step;
        a.cell[C_ROWS] = sh.ctx_rows; a.cell[C_POS0] = sh.ctx_pos0; a.cell[C_Q0] = sh.q0; a.cell[C_LO] = sh.lo; a.cell[C_RING] = sh.ring;
    }
    if (t < B)
    {
        a.tok[t] = t ? a.mask_id : sh.tok0;
        a.qpos[t] = sh.q0 + t;
        a.srow[t] = sh.srow[t];
    }
}

__device__ __forceinline__ float block_sum128(float v, float* sh)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

__device__ __forceinline__ float block_sum256(float v, float* sh)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += sh[i];
    return s;
}

__device__ __forceinline__ float block_sum512(float v, float* sh)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += sh[i];
    return s;
}

// r2v41 Suite 16: 1-CTA 768t sum of squares (8*3 warps, exact cluster_sum_sq FP32 order, zero cluster overhead).
__device__ __forceinline__ float cta1_sum_sq(const float (&x)[8])
{
    constexpr int WPC = glue::RN_T / 32;
    __shared__ float s_w[glue::RN_CL * WPC];
    __shared__ float s_tot;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) s += x[k] * x[k];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float total = 0.f;
        #pragma unroll
        for (int r = 0; r < glue::RN_CL; ++r)
        {
            float t = 0.f;
            #pragma unroll
            for (int i = 0; i < WPC; ++i) t += s_w[r * WPC + i];
            total += t;
        }
        s_tot = total;
    }
    __syncthreads();
    return s_tot;
}


// k_xfrag half index for B=16 (NT=2 row tiles of 8), matching bind.cuh k_xfrag bit-for-bit
__host__ __device__ __forceinline__ size_t dsp_xfrag_half(int r, int c, int K_)
{
    const int tile = r >> 3, rr8 = r & 7;
    const int ks = c >> 4, w = c & 15, rr = w >> 3, cc = (w & 7) >> 1;
    return (size_t)tile * (K_ / 16) * 128 + ((size_t)(ks * 32 + rr8 * 4 + cc) * 2 + rr) * 2 + (c & 1);
}
__device__ __forceinline__ void dsp_xfrag_put(u32* xf, u32* xb, int r, int c, int K_, __half h)
{
    const size_t i = dsp_xfrag_half(r, c, K_);
    if (xf) reinterpret_cast<__half*>(xf)[i] = h;
    if (xb) reinterpret_cast<uint16_t*>(xb)[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(h)));
}
__device__ __forceinline__ u32 dsp_pack_h2(float a, float b)
{
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const u32*>(&h2);
}
__device__ __forceinline__ u32 dsp_h2_to_bf2(u32 w)
{
    const __half2 h2 = *reinterpret_cast<const __half2*>(&w);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(__half22float2(h2));
    return *reinterpret_cast<const u32*>(&b2);
}
// Vectorized 8-half (4x u32) bit-exact xfrag store for col0 % 8 == 0 (RN_COLS / cluster_rms_store).
__device__ __forceinline__ void dsp_xfrag_put_u4(u32* xf, u32* xb, int r, int col0, int K_, uint4 o)
{
    if (!xf && !xb) return;
    const size_t base = (size_t)(r >> 3) * (K_ / 16) * 64 + ((size_t)((col0 >> 4) * 32 + (r & 7) * 4) * 2 + ((col0 & 8) >> 3));
    if (xf) { xf[base] = o.x; xf[base + 2] = o.y; xf[base + 4] = o.z; xf[base + 6] = o.w; }
    if (xb) { xb[base] = dsp_h2_to_bf2(o.x); xb[base + 2] = dsp_h2_to_bf2(o.y); xb[base + 4] = dsp_h2_to_bf2(o.z); xb[base + 6] = dsp_h2_to_bf2(o.w); }
}
// r2v41 Suite 16: 1-CTA 768t bit-exact RMSNorm + fused xfrag store (0-ULP match with glue::cluster_rms_store).
__device__ __forceinline__ void dsp_cta1_rms_store_xf(const float (&x)[8], const __nv_bfloat16* w, float eps,
                                                      __half* out_row, int m, int col0, u32* xf, u32* xb)
{
    constexpr int WPC = glue::RN_T / 32;
    __shared__ float wsum[glue::RN_CL * WPC];
    __shared__ float s_inv;
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(x[k], x[k], ss);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float tot = 0.f;
        #pragma unroll
        for (int r = 0; r < glue::RN_CL; ++r)
        {
            float t = 0.f;
            #pragma unroll
            for (int i = 0; i < WPC; ++i) t += wsum[r * WPC + i];
            tot += t;
        }
        s_inv = rsqrtf(tot * (1.f / HID) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    uint4 wv = *reinterpret_cast<const uint4*>(w + col0);
    float wf[8];
    glue::bf16x8_to_f(wv, wf);
    uint4 o;
    o.x = dsp_pack_h2(x[0] * inv * wf[0], x[1] * inv * wf[1]);
    o.y = dsp_pack_h2(x[2] * inv * wf[2], x[3] * inv * wf[3]);
    o.z = dsp_pack_h2(x[4] * inv * wf[4], x[5] * inv * wf[5]);
    o.w = dsp_pack_h2(x[6] * inv * wf[6], x[7] * inv * wf[7]);
    *reinterpret_cast<uint4*>(out_row + col0) = o;
    dsp_xfrag_put_u4(xf, xb, m, col0, HID, o);
}

// Fused peer-tail wait for 1-CTA 768t DSpine kernels (zero cluster barrier overhead; 0-ULP bit-exact).
__device__ __forceinline__ void dsp_cta1_wait(const g6::FabricDev& f, u64 step, int c, size_t payload, unsigned wait_code)
{
    if (!wait_code) return;
    const u64 seq = g6::coll_seq(step, c, f.ncoll);
    glue::wait_peers(f, step, c, seq, payload, wait_code, blockIdx.x == 0);
}

// collective 0: fc slices [B][NFR] fp32 -> full rows -> hidden_norm -> fp16 + fused xfrag. grid B, block 768
struct CtxArgs { g6::FabricDev f; const u64* stepp; int c; const __nv_bfloat16* w; __half* out; u32* xf; u32* xb; float eps; size_t wait_bytes = 0; unsigned wait_code = 0; };
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_ctx_norm(CtxArgs a)
{
    const u64 step = *a.stepp;
    dsp_cta1_wait(a.f, step, a.c, a.wait_bytes, a.wait_code);
    const int m = blockIdx.x, col0 = threadIdx.x * 8;
    const int p = col0 / NFR, lc = col0 % NFR;
    const char* src = glue::peer_slot(a.f, step, a.c, p) + ((size_t)m * NFR + lc) * 4;
    const float4 v0 = __ldcv(reinterpret_cast<const float4*>(src)), v1 = __ldcv(reinterpret_cast<const float4*>(src) + 1);
    constexpr float u = 1.f / FEAT_SCALE;
    float x[8] = {v0.x * u, v0.y * u, v0.z * u, v0.w * u, v1.x * u, v1.y * u, v1.z * u, v1.w * u};
    dsp_cta1_rms_store_xf(x, a.w, a.eps, a.out + (size_t)m * HID, m, col0, a.xf, a.xb);
}

__device__ __forceinline__ void rope_cs(int pos, int d, float theta, float& c, float& s)
{
    const double inv = exp(-(2.0 * (d & 63) / HD) * log((double)theta));
    double sd, cd;
    sincos((double)pos * inv, &sd, &cd);
    c = (float)cd; s = (float)sd;
}

__device__ __forceinline__ float norm_rope(float v, const __nv_bfloat16* w, float eps, float c, float s, float* sh, float* rot)
{
    const float ss = block_sum128(v * v, sh);
    v = v * rsqrtf(ss * (1.f / HD) + eps) * __bfloat162float(w[threadIdx.x]);
    rot[threadIdx.x] = v;
    __syncthreads();
    const float o = rot[threadIdx.x ^ 64];
    __syncthreads();
    return threadIdx.x < 64 ? v * c - o * s : v * c + o * s;
}

struct KvArgs
{
    const __half* src[L_MAX];
    const __nv_bfloat16* knorm[L_MAX];
    __half *kr[L_MAX], *vr[L_MAX];
    const int* cell;
    const int* qpos;
    float theta, eps;
    int ctx;
    int row_off;
    size_t lstride = 0;
};
// grid (B or BF_H, layers), block 128
__global__ void __launch_bounds__(128) k_kv(KvArgs a)
{
    __shared__ float sh[4], rot[HD];
    const int r = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
    const int gr = r + a.row_off;
    if (a.ctx && gr >= a.cell[C_ROWS]) return;
    const int pos = a.ctx ? a.cell[C_POS0] + gr : a.qpos[r];
    float c, s;
    rope_cs(pos, d, a.theta, c, s);
    const __half* row = a.src[j] + (size_t)r * 2 * NKR * HD;
    const size_t roff = (size_t)a.cell[C_RING] * a.lstride;
    const size_t slot = (size_t)(pos & (RING - 1)) * HD + d;
    for (int h = 0; h < NKR; ++h)
    {
        const float k = norm_rope(__half2float(row[h * HD + d]), a.knorm[j], a.eps, c, s, sh, rot);
        a.kr[j][roff + (size_t)h * RING * HD + slot] = __float2half_rn(k);
        a.vr[j][roff + (size_t)h * RING * HD + slot] = row[(NKR + h) * HD + d];
    }
}

// grid B, block 128
__global__ void __launch_bounds__(128) k_q(const __half* q, const __nv_bfloat16* qnorm, const int* qpos, float theta, float eps, float* out)
{
    __shared__ float sh[4], rot[HD];
    const int r = blockIdx.x, d = threadIdx.x;
    float c, s;
    rope_cs(qpos[r], d, theta, c, s);
    for (int h = 0; h < NHR; ++h)
        out[((size_t)r * NHR + h) * HD + d] = norm_rope(__half2float(q[((size_t)r * NHR + h) * HD + d]), qnorm, eps, c, s, sh, rot);
}

// BLOCK-CAUSAL sliding-window attention partials: CTA = (local q head h, key split s),
// warp w = block row 0..15 (16 warps = 512 threads). Row w attends strictly to keys k in
// [max(lo, q0 + w - WIN + 1), q0 + w] (context < q0 AND block <= q0 + w).
struct AttnArgs { const float* q; const __half *kr, *vr; const int* cell; float* part; size_t lstride = 0; };
// r2v38: 0-ULP cooperative 16-row shared-memory K/V tiling (16x fewer global KV loads; identical ascending k recurrence).
__global__ void __launch_bounds__(512) k_attn(AttnArgs a)
{
    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];
    const int h = blockIdx.x, s = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int q0 = a.cell[C_Q0], lo = a.cell[C_LO];
    const int kmin = max(lo, q0 - (WIN - 1)), kmax = q0 + B - 1;
    const int n = kmax - kmin + 1, per = (n + SPLIT - 1) / SPLIT;
    const int s_k0 = kmin + s * per;
    const int s_k1 = min(kmax + 1, s_k0 + per);
    const int k0 = max(s_k0, max(lo, q0 + w - (WIN - 1)));
    const int k1 = min(q0 + w + 1, s_k1);
    const int hk = h / (NHR / NKR);
    const float4 qv = *reinterpret_cast<const float4*>(a.q + ((size_t)w * NHR + h) * HD + l * 4);
    const float sc = rsqrtf((float)HD);
    const size_t roff = (size_t)a.cell[C_RING] * a.lstride;
    const __half* kb = a.kr + roff + (size_t)hk * RING * HD + l * 4;
    const __half* vb = a.vr + roff + (size_t)hk * RING * HD + l * 4;
    float m = -INFINITY, sum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (s_k1 - s_k0 > 64)
    {
        for (int kt = s_k0; kt < s_k1; kt += 16)
        {
            const int ki = kt + w;
            if (ki < s_k1)
            {
                const size_t o = (size_t)(ki & (RING - 1)) * HD;
                s_k[w][l] = *reinterpret_cast<const uint2*>(kb + o);
                s_v[w][l] = *reinterpret_cast<const uint2*>(vb + o);
            }
            __syncthreads();
            const int j0 = max(k0, kt) - kt;
            const int j1 = min(k1, min(s_k1, kt + 16)) - kt;
            for (int j = j0; j < j1; ++j)
            {
                const uint2 kk = s_k[j][l];
                const uint2 vv = s_v[j][l];
                const float2 k01 = __half22float2(as_h2(kk.x)), k23 = __half22float2(as_h2(kk.y));
                float d = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                #pragma unroll
                for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
                d *= sc;
                const float mn = fmaxf(m, d), cf = __expf(m - mn), p = __expf(d - mn);
                const float2 v01 = __half22float2(as_h2(vv.x)), v23 = __half22float2(as_h2(vv.y));
                sum = sum * cf + p;
                acc[0] = acc[0] * cf + p * v01.x; acc[1] = acc[1] * cf + p * v01.y;
                acc[2] = acc[2] * cf + p * v23.x; acc[3] = acc[3] * cf + p * v23.y;
                m = mn;
            }
            __syncthreads();
        }
    }
    else
    {
        for (int k = k0; k < k1; ++k)
        {
            const size_t o = (size_t)(k & (RING - 1)) * HD;
            const uint2 kk = *reinterpret_cast<const uint2*>(kb + o);
            const uint2 vv = *reinterpret_cast<const uint2*>(vb + o);
            const float2 k01 = __half22float2(as_h2(kk.x)), k23 = __half22float2(as_h2(kk.y));
            float d = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
            #pragma unroll
            for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
            d *= sc;
            const float mn = fmaxf(m, d), cf = __expf(m - mn), p = __expf(d - mn);
            const float2 v01 = __half22float2(as_h2(vv.x)), v23 = __half22float2(as_h2(vv.y));
            sum = sum * cf + p;
            acc[0] = acc[0] * cf + p * v01.x; acc[1] = acc[1] * cf + p * v01.y;
            acc[2] = acc[2] * cf + p * v23.x; acc[3] = acc[3] * cf + p * v23.y;
            m = mn;
        }
    }
    float* o = a.part + (((size_t)h * SPLIT + s) * B + w) * (HD + 4);
    *reinterpret_cast<float4*>(o + l * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (l == 0) { o[HD] = m; o[HD + 1] = sum; }
}


// r2v44: Blackwell/Ampere FP16/BF16 Tensor-Core PTX helpers + GQA=4 DSpine Attention (Suite 18: 3.58x solo, 5.67x batch, err=0.0000)
__device__ __forceinline__ void dsp_cp_async_16(void* smem_ptr, const void* gmem_ptr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void dsp_cp_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void dsp_cp_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void dsp_ldsm_x4_trans(const void* ptr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void)ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void dsp_mma_f16_16row(float& d0, float& d1, float& d2, float& d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void dsp_mma_bf16_16row(float& d0, float& d1, float& d2, float& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Solo GQA=NHR/NKR FP16 Tensor-Core DSpine Attention: grid (NKR, SPLIT), block GQA*32 (256 for GLM-5.3 GQA=8, 128 for Flash GQA=4).
// Suite 19: MINB=1 -> REG:217 STACK:0, max_err=0.00001 across all 16 heads, 3.51x solo ctx=2048; early-exit empty splits!
__global__ void __launch_bounds__((NHR / NKR) * 32, 1) k_attn_tc(AttnArgs a)
{
    constexpr int GQA = NHR / NKR;
    constexpr int BD = GQA * 32;
    static_assert(512 % BD == 0, "k_attn_tc requires 512 divisible by GQA*32");
    __shared__ __align__(16) __half sm_kv[2][2][32 * HD];
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = kh * GQA + warp;
    const int g = lane >> 2, t = lane & 3;
    const int mat = lane >> 3, lr = lane & 7;
    const float scale = rsqrtf((float)HD);

    const int q0 = a.cell[C_Q0], lo = a.cell[C_LO];
    const int kmin = max(lo, q0 - (WIN - 1)), kmax = q0 + B - 1;
    const int n_all = kmax - kmin + 1;
    const int per = ((n_all + SPLIT - 1) / SPLIT + 31) & ~31;
    const int p0 = kmin + sp * per;
    const int p1 = min(kmax + 1, p0 + per);
    const int ntiles = (p1 > p0) ? ((p1 - p0 + 31) >> 5) : 0;
    if (ntiles <= 0)
    {
        if (t == 0)
        {
            float* o0 = a.part + (((size_t)h * SPLIT + sp) * B + g) * (HD + 4);
            float* o1 = a.part + (((size_t)h * SPLIT + sp) * B + g + 8) * (HD + 4);
            o0[HD] = -INFINITY; o0[HD + 1] = 0.f;
            o1[HD] = -INFINITY; o1[HD + 1] = 0.f;
        }
        return;
    }

    uint32_t q16[8][4];
    const float* q_lo = a.q + ((size_t)g * NHR + h) * HD;
    const float* q_hi = a.q + ((size_t)(g + 8) * NHR + h) * HD;
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk)
    {
        const int c0 = kk * 16 + 2 * t, c1 = c0 + 8;
        const __half2 h0 = __floats2half2_rn(q_lo[c0], q_lo[c0 + 1]);
        const __half2 h1 = __floats2half2_rn(q_hi[c0], q_hi[c0 + 1]);
        const __half2 h2 = __floats2half2_rn(q_lo[c1], q_lo[c1 + 1]);
        const __half2 h3 = __floats2half2_rn(q_hi[c1], q_hi[c1 + 1]);
        q16[kk][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q16[kk][1] = *reinterpret_cast<const uint32_t*>(&h1);
        q16[kk][2] = *reinterpret_cast<const uint32_t*>(&h2);
        q16[kk][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    const size_t roff = (size_t)a.cell[C_RING] * a.lstride;
    const __half* kbase = a.kr + roff + (size_t)kh * RING * HD;
    const __half* vbase = a.vr + roff + (size_t)kh * RING * HD;

    float rm0 = -INFINITY, rl0 = 0.f, rm1 = -INFINITY, rl1 = 0.f;
    float oc[16][4];
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd) oc[nd][0] = oc[nd][1] = oc[nd][2] = oc[nd][3] = 0.f;

    auto load_tile = [&](int stage, int p_base, int valid_n) {
        __half* sK = sm_kv[stage][0];
        __half* sV = sm_kv[stage][1];
        #pragma unroll
        for (int it = 0; it < 512 / BD; ++it)
        {
            const int idx = it * BD + tid;
            const int r = idx >> 4, ch = idx & 15;
            const int sw = ch ^ (r & 7);
            __half* dk = sK + r * HD + (sw << 3);
            __half* dv = sV + r * HD + (sw << 3);
            if (r < valid_n)
            {
                const size_t off = (size_t)((p_base + r) & (RING - 1)) * HD + (ch << 3);
                dsp_cp_async_16(dk, kbase + off);
                dsp_cp_async_16(dv, vbase + off);
            }
            else
            {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto compute_tile = [&](int stage, int p_base, int valid_n) {
        const __half* sK = sm_kv[stage][0];
        const __half* sV = sm_kv[stage][1];
        float sc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
            const int kr_i = nt * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk)
            {
                const int sw0 = (kk * 2) ^ g, sw1 = (kk * 2 + 1) ^ g;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(sK + kr_i * HD + (sw0 << 3))[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(sK + kr_i * HD + (sw1 << 3))[t];
                dsp_mma_f16_16row(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                  q16[kk][0], q16[kk][1], q16[kk][2], q16[kk][3], b0, b1);
            }
        }
        const int qpos0 = q0 + g, qpos1 = q0 + g + 8;
        const int lo0 = max(lo, qpos0 - (WIN - 1)), lo1 = max(lo, qpos1 - (WIN - 1));
        float tmax0 = -INFINITY, tmax1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const int k0 = nt * 8 + 2 * t, k1 = k0 + 1;
            const int kp0 = p_base + k0, kp1 = p_base + k1;
            sc[nt][0] = (k0 < valid_n && kp0 >= lo0 && kp0 <= qpos0) ? (sc[nt][0] * scale) : -INFINITY;
            sc[nt][1] = (k1 < valid_n && kp1 >= lo0 && kp1 <= qpos0) ? (sc[nt][1] * scale) : -INFINITY;
            sc[nt][2] = (k0 < valid_n && kp0 >= lo1 && kp0 <= qpos1) ? (sc[nt][2] * scale) : -INFINITY;
            sc[nt][3] = (k1 < valid_n && kp1 >= lo1 && kp1 <= qpos1) ? (sc[nt][3] * scale) : -INFINITY;
            tmax0 = fmaxf(tmax0, fmaxf(sc[nt][0], sc[nt][1]));
            tmax1 = fmaxf(tmax1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        const float nm0 = fmaxf(rm0, tmax0), nm1 = fmaxf(rm1, tmax1);
        const float al0 = (rm0 == -INFINITY || nm0 == -INFINITY) ? 0.f : __expf(rm0 - nm0);
        const float al1 = (rm1 == -INFINITY || nm1 == -INFINITY) ? 0.f : __expf(rm1 - nm1);
        if (nm0 > -INFINITY || nm1 > -INFINITY)
        {
            #pragma unroll
            for (int nd = 0; nd < 16; ++nd)
            {
                oc[nd][0] *= al0; oc[nd][1] *= al0;
                oc[nd][2] *= al1; oc[nd][3] *= al1;
            }
            rl0 *= al0; rl1 *= al1;
        }
        uint32_t plo[2][2], phi[2][2];
        float add0 = 0.f, add1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
        {
            const float p00 = (nm0 > -INFINITY && sc[nt][0] > -INFINITY) ? __expf(sc[nt][0] - nm0) : 0.f;
            const float p01 = (nm0 > -INFINITY && sc[nt][1] > -INFINITY) ? __expf(sc[nt][1] - nm0) : 0.f;
            const float p10 = (nm1 > -INFINITY && sc[nt][2] > -INFINITY) ? __expf(sc[nt][2] - nm1) : 0.f;
            const float p11 = (nm1 > -INFINITY && sc[nt][3] > -INFINITY) ? __expf(sc[nt][3] - nm1) : 0.f;
            add0 += p00 + p01; add1 += p10 + p11;
            const __half2 hlo = __floats2half2_rn(p00, p01);
            const __half2 hhi = __floats2half2_rn(p10, p11);
            plo[nt >> 1][nt & 1] = *reinterpret_cast<const uint32_t*>(&hlo);
            phi[nt >> 1][nt & 1] = *reinterpret_cast<const uint32_t*>(&hhi);
        }
        add0 += __shfl_xor_sync(0xffffffffu, add0, 1); add0 += __shfl_xor_sync(0xffffffffu, add0, 2);
        add1 += __shfl_xor_sync(0xffffffffu, add1, 1); add1 += __shfl_xor_sync(0xffffffffu, add1, 2);
        rl0 += add0; rl1 += add1;
        rm0 = nm0; rm1 = nm1;

        const int n_kkp = (valid_n > 16) ? 2 : 1;
        for (int kk_p = 0; kk_p < n_kkp; ++kk_p)
        {
            const int vr_i = kk_p * 16 + (mat & 1) * 8 + lr;
            #pragma unroll
            for (int nd16 = 0; nd16 < 8; ++nd16)
            {
                if (nd16 > 0 && (nd16 & 1) == 0) __syncwarp();
                const int vch = nd16 * 2 + (mat >> 1);
                uint32_t b00, b01, b10, b11;
                dsp_ldsm_x4_trans(sV + vr_i * HD + ((vch ^ (vr_i & 7)) << 3), b00, b01, b10, b11);
                dsp_mma_f16_16row(oc[nd16 * 2][0],     oc[nd16 * 2][1],     oc[nd16 * 2][2],     oc[nd16 * 2][3],
                                  plo[kk_p][0], phi[kk_p][0], plo[kk_p][1], phi[kk_p][1], b00, b01);
                dsp_mma_f16_16row(oc[nd16 * 2 + 1][0], oc[nd16 * 2 + 1][1], oc[nd16 * 2 + 1][2], oc[nd16 * 2 + 1][3],
                                  plo[kk_p][0], phi[kk_p][0], plo[kk_p][1], phi[kk_p][1], b10, b11);
            }
        }
    };

    if (ntiles > 0) { load_tile(0, p0, min(32, p1 - p0)); dsp_cp_commit(); }
    for (int ti = 0; ti < ntiles; ++ti)
    {
        dsp_cp_wait<0>(); __syncthreads();
        if (ti + 1 < ntiles)
        {
            const int pn = p0 + (ti + 1) * 32;
            load_tile((ti + 1) & 1, pn, min(32, p1 - pn)); dsp_cp_commit();
        }
        const int pc = p0 + ti * 32;
        compute_tile(ti & 1, pc, min(32, p1 - pc));
    }

    float* o0 = a.part + (((size_t)h * SPLIT + sp) * B + g) * (HD + 4);
    float* o1 = a.part + (((size_t)h * SPLIT + sp) * B + g + 8) * (HD + 4);
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd)
    {
        o0[nd * 8 + 2 * t]     = oc[nd][0]; o0[nd * 8 + 2 * t + 1] = oc[nd][1];
        o1[nd * 8 + 2 * t]     = oc[nd][2]; o1[nd * 8 + 2 * t + 1] = oc[nd][3];
    }
    if (t == 0)
    {
        o0[HD] = rm0; o0[HD + 1] = rl0;
        o1[HD] = rm1; o1[HD + 1] = rl1;
    }
}

// combine splits -> fp16 [B][NHR*HD]. grid (NHR, B), block 128
__global__ void __launch_bounds__(128) k_attn_comb(const float* part, __half* out, u32* xf, u32* xb)
{
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < SPLIT; ++s) mx = fmaxf(mx, part[(((size_t)h * SPLIT + s) * B + r) * (HD + 4) + HD]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < SPLIT; ++s)
    {
        const float* o = part + (((size_t)h * SPLIT + s) * B + r) * (HD + 4);
        if (o[HD] == -INFINITY) continue;
        const float e = __expf(o[HD] - mx);
        num += e * o[d];
        den += e * o[HD + 1];
    }
    const __half hv = __float2half_rn(num / den);
    out[((size_t)r * NHR + h) * HD + d] = hv;
    dsp_xfrag_put(xf, xb, r, h * HD + d, NHR * HD, hv);
}


// (dsp_xfrag_half/put moved above k_ctx_norm for fused xfrag stores)

// Strictly causal 2-tap grouped dynamic depthwise conv (prepare, side 0) fused with B=16 xfrag write. grid (HID/256, B), block 256
__global__ void __launch_bounds__(256) k_conv_xf(const __half* x, const float* dlt, const __nv_bfloat16* base,
                                                 __half* xc, u32* xf, u32* xb, const uint8_t* is_anchor = nullptr)
{
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, g = c / GS;
    const bool has_prev = is_anchor ? (is_anchor[r] == 0) : (r > 0);
    const float* dl = dlt + (size_t)r * CPO;
    float v = (__bfloat162float(base[c]) + dl[g]) * __half2float(x[(size_t)r * HID + c]);
    if (has_prev) v += (__bfloat162float(base[HID + c]) + dl[NG + g]) * __half2float(x[(size_t)(r - 1) * HID + c]);
    const __half h = __float2half_rn(v);
    xc[(size_t)r * HID + c] = h;
    dsp_xfrag_put(xf, xb, r, c, HID, h);
}

// Attention all-reduce + side-1 causal conv finish + residual add + post_norm. grid (RN_CL, B), block RN_T
struct ArConvNormArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    const float* dlt;
    const __nv_bfloat16* base;
    float* resid;
    const __nv_bfloat16* w;
    __half* out;
    u32* xf;
    u32* xb;
    float eps;
    size_t wait_bytes = 0;
    unsigned wait_code = 0;
    const uint8_t* is_anchor = nullptr;
};
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_ar_conv_norm(ArConvNormArgs a)
{
    const u64 step = *a.stepp;
    dsp_cta1_wait(a.f, step, a.c, a.wait_bytes, a.wait_code);
    const int m = blockIdx.x;
    const bool has_prev = a.is_anchor ? (a.is_anchor[m] == 0) : (m > 0);
    const int col0 = threadIdx.x * 8, g = col0 / GS;
    float y[8] = {}, yp[8] = {};
    if (a.f.nr == g6nr::NR)
    {
        const size_t off0 = ((size_t)m * HID + col0) * 2;
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
            v[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off0));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            glue::bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) y[k] += b[k];
        }
        if (has_prev)
        {
            const size_t off1 = ((size_t)(m - 1) * HID + col0) * 2;
            uint4 vp[g6nr::NR];
            #pragma unroll
            for (int p = 0; p < g6nr::NR; ++p)
                vp[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off1));
            #pragma unroll
            for (int p = 0; p < g6nr::NR; ++p)
            {
                float b[8];
                glue::bf16x8_to_f(vp[p], b);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yp[k] += b[k];
            }
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const char* sl = glue::peer_slot(a.f, step, a.c, p);
            float b[8];
            glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)m * HID + col0) * 2)), b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) y[k] += b[k];
            if (has_prev)
            {
                glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)(m - 1) * HID + col0) * 2)), b);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yp[k] += b[k];
            }
        }
    const float* dl = a.dlt + (size_t)m * CPO + 2 * NG;
    const __nv_bfloat16* b0 = a.base + 2 * HID + col0;
    const __nv_bfloat16* b1 = a.base + 3 * HID + col0;
    float4* r = reinterpret_cast<float4*>(a.resid + (size_t)m * HID + col0);
    const float4 r0 = r[0], r1 = r[1];
    float x[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float v = (__bfloat162float(b0[k]) + dl[g]) * y[k];
        if (has_prev) v += (__bfloat162float(b1[k]) + dl[NG + g]) * yp[k];
        x[k] += v;
    }
    r[0] = make_float4(x[0], x[1], x[2], x[3]);
    r[1] = make_float4(x[4], x[5], x[6], x[7]);
    dsp_cta1_rms_store_xf(x, a.w, a.eps, a.out + (size_t)m * HID, m, col0, a.xf, a.xb);
}

// MLP all-reduce + side-1 causal conv finish + residual add -> pre_inj / rms_buf / norm2_out / x_br. grid (RN_CL, B), block RN_T
struct ArConvPreBridgeArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    const float* dlt;
    const __nv_bfloat16* base;
    float* resid;
    float* pre_inj;
    float* rms_buf;
    float* norm2_out;
    __half* x_br;
    u32* xf;
    u32* xb;
    float br_eps;
    size_t wait_bytes = 0;
    unsigned wait_code = 0;
    const uint8_t* is_anchor = nullptr;
};
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_ar_conv_pre_bridge(ArConvPreBridgeArgs a)
{
    const u64 step = *a.stepp;
    dsp_cta1_wait(a.f, step, a.c, a.wait_bytes, a.wait_code);
    const int m = blockIdx.x;
    const bool has_prev = a.is_anchor ? (a.is_anchor[m] == 0) : (m > 0);
    const int col0 = threadIdx.x * 8, g = col0 / GS;
    float y[8] = {}, yp[8] = {};
    if (a.f.nr == g6nr::NR)
    {
        const size_t off0 = ((size_t)m * HID + col0) * 2;
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
            v[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off0));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            glue::bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) y[k] += b[k];
        }
        if (has_prev)
        {
            const size_t off1 = ((size_t)(m - 1) * HID + col0) * 2;
            uint4 vp[g6nr::NR];
            #pragma unroll
            for (int p = 0; p < g6nr::NR; ++p)
                vp[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off1));
            #pragma unroll
            for (int p = 0; p < g6nr::NR; ++p)
            {
                float b[8];
                glue::bf16x8_to_f(vp[p], b);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yp[k] += b[k];
            }
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const char* sl = glue::peer_slot(a.f, step, a.c, p);
            float b[8];
            glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)m * HID + col0) * 2)), b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) y[k] += b[k];
            if (has_prev)
            {
                glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)(m - 1) * HID + col0) * 2)), b);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yp[k] += b[k];
            }
        }
    const float* dl = a.dlt + (size_t)m * CPO + 2 * NG;
    const __nv_bfloat16* b0 = a.base + 2 * HID + col0;
    const __nv_bfloat16* b1 = a.base + 3 * HID + col0;
    float4* r = reinterpret_cast<float4*>(a.resid + (size_t)m * HID + col0);
    const float4 r0 = r[0], r1 = r[1];
    float x[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float v = (__bfloat162float(b0[k]) + dl[g]) * y[k];
        if (has_prev) v += (__bfloat162float(b1[k]) + dl[NG + g]) * yp[k];
        x[k] += v;
    }
    r[0] = make_float4(x[0], x[1], x[2], x[3]);
    r[1] = make_float4(x[4], x[5], x[6], x[7]);
    if (a.pre_inj)
    {
        float4* pi = reinterpret_cast<float4*>(a.pre_inj + (size_t)m * HID + col0);
        pi[0] = r[0]; pi[1] = r[1];
    }
    const float ss = cta1_sum_sq(x);
    const float rms = sqrtf(fmaxf(ss * (1.f / HID), 1e-12f));
    const float inv = 1.f / (rms + a.br_eps);
    uint4 o;
    o.x = dsp_pack_h2(x[0] * inv, x[1] * inv);
    o.y = dsp_pack_h2(x[2] * inv, x[3] * inv);
    o.z = dsp_pack_h2(x[4] * inv, x[5] * inv);
    o.w = dsp_pack_h2(x[6] * inv, x[7] * inv);
    *reinterpret_cast<uint4*>(a.x_br + (size_t)m * HID + col0) = o;
    dsp_xfrag_put_u4(a.xf, a.xb, m, col0, HID, o);
    if (threadIdx.x == 0)
    {
        a.rms_buf[m] = rms;
        if (a.norm2_out) a.norm2_out[m] = ss;
    }
}

// Attention all-reduce consume + residual add + post_norm (NO conv). grid (RN_CL, B), block RN_T
struct ArNormArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    float* resid;
    const __nv_bfloat16* w;
    __half* out;
    u32* xf;
    u32* xb;
    float eps;
    size_t wait_bytes = 0;
    unsigned wait_code = 0;
};
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_ar_norm(ArNormArgs a)
{
    const u64 step = *a.stepp;
    dsp_cta1_wait(a.f, step, a.c, a.wait_bytes, a.wait_code);
    const int m = blockIdx.x, col0 = threadIdx.x * 8;
    float4* r = reinterpret_cast<float4*>(a.resid + (size_t)m * HID + col0);
    const float4 r0 = r[0], r1 = r[1];
    float x[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    if (a.f.nr == g6nr::NR)
    {
        const size_t off = ((size_t)m * HID + col0) * 2;
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
            v[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            glue::bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const char* sl = glue::peer_slot(a.f, step, a.c, p);
            float b[8];
            glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)m * HID + col0) * 2)), b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    r[0] = make_float4(x[0], x[1], x[2], x[3]);
    r[1] = make_float4(x[4], x[5], x[6], x[7]);
    dsp_cta1_rms_store_xf(x, a.w, a.eps, a.out + (size_t)m * HID, m, col0, a.xf, a.xb);
}

// SiLU(gate) * up fused with B=16 xfrag write. grid (NIR / 256, B), block 256
__global__ void __launch_bounds__(256) k_silu_xf(const __half* gu, __half* act, u32* xf, u32* xb)
{
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float g = __half2float(gu[(size_t)r * 2 * NIR + i]), u = __half2float(gu[(size_t)r * 2 * NIR + NIR + i]);
    const __half h = __float2half_rn(silu_f(g) * u);
    act[(size_t)r * NIR + i] = h;
    dsp_xfrag_put(xf, xb, r, i, NIR, h);
}

// MLP all-reduce consume + residual add -> pre_injection -> rms_buf & normalized x_br for CodeBridge readout.
// On layer L-1, also saves pre_inj and exact norm2_pre for Last-Write Refinement.
// grid (RN_CL, B), block RN_T
struct ArPreBridgeArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    float* resid;
    float* pre_inj;          // non-null only on last layer L-1
    float* rms_buf;          // [B]
    float* norm2_out;        // [B] non-null only on last layer L-1
    __half* x_br;            // [B][HID] = h / (rms(h) + br_eps)
    u32* xf;
    u32* xb;
    float br_eps;
    size_t wait_bytes = 0;
    unsigned wait_code = 0;
};
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_ar_pre_bridge(ArPreBridgeArgs a)
{
    const u64 step = *a.stepp;
    dsp_cta1_wait(a.f, step, a.c, a.wait_bytes, a.wait_code);
    const int m = blockIdx.x, col0 = threadIdx.x * 8;
    float4* r = reinterpret_cast<float4*>(a.resid + (size_t)m * HID + col0);
    const float4 r0 = r[0], r1 = r[1];
    float x[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    if (a.f.nr == g6nr::NR)
    {
        const size_t off = ((size_t)m * HID + col0) * 2;
        uint4 v[g6nr::NR];
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
            v[p] = __ldcv(reinterpret_cast<const uint4*>(glue::peer_slot(a.f, step, a.c, p) + off));
        #pragma unroll
        for (int p = 0; p < g6nr::NR; ++p)
        {
            float b[8];
            glue::bf16x8_to_f(v[p], b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    }
    else
        for (int p = 0; p < a.f.nr; ++p)
        {
            const char* sl = glue::peer_slot(a.f, step, a.c, p);
            float b[8];
            glue::bf16x8_to_f(__ldcv(reinterpret_cast<const uint4*>(sl + ((size_t)m * HID + col0) * 2)), b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k];
        }
    r[0] = make_float4(x[0], x[1], x[2], x[3]);
    r[1] = make_float4(x[4], x[5], x[6], x[7]);
    if (a.pre_inj)
    {
        float4* pi = reinterpret_cast<float4*>(a.pre_inj + (size_t)m * HID + col0);
        pi[0] = r[0]; pi[1] = r[1];
    }
    const float ss = cta1_sum_sq(x);
    const float rms = sqrtf(fmaxf(ss * (1.f / HID), 1e-12f));
    const float inv = 1.f / (rms + a.br_eps);
    uint4 o;
    o.x = dsp_pack_h2(x[0] * inv, x[1] * inv);
    o.y = dsp_pack_h2(x[2] * inv, x[3] * inv);
    o.z = dsp_pack_h2(x[4] * inv, x[5] * inv);
    o.w = dsp_pack_h2(x[6] * inv, x[7] * inv);
    *reinterpret_cast<uint4*>(a.x_br + (size_t)m * HID + col0) = o;
    dsp_xfrag_put_u4(a.xf, a.xb, m, col0, HID, o);
    if (threadIdx.x == 0)
    {
        a.rms_buf[m] = rms;
        if (a.norm2_out) a.norm2_out[m] = ss;
    }
}

// Normalize CodeBridge readout [B][CODE_C]: feat = sqrt(CODE_C) * proj / (||proj||_2 + br_eps).
// grid B, block 256
__global__ void __launch_bounds__(256) k_code_norm(const float* in, float* out, float br_eps)
{
    __shared__ float sh[8];
    const int r = blockIdx.x, t = threadIdx.x;
    const float* src = in + (size_t)r * CODE_C;
    float* dst = out + (size_t)r * CODE_C;
    float v[4];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        v[i] = src[t + i * 256];
        ss += v[i] * v[i];
    }
    const float nrm = sqrtf(block_sum256(ss, sh));
    const float sc = CODE_SCALE / (nrm + br_eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[t + i * 256] = v[i] * sc;
}

// CodeBridge gated message for backbone rows 1..15 (row 0 = zeros):
//   pred = (r == 1) ? CODE_SCALE * codebook[tok[0]] : br_feat[r - 1]
//   gm[r][k] = fp16(sigmoid(G_q[k] . br_feat[r] + G_p[k] . pred + b[k]) * (A[k] . pred))
// grid B, block 512 (1 thread per rank index k = 0..CODE_R-1)
struct BridgeMsgArgs
{
    const float* br_feat;
    const int* tok;
    const __nv_bfloat16 *cb, *gq, *gp, *prev, *gb;
    __half* gm;
    u32* xf;
    u32* xb;
};
// Coalesced tiled warp-per-k CodeBridge message: reads gq/gp/prev ONCE across all 15 rows (100% coalesced bf162).
// grid CODE_R / 8 (64), block 256 (8 warps)
__global__ void __launch_bounds__(256) k_bridge_msg(BridgeMsgArgs a)
{
    __shared__ float s_recv[K][64];
    __shared__ float s_pred[K][64];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int k = blockIdx.x * 8 + w;
    if (l == 0) { const __half hz = __float2half_rn(0.f); a.gm[k] = hz; dsp_xfrag_put(a.xf, a.xb, 0, k, CODE_R, hz); }
    const int tok0 = a.tok[0];
    float gq_a[K] = {}, gp_a[K] = {}, pv_a[K] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int idx = t; idx < K * 64; idx += 256)
        {
            const int m = idx >> 6, ci = idx & 63, c = c0 + ci;
            s_recv[m][ci] = a.br_feat[(size_t)(m + 1) * CODE_C + c];
            s_pred[m][ci] = (m == 0)
                ? (CODE_SCALE * __bfloat162float(a.cb[(size_t)tok0 * CODE_C + c]))
                : a.br_feat[(size_t)m * CODE_C + c];
        }
        __syncthreads();
        const float2 w_gq = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.gq + (size_t)k * CODE_C + c0)[l]);
        const float2 w_gp = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.gp + (size_t)k * CODE_C + c0)[l]);
        const float2 w_pv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.prev + (size_t)k * CODE_C + c0)[l]);
        #pragma unroll
        for (int m = 0; m < K; ++m)
        {
            const float2 rv = reinterpret_cast<const float2*>(s_recv[m])[l];
            const float2 pv = reinterpret_cast<const float2*>(s_pred[m])[l];
            gq_a[m] += w_gq.x * rv.x + w_gq.y * rv.y;
            gp_a[m] += w_gp.x * pv.x + w_gp.y * pv.y;
            pv_a[m] += w_pv.x * pv.x + w_pv.y * pv.y;
        }
        __syncthreads();
    }
    const float gb = __bfloat162float(a.gb[k]);
    #pragma unroll
    for (int m = 0; m < K; ++m)
    {
        float gq_s = gq_a[m], gp_s = gp_a[m], pv_s = pv_a[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            gq_s += __shfl_xor_sync(0xffffffffu, gq_s, o);
            gp_s += __shfl_xor_sync(0xffffffffu, gp_s, o);
            pv_s += __shfl_xor_sync(0xffffffffu, pv_s, o);
        }
        if (l == 0)
        {
            const float gate = 1.f / (1.f + __expf(-(gb + gq_s + gp_s)));
            const __half hv = __float2half_rn(gate * pv_s);
            a.gm[(size_t)(m + 1) * CODE_R + k] = hv;
            dsp_xfrag_put(a.xf, a.xb, m + 1, k, CODE_R, hv);
        }
    }
}


// r2v44: BF16 Tensor-Core solo CodeBridge message (Suite 18: 1.20x faster M=16, STACK:0). grid CODE_R/64, block 256 (8 warps)
__global__ void __launch_bounds__(256, 2) k_bridge_msg_tc(BridgeMsgArgs a)
{
    constexpr int WPC = 8, BD = WPC * 32;
    __shared__ __align__(16) __nv_bfloat16 s_recv[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_pred[16][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int k0 = (blockIdx.x * WPC + warp) * 8;
    const int kg = k0 + g;
    const int tok0 = a.tok[0];

    float gq_a[4] = {}, gp_a[4] = {}, pv_a[4] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 32)
    {
        for (int idx = tid; idx < 16 * 16; idx += BD)
        {
            const int r = idx >> 4, c2 = (idx & 15) * 2;
            if (r == 0)
            {
                reinterpret_cast<uint32_t*>(s_recv[0])[c2 >> 1] = 0u;
                reinterpret_cast<uint32_t*>(s_pred[0])[c2 >> 1] = 0u;
            }
            else
            {
                const float2 rv = *reinterpret_cast<const float2*>(a.br_feat + (size_t)r * CODE_C + c0 + c2);
                float2 pv;
                if (r == 1)
                {
                    const float2 cbv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a.cb + (size_t)tok0 * CODE_C + c0 + c2));
                    pv = make_float2(CODE_SCALE * cbv.x, CODE_SCALE * cbv.y);
                }
                else
                {
                    pv = *reinterpret_cast<const float2*>(a.br_feat + (size_t)(r - 1) * CODE_C + c0 + c2);
                }
                const __nv_bfloat162 r2 = __floats2bfloat162_rn(rv.x, rv.y);
                const __nv_bfloat162 p2 = __floats2bfloat162_rn(pv.x, pv.y);
                reinterpret_cast<uint32_t*>(s_recv[r])[c2 >> 1] = *reinterpret_cast<const uint32_t*>(&r2);
                reinterpret_cast<uint32_t*>(s_pred[r])[c2 >> 1] = *reinterpret_cast<const uint32_t*>(&p2);
            }
        }
        __syncthreads();
        const uint32_t* p_gq = reinterpret_cast<const uint32_t*>(a.gq + (size_t)kg * CODE_C + c0);
        const uint32_t* p_gp = reinterpret_cast<const uint32_t*>(a.gp + (size_t)kg * CODE_C + c0);
        const uint32_t* p_pv = reinterpret_cast<const uint32_t*>(a.prev + (size_t)kg * CODE_C + c0);
        const uint32_t* rlo = reinterpret_cast<const uint32_t*>(s_recv[g]);
        const uint32_t* rhi = reinterpret_cast<const uint32_t*>(s_recv[g + 8]);
        const uint32_t* plo = reinterpret_cast<const uint32_t*>(s_pred[g]);
        const uint32_t* phi = reinterpret_cast<const uint32_t*>(s_pred[g + 8]);
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            const int ck = kk * 8;
            const uint32_t bgq0 = p_gq[ck + t], bgq1 = p_gq[ck + t + 4];
            const uint32_t bgp0 = p_gp[ck + t], bgp1 = p_gp[ck + t + 4];
            const uint32_t bpv0 = p_pv[ck + t], bpv1 = p_pv[ck + t + 4];
            const uint32_t ra0 = rlo[ck + t], ra1 = rhi[ck + t], ra2 = rlo[ck + t + 4], ra3 = rhi[ck + t + 4];
            const uint32_t pa0 = plo[ck + t], pa1 = phi[ck + t], pa2 = plo[ck + t + 4], pa3 = phi[ck + t + 4];
            dsp_mma_bf16_16row(gq_a[0], gq_a[1], gq_a[2], gq_a[3], ra0, ra1, ra2, ra3, bgq0, bgq1);
            dsp_mma_bf16_16row(gp_a[0], gp_a[1], gp_a[2], gp_a[3], pa0, pa1, pa2, pa3, bgp0, bgp1);
            dsp_mma_bf16_16row(pv_a[0], pv_a[1], pv_a[2], pv_a[3], pa0, pa1, pa2, pa3, bpv0, bpv1);
        }
        __syncthreads();
    }
    const int c0 = k0 + 2 * t, c1 = c0 + 1;
    const float gb0 = __bfloat162float(a.gb[c0]);
    const float gb1 = __bfloat162float(a.gb[c1]);
    auto ep = [](float gbv, float gqv, float gpv, float pvv) -> __half {
        return __float2half_rn((1.f / (1.f + __expf(-(gbv + gqv + gpv)))) * pvv);
    };
    const __half hz = __float2half_rn(0.f);
    const __half h00 = (g == 0) ? hz : ep(gb0, gq_a[0], gp_a[0], pv_a[0]);
    const __half h01 = (g == 0) ? hz : ep(gb1, gq_a[1], gp_a[1], pv_a[1]);
    const __half h10 = ep(gb0, gq_a[2], gp_a[2], pv_a[2]);
    const __half h11 = ep(gb1, gq_a[3], gp_a[3], pv_a[3]);
    *reinterpret_cast<__half2*>(a.gm + (size_t)g * CODE_R + c0) = __halves2half2(h00, h01);
    *reinterpret_cast<__half2*>(a.gm + (size_t)(g + 8) * CODE_R + c0) = __halves2half2(h10, h11);
    dsp_xfrag_put(a.xf, a.xb, g, c0, CODE_R, h00);
    dsp_xfrag_put(a.xf, a.xb, g, c1, CODE_R, h01);
    dsp_xfrag_put(a.xf, a.xb, g + 8, c0, CODE_R, h10);
    dsp_xfrag_put(a.xf, a.xb, g + 8, c1, CODE_R, h11);
}

// Apply bridge write delta to resid (rows 1..15 only; row 0 untouched) + RMSNorm -> x for next layer / final norm.
// grid (RN_CL, B), block RN_T
struct WriteNormArgs
{
    float* resid;
    const float* rms_buf;
    const float* br_delta;
    const __nv_bfloat16* w;
    __half* out;
    u32* xf;
    u32* xb;
    float eps;
    const uint8_t* is_anchor = nullptr;
};
__global__ void __launch_bounds__(glue::RN_CL * glue::RN_T, 2) k_write_norm(WriteNormArgs a)
{
    const int m = blockIdx.x, col0 = threadIdx.x * 8;
    const bool has_prev = a.is_anchor ? (a.is_anchor[m] == 0) : (m > 0);
    float4* r = reinterpret_cast<float4*>(a.resid + (size_t)m * HID + col0);
    const float4 r0 = r[0], r1 = r[1];
    float x[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    if (has_prev)
    {
        const float rms = a.rms_buf[m];
        const float4 d0 = *reinterpret_cast<const float4*>(a.br_delta + (size_t)m * HID + col0);
        const float4 d1 = *reinterpret_cast<const float4*>(a.br_delta + (size_t)m * HID + col0 + 4);
        x[0] += rms * d0.x; x[1] += rms * d0.y; x[2] += rms * d0.z; x[3] += rms * d0.w;
        x[4] += rms * d1.x; x[5] += rms * d1.y; x[6] += rms * d1.z; x[7] += rms * d1.w;
        r[0] = make_float4(x[0], x[1], x[2], x[3]);
        r[1] = make_float4(x[4], x[5], x[6], x[7]);
    }
    dsp_cta1_rms_store_xf(x, a.w, a.eps, a.out + (size_t)m * HID, m, col0, a.xf, a.xb);
}

// Exact 2-pass 2048-bin histogram top-16 per row (100% bit-exact match with dflk::k_top_local, ~5x faster).
// Falls back to exact 16-pass scan only if the cutoff bin overflows MAX_COLLECT=256 or logit range > 32.
__global__ void __launch_bounds__(1024) k_top_local_hist(dflk::TopArgs a, bool full_lp, const int* d_row = nullptr, const int* meta = nullptr)
{
    constexpr int BINS = 2048;
    constexpr int MAX_C = 256;
    constexpr float RANGE = 32.f;
    __shared__ unsigned hist[BINS];
    __shared__ float s_mx[32];
    __shared__ float s_se[32];
    __shared__ float c_l[MAX_C];
    __shared__ int c_i[MAX_C];
    __shared__ int s_cut, s_total, s_cnt, s_fallback;
    __shared__ int s_taken[TOPK];
    const int slot_d = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int stride = TOPK + (full_lp ? 1 : 0);
    dflk::Cand* dst = reinterpret_cast<dflk::Cand*>(glue::send_slot(a.f, *a.stepp, a.c)) + (size_t)slot_d * stride;
    if (d_row && meta && slot_d >= meta[2])
    {
        if (t < TOPK) dst[t] = dflk::Cand{-INFINITY, 0};
        else if (full_lp && t == TOPK) dst[TOPK] = dflk::Cand{-INFINITY, 0};
        __syncthreads();
        glue::publish(a.f, a.c, g6::coll_seq(*a.stepp, a.c, a.f.ncoll), a.ticket);
        return;
    }
    const int r = d_row ? d_row[slot_d] : (slot_d + 1);
    const float* row = a.logits + (size_t)r * a.ldl;

    // Pass 1: find row max (skip NaN) & zero histogram
    float mx = -INFINITY;
    for (int i = t; i < a.vn; i += 1024)
    {
        const float v = row[i];
        if (!isnan(v) && v > mx) mx = v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        const float om = __shfl_xor_sync(0xffffffffu, mx, o);
        if (om > mx) mx = om;
    }
    if (l == 0) s_mx[w] = mx;
    for (int b = t; b < BINS; b += 1024) hist[b] = 0u;
    __syncthreads();
    if (w == 0)
    {
        float m = s_mx[l];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float om = __shfl_xor_sync(0xffffffffu, m, o);
            if (om > m) m = om;
        }
        if (l == 0) s_mx[0] = m;
    }
    __syncthreads();
    mx = s_mx[0];

    const bool ok_mx = isfinite(mx);
    const float scale = (float)(BINS - 1) / RANGE;
    float se = 0.f;
    if (ok_mx)
    {
        for (int i = t; i < a.vn; i += 1024)
        {
            const float v = row[i];
            if (!isnan(v))
            {
                const float d = mx - v;
                if (full_lp && d < RANGE) se += __expf(-d);
                int bin = d <= 0.f ? 0 : (d >= RANGE ? (BINS - 1) : (int)(d * scale));
                atomicAdd(&hist[bin], 1u);
            }
        }
    }
    if (full_lp)
    {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
        if (l == 0) s_se[w] = se;
    }
    __syncthreads();
    if (full_lp && w == 0)
    {
        float ss = s_se[l];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (l == 0) dst[TOPK] = dflk::Cand{ok_mx ? mx : -INFINITY, __float_as_int(ok_mx ? ss : 0.f)};
    }
    if (t == 0)
    {
        int acc = 0, cut = BINS - 1;
        if (ok_mx)
        {
            for (int b = 0; b < BINS; ++b)
            {
                acc += (int)hist[b];
                if (acc >= TOPK) { cut = b; break; }
            }
        }
        s_cut = cut;
        s_total = acc;
        s_cnt = 0;
        s_fallback = (!ok_mx || cut >= BINS - 1 || acc > MAX_C) ? 1 : 0;
    }
    __syncthreads();

    if (!s_fallback)
    {
        const int cut = s_cut;
        for (int i = t; i < a.vn; i += 1024)
        {
            const float v = row[i];
            if (!isnan(v))
            {
                const float d = mx - v;
                int bin = d <= 0.f ? 0 : (d >= RANGE ? (BINS - 1) : (int)(d * scale));
                if (bin <= cut)
                {
                    const int pos = atomicAdd(&s_cnt, 1);
                    if (pos < MAX_C) { c_l[pos] = v; c_i[pos] = i; }
                }
            }
        }
        __syncthreads();
        const int cnt = min(s_cnt, MAX_C);
        // Warp-level exact selection sort for top-16 (only warp 0 does work over <= 256 items in smem -> < 2 us!)
        if (w == 0)
        {
            for (int k = 0; k < TOPK; ++k)
            {
                float bl = -INFINITY;
                int bi = dfl::TOP_NONE;
                int bpos = -1;
                for (int p = l; p < cnt; p += 32)
                {
                    const float vl = c_l[p];
                    const int vi = c_i[p];
                    if (vi != dfl::TOP_NONE && dflk::cand_before(vl, vi, bl, bi)) { bl = vl; bi = vi; bpos = p; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float ol = __shfl_xor_sync(0xffffffffu, bl, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    const int op = __shfl_xor_sync(0xffffffffu, bpos, o);
                    if (dflk::cand_before(ol, oi, bl, bi)) { bl = ol; bi = oi; bpos = op; }
                }
                if (l == 0)
                {
                    if (bpos >= 0) c_i[bpos] = dfl::TOP_NONE;
                    dst[k] = dflk::Cand{bl, dfl::top_id(a.vlo, bi)};
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
    else
    {
        // Exact 16-pass fallback (identical to dflk::k_top_local)
        __shared__ int s_bi[32];
        for (int k = 0; k < TOPK; ++k)
        {
            float bl = -INFINITY;
            int bi = dfl::TOP_NONE;
            for (int i = t; i < a.vn; i += 1024)
            {
                bool taken = false;
                for (int q = 0; q < k; ++q) taken |= s_taken[q] == i;
                if (!taken && dflk::cand_before(row[i], i, bl, bi)) { bl = row[i]; bi = i; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                const float ol = __shfl_xor_sync(0xffffffffu, bl, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (dflk::cand_before(ol, oi, bl, bi)) { bl = ol; bi = oi; }
            }
            if (l == 0) { s_mx[w] = bl; s_bi[w] = bi; }
            __syncthreads();
            if (t == 0)
            {
                for (int i = 1; i < 32; ++i)
                    if (dflk::cand_before(s_mx[i], s_bi[i], bl, bi)) { bl = s_mx[i]; bi = s_bi[i]; }
                s_taken[k] = bi;
                dst[k] = dflk::Cand{bl, dfl::top_id(a.vlo, bi)};
            }
            __syncthreads();
        }
    }
    glue::publish(a.f, a.c, g6::coll_seq(*a.stepp, a.c, a.f.ncoll), a.ticket);
}


// ---------------------------------------------------------------- DSPINE_HEAD2: single-pass split-K=3 2-bit screen + MXFP8 rescore
// grid (h2_grid, 3), block 256, dynamic smem = K * (2048/8) * 16 = 61,440 B (60 KB <= 99 KB).
// Reads the 74.5 MB 2-bit screen records ONCE across 3 K-splits (1.8x less DRAM traffic than INT4 head_i4).
__global__ void __launch_bounds__(256) k_dsp_screen15_split3(
    const uint4* __restrict__ codes, const __half2* __restrict__ scales,
    const __half* __restrict__ x, int ldx, float* __restrict__ part, int vn)
{
    constexpr int M = dsp::K;
    constexpr int U_SP = head2::K / 3 / 8; // 256 uint4s = 2048 halfs per split
    extern __shared__ uint4 xs4[];
    const int j = blockIdx.y;
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    for (int i = t; i < M * U_SP; i += 256)
    {
        const int m = i / U_SP, u = i % U_SP;
        xs4[m * U_SP + head2::swz(u)] = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + (size_t)j * (head2::K / 3) + 8 * u);
    }
    __syncthreads();
    const __half2 off = __float2half2_rn(1027.f);
    const int c = 32 * j + l;
    for (int v = blockIdx.x * 8 + w; v < vn; v += gridDim.x * 8)
    {
        const uint4 cw = __ldcs(codes + (size_t)v * head2::NCH + c);
        const __half2 sc = __ldcs(scales + (size_t)v * head2::NCH + c);
        const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.f;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg)
        {
            __half2 p[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) p[m] = __float2half2_rn(0.f);
            #pragma unroll
            for (int q = 2 * gg; q < 2 * gg + 2; ++q)
            {
                #pragma unroll
                for (int h8 = 0; h8 < 2; ++h8)
                {
                    const int u = 8 * l + 2 * q + h8;
                    __half2 wv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int sh = 2 * (4 * h8 + i);
                        const uint32_t b = ((sh ? wd[q] >> (sh - 1) : wd[q] << 1) & 0x00060006u) | 0x64006400u;
                        wv[i] = __hsub2(*reinterpret_cast<const __half2*>(&b), off);
                    }
                    #pragma unroll
                    for (int m = 0; m < M; ++m)
                    {
                        const uint4 xv = xs4[m * U_SP + head2::swz(u)];
                        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) p[m] = __hfma2(wv[i], *reinterpret_cast<const __half2*>(&xw[i]), p[m]);
                    }
                }
            }
            const float s = 0.5f * (gg ? __high2float(sc) : __low2float(sc));
            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                const float2 f = __half22float2(p[m]);
                acc[m] = fmaf(s, f.x + f.y, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
            if (l == 0) part[((size_t)j * M + m) * vn + v] = acc[m];
        }
    }
}

// Fused split-3 sum + 2048-bin histogram top-SL (SL=64) screen selector. grid K (15), block 1024.
__global__ void __launch_bounds__(1024) k_dsp_screen_top_split3(
    const float* __restrict__ part, float* __restrict__ y, int vn, int* __restrict__ cand, float2* __restrict__ h2_lse = nullptr)
{
    constexpr int BINS = head2::BINS;
    constexpr int SL = head2::SL;
    constexpr float RANGE = head2::RANGE;
    __shared__ unsigned hist[BINS];
    __shared__ float s_mx[32];
    __shared__ int s_cut, s_lt;
    __shared__ int s_n[2][1024];
    const int m = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    const float* p0 = part + (size_t)m * vn;
    const float* p1 = part + ((size_t)dsp::K + m) * vn;
    const float* p2 = part + ((size_t)(2 * dsp::K) + m) * vn;
    float* row = y + (size_t)m * vn;
    const int per = (vn + 1023) / 1024, i0 = min(t * per, vn), i1 = min(i0 + per, vn);
    float mx = -INFINITY;
    for (int i = i0; i < i1; ++i)
    {
        const float v = (p0[i] + p1[i]) + p2[i];
        row[i] = v;
        if (!isnan(v) && v > mx) mx = v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (l == 0) s_mx[w] = mx;
    for (int i = t; i < BINS; i += 1024) hist[i] = 0u;
    __syncthreads();
    mx = s_mx[0];
    for (int i = 1; i < 32; ++i) mx = fmaxf(mx, s_mx[i]);
    auto bin = [&](float v) { const float b = (mx - v) * (BINS / RANGE); return (isnan(v) || b >= (float)(BINS - 1)) ? (BINS - 1) : (b <= 0.f ? 0 : (int)b); };
    for (int i = i0; i < i1; ++i) atomicAdd(&hist[bin(row[i])], 1u);
    __syncthreads();
    if (w == 0)
    {
        constexpr int PER = BINS / 32;
        unsigned c = 0;
        for (int i = 0; i < PER; ++i) c += hist[l * PER + i];
        unsigned inc = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned z = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += z; }
        const unsigned over = __ballot_sync(0xffffffffu, inc >= (unsigned)SL);
        const int L = over ? __ffs(over) - 1 : 31;
        if (l == L)
        {
            unsigned cum = inc - c;
            int cut = L * PER + PER - 1;
            for (int i = 0; i < PER; ++i)
            {
                if (cum + hist[L * PER + i] >= (unsigned)SL) { cut = L * PER + i; break; }
                cum += hist[L * PER + i];
            }
            s_cut = cut;
            s_lt = (int)cum;
        }
    }
    __syncthreads();
    const int cut = s_cut, lt = s_lt;
    int nlt = 0, neq = 0;
    for (int i = i0; i < i1; ++i) { const int b = bin(row[i]); nlt += b < cut; neq += b == cut; }
    s_n[0][t] = nlt; s_n[1][t] = neq;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1)
    {
        const int a = t >= o ? s_n[0][t - o] : 0, b = t >= o ? s_n[1][t - o] : 0;
        __syncthreads();
        s_n[0][t] += a; s_n[1][t] += b;
        __syncthreads();
    }
    int plt = s_n[0][t] - nlt, peq = lt + s_n[1][t] - neq;
    int* out = cand + (size_t)m * SL;
    float se_tail = 0.f;
    const bool ok_mx = isfinite(mx);
    for (int i = i0; i < i1; ++i)
    {
        const float v = row[i];
        const int b = bin(v);
        if (b < cut) out[plt++] = i;
        else if (b == cut && peq < SL) out[peq++] = i;
        else if (h2_lse && ok_mx && !isnan(v))
        {
            const float d = mx - v;
            if (d < RANGE) se_tail += __expf(-d);
        }
    }
    if (h2_lse)
    {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) se_tail += __shfl_xor_sync(0xffffffffu, se_tail, o);
        if (l == 0) s_mx[w] = se_tail;
        __syncthreads();
        if (w == 0)
        {
            float ss = s_mx[l];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (l == 0) h2_lse[m] = make_float2(ok_mx ? mx : -INFINITY, ok_mx ? ss : 0.f);
        }
    }
}

// Pick exact top-16 from 64 MXFP8-rescored candidates (+ exact MXFP8 top-64 + 2-bit tail full_lp lse_tail) and publish to peers. grid K (15), block 64.
__global__ void __launch_bounds__(64) k_dsp_head2_pub(dflk::TopArgs a, const int* __restrict__ cand, const float* __restrict__ cl,
                                                      bool full_lp = false, const float2* __restrict__ h2_lse = nullptr)
{
    constexpr int SL = head2::SL;
    __shared__ float s_l[SL];
    __shared__ int s_i[SL];
    __shared__ float s_w[2];
    const int m = blockIdx.x, t = threadIdx.x;
    const float my_l = cl[(size_t)m * SL + t];
    const int my_i = cand[(size_t)m * SL + t];
    s_l[t] = my_l;
    s_i[t] = my_i;
    const int stride = TOPK + (full_lp ? 1 : 0);
    dflk::Cand* dst = reinterpret_cast<dflk::Cand*>(glue::send_slot(a.f, *a.stepp, a.c)) + (size_t)m * stride;
    if (full_lp)
    {
        const int w = t >> 5, l = t & 31;
        const bool ok_v = (my_i != dfl::TOP_NONE) && !isnan(my_l);
        float wmx = ok_v ? my_l : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, o));
        if (l == 0) s_w[w] = wmx;
        __syncthreads();
        const float2 tl = h2_lse ? h2_lse[m] : make_float2(-INFINITY, 0.f);
        const float mx_all = fmaxf(fmaxf(s_w[0], s_w[1]), tl.x);
        float wse = (ok_v && isfinite(mx_all) && (mx_all - my_l) < 32.f) ? __expf(my_l - mx_all) : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wse += __shfl_xor_sync(0xffffffffu, wse, o);
        if (l == 0) s_w[w] = wse;
        __syncthreads();
        if (t == 0)
        {
            const bool ok_all = isfinite(mx_all);
            const float tail_e = (ok_all && isfinite(tl.x) && tl.y > 0.f && (mx_all - tl.x) < 32.f) ? (tl.y * __expf(tl.x - mx_all)) : 0.f;
            const float ss_all = ok_all ? (s_w[0] + s_w[1] + tail_e) : 0.f;
            dst[TOPK] = dflk::Cand{ok_all ? mx_all : -INFINITY, __float_as_int(ss_all)};
        }
    }
    __syncthreads();
    if (t < 32)
    {
        for (int k = 0; k < TOPK; ++k)
        {
            float bl = -INFINITY;
            int bi = dfl::TOP_NONE;
            int bpos = -1;
            for (int p = t; p < SL; p += 32)
            {
                const float vl = s_l[p];
                const int vi = s_i[p];
                if (vi != dfl::TOP_NONE && dflk::cand_before(vl, vi, bl, bi)) { bl = vl; bi = vi; bpos = p; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                const float ol = __shfl_xor_sync(0xffffffffu, bl, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int op = __shfl_xor_sync(0xffffffffu, bpos, o);
                if (dflk::cand_before(ol, oi, bl, bi)) { bl = ol; bi = oi; bpos = op; }
            }
            if (t == 0)
            {
                if (bpos >= 0) s_i[bpos] = dfl::TOP_NONE;
                dst[k] = dflk::Cand{bl, dfl::top_id(a.vlo, bi)};
            }
            __syncwarp();
        }
    }
    __syncthreads();
    glue::publish(a.f, a.c, g6::coll_seq(*a.stepp, a.c, a.f.ncoll), a.ticket);
}

// ---------------------------------------------------------------- exact parallel last-write refinement
// Precompute G = W_last^T @ W_last [CODE_R][CODE_R] once at dsp_build. grid (CODE_R/16, CODE_R/16), block (16, 16)
__global__ void __launch_bounds__(256) k_precompute_gram(const __nv_bfloat16* wlast, float* G, __nv_bfloat16* G_bf)
{
    __shared__ float sA[32][16];
    __shared__ float sB[32][16];
    const int r = blockIdx.y * 16 + threadIdx.y;
    const int c = blockIdx.x * 16 + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    float acc = 0.f;
    for (int h0 = 0; h0 < HID; h0 += 32)
    {
        // Load 32 rows x 16 cols of W_last into sA and sB (coalesced along cols!)
        sA[ty][tx]      = __bfloat162float(wlast[(size_t)(h0 + ty)      * CODE_R + (blockIdx.y * 16 + tx)]);
        sA[ty + 16][tx] = __bfloat162float(wlast[(size_t)(h0 + ty + 16) * CODE_R + (blockIdx.y * 16 + tx)]);
        sB[ty][tx]      = __bfloat162float(wlast[(size_t)(h0 + ty)      * CODE_R + (blockIdx.x * 16 + tx)]);
        sB[ty + 16][tx] = __bfloat162float(wlast[(size_t)(h0 + ty + 16) * CODE_R + (blockIdx.x * 16 + tx)]);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc += sA[k][ty] * sB[k][tx];
        __syncthreads();
    }
    G[(size_t)r * CODE_R + c] = acc;
    G_bf[(size_t)r * CODE_R + c] = __float2bfloat16(acc);
}

// Merge nr ranks' top-16 candidates per draft row s = 0..14 (collective c = 2L + 1). grid K, block 32
struct TopMergeArgs { g6::FabricDev f; const u64* stepp; int c; int* cand_id; float* cand_l; float* lse_tail; size_t wait_bytes = 0; unsigned wait_code = 0; };
__global__ void __launch_bounds__(32) k_top_merge(TopMergeArgs a)
{
    const u64 step = *a.stepp;
    if (a.wait_code)
        glue::wait_peers(a.f, step, a.c, g6::coll_seq(step, a.c, a.f.ncoll), a.wait_bytes, a.wait_code, blockIdx.x == 0);
    if (threadIdx.x != 0) return;
    const int s = blockIdx.x;
    const int stride = TOPK + (a.lse_tail ? 1 : 0);
    float bl[TOPK];
    int bi[TOPK];
    int n = 0;
    float p_mx[8], p_se[8];
    float g_mx = -INFINITY;
    for (int p = 0; p < a.f.nr; ++p)
    {
        const dflk::Cand* src = reinterpret_cast<const dflk::Cand*>(glue::peer_slot(a.f, step, a.c, p)) + (size_t)s * stride;
        for (int k = 0; k < TOPK; ++k)
        {
            const dflk::Cand x{__ldcv(&src[k].logit), __ldcv(&src[k].id)};
            if (n == TOPK && !dflk::cand_before(x.logit, x.id, bl[TOPK - 1], bi[TOPK - 1])) break;
            int at = n < TOPK ? n++ : TOPK - 1;
            while (at > 0 && dflk::cand_before(x.logit, x.id, bl[at - 1], bi[at - 1])) { bl[at] = bl[at - 1]; bi[at] = bi[at - 1]; --at; }
            bl[at] = x.logit; bi[at] = x.id;
        }
        if (a.lse_tail)
        {
            const float mp = __ldcv(&src[TOPK].logit);
            const float sp = __int_as_float(__ldcv(&src[TOPK].id));
            p_mx[p] = mp; p_se[p] = sp;
            if (mp > g_mx) g_mx = mp;
        }
    }
    bool bad = false;
    for (int k = 0; k < TOPK; ++k)
    {
        a.cand_l[(size_t)s * TOPK + k] = bl[k];
        a.cand_id[(size_t)s * TOPK + k] = dfl::walk_id(bi[k], glue::VOCAB, bad);
    }
    if (a.lse_tail)
    {
        if (isfinite(g_mx))
        {
            float z_all = 0.f, z_top = 0.f;
            for (int p = 0; p < a.f.nr; ++p)
                if (isfinite(p_mx[p]) && p_se[p] > 0.f) z_all += p_se[p] * expf(p_mx[p] - g_mx);
            for (int k = 0; k < TOPK; ++k)
                if (isfinite(bl[k])) z_top += expf(bl[k] - g_mx);
            const float z_tail = z_all - z_top;
            a.lse_tail[s] = (z_tail > 1e-12f) ? (g_mx + logf(z_tail)) : -INFINITY;
        }
        else a.lse_tail[s] = -INFINITY;
    }
    if (bad) atomicCAS(a.f.error, 0u, dfl::ERR_TOPK | ((unsigned)(s + 1) << 8));
}

// Coalesced tiled wt_pre[s][r] = sum_h W_last[h][r] * pre_inj[s+1][h]: reads W_last ONCE (100% coalesced along r).
// Part 1: grid (CODE_R / 128, 16), block 128 -> wt_part[16][K][CODE_R]
__global__ void __launch_bounds__(128) k_ref_wt_pre_part(const __nv_bfloat16* wlast, const float* pre_inj, float* wt_part)
{
    __shared__ float s_pre[K][64];
    const int t = threadIdx.x, r = blockIdx.x * 128 + t, sp = blockIdx.y;
    const int h0 = sp * (HID / 16), h1 = h0 + (HID / 16);
    float acc[K] = {};
    for (int hb = h0; hb < h1; hb += 64)
    {
        for (int idx = t; idx < K * 64; idx += 128)
        {
            const int m = idx >> 6, dh = idx & 63;
            s_pre[m][dh] = pre_inj[(size_t)(m + 1) * HID + hb + dh];
        }
        __syncthreads();
        #pragma unroll 4
        for (int dh = 0; dh < 64; ++dh)
        {
            const float wv = __bfloat162float(wlast[(size_t)(hb + dh) * CODE_R + r]);
            #pragma unroll
            for (int m = 0; m < K; ++m) acc[m] += wv * s_pre[m][dh];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < K; ++m)
        wt_part[((size_t)sp * K + m) * CODE_R + r] = acc[m];
}
// Part 2: reduce 16 splits -> wt_pre[K][CODE_R]. grid (CODE_R / 128, K), block 128
__global__ void __launch_bounds__(128) k_ref_wt_pre_red(const float* wt_part, float* wt_pre)
{
    const int r = blockIdx.x * 128 + threadIdx.x, m = blockIdx.y;
    float s = 0.f;
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) s += wt_part[((size_t)sp * K + m) * CODE_R + r];
    wt_pre[(size_t)m * CODE_R + r] = s;
}

// Coalesced tiled gq_recv[s][r] = G_q[r] . recv_last[s+1] + b[r]. grid CODE_R / 8 (64), block 256
__global__ void __launch_bounds__(256) k_ref_gq_recv(const __nv_bfloat16* gq, const __nv_bfloat16* gb, const float* recv_last, float* gq_recv)
{
    __shared__ float s_recv[K][64];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int r = blockIdx.x * 8 + w;
    float acc[K] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int idx = t; idx < K * 64; idx += 256)
        {
            const int m = idx >> 6, ci = idx & 63;
            s_recv[m][ci] = recv_last[(size_t)(m + 1) * CODE_C + c0 + ci];
        }
        __syncthreads();
        const float2 w_gq = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gq + (size_t)r * CODE_C + c0)[l]);
        #pragma unroll
        for (int m = 0; m < K; ++m)
        {
            const float2 rv = reinterpret_cast<const float2*>(s_recv[m])[l];
            acc[m] += w_gq.x * rv.x + w_gq.y * rv.y;
        }
        __syncthreads();
    }
    const float b = __bfloat162float(gb[r]);
    #pragma unroll
    for (int m = 0; m < K; ++m)
    {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (l == 0) gq_recv[(size_t)m * CODE_R + r] = b + v;
    }
}

// Coalesced L2-cached tiled bridge messages ref_m[N_PREDS][CODE_R]: 16 preds/CTA x 8 r-warps/CTA.
// grid (CODE_R / 8, (N_PREDS + 15) / 16) = (64, 15), block 256
struct RefMsgArgs
{
    const int* tok;
    const int* cand_id;
    const __nv_bfloat16 *cb, *gp, *prev;
    const float* gq_recv;
    float* ref_m;
};
// WMMA BF16 Tensor-Core bridge messages ref_m[N_PREDS][CODE_R]: grid (CODE_R / 64, (N_PREDS + 15) / 16) = (8, 15), block 128
__global__ void __launch_bounds__(128) k_ref_msgs(RefMsgArgs a)
{
    using namespace nvcuda;
    __shared__ int s_u[16];
    __shared__ int s_s[16];
    __shared__ __nv_bfloat16 s_cb[16][64];
    __shared__ float s_gp[4][256];
    __shared__ float s_pv[4][256];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int n0 = blockIdx.x * 64 + w * 16;
    const int idx0 = blockIdx.y * 16;
    const int m_cnt = min(16, N_PREDS - idx0);
    if (t < 16)
    {
        const int idx = idx0 + t;
        if (t < m_cnt)
        {
            const int s = (idx == 0) ? 0 : 1 + (idx - 1) / TOPK;
            const int p = (idx == 0) ? 0 : (idx - 1) % TOPK;
            s_s[t] = s;
            s_u[t] = (idx == 0) ? a.tok[0] : a.cand_id[(size_t)(s - 1) * TOPK + p];
        }
        else { s_s[t] = 0; s_u[t] = 0; }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_gp, b_pv;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_gp, c_pv;
    wmma::fill_fragment(c_gp, 0.f);
    wmma::fill_fragment(c_pv, 0.f);
    const __nv_bfloat16 z = __float2bfloat16(0.f);
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int ii = t; ii < 16 * 64; ii += 128)
        {
            const int m = ii >> 6, ci = ii & 63;
            s_cb[m][ci] = (m < m_cnt) ? a.cb[(size_t)s_u[m] * CODE_C + c0 + ci] : z;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 64; k += 16)
        {
            wmma::load_matrix_sync(a_frag, &s_cb[0][k], 64);
            wmma::load_matrix_sync(b_gp, a.gp + (size_t)n0 * CODE_C + c0 + k, CODE_C);
            wmma::mma_sync(c_gp, a_frag, b_gp, c_gp);
            wmma::load_matrix_sync(b_pv, a.prev + (size_t)n0 * CODE_C + c0 + k, CODE_C);
            wmma::mma_sync(c_pv, a_frag, b_pv, c_pv);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_gp[w], c_gp, 16, wmma::mem_row_major);
    wmma::store_matrix_sync(s_pv[w], c_pv, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt)
        {
            const int r = n0 + c;
            const float gp_s = CODE_SCALE * s_gp[w][ii];
            const float pv_s = CODE_SCALE * s_pv[w][ii];
            const float gate = 1.f / (1.f + __expf(-(a.gq_recv[(size_t)s_s[m] * CODE_R + r] + gp_s)));
            a.ref_m[(size_t)(idx0 + m) * CODE_R + r] = gate * pv_s;
        }
    }
}

// Exact inv_rms for all 225 (s, pred) pairs via coalesced L2-cached G @ ref_m + 1-block reduce.
// Part 1: exact FP32 coalesced L2-cached G @ ref_m: grid (CODE_R / 8, (N_PREDS + 15) / 16) = (64, 15), block 256
// WMMA TF32 Tensor-Core G @ ref_m (g_wlast is symmetric): grid (CODE_R / 64, (N_PREDS + 15) / 16) = (8, 15), block 128
__global__ void __launch_bounds__(128) k_ref_gm(const float* ref_m, const float* g_wlast, float* ref_gm)
{
    using namespace nvcuda;
    __shared__ float s_a[16][32];
    __shared__ float s_b[32][64];
    __shared__ float s_c[4][256];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int n0 = blockIdx.x * 64;
    const int idx0 = blockIdx.y * 16;
    const int m_cnt = min(16, N_PREDS - idx0);
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf;
    wmma::fill_fragment(cf, 0.f);
    for (int j0 = 0; j0 < CODE_R; j0 += 32)
    {
        for (int ii = t; ii < 16 * 32; ii += 128)
        {
            const int m = ii >> 5, ji = ii & 31;
            s_a[m][ji] = (m < m_cnt) ? ref_m[(size_t)(idx0 + m) * CODE_R + j0 + ji] : 0.f;
        }
        for (int ii = t; ii < 32 * 64; ii += 128)
        {
            const int ji = ii >> 6, ci = ii & 63;
            s_b[ji][ci] = g_wlast[(size_t)(j0 + ji) * CODE_R + n0 + ci];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k += 8)
        {
            wmma::load_matrix_sync(af, &s_a[0][k], 32);
            wmma::load_matrix_sync(bf, &s_b[k][w * 16], 64);
            wmma::mma_sync(cf, af, bf, cf);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_c[w], cf, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt) ref_gm[(size_t)(idx0 + m) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
    }
}
// Part 2: grid N_PREDS, block 512
struct RefInvRmsArgs
{
    const float* ref_m;
    const float* ref_gm;
    const float* wt_pre;
    const float* rms_buf;
    const float* norm2_pre;
    float eps;
    float* inv_rms;
};
__global__ void __launch_bounds__(512) k_ref_inv_rms(RefInvRmsArgs a)
{
    __shared__ float sh1[16];
    __shared__ float sh2[16];
    const int idx = blockIdx.x, r = threadIdx.x;
    const int s = (idx == 0) ? 0 : 1 + (idx - 1) / TOPK;
    const float mr = a.ref_m[(size_t)idx * CODE_R + r];
    const float m_G_m = block_sum512(mr * a.ref_gm[(size_t)idx * CODE_R + r], sh1);
    const float wt_m  = block_sum512(a.wt_pre[(size_t)s * CODE_R + r] * mr, sh2);
    if (r == 0)
    {
        const float rms_p = a.rms_buf[s + 1];
        const float ss = a.norm2_pre[s + 1] + 2.f * rms_p * wt_m + rms_p * rms_p * m_G_m;
        a.inv_rms[idx] = rsqrtf(fmaxf(ss, 0.f) * (1.f / HID) + a.eps);
    }
}

// Inline single-row dequantization from packed gv lm_head (MXFP8 528B groups or BF16W 512B groups or FP8R 512B groups),
// multiplied by final norm weight -> v_k[HID] in shared memory. Matches densev.cuh & dflash2.rs lane_order bit-for-bit.
__device__ __forceinline__ void dequant_lm_head_row(const uint8_t* rec_base, const float* rscale, int codec,
                                                    int local_row, const __nv_bfloat16* norm_w, float* v_k)
{
    const int t = threadIdx.x; // 0..255
    const int ti = local_row >> 4, r_in = local_row & 15;
    const int row_hi = r_in >= 8 ? 1 : 0;
    const int r8 = r_in & 7;
    if (codec == bind::MXFP8)
    {
        constexpr int NG = HID / 32; // 192
        // 192 groups x 2 halves x 4 c-values = 1536 quads (each quad = 4 cols)
        const uint8_t* tbase = rec_base + (size_t)ti * NG * 528;
        for (int q = t; q < NG * 8; q += 256)
        {
            const int gi = q >> 3, half = (q >> 2) & 1, c = q & 3;
            const uint8_t* grp = tbase + (size_t)gi * 528;
            const float sc = Mxfp8::e8m0(grp[512 + 2 * r8 + row_hi]);
            const int lane = r8 * 4 + c;
            const uint8_t* lp = grp + 256 * half + 8 * lane;
            const u32 p0 = (u32)lp[row_hi ? 2 : 0] | ((u32)lp[row_hi ? 3 : 1] << 8);
            const u32 p1 = (u32)lp[row_hi ? 6 : 4] | ((u32)lp[row_hi ? 7 : 5] << 8);
            const float2 f0 = __half22float2(as_h2(e4m3x2(p0)));
            const float2 f1 = __half22float2(as_h2(e4m3x2(p1)));
            const int h0 = gi * 32 + half * 16 + 2 * c;
            v_k[h0]     = f0.x * sc * __bfloat162float(norm_w[h0]);
            v_k[h0 + 1] = f0.y * sc * __bfloat162float(norm_w[h0 + 1]);
            v_k[h0 + 8] = f1.x * sc * __bfloat162float(norm_w[h0 + 8]);
            v_k[h0 + 9] = f1.y * sc * __bfloat162float(norm_w[h0 + 9]);
        }
    }
    else if (codec == bind::FP8R)
    {
        constexpr int NG = HID / 32;
        const float sc = rscale[local_row];
        const uint8_t* tbase = rec_base + (size_t)ti * NG * 512;
        for (int q = t; q < NG * 8; q += 256)
        {
            const int gi = q >> 3, half = (q >> 2) & 1, c = q & 3;
            const uint8_t* grp = tbase + (size_t)gi * 512;
            const int lane = r8 * 4 + c;
            const uint8_t* lp = grp + 256 * half + 8 * lane;
            const u32 p0 = (u32)lp[row_hi ? 2 : 0] | ((u32)lp[row_hi ? 3 : 1] << 8);
            const u32 p1 = (u32)lp[row_hi ? 6 : 4] | ((u32)lp[row_hi ? 7 : 5] << 8);
            const float2 f0 = __half22float2(as_h2(e4m3x2(p0)));
            const float2 f1 = __half22float2(as_h2(e4m3x2(p1)));
            const int h0 = gi * 32 + half * 16 + 2 * c;
            v_k[h0]     = f0.x * sc * __bfloat162float(norm_w[h0]);
            v_k[h0 + 1] = f0.y * sc * __bfloat162float(norm_w[h0 + 1]);
            v_k[h0 + 8] = f1.x * sc * __bfloat162float(norm_w[h0 + 8]);
            v_k[h0 + 9] = f1.y * sc * __bfloat162float(norm_w[h0 + 9]);
        }
    }
    else // bind::BF16W (512B per 16-col step)
    {
        constexpr int NS = HID / 16; // 384
        const uint8_t* tbase = rec_base + (size_t)ti * NS * 512;
        for (int q = t; q < NS * 4; q += 256)
        {
            const int si = q >> 2, c = q & 3;
            const int lane = r8 * 4 + c;
            const __nv_bfloat16* lp = reinterpret_cast<const __nv_bfloat16*>(tbase + (size_t)si * 512) + 8 * lane;
            const int h0 = si * 16 + 2 * c;
            v_k[h0]     = __bfloat162float(lp[row_hi ? 2 : 0]) * __bfloat162float(norm_w[h0]);
            v_k[h0 + 1] = __bfloat162float(lp[row_hi ? 3 : 1]) * __bfloat162float(norm_w[h0 + 1]);
            v_k[h0 + 8] = __bfloat162float(lp[row_hi ? 6 : 4]) * __bfloat162float(norm_w[h0 + 8]);
            v_k[h0 + 9] = __bfloat162float(lp[row_hi ? 7 : 5]) * __bfloat162float(norm_w[h0 + 9]);
        }
    }
}

// Batched 4-kernel exact refinement candidate scoring: reads W_last ONCE into L2 instead of 60x!
struct RefScoreArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    unsigned* ticket;
    const int* cand_id;
    const uint8_t* lm_head_p;
    const float* lm_head_rscale;
    int lm_head_codec;
    int vlo, vn;
    const __nv_bfloat16* norm_w;
    const __nv_bfloat16* wlast;
    const float* pre_inj;
    const float* rms_buf;
    const float* ref_m;
    const float* ref_inv_rms;
    int* own_sk;
    int* n_own;
    float* base_dot;
    float* v_own;
    float* u_part;
};
// Stage 1: zero non-owned send slots & deterministically compact owned (s,k) pairs. grid 1, block 256
__global__ void __launch_bounds__(256) k_ref_compact_own(RefScoreArgs a)
{
    __shared__ int s_own[K * TOPK];
    const u64 step = *a.stepp;
    const int t = threadIdx.x;
    float* dst = reinterpret_cast<float*>(glue::send_slot(a.f, step, a.c));
    if (t < K * TOPK)
    {
        const int s = t / TOPK, k = t % TOPK;
        const int cid = a.cand_id[t];
        const bool own = (cid >= a.vlo && cid < a.vlo + a.vn);
        s_own[t] = own ? 1 : 0;
        if (!own)
        {
            const int n_p = (s == 0) ? 1 : TOPK;
            const int idx0 = (s == 0) ? 0 : 1 + (s - 1) * TOPK;
            for (int p = 0; p < n_p; ++p) dst[(size_t)(idx0 + p) * TOPK + k] = 0.f;
        }
    }
    __syncthreads();
    if (t == 0)
    {
        int cnt = 0;
        for (int i = 0; i < K * TOPK; ++i)
            if (s_own[i]) a.own_sk[cnt++] = i;
        *a.n_own = cnt;
    }
    __threadfence_system();
}
// Stage 2: dequantize owned lm_head rows -> v_own[idx][HID] and compute base_dot[idx]. grid K*TOPK, block 256
__global__ void __launch_bounds__(256) k_ref_dequant_own(RefScoreArgs a)
{
    __shared__ float s_v[HID];
    __shared__ float sh[8];
    const int idx = blockIdx.x, t = threadIdx.x;
    if (idx >= *a.n_own) return;
    const int sk = a.own_sk[idx], s = sk / TOPK, cid = a.cand_id[sk];
    dequant_lm_head_row(a.lm_head_p, a.lm_head_rscale, a.lm_head_codec, cid - a.vlo, a.norm_w, s_v);
    __syncthreads();
    const float* pi = a.pre_inj + (size_t)(s + 1) * HID;
    float* vo = a.v_own + (size_t)idx * HID;
    float bacc = 0.f;
    for (int h = t; h < HID; h += 256)
    {
        const float vh = s_v[h];
        vo[h] = vh;
        bacc += pi[h] * vh;
    }
    const float bd = block_sum256(bacc, sh);
    if (t == 0) a.base_dot[idx] = bd;
}
// Stage 3: batched coalesced FP32 GEMM u_part[4][n_own][CODE_R] = v_own @ W_last (exact FP32 parity).
// grid (CODE_R / 128, (K * TOPK + 15) / 16, 4) = (4, 15, 4), block 128
// WMMA TF32 Tensor-Core u_part[4][n_own][CODE_R] = v_own @ W_last with M_TILE=32 (2x W_last reuse):
// grid (CODE_R / 64, (K*TOPK + 31) / 32, 4) = (8, 8, 4), block 128
__global__ void __launch_bounds__(128) k_ref_u_gemm(RefScoreArgs a)
{
    using namespace nvcuda;
    const int n_own = *a.n_own;
    const int m0 = blockIdx.y * 32;
    if (m0 >= n_own) return;
    const int m_cnt = min(32, n_own - m0);
    const bool has1 = (m_cnt > 16);
    const int t = threadIdx.x, w = t >> 5, l = t & 31, sp = blockIdx.z;
    const int n0 = blockIdx.x * 64;
    const int h0 = sp * (HID / 4), h1 = h0 + (HID / 4);
    __shared__ float s_v[32][32];
    __shared__ float s_w[32][64];
    __shared__ float s_c[4][256];
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af0, af1;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf0, cf1;
    wmma::fill_fragment(cf0, 0.f);
    wmma::fill_fragment(cf1, 0.f);
    for (int hb = h0; hb < h1; hb += 32)
    {
        #pragma unroll
        for (int ii = t; ii < 256; ii += 128)
        {
            const int m = ii >> 3, dh4 = (ii & 7) << 2;
            const float4 v4 = (m < m_cnt)
                ? *reinterpret_cast<const float4*>(a.v_own + (size_t)(m0 + m) * HID + hb + dh4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&s_v[m][dh4]) = v4;
        }
        #pragma unroll
        for (int ii = t; ii < 256; ii += 128)
        {
            const int dh = ii >> 3, ci8 = (ii & 7) << 3;
            const uint4 raw = *reinterpret_cast<const uint4*>(a.wlast + (size_t)(hb + dh) * CODE_R + n0 + ci8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            *reinterpret_cast<float4*>(&s_w[dh][ci8])     = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(&s_w[dh][ci8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k += 8)
        {
            wmma::load_matrix_sync(bf, &s_w[k][w * 16], 64);
            wmma::load_matrix_sync(af0, &s_v[0][k], 32);
            wmma::mma_sync(cf0, af0, bf, cf0);
            if (has1)
            {
                wmma::load_matrix_sync(af1, &s_v[16][k], 32);
                wmma::mma_sync(cf1, af1, bf, cf1);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_c[w], cf0, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt) a.u_part[((size_t)sp * (K * TOPK) + (m0 + m)) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
    }
    if (has1)
    {
        __syncwarp();
        wmma::store_matrix_sync(s_c[w], cf1, 16, wmma::mem_row_major);
        __syncwarp();
        for (int ii = l; ii < 256; ii += 32)
        {
            const int m = (ii >> 4) + 16, c = ii & 15;
            if (m < m_cnt) a.u_part[((size_t)sp * (K * TOPK) + (m0 + m)) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
        }
    }
}
// Stage 4: reduce 4 H-splits of u_k, score all predecessors, write send_slot & publish. grid K*TOPK, block 256
__global__ void __launch_bounds__(256) k_ref_score_pub(RefScoreArgs a)
{
    __shared__ float sh[8];
    const u64 step = *a.stepp;
    const int idx = blockIdx.x, t = threadIdx.x;
    if (idx < *a.n_own)
    {
        const int sk = a.own_sk[idx], s = sk / TOPK, k = sk % TOPK;
        const int n_p = (s == 0) ? 1 : TOPK;
        const int idx0 = (s == 0) ? 0 : 1 + (s - 1) * TOPK;
        float u0 = 0.f, u1 = 0.f;
        #pragma unroll
        for (int sp = 0; sp < 4; ++sp)
        {
            const float* up = a.u_part + ((size_t)sp * (K * TOPK) + idx) * CODE_R;
            u0 += up[2 * t];
            u1 += up[2 * t + 1];
        }
        const float bd = a.base_dot[idx], rms_p = a.rms_buf[s + 1];
        float* dst = reinterpret_cast<float*>(glue::send_slot(a.f, step, a.c));
        for (int p = 0; p < n_p; ++p)
        {
            const float2 mp2 = reinterpret_cast<const float2*>(a.ref_m + (size_t)(idx0 + p) * CODE_R)[t];
            const float ddot = block_sum256(u0 * mp2.x + u1 * mp2.y, sh);
            if (t == 0)
                dst[(size_t)(idx0 + p) * TOPK + k] = (bd + rms_p * ddot) * a.ref_inv_rms[idx0 + p];
        }
    }
    __syncthreads();
    glue::publish(a.f, a.c, g6::coll_seq(step, a.c, a.f.ncoll), a.ticket);
}

// Wait for collective 2L + 2 (14,400 B), walk s = 0..14 greedily or with Gumbel sampling, write DspOut!
// grid 1, block 32
struct RefWalkArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    const int* cand_id;
    const float* cand_l;
    const float* lse_tail;
    float full_lp_w;
    float lp_temp;
    const int* tok;
    const glue::SampleRow* srow;
    int* tok_out;
    float* lp_out;
    DspOut* out;
    bool refine;
    float dp_temp;
    float dp_gamma;
    float disagree_pen;
    float bb_blend;
    float ent_w;
    float markov_w;
};
__global__ void __launch_bounds__(32) k_ref_walk(RefWalkArgs a)
{
    const u64 step = *a.stepp;
    const int l = threadIdx.x;
    if (a.refine)
        glue::wait_peers(a.f, step, a.c, g6::coll_seq(step, a.c, a.f.ncoll), (size_t)N_PREDS * TOPK * 4, ERR);
    __shared__ float s_sc[TOPK];
    __shared__ int s_idx;
    if (l == 0)
    {
        s_idx = 0;
        a.tok_out[0] = a.tok[0];
        a.lp_out[0] = 0.f;
    }
    __syncwarp();
    float prev_miss = 0.f;
    for (int s = 0; s < K; ++s)
    {
        const int idx = s_idx;
        if (l < TOPK)
        {
            float sc = 0.f;
            if (a.refine)
            {
                for (int p = 0; p < a.f.nr; ++p)
                    sc += __ldcv(reinterpret_cast<const float*>(glue::peer_slot(a.f, step, a.c, p)) + (size_t)idx * TOPK + l);
            }
            else
            {
                sc = a.cand_l[(size_t)s * TOPK + l];
            }
            s_sc[l] = sc;
        }
        __syncwarp();
        if (l == 0)
        {
            const glue::SampleRow sr = a.srow[s + 1];
            float best = -INFINITY;
            int bk = 0;
            for (int k = 0; k < TOPK; ++k)
            {
                const int cid = a.cand_id[(size_t)s * TOPK + k];
                const float v = sr.inv_temp == 0.f ? s_sc[k] : s_sc[k] * sr.inv_temp + glue::gumbel(sr, cid);
                if (v > best || (v == best && cid < a.cand_id[(size_t)s * TOPK + bk])) { best = v; bk = k; }
            }
            const float inv_lt = (a.lp_temp > 0.f && a.lp_temp != 1.f) ? (1.f / a.lp_temp) : 1.f;
            float mx = -INFINITY, z = 0.f;
            for (int k = 0; k < TOPK; ++k) mx = fmaxf(mx, s_sc[k] * inv_lt);
            for (int k = 0; k < TOPK; ++k) z += expf(s_sc[k] * inv_lt - mx);
            float lp_val = s_sc[bk] * inv_lt - mx - logf(z);
            if (a.disagree_pen > 1.f && a.refine)
            {
                int bb_bk = 0;
                float bb_mx = a.cand_l[(size_t)s * TOPK];
                for (int k = 1; k < TOPK; ++k)
                {
                    const float cv = a.cand_l[(size_t)s * TOPK + k];
                    if (cv > bb_mx || (cv == bb_mx && a.cand_id[(size_t)s * TOPK + k] < a.cand_id[(size_t)s * TOPK + bb_bk]))
                    {
                        bb_mx = cv;
                        bb_bk = k;
                    }
                }
                if (bk != bb_bk)
                {
                    const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                    lp_val = logf(p / (p + (1.f - p) * a.disagree_pen));
                }
            }
            if (a.lse_tail && a.full_lp_w > 0.f)
            {
                const float lt = a.lse_tail[s];
                if (isfinite(lt))
                {
                    float mx0 = -INFINITY, zb = 0.f;
                    for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                    for (int k = 0; k < TOPK; ++k) zb += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                    if (zb > 0.f) lp_val -= a.full_lp_w * log1pf(expf(fminf(lt - mx0, 40.f)) / zb);
                }
            }
            if (a.bb_blend > 0.f && a.refine)
            {
                float mx_bb = -INFINITY, zb_bb = 0.f;
                for (int k = 0; k < TOPK; ++k) mx_bb = fmaxf(mx_bb, a.cand_l[(size_t)s * TOPK + k] * inv_lt);
                for (int k = 0; k < TOPK; ++k) zb_bb += expf(a.cand_l[(size_t)s * TOPK + k] * inv_lt - mx_bb);
                float bb_lp = a.cand_l[(size_t)s * TOPK + bk] * inv_lt - mx_bb - logf(zb_bb);
                if (a.lse_tail)
                {
                    const float lt = a.lse_tail[s];
                    if (isfinite(lt))
                    {
                        float mx0 = -INFINITY, z0 = 0.f;
                        for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                        for (int k = 0; k < TOPK; ++k) z0 += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                        if (z0 > 0.f) bb_lp -= log1pf(expf(fminf(lt - mx0, 40.f)) / z0);
                    }
                }
                lp_val = (1.f - a.bb_blend) * lp_val + a.bb_blend * bb_lp;
            }
            if (a.ent_w > 0.f)
            {
                float ent = 0.f;
                for (int k = 0; k < TOPK; ++k)
                {
                    const float pk = expf(s_sc[k] * inv_lt - mx) / z;
                    if (pk > 1e-9f) ent -= pk * logf(pk);
                }
                const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                lp_val = logf(p / (p + (1.f - p) * expf(a.ent_w * ent)));
            }
            if (a.markov_w > 0.f && s > 0)
            {
                const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                lp_val = logf(p / (p + (1.f - p) * (1.f + a.markov_w * prev_miss)));
            }
            prev_miss = 1.f - fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
            a.tok_out[s + 1] = a.cand_id[(size_t)s * TOPK + bk];
            a.lp_out[s + 1] = lp_val;
            s_idx = 1 + s * TOPK + bk;
        }
        __syncwarp();
    }
    if (l < B)
    {
        a.out->tok[l] = a.tok_out[l];
        a.out->lp[l] = a.lp_out[l];
    }
    __syncwarp();
    if (l == 0) __threadfence_system();
}

// Bellman DP optimal chain selection over the already-computed 225x16 conditional refinement graph.
// Strictly maximizes E[accepted tokens] = 1 + sum_{s=0..14} prod_{i<=s} P(c_i | c_{i-1}) under greedy T=0.
// Falls back to exact Gumbel walk when srow[1].inv_temp != 0. grid 1, block 256 (~28.5 KB smem, ~12 us).
__global__ void __launch_bounds__(256) k_ref_walk_dp(RefWalkArgs a)
{
    const u64 step = *a.stepp;
    const int t = threadIdx.x;
    glue::wait_peers(a.f, step, a.c, g6::coll_seq(step, a.c, a.f.ncoll), (size_t)N_PREDS * TOPK * 4, ERR);
    __shared__ float s_sc[N_PREDS][TOPK];
    __shared__ float s_p[N_PREDS][TOPK];
    __shared__ float V_nxt[TOPK];
    __shared__ float V_cur[TOPK];
    __shared__ unsigned char best_nxt[K][TOPK];
    if (t == 0)
    {
        a.tok_out[0] = a.tok[0];
        a.lp_out[0] = 0.f;
    }
    __syncthreads();

    // 1) Sum all 225 x 16 peer scores in parallel across 256 threads
    for (int ii = t; ii < N_PREDS * TOPK; ii += 256)
    {
        const int idx = ii / TOPK, k = ii % TOPK;
        float sc = 0.f;
        for (int p = 0; p < a.f.nr; ++p)
            sc += __ldcv(reinterpret_cast<const float*>(glue::peer_slot(a.f, step, a.c, p)) + (size_t)idx * TOPK + k);
        s_sc[idx][k] = sc;
    }
    __syncthreads();

    // Check if greedy (inv_temp == 0 across all 15 draft positions)
    bool all_greedy = true;
    for (int s = 0; s < K; ++s)
        if (a.srow[s + 1].inv_temp != 0.f) all_greedy = false;

    if (all_greedy && a.dp_temp > 0.f)
    {
        // 2) Parallel row softmax at temperature dp_temp (1 thread per row, 225 rows < 256 threads)
        const float inv_t = 1.f / a.dp_temp;
        if (t < N_PREDS)
        {
            float mx = -INFINITY, z = 0.f;
            for (int k = 0; k < TOPK; ++k) mx = fmaxf(mx, s_sc[t][k]);
            for (int k = 0; k < TOPK; ++k) z += expf((s_sc[t][k] - mx) * inv_t);
            const float iz = z > 0.f ? (1.f / z) : 0.f;
            for (int k = 0; k < TOPK; ++k) s_p[t][k] = expf((s_sc[t][k] - mx) * inv_t) * iz;
        }
        if (t < TOPK) V_nxt[t] = 1.f;
        __syncthreads();

        // 3) 14-step backward Bellman DP in warp 0 (16 threads = 1 thread per predecessor candidate c)
        if (t < 32)
        {
            for (int s = K - 2; s >= 0; --s)
            {
                if (t < TOPK)
                {
                    const int row_idx = 1 + s * TOPK + t;
                    float best_v = -INFINITY;
                    int best_k = 0;
                    for (int k = 0; k < TOPK; ++k)
                    {
                        const float v = s_p[row_idx][k] * V_nxt[k];
                        const int cid = a.cand_id[(size_t)(s + 1) * TOPK + k];
                        if (v > best_v || (v == best_v && cid < a.cand_id[(size_t)(s + 1) * TOPK + best_k]))
                        {
                            best_v = v;
                            best_k = k;
                        }
                    }
                    V_cur[t] = 1.f + a.dp_gamma * best_v;
                    best_nxt[s][t] = (unsigned char)best_k;
                }
                __syncwarp();
                if (t < TOPK) V_nxt[t] = V_cur[t];
                __syncwarp();
            }

            // 4) Forward optimal chain walk + exact Bayesian FULL_LP output on thread 0
            if (t == 0)
            {
                float best_v = -INFINITY;
                int bk = 0;
                for (int k = 0; k < TOPK; ++k)
                {
                    const float v = s_p[0][k] * V_nxt[k];
                    const int cid = a.cand_id[k];
                    if (v > best_v || (v == best_v && cid < a.cand_id[bk])) { best_v = v; bk = k; }
                }
                int s_idx = 0;
                float prev_miss = 0.f;
                for (int s = 0; s < K; ++s)
                {
                    const float inv_lt = (a.lp_temp > 0.f && a.lp_temp != 1.f) ? (1.f / a.lp_temp) : 1.f;
                    float mx = -INFINITY, z = 0.f;
                    for (int k = 0; k < TOPK; ++k) mx = fmaxf(mx, s_sc[s_idx][k] * inv_lt);
                    for (int k = 0; k < TOPK; ++k) z += expf(s_sc[s_idx][k] * inv_lt - mx);
                    float lp_val = s_sc[s_idx][bk] * inv_lt - mx - logf(z);
                    if (a.disagree_pen > 1.f && a.refine)
                    {
                        int bb_bk = 0;
                        float bb_mx = a.cand_l[(size_t)s * TOPK];
                        for (int k = 1; k < TOPK; ++k)
                        {
                            const float cv = a.cand_l[(size_t)s * TOPK + k];
                            if (cv > bb_mx || (cv == bb_mx && a.cand_id[(size_t)s * TOPK + k] < a.cand_id[(size_t)s * TOPK + bb_bk]))
                            {
                                bb_mx = cv;
                                bb_bk = k;
                            }
                        }
                        if (bk != bb_bk)
                        {
                            const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                            lp_val = logf(p / (p + (1.f - p) * a.disagree_pen));
                        }
                    }
                    if (a.lse_tail && a.full_lp_w > 0.f)
                    {
                        const float lt = a.lse_tail[s];
                        if (isfinite(lt))
                        {
                            float mx0 = -INFINITY, zb = 0.f;
                            for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                            for (int k = 0; k < TOPK; ++k) zb += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                            if (zb > 0.f) lp_val -= a.full_lp_w * log1pf(expf(fminf(lt - mx0, 40.f)) / zb);
                        }
                    }
                    if (a.bb_blend > 0.f && a.refine)
                    {
                        float mx_bb = -INFINITY, zb_bb = 0.f;
                        for (int k = 0; k < TOPK; ++k) mx_bb = fmaxf(mx_bb, a.cand_l[(size_t)s * TOPK + k] * inv_lt);
                        for (int k = 0; k < TOPK; ++k) zb_bb += expf(a.cand_l[(size_t)s * TOPK + k] * inv_lt - mx_bb);
                        float bb_lp = a.cand_l[(size_t)s * TOPK + bk] * inv_lt - mx_bb - logf(zb_bb);
                        if (a.lse_tail)
                        {
                            const float lt = a.lse_tail[s];
                            if (isfinite(lt))
                            {
                                float mx0 = -INFINITY, z0 = 0.f;
                                for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                                for (int k = 0; k < TOPK; ++k) z0 += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                                if (z0 > 0.f) bb_lp -= log1pf(expf(fminf(lt - mx0, 40.f)) / z0);
                            }
                        }
                        lp_val = (1.f - a.bb_blend) * lp_val + a.bb_blend * bb_lp;
                    }
                    if (a.ent_w > 0.f)
                    {
                        float ent = 0.f;
                        for (int k = 0; k < TOPK; ++k)
                        {
                            const float pk = expf(s_sc[s_idx][k] * inv_lt - mx) / z;
                            if (pk > 1e-9f) ent -= pk * logf(pk);
                        }
                        const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                        lp_val = logf(p / (p + (1.f - p) * expf(a.ent_w * ent)));
                    }
                    if (a.markov_w > 0.f && s > 0)
                    {
                        const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                        lp_val = logf(p / (p + (1.f - p) * (1.f + a.markov_w * prev_miss)));
                    }
                    prev_miss = 1.f - fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                    a.tok_out[s + 1] = a.cand_id[(size_t)s * TOPK + bk];
                    a.lp_out[s + 1] = lp_val;
                    if (s < K - 1)
                    {
                        s_idx = 1 + s * TOPK + bk;
                        bk = (int)best_nxt[s][bk];
                    }
                }
            }
        }
    }
    else if (t == 0)
    {
        // Exact non-greedy Gumbel walk fallback
        int s_idx = 0;
        float prev_miss = 0.f;
        for (int s = 0; s < K; ++s)
        {
            const glue::SampleRow sr = a.srow[s + 1];
            float best = -INFINITY;
            int bk = 0;
            for (int k = 0; k < TOPK; ++k)
            {
                const int cid = a.cand_id[(size_t)s * TOPK + k];
                const float v = sr.inv_temp == 0.f ? s_sc[s_idx][k] : s_sc[s_idx][k] * sr.inv_temp + glue::gumbel(sr, cid);
                if (v > best || (v == best && cid < a.cand_id[(size_t)s * TOPK + bk])) { best = v; bk = k; }
            }
            const float inv_lt = (a.lp_temp > 0.f && a.lp_temp != 1.f) ? (1.f / a.lp_temp) : 1.f;
            float mx = -INFINITY, z = 0.f;
            for (int k = 0; k < TOPK; ++k) mx = fmaxf(mx, s_sc[s_idx][k] * inv_lt);
            for (int k = 0; k < TOPK; ++k) z += expf(s_sc[s_idx][k] * inv_lt - mx);
            float lp_val = s_sc[s_idx][bk] * inv_lt - mx - logf(z);
            if (a.disagree_pen > 1.f && a.refine)
            {
                int bb_bk = 0;
                float bb_mx = a.cand_l[(size_t)s * TOPK];
                for (int k = 1; k < TOPK; ++k)
                {
                    const float cv = a.cand_l[(size_t)s * TOPK + k];
                    if (cv > bb_mx || (cv == bb_mx && a.cand_id[(size_t)s * TOPK + k] < a.cand_id[(size_t)s * TOPK + bb_bk]))
                    {
                        bb_mx = cv;
                        bb_bk = k;
                    }
                }
                if (bk != bb_bk)
                {
                    const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                    lp_val = logf(p / (p + (1.f - p) * a.disagree_pen));
                }
            }
            if (a.lse_tail && a.full_lp_w > 0.f)
            {
                const float lt = a.lse_tail[s];
                if (isfinite(lt))
                {
                    float mx0 = -INFINITY, zb = 0.f;
                    for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                    for (int k = 0; k < TOPK; ++k) zb += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                    if (zb > 0.f) lp_val -= a.full_lp_w * log1pf(expf(fminf(lt - mx0, 40.f)) / zb);
                }
            }
            if (a.bb_blend > 0.f && a.refine)
            {
                float mx_bb = -INFINITY, zb_bb = 0.f;
                for (int k = 0; k < TOPK; ++k) mx_bb = fmaxf(mx_bb, a.cand_l[(size_t)s * TOPK + k] * inv_lt);
                for (int k = 0; k < TOPK; ++k) zb_bb += expf(a.cand_l[(size_t)s * TOPK + k] * inv_lt - mx_bb);
                float bb_lp = a.cand_l[(size_t)s * TOPK + bk] * inv_lt - mx_bb - logf(zb_bb);
                if (a.lse_tail)
                {
                    const float lt = a.lse_tail[s];
                    if (isfinite(lt))
                    {
                        float mx0 = -INFINITY, z0 = 0.f;
                        for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)s * TOPK + k]);
                        for (int k = 0; k < TOPK; ++k) z0 += expf(a.cand_l[(size_t)s * TOPK + k] - mx0);
                        if (z0 > 0.f) bb_lp -= log1pf(expf(fminf(lt - mx0, 40.f)) / z0);
                    }
                }
                lp_val = (1.f - a.bb_blend) * lp_val + a.bb_blend * bb_lp;
            }
            if (a.ent_w > 0.f)
            {
                float ent = 0.f;
                for (int k = 0; k < TOPK; ++k)
                {
                    const float pk = expf(s_sc[s_idx][k] * inv_lt - mx) / z;
                    if (pk > 1e-9f) ent -= pk * logf(pk);
                }
                const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                lp_val = logf(p / (p + (1.f - p) * expf(a.ent_w * ent)));
            }
            if (a.markov_w > 0.f && s > 0)
            {
                const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                lp_val = logf(p / (p + (1.f - p) * (1.f + a.markov_w * prev_miss)));
            }
            prev_miss = 1.f - fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
            a.tok_out[s + 1] = a.cand_id[(size_t)s * TOPK + bk];
            a.lp_out[s + 1] = lp_val;
            s_idx = 1 + s * TOPK + bk;
        }
    }
    __syncthreads();
    if (t < B)
    {
        a.out->tok[t] = a.tok_out[t];
        a.out->lp[t] = a.lp_out[t];
    }
    __syncthreads();
    if (t == 0) __threadfence_system();
}


// ---------------------------------------------------------------- GR8_S2_DSP_CONC: batched concurrent DSpine (M=32, S=2..8)
struct BatchInArgs
{
    const uint32_t* in;
    u64* stepp;
    int* meta;
    int *ctx_src, *ctx_pos, *ctx_ring;
    int *tok, *qpos, *row_ring, *row_q0, *row_lo, *row_loc;
    uint8_t *is_anchor, *row_valid;
    glue::SampleRow* srow;
    int *d_row, *d_is_first, *d_tok0, *d_pred0;
    int *p_didx, *p_k;
    int mask_id;
};
__global__ void __launch_bounds__(128) k_in_batch(BatchInArgs a)
{
    __shared__ DspBatchIn sh;
    const int t = threadIdx.x;
    for (int i = t; i < (int)(sizeof(DspBatchIn) / 4); i += 128)
        reinterpret_cast<uint32_t*>(&sh)[i] = __ldcv(a.in + i);
    __syncthreads();
    if (t == 0)
    {
        *a.stepp = sh.step;
        const int S = sh.S < 1 ? 1 : (sh.S > SMAX ? SMAX : sh.S);
        const int bs = sh.bs < 2 ? 2 : (sh.bs > B ? B : sh.bs);
        int ctx_n = 0;
        for (int si = 0; si < S; ++si)
        {
            const int nr = sh.ctx_rows[si];
            for (int k = 0; k < nr && ctx_n < MB; ++k)
            {
                a.ctx_src[ctx_n] = sh.src_row0[si] + k;
                a.ctx_pos[ctx_n] = sh.ctx_pos0[si] + k;
                a.ctx_ring[ctx_n] = sh.ring[si];
                ++ctx_n;
            }
        }
        for (int r = ctx_n; r < MB; ++r)
        {
            a.ctx_src[r] = 0; a.ctx_pos[r] = 0; a.ctx_ring[r] = 0;
        }
        for (int r = 0; r < MB; ++r)
        {
            const int si = r / bs;
            const int loc = r % bs;
            if (si < S)
            {
                a.tok[r] = (loc == 0) ? sh.tok0[si] : a.mask_id;
                a.qpos[r] = sh.q0[si] + loc;
                a.row_ring[r] = sh.ring[si];
                a.row_q0[r] = sh.q0[si];
                a.row_lo[r] = sh.lo[si];
                a.row_loc[r] = loc;
                a.is_anchor[r] = (loc == 0) ? 1 : 0;
                a.row_valid[r] = 1;
            }
            else
            {
                a.tok[r] = a.mask_id;
                a.qpos[r] = 0;
                a.row_ring[r] = sh.ring[0];
                a.row_q0[r] = sh.q0[0];
                a.row_lo[r] = sh.lo[0];
                a.row_loc[r] = 0;
                a.is_anchor[r] = 1;
                a.row_valid[r] = 0;
            }
            a.srow[r] = sh.srow[r];
        }
        int nd = 0, np = 0;
        for (int si = 0; si < S; ++si)
        {
            for (int ls = 0; ls < bs - 1 && nd < KB_MAX; ++ls)
            {
                const int d = nd++;
                a.d_row[d] = si * bs + 1 + ls;
                a.d_is_first[d] = (ls == 0) ? 1 : 0;
                a.d_tok0[d] = sh.tok0[si];
                a.d_pred0[d] = np;
                if (ls == 0)
                {
                    a.p_didx[np] = d;
                    a.p_k[np] = -1;
                    ++np;
                }
                else
                {
                    for (int k = 0; k < TOPK; ++k)
                    {
                        a.p_didx[np] = d;
                        a.p_k[np] = k;
                        ++np;
                    }
                }
            }
        }
        a.meta[0] = S;
        a.meta[1] = bs;
        a.meta[2] = nd;
        a.meta[3] = np;
        a.meta[4] = ctx_n;
    }
}

// Fused gather + xfrag pack of verified target tap rows directly from D.feat -> xf_feat/xb_feat (0-ULP, eliminates 5.9 MB/step feat_c round-trip).
// grid ((NT*HID/16*8+255)/256, mb_eff/8), block 256
__global__ void __launch_bounds__(256) k_xfrag_feat_b(const __half* src, const int* ctx_src, const int* meta, int mb_eff, u32* f16, u32* bf16)
{
    constexpr int K_ = NT * HID;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int ks = idx >> 3, row = idx & 7;
    if (ks >= K_ / 16) return;
    const int tile = blockIdx.y, grow = tile * 8 + row;
    uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
    if (grow < mb_eff && grow < meta[4])
    {
        const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)ctx_src[grow] * K_ + ks * 16);
        lo = s[0]; hi = s[1];
    }
    const size_t o = (size_t)tile * (K_ / 16) * 64 + ((size_t)ks * 32 + row * 4) * 2;
    if (f16)
    {
        uint4* d = reinterpret_cast<uint4*>(f16 + o);
        d[0] = make_uint4(lo.x, hi.x, lo.y, hi.y);
        d[1] = make_uint4(lo.z, hi.z, lo.w, hi.w);
    }
    if (bf16)
    {
        uint4* d = reinterpret_cast<uint4*>(bf16 + o);
        d[0] = make_uint4(bind::h2_to_bf2(lo.x), bind::h2_to_bf2(hi.x), bind::h2_to_bf2(lo.y), bind::h2_to_bf2(hi.y));
        d[1] = make_uint4(bind::h2_to_bf2(lo.z), bind::h2_to_bf2(hi.z), bind::h2_to_bf2(lo.w), bind::h2_to_bf2(hi.w));
    }
}

struct KvBatchCtxArgs
{
    const __half* src[L_MAX];
    const __nv_bfloat16* knorm[L_MAX];
    __half *kr[L_MAX], *vr[L_MAX];
    const int *ctx_pos, *ctx_ring, *meta;
    float theta, eps;
    size_t lstride;
};
// grid (MB, nl), block 128
__global__ void __launch_bounds__(128) k_kv_batch_ctx(KvBatchCtxArgs a)
{
    __shared__ float sh[4], rot[HD];
    const int r = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
    if (r >= a.meta[4]) return;
    const int pos = a.ctx_pos[r];
    const size_t roff = (size_t)a.ctx_ring[r] * a.lstride;
    float c, s;
    rope_cs(pos, d, a.theta, c, s);
    const __half* row = a.src[j] + (size_t)r * 2 * NKR * HD;
    const size_t slot = (size_t)(pos & (RING - 1)) * HD + d;
    for (int h = 0; h < NKR; ++h)
    {
        const float k = norm_rope(__half2float(row[h * HD + d]), a.knorm[j], a.eps, c, s, sh, rot);
        a.kr[j][roff + (size_t)h * RING * HD + slot] = __float2half_rn(k);
        a.vr[j][roff + (size_t)h * RING * HD + slot] = row[(NKR + h) * HD + d];
    }
}

struct KvBatchQArgs
{
    const __half* src;
    const __nv_bfloat16* knorm;
    __half *kr, *vr;
    const int *qpos, *row_ring;
    const uint8_t* row_valid;
    float theta, eps;
    size_t lstride;
};
// grid MB, block 128
__global__ void __launch_bounds__(128) k_kv_batch_q(KvBatchQArgs a)
{
    __shared__ float sh[4], rot[HD];
    const int r = blockIdx.x, d = threadIdx.x;
    if (!a.row_valid[r]) return;
    const int pos = a.qpos[r];
    const size_t roff = (size_t)a.row_ring[r] * a.lstride;
    float c, s;
    rope_cs(pos, d, a.theta, c, s);
    const __half* row = a.src + (size_t)r * 2 * NKR * HD;
    const size_t slot = (size_t)(pos & (RING - 1)) * HD + d;
    for (int h = 0; h < NKR; ++h)
    {
        const float k = norm_rope(__half2float(row[h * HD + d]), a.knorm, a.eps, c, s, sh, rot);
        a.kr[roff + (size_t)h * RING * HD + slot] = __float2half_rn(k);
        a.vr[roff + (size_t)h * RING * HD + slot] = row[(NKR + h) * HD + d];
    }
}

// Batched block-causal per-session sliding-window attention partials. grid (NHR, SPLIT, 2), block 512 (16 warps/half = 32 rows)
struct AttnBatchArgs
{
    const float* q;
    const __half *kr, *vr;
    const int *row_ring, *row_q0, *row_lo, *row_loc;
    const uint8_t* row_valid;
    float* part;
    size_t lstride;
};
// r2v38: 0-ULP cooperative shared-memory K/V tiling for batched DSpine (16x reuse at S<=3, 8x half-CTA reuse at S=4,6).
__global__ void __launch_bounds__(512) k_attn_batch(AttnBatchArgs a)
{
    __shared__ uint2 s_k[16][32];
    __shared__ uint2 s_v[16][32];
    __shared__ int s_k0[16], s_k1[16], s_ring[16], s_q0[16], s_lo[16];
    __shared__ uint8_t s_val[16];
    const int h = blockIdx.x, s = blockIdx.y, wi = threadIdx.x >> 5, w = blockIdx.z * 16 + wi, l = threadIdx.x & 31;
    const int hk = h / (NHR / NKR);
    const float sc = rsqrtf((float)HD);
    const uint8_t valid = a.row_valid[w];
    int k0 = 0, k1 = 0, ring = -1, q0 = 0, lo = 0;
    float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid)
    {
        q0 = a.row_q0[w]; lo = a.row_lo[w]; ring = a.row_ring[w];
        const int loc = a.row_loc[w];
        const int klo = max(lo, q0 + loc - (WIN - 1));
        const int khi = q0 + loc;
        const int n = khi - klo + 1;
        const int per = (n + SPLIT - 1) / SPLIT;
        k0 = klo + s * per;
        k1 = min(khi + 1, k0 + per);
        qv = *reinterpret_cast<const float4*>(a.q + ((size_t)w * NHR + h) * HD + l * 4);
    }
    if (l == 0)
    {
        s_val[wi] = valid;
        s_ring[wi] = ring;
        s_q0[wi] = q0;
        s_lo[wi] = lo;
        s_k0[wi] = k0;
        s_k1[wi] = k1;
    }
    __syncthreads();

    // Check if all 16 warps share one session (C2/C3 -> 16x reuse), or each 8-warp half shares one session (C4/C6 -> 8x reuse).
    bool same16 = (s_val[0] != 0);
    int u0_16 = 0x7fffffff, u1_16 = -0x7fffffff;
    for (int i = 0; i < 16; ++i)
    {
        if (!s_val[i] || s_ring[i] != s_ring[0] || s_q0[i] != s_q0[0] || s_lo[i] != s_lo[0]) same16 = false;
        if (s_val[i] && s_k0[i] < s_k1[i]) { u0_16 = min(u0_16, s_k0[i]); u1_16 = max(u1_16, s_k1[i]); }
    }
    float m = -INFINITY, sum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (same16 && u0_16 < u1_16)
    {
        const size_t roff = (size_t)s_ring[0] * a.lstride;
        const __half* kb = a.kr + roff + (size_t)hk * RING * HD + l * 4;
        const __half* vb = a.vr + roff + (size_t)hk * RING * HD + l * 4;
        for (int kt = u0_16; kt < u1_16; kt += 16)
        {
            const int ki = kt + wi;
            if (ki < u1_16)
            {
                const size_t o = (size_t)(ki & (RING - 1)) * HD;
                s_k[wi][l] = *reinterpret_cast<const uint2*>(kb + o);
                s_v[wi][l] = *reinterpret_cast<const uint2*>(vb + o);
            }
            __syncthreads();
            const int j0 = max(k0, kt) - kt;
            const int j1 = min(k1, min(u1_16, kt + 16)) - kt;
            for (int j = j0; j < j1; ++j)
            {
                const uint2 kk = s_k[j][l];
                const uint2 vv = s_v[j][l];
                const float2 k01 = __half22float2(as_h2(kk.x)), k23 = __half22float2(as_h2(kk.y));
                float d = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                #pragma unroll
                for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
                d *= sc;
                const float mn = fmaxf(m, d), cf = __expf(m - mn), p = __expf(d - mn);
                const float2 v01 = __half22float2(as_h2(vv.x)), v23 = __half22float2(as_h2(vv.y));
                sum = sum * cf + p;
                acc[0] = acc[0] * cf + p * v01.x; acc[1] = acc[1] * cf + p * v01.y;
                acc[2] = acc[2] * cf + p * v23.x; acc[3] = acc[3] * cf + p * v23.y;
                m = mn;
            }
            __syncthreads();
        }
    }
    else
    {
        // Check 8-warp half-CTA homogeneity (covers S=4 BS=8 and S=6 BS=8 cleanly!)
        const int half = wi >> 3, hw = wi & 7, hbase = half * 8;
        bool same8_0 = (s_val[0] != 0), same8_1 = (s_val[8] != 0);
        int u0_h[2] = {0x7fffffff, 0x7fffffff}, u1_h[2] = {-0x7fffffff, -0x7fffffff};
        for (int i = 0; i < 8; ++i)
        {
            if (!s_val[i] || s_ring[i] != s_ring[0] || s_q0[i] != s_q0[0] || s_lo[i] != s_lo[0]) same8_0 = false;
            if (s_val[i] && s_k0[i] < s_k1[i]) { u0_h[0] = min(u0_h[0], s_k0[i]); u1_h[0] = max(u1_h[0], s_k1[i]); }
            if (!s_val[8 + i] || s_ring[8 + i] != s_ring[8] || s_q0[8 + i] != s_q0[8] || s_lo[8 + i] != s_lo[8]) same8_1 = false;
            if (s_val[8 + i] && s_k0[8 + i] < s_k1[8 + i]) { u0_h[1] = min(u0_h[1], s_k0[8 + i]); u1_h[1] = max(u1_h[1], s_k1[8 + i]); }
        }
        if (same8_0 && same8_1)
        {
            const int u0 = u0_h[half], u1 = u1_h[half];
            const int n0 = u0_h[0] < u1_h[0] ? (u1_h[0] - u0_h[0] + 7) / 8 : 0;
            const int n1 = u0_h[1] < u1_h[1] ? (u1_h[1] - u0_h[1] + 7) / 8 : 0;
            const int ntiles = max(n0, n1);
            const size_t roff = (size_t)s_ring[hbase] * a.lstride;
            const __half* kb = a.kr + roff + (size_t)hk * RING * HD + l * 4;
            const __half* vb = a.vr + roff + (size_t)hk * RING * HD + l * 4;
            for (int tile = 0; tile < ntiles; ++tile)
            {
                const int kt = u0 + tile * 8;
                if (u0 < u1 && kt + hw < u1)
                {
                    const size_t o = (size_t)((kt + hw) & (RING - 1)) * HD;
                    s_k[hbase + hw][l] = *reinterpret_cast<const uint2*>(kb + o);
                    s_v[hbase + hw][l] = *reinterpret_cast<const uint2*>(vb + o);
                }
                __syncthreads();
                if (u0 < u1 && kt < u1)
                {
                    const int j0 = max(k0, kt) - kt;
                    const int j1 = min(k1, min(u1, kt + 8)) - kt;
                    for (int j = j0; j < j1; ++j)
                    {
                        const uint2 kk = s_k[hbase + j][l];
                        const uint2 vv = s_v[hbase + j][l];
                        const float2 k01 = __half22float2(as_h2(kk.x)), k23 = __half22float2(as_h2(kk.y));
                        float d = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                        #pragma unroll
                        for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
                        d *= sc;
                        const float mn = fmaxf(m, d), cf = __expf(m - mn), p = __expf(d - mn);
                        const float2 v01 = __half22float2(as_h2(vv.x)), v23 = __half22float2(as_h2(vv.y));
                        sum = sum * cf + p;
                        acc[0] = acc[0] * cf + p * v01.x; acc[1] = acc[1] * cf + p * v01.y;
                        acc[2] = acc[2] * cf + p * v23.x; acc[3] = acc[3] * cf + p * v23.y;
                        m = mn;
                    }
                }
                __syncthreads();
            }
        }
        else if (valid)
        {
            const size_t roff = (size_t)ring * a.lstride;
            const __half* kb = a.kr + roff + (size_t)hk * RING * HD + l * 4;
            const __half* vb = a.vr + roff + (size_t)hk * RING * HD + l * 4;
            for (int k = k0; k < k1; ++k)
            {
                const size_t o = (size_t)(k & (RING - 1)) * HD;
                const uint2 kk = *reinterpret_cast<const uint2*>(kb + o);
                const uint2 vv = *reinterpret_cast<const uint2*>(vb + o);
                const float2 k01 = __half22float2(as_h2(kk.x)), k23 = __half22float2(as_h2(kk.y));
                float d = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                #pragma unroll
                for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
                d *= sc;
                const float mn = fmaxf(m, d), cf = __expf(m - mn), p = __expf(d - mn);
                const float2 v01 = __half22float2(as_h2(vv.x)), v23 = __half22float2(as_h2(vv.y));
                sum = sum * cf + p;
                acc[0] = acc[0] * cf + p * v01.x; acc[1] = acc[1] * cf + p * v01.y;
                acc[2] = acc[2] * cf + p * v23.x; acc[3] = acc[3] * cf + p * v23.y;
                m = mn;
            }
        }
    }
    float* o = a.part + (((size_t)h * SPLIT + s) * MB + w) * (HD + 4);
    *reinterpret_cast<float4*>(o + l * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    if (l == 0) { o[HD] = m; o[HD + 1] = sum; }
}

// combine splits for MB=32 rows. grid (NHR, MB), block 128
__global__ void __launch_bounds__(128) k_attn_comb_b(const float* part, __half* out, u32* xf, u32* xb)
{
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < SPLIT; ++s) mx = fmaxf(mx, part[(((size_t)h * SPLIT + s) * MB + r) * (HD + 4) + HD]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < SPLIT; ++s)
    {
        const float* o = part + (((size_t)h * SPLIT + s) * MB + r) * (HD + 4);
        if (o[HD] == -INFINITY) continue;
        const float e = __expf(o[HD] - mx);
        num += e * o[d];
        den += e * o[HD + 1];
    }
    const __half hv = (den > 0.f) ? __float2half_rn(num / den) : __float2half_rn(0.f);
    out[((size_t)r * NHR + h) * HD + d] = hv;
    dsp_xfrag_put(xf, xb, r, h * HD + d, NHR * HD, hv);
}


// r2v45: Batched GQA=NHR/NKR FP16 Tensor-Core DSpine Attention for ALL S=2..8 (Suite 19: GQA=8 256T STACK:0, 6.65x faster M=48 ctx=2048!).
template <int NSPLIT>
__global__ void __launch_bounds__((NHR / NKR) * 32, 1) k_attn_batch_tc(AttnBatchArgs a)
{
    constexpr int GQA = NHR / NKR;
    constexpr int BD = GQA * 32;
    static_assert(512 % BD == 0, "k_attn_batch_tc requires 512 divisible by GQA*32");
    __shared__ __align__(16) __half sm_kv[2][2][32 * HD];
    __shared__ uint8_t s_val[16];
    __shared__ int s_ring[16], s_q0[16], s_lo[16], s_loc[16], s_grp[16];
    __shared__ int g_ring[16], g_kmin[16], g_kmax[16], g_cnt;
    const int kh = blockIdx.x, sp = blockIdx.y, w_base = blockIdx.z * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = kh * GQA + warp;
    const int g = lane >> 2, t = lane & 3;
    const int mat = lane >> 3, lr = lane & 7;
    const float scale = rsqrtf((float)HD);

    if (tid < 16)
    {
        const int w = w_base + tid;
        const uint8_t v = a.row_valid[w];
        s_val[tid] = v;
        if (v) { s_ring[tid] = a.row_ring[w]; s_q0[tid] = a.row_q0[w]; s_lo[tid] = a.row_lo[w]; s_loc[tid] = a.row_loc[w]; }
        else   { s_ring[tid] = -1; s_q0[tid] = 0; s_lo[tid] = 0; s_loc[tid] = 0; }
    }
    __syncthreads();
    if (tid == 0)
    {
        int ng = 0;
        for (int i = 0; i < 16; ++i)
        {
            if (!s_val[i]) { s_grp[i] = -1; continue; }
            const int rg = s_ring[i], q0 = s_q0[i], lo = s_lo[i], loc = s_loc[i];
            const int rlo = max(lo, q0 + loc - (WIN - 1)), rhi = q0 + loc;
            int gi = -1;
            for (int u = 0; u < ng; ++u)
            {
                if (g_ring[u] == rg) { gi = u; break; }
            }
            if (gi < 0)
            {
                gi = ng++;
                g_ring[gi] = rg; g_kmin[gi] = rlo; g_kmax[gi] = rhi;
            }
            else
            {
                if (rlo < g_kmin[gi]) g_kmin[gi] = rlo;
                if (rhi > g_kmax[gi]) g_kmax[gi] = rhi;
            }
            s_grp[i] = gi;
        }
        g_cnt = ng;
    }
    __syncthreads();
    {
        bool any_work = false;
        for (int gi = 0; gi < g_cnt; ++gi)
        {
            const int n_all = g_kmax[gi] - g_kmin[gi] + 1;
            const int per = ((n_all + NSPLIT - 1) / NSPLIT + 31) & ~31;
            const int p0 = g_kmin[gi] + sp * per;
            const int p1 = min(g_kmax[gi] + 1, p0 + per);
            if (p1 > p0) { any_work = true; break; }
        }
        if (!any_work)
        {
            if (t == 0)
            {
                float* o0 = a.part + (((size_t)h * NSPLIT + sp) * MB + (w_base + g)) * (HD + 4);
                float* o1 = a.part + (((size_t)h * NSPLIT + sp) * MB + (w_base + g + 8)) * (HD + 4);
                o0[HD] = -INFINITY; o0[HD + 1] = 0.f;
                o1[HD] = -INFINITY; o1[HD + 1] = 0.f;
            }
            return;
        }
    }

    const bool v0 = s_val[g] != 0, v1 = s_val[g + 8] != 0;
    uint32_t q16[8][4];
    const float* q_lo = a.q + ((size_t)(w_base + g) * NHR + h) * HD;
    const float* q_hi = a.q + ((size_t)(w_base + g + 8) * NHR + h) * HD;
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk)
    {
        const int c0 = kk * 16 + 2 * t, c1 = c0 + 8;
        const __half2 h0 = v0 ? __floats2half2_rn(q_lo[c0], q_lo[c0 + 1]) : __floats2half2_rn(0.f, 0.f);
        const __half2 h1 = v1 ? __floats2half2_rn(q_hi[c0], q_hi[c0 + 1]) : __floats2half2_rn(0.f, 0.f);
        const __half2 h2 = v0 ? __floats2half2_rn(q_lo[c1], q_lo[c1 + 1]) : __floats2half2_rn(0.f, 0.f);
        const __half2 h3 = v1 ? __floats2half2_rn(q_hi[c1], q_hi[c1 + 1]) : __floats2half2_rn(0.f, 0.f);
        q16[kk][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q16[kk][1] = *reinterpret_cast<const uint32_t*>(&h1);
        q16[kk][2] = *reinterpret_cast<const uint32_t*>(&h2);
        q16[kk][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    const int grp0 = s_grp[g], grp1 = s_grp[g + 8];
    const int qpos0 = s_q0[g] + s_loc[g], qpos1 = s_q0[g + 8] + s_loc[g + 8];
    const int lo0 = max(s_lo[g], qpos0 - (WIN - 1)), lo1 = max(s_lo[g + 8], qpos1 - (WIN - 1));

    float rm0 = -INFINITY, rl0 = 0.f, rm1 = -INFINITY, rl1 = 0.f;
    float oc[16][4];
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd) oc[nd][0] = oc[nd][1] = oc[nd][2] = oc[nd][3] = 0.f;

    const int ng = g_cnt;
    for (int gi = 0; gi < ng; ++gi)
    {
        const int kmin = g_kmin[gi], kmax = g_kmax[gi];
        const int n_all = kmax - kmin + 1;
        const int per = ((n_all + NSPLIT - 1) / NSPLIT + 31) & ~31;
        const int p0 = kmin + sp * per;
        const int p1 = min(kmax + 1, p0 + per);
        const int ntiles = (p1 > p0) ? ((p1 - p0 + 31) >> 5) : 0;
        if (ntiles <= 0) continue;

        const size_t roff = (size_t)g_ring[gi] * a.lstride;
        const __half* kbase = a.kr + roff + (size_t)kh * RING * HD;
        const __half* vbase = a.vr + roff + (size_t)kh * RING * HD;
        const bool m0 = (grp0 == gi), m1 = (grp1 == gi);

        auto load_tile = [&](int stage, int p_base, int valid_n) {
            __half* sK = sm_kv[stage][0];
            __half* sV = sm_kv[stage][1];
            #pragma unroll
            for (int it = 0; it < 512 / BD; ++it)
            {
                const int idx = it * BD + tid;
                const int r = idx >> 4, ch = idx & 15;
                const int sw = ch ^ (r & 7);
                __half* dk = sK + r * HD + (sw << 3);
                __half* dv = sV + r * HD + (sw << 3);
                if (r < valid_n)
                {
                    const size_t off = (size_t)((p_base + r) & (RING - 1)) * HD + (ch << 3);
                    dsp_cp_async_16(dk, kbase + off);
                    dsp_cp_async_16(dv, vbase + off);
                }
                else
                {
                    *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        auto compute_tile = [&](int stage, int p_base, int valid_n) {
            const __half* sK = sm_kv[stage][0];
            const __half* sV = sm_kv[stage][1];
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
                const int kr_i = nt * 8 + g;
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk)
                {
                    const int sw0 = (kk * 2) ^ g, sw1 = (kk * 2 + 1) ^ g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(sK + kr_i * HD + (sw0 << 3))[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(sK + kr_i * HD + (sw1 << 3))[t];
                    dsp_mma_f16_16row(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                      q16[kk][0], q16[kk][1], q16[kk][2], q16[kk][3], b0, b1);
                }
            }
            float tmax0 = -INFINITY, tmax1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int k0 = nt * 8 + 2 * t, k1 = k0 + 1;
                const int kp0 = p_base + k0, kp1 = p_base + k1;
                sc[nt][0] = (m0 && k0 < valid_n && kp0 >= lo0 && kp0 <= qpos0) ? (sc[nt][0] * scale) : -INFINITY;
                sc[nt][1] = (m0 && k1 < valid_n && kp1 >= lo0 && kp1 <= qpos0) ? (sc[nt][1] * scale) : -INFINITY;
                sc[nt][2] = (m1 && k0 < valid_n && kp0 >= lo1 && kp0 <= qpos1) ? (sc[nt][2] * scale) : -INFINITY;
                sc[nt][3] = (m1 && k1 < valid_n && kp1 >= lo1 && kp1 <= qpos1) ? (sc[nt][3] * scale) : -INFINITY;
                tmax0 = fmaxf(tmax0, fmaxf(sc[nt][0], sc[nt][1]));
                tmax1 = fmaxf(tmax1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

            const float nm0 = fmaxf(rm0, tmax0), nm1 = fmaxf(rm1, tmax1);
            const float al0 = (rm0 == -INFINITY || nm0 == -INFINITY) ? 0.f : __expf(rm0 - nm0);
            const float al1 = (rm1 == -INFINITY || nm1 == -INFINITY) ? 0.f : __expf(rm1 - nm1);
            if (nm0 > -INFINITY || nm1 > -INFINITY)
            {
                #pragma unroll
                for (int nd = 0; nd < 16; ++nd)
                {
                    oc[nd][0] *= al0; oc[nd][1] *= al0;
                    oc[nd][2] *= al1; oc[nd][3] *= al1;
                }
                rl0 *= al0; rl1 *= al1;
            }
            uint32_t plo[2][2], phi[2][2];
            float add0 = 0.f, add1 = 0.f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const float p00 = (nm0 > -INFINITY && sc[nt][0] > -INFINITY) ? __expf(sc[nt][0] - nm0) : 0.f;
                const float p01 = (nm0 > -INFINITY && sc[nt][1] > -INFINITY) ? __expf(sc[nt][1] - nm0) : 0.f;
                const float p10 = (nm1 > -INFINITY && sc[nt][2] > -INFINITY) ? __expf(sc[nt][2] - nm1) : 0.f;
                const float p11 = (nm1 > -INFINITY && sc[nt][3] > -INFINITY) ? __expf(sc[nt][3] - nm1) : 0.f;
                add0 += p00 + p01; add1 += p10 + p11;
                const __half2 hlo = __floats2half2_rn(p00, p01);
                const __half2 hhi = __floats2half2_rn(p10, p11);
                plo[nt >> 1][nt & 1] = *reinterpret_cast<const uint32_t*>(&hlo);
                phi[nt >> 1][nt & 1] = *reinterpret_cast<const uint32_t*>(&hhi);
            }
            add0 += __shfl_xor_sync(0xffffffffu, add0, 1); add0 += __shfl_xor_sync(0xffffffffu, add0, 2);
            add1 += __shfl_xor_sync(0xffffffffu, add1, 1); add1 += __shfl_xor_sync(0xffffffffu, add1, 2);
            rl0 += add0; rl1 += add1;
            rm0 = nm0; rm1 = nm1;

            const int n_kkp = (valid_n > 16) ? 2 : 1;
            for (int kk_p = 0; kk_p < n_kkp; ++kk_p)
            {
                const int vr_i = kk_p * 16 + (mat & 1) * 8 + lr;
                #pragma unroll
                for (int nd16 = 0; nd16 < 8; ++nd16)
                {
                    if (nd16 > 0 && (nd16 & 1) == 0) __syncwarp();
                    const int vch = nd16 * 2 + (mat >> 1);
                    uint32_t b00, b01, b10, b11;
                    dsp_ldsm_x4_trans(sV + vr_i * HD + ((vch ^ (vr_i & 7)) << 3), b00, b01, b10, b11);
                    dsp_mma_f16_16row(oc[nd16 * 2][0],     oc[nd16 * 2][1],     oc[nd16 * 2][2],     oc[nd16 * 2][3],
                                      plo[kk_p][0], phi[kk_p][0], plo[kk_p][1], phi[kk_p][1], b00, b01);
                    dsp_mma_f16_16row(oc[nd16 * 2 + 1][0], oc[nd16 * 2 + 1][1], oc[nd16 * 2 + 1][2], oc[nd16 * 2 + 1][3],
                                      plo[kk_p][0], phi[kk_p][0], plo[kk_p][1], phi[kk_p][1], b10, b11);
                }
            }
        };

        load_tile(0, p0, min(32, p1 - p0)); dsp_cp_commit();
        for (int ti = 0; ti < ntiles; ++ti)
        {
            dsp_cp_wait<0>(); __syncthreads();
            if (ti + 1 < ntiles)
            {
                const int pn = p0 + (ti + 1) * 32;
                load_tile((ti + 1) & 1, pn, min(32, p1 - pn)); dsp_cp_commit();
            }
            const int pc = p0 + ti * 32;
            compute_tile(ti & 1, pc, min(32, p1 - pc));
        }
        if (gi + 1 < ng) __syncthreads();
    }

    float* o0 = a.part + (((size_t)h * NSPLIT + sp) * MB + (w_base + g)) * (HD + 4);
    float* o1 = a.part + (((size_t)h * NSPLIT + sp) * MB + (w_base + g + 8)) * (HD + 4);
    #pragma unroll
    for (int nd = 0; nd < 16; ++nd)
    {
        o0[nd * 8 + 2 * t]     = oc[nd][0]; o0[nd * 8 + 2 * t + 1] = oc[nd][1];
        o1[nd * 8 + 2 * t]     = oc[nd][2]; o1[nd * 8 + 2 * t + 1] = oc[nd][3];
    }
    if (t == 0)
    {
        o0[HD] = rm0; o0[HD + 1] = rl0;
        o1[HD] = rm1; o1[HD + 1] = rl1;
    }
}

template <int NSPLIT>
__global__ void __launch_bounds__(128) k_attn_comb_b_n(const float* part, __half* out, u32* xf, u32* xb)
{
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float mx = -INFINITY;
    #pragma unroll
    for (int s = 0; s < NSPLIT; ++s) mx = fmaxf(mx, part[(((size_t)h * NSPLIT + s) * MB + r) * (HD + 4) + HD]);
    float num = 0.f, den = 0.f;
    #pragma unroll
    for (int s = 0; s < NSPLIT; ++s)
    {
        const float* o = part + (((size_t)h * NSPLIT + s) * MB + r) * (HD + 4);
        if (o[HD] == -INFINITY) continue;
        const float e = __expf(o[HD] - mx);
        num += e * o[d];
        den += e * o[HD + 1];
    }
    const __half hv = (den > 0.f) ? __float2half_rn(num / den) : __float2half_rn(0.f);
    out[((size_t)r * NHR + h) * HD + d] = hv;
    dsp_xfrag_put(xf, xb, r, h * HD + d, NHR * HD, hv);
}

// Batched CodeBridge message for MB=32 rows in 2 halves of 16 rows. grid (CODE_R / 8, 2), block 256
struct BridgeMsgBatchArgs
{
    const float* br_feat;
    const int *tok, *row_loc;
    const uint8_t* is_anchor;
    const __nv_bfloat16 *cb, *gq, *gp, *prev, *gb;
    __half* gm;
    u32 *xf, *xb;
};
__global__ void __launch_bounds__(256) k_bridge_msg_batch(BridgeMsgBatchArgs a)
{
    __shared__ float s_recv[16][64];
    __shared__ float s_pred[16][64];
    __shared__ uint8_t s_anc[16];
    __shared__ int s_loc[16];
    __shared__ int s_ptok[16];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int k = blockIdx.x * 8 + w;
    const int base = blockIdx.y * 16;
    if (t < 16)
    {
        const int m = base + t;
        s_anc[t] = a.is_anchor[m];
        s_loc[t] = a.row_loc[m];
        s_ptok[t] = (m > 0 && s_loc[t] == 1) ? a.tok[m - 1] : 0;
    }
    __syncthreads();
    float gq_a[16] = {}, gp_a[16] = {}, pv_a[16] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int idx = t; idx < 16 * 64; idx += 256)
        {
            const int i = idx >> 6, ci = idx & 63, c = c0 + ci, m = base + i;
            if (s_anc[i]) { s_recv[i][ci] = 0.f; s_pred[i][ci] = 0.f; }
            else
            {
                s_recv[i][ci] = a.br_feat[(size_t)m * CODE_C + c];
                s_pred[i][ci] = (s_loc[i] == 1)
                    ? (CODE_SCALE * __bfloat162float(a.cb[(size_t)s_ptok[i] * CODE_C + c]))
                    : a.br_feat[(size_t)(m - 1) * CODE_C + c];
            }
        }
        __syncthreads();
        const float2 w_gq = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.gq + (size_t)k * CODE_C + c0)[l]);
        const float2 w_gp = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.gp + (size_t)k * CODE_C + c0)[l]);
        const float2 w_pv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.prev + (size_t)k * CODE_C + c0)[l]);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            const float2 rv = reinterpret_cast<const float2*>(s_recv[i])[l];
            const float2 pv = reinterpret_cast<const float2*>(s_pred[i])[l];
            gq_a[i] += w_gq.x * rv.x + w_gq.y * rv.y;
            gp_a[i] += w_gp.x * pv.x + w_gp.y * pv.y;
            pv_a[i] += w_pv.x * pv.x + w_pv.y * pv.y;
        }
        __syncthreads();
    }
    const float gb = __bfloat162float(a.gb[k]);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        float gq_s = gq_a[i], gp_s = gp_a[i], pv_s = pv_a[i];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            gq_s += __shfl_xor_sync(0xffffffffu, gq_s, o);
            gp_s += __shfl_xor_sync(0xffffffffu, gp_s, o);
            pv_s += __shfl_xor_sync(0xffffffffu, pv_s, o);
        }
        if (l == 0)
        {
            const int m = base + i;
            const __half hv = s_anc[i] ? __float2half_rn(0.f) : __float2half_rn((1.f / (1.f + __expf(-(gb + gq_s + gp_s)))) * pv_s);
            a.gm[(size_t)m * CODE_R + k] = hv;
            dsp_xfrag_put(a.xf, a.xb, m, k, CODE_R, hv);
        }
    }
}


// r2v44: BF16 Tensor-Core batched CodeBridge (Suite 18: 1.23x M=32, 1.55x M=48; single weight pass over all NB*16 rows!).
template <int NB, int WPC>
__global__ void __launch_bounds__(WPC * 32, 2) k_bridge_msg_batch_tc(BridgeMsgBatchArgs a)
{
    constexpr int BD = WPC * 32;
    __shared__ __align__(16) __nv_bfloat16 s_recv[NB * 16][32];
    __shared__ __align__(16) __nv_bfloat16 s_pred[NB * 16][32];
    __shared__ uint8_t s_anc[NB * 16];
    __shared__ int s_loc[NB * 16];
    __shared__ int s_ptok[NB * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int k0 = (blockIdx.x * WPC + warp) * 8;
    const int kg = k0 + g;

    for (int m = tid; m < NB * 16; m += BD)
    {
        s_anc[m] = a.is_anchor[m];
        s_loc[m] = a.row_loc[m];
        s_ptok[m] = (m > 0 && s_loc[m] == 1) ? a.tok[m - 1] : 0;
    }
    __syncthreads();

    float gq_a[NB][4] = {}, gp_a[NB][4] = {}, pv_a[NB][4] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 32)
    {
        for (int idx = tid; idx < NB * 16 * 16; idx += BD)
        {
            const int m = idx >> 4, c2 = (idx & 15) * 2;
            if (s_anc[m])
            {
                reinterpret_cast<uint32_t*>(s_recv[m])[c2 >> 1] = 0u;
                reinterpret_cast<uint32_t*>(s_pred[m])[c2 >> 1] = 0u;
            }
            else
            {
                const float2 rv = *reinterpret_cast<const float2*>(a.br_feat + (size_t)m * CODE_C + c0 + c2);
                float2 pv;
                if (s_loc[m] == 1)
                {
                    const float2 cbv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a.cb + (size_t)s_ptok[m] * CODE_C + c0 + c2));
                    pv = make_float2(CODE_SCALE * cbv.x, CODE_SCALE * cbv.y);
                }
                else
                {
                    pv = *reinterpret_cast<const float2*>(a.br_feat + (size_t)(m - 1) * CODE_C + c0 + c2);
                }
                const __nv_bfloat162 r2 = __floats2bfloat162_rn(rv.x, rv.y);
                const __nv_bfloat162 p2 = __floats2bfloat162_rn(pv.x, pv.y);
                reinterpret_cast<uint32_t*>(s_recv[m])[c2 >> 1] = *reinterpret_cast<const uint32_t*>(&r2);
                reinterpret_cast<uint32_t*>(s_pred[m])[c2 >> 1] = *reinterpret_cast<const uint32_t*>(&p2);
            }
        }
        __syncthreads();
        const uint32_t* p_gq = reinterpret_cast<const uint32_t*>(a.gq + (size_t)kg * CODE_C + c0);
        const uint32_t* p_gp = reinterpret_cast<const uint32_t*>(a.gp + (size_t)kg * CODE_C + c0);
        const uint32_t* p_pv = reinterpret_cast<const uint32_t*>(a.prev + (size_t)kg * CODE_C + c0);
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            const int ck = kk * 8;
            const uint32_t bgq0 = p_gq[ck + t], bgq1 = p_gq[ck + t + 4];
            const uint32_t bgp0 = p_gp[ck + t], bgp1 = p_gp[ck + t + 4];
            const uint32_t bpv0 = p_pv[ck + t], bpv1 = p_pv[ck + t + 4];
            #pragma unroll
            for (int b = 0; b < NB; ++b)
            {
                const uint32_t* rlo = reinterpret_cast<const uint32_t*>(s_recv[b * 16 + g]);
                const uint32_t* rhi = reinterpret_cast<const uint32_t*>(s_recv[b * 16 + g + 8]);
                const uint32_t* plo = reinterpret_cast<const uint32_t*>(s_pred[b * 16 + g]);
                const uint32_t* phi = reinterpret_cast<const uint32_t*>(s_pred[b * 16 + g + 8]);
                const uint32_t ra0 = rlo[ck + t], ra1 = rhi[ck + t], ra2 = rlo[ck + t + 4], ra3 = rhi[ck + t + 4];
                const uint32_t pa0 = plo[ck + t], pa1 = phi[ck + t], pa2 = plo[ck + t + 4], pa3 = phi[ck + t + 4];
                dsp_mma_bf16_16row(gq_a[b][0], gq_a[b][1], gq_a[b][2], gq_a[b][3], ra0, ra1, ra2, ra3, bgq0, bgq1);
                dsp_mma_bf16_16row(gp_a[b][0], gp_a[b][1], gp_a[b][2], gp_a[b][3], pa0, pa1, pa2, pa3, bgp0, bgp1);
                dsp_mma_bf16_16row(pv_a[b][0], pv_a[b][1], pv_a[b][2], pv_a[b][3], pa0, pa1, pa2, pa3, bpv0, bpv1);
            }
        }
        __syncthreads();
    }
    const int c0 = k0 + 2 * t, c1 = c0 + 1;
    const float gb0 = __bfloat162float(a.gb[c0]);
    const float gb1 = __bfloat162float(a.gb[c1]);
    auto ep = [](float gbv, float gqv, float gpv, float pvv) -> __half {
        return __float2half_rn((1.f / (1.f + __expf(-(gbv + gqv + gpv)))) * pvv);
    };
    const __half hz = __float2half_rn(0.f);
    #pragma unroll
    for (int b = 0; b < NB; ++b)
    {
        const int r0 = b * 16 + g, r1 = b * 16 + g + 8;
        const __half h00 = s_anc[r0] ? hz : ep(gb0, gq_a[b][0], gp_a[b][0], pv_a[b][0]);
        const __half h01 = s_anc[r0] ? hz : ep(gb1, gq_a[b][1], gp_a[b][1], pv_a[b][1]);
        const __half h10 = s_anc[r1] ? hz : ep(gb0, gq_a[b][2], gp_a[b][2], pv_a[b][2]);
        const __half h11 = s_anc[r1] ? hz : ep(gb1, gq_a[b][3], gp_a[b][3], pv_a[b][3]);
        *reinterpret_cast<__half2*>(a.gm + (size_t)r0 * CODE_R + c0) = __halves2half2(h00, h01);
        *reinterpret_cast<__half2*>(a.gm + (size_t)r1 * CODE_R + c0) = __halves2half2(h10, h11);
        dsp_xfrag_put(a.xf, a.xb, r0, c0, CODE_R, h00);
        dsp_xfrag_put(a.xf, a.xb, r0, c1, CODE_R, h01);
        dsp_xfrag_put(a.xf, a.xb, r1, c0, CODE_R, h10);
        dsp_xfrag_put(a.xf, a.xb, r1, c1, CODE_R, h11);
    }
}

// Batched LWR refinement kernels (single-pass weight streaming over NH*K draft rows, 0-ULP exact)
// grid (CODE_R / 128, 16, grid_z), block 128
template <int NH>
__global__ void __launch_bounds__(128) k_ref_wt_pre_part_b(const __nv_bfloat16* wlast, const float* pre_inj,
                                                           const int* d_row, const int* meta, float* wt_part)
{
    constexpr int NR = NH * K;
    __shared__ float s_pre[NR][64];
    const int t = threadIdx.x, r = blockIdx.x * 128 + t, sp = blockIdx.y, blk = blockIdx.z;
    const int nd = meta[2];
    const int h0 = sp * (HID / 16), h1 = h0 + (HID / 16);
    float acc[NR] = {};
    for (int hb = h0; hb < h1; hb += 64)
    {
        for (int idx = t; idx < NR * 64; idx += 128)
        {
            const int m = idx >> 6, dh = idx & 63, d = blk * NR + m;
            s_pre[m][dh] = (d < nd) ? pre_inj[(size_t)d_row[d] * HID + hb + dh] : 0.f;
        }
        __syncthreads();
        #pragma unroll 4
        for (int dh = 0; dh < 64; ++dh)
        {
            const float wv = __bfloat162float(wlast[(size_t)(hb + dh) * CODE_R + r]);
            #pragma unroll
            for (int m = 0; m < NR; ++m) acc[m] += wv * s_pre[m][dh];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < NR; ++m)
        wt_part[((size_t)sp * KB_MAX + (blk * NR + m)) * CODE_R + r] = acc[m];
}
// grid (CODE_R / 128, kb), block 128
__global__ void __launch_bounds__(128) k_ref_wt_pre_red_b(const float* wt_part, float* wt_pre)
{
    const int r = blockIdx.x * 128 + threadIdx.x, d = blockIdx.y;
    float s = 0.f;
    #pragma unroll
    for (int sp = 0; sp < 16; ++sp) s += wt_part[((size_t)sp * KB_MAX + d) * CODE_R + r];
    wt_pre[(size_t)d * CODE_R + r] = s;
}
// grid (CODE_R / 8, grid_y), block 256
template <int NH>
__global__ void __launch_bounds__(256) k_ref_gq_recv_b(const __nv_bfloat16* gq, const __nv_bfloat16* gb,
                                                       const float* recv_last, const int* d_row, const int* meta, float* gq_recv)
{
    constexpr int NR = NH * K;
    __shared__ float s_recv[NR][64];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int r = blockIdx.x * 8 + w, blk = blockIdx.y, nd = meta[2];
    float acc[NR] = {};
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int idx = t; idx < NR * 64; idx += 256)
        {
            const int m = idx >> 6, ci = idx & 63, d = blk * NR + m;
            s_recv[m][ci] = (d < nd) ? recv_last[(size_t)d_row[d] * CODE_C + c0 + ci] : 0.f;
        }
        __syncthreads();
        const float2 w_gq = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gq + (size_t)r * CODE_C + c0)[l]);
        #pragma unroll
        for (int m = 0; m < NR; ++m)
        {
            const float2 rv = reinterpret_cast<const float2*>(s_recv[m])[l];
            acc[m] += w_gq.x * rv.x + w_gq.y * rv.y;
        }
        __syncthreads();
    }
    const float b = __bfloat162float(gb[r]);
    #pragma unroll
    for (int m = 0; m < NR; ++m)
    {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (l == 0) gq_recv[(size_t)(blk * NR + m) * CODE_R + r] = b + v;
    }
}

struct RefMsgBatchArgs
{
    const int *cand_id, *d_tok0, *p_didx, *p_k, *meta;
    const __nv_bfloat16 *cb, *gp, *prev;
    const float* gq_recv;
    float* ref_m;
};
// grid (CODE_R / 64, (N_PREDS_B + 15) / 16), block 128
__global__ void __launch_bounds__(128) k_ref_msgs_b(RefMsgBatchArgs a)
{
    using namespace nvcuda;
    const int np = a.meta[3];
    const int idx0 = blockIdx.y * 16;
    if (idx0 >= np) return;
    __shared__ int s_u[16];
    __shared__ int s_d[16];
    __shared__ __nv_bfloat16 s_cb[16][64];
    __shared__ float s_gp[4][256];
    __shared__ float s_pv[4][256];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int n0 = blockIdx.x * 64 + w * 16;
    const int m_cnt = min(16, np - idx0);
    if (t < 16)
    {
        if (t < m_cnt)
        {
            const int idx = idx0 + t;
            const int d = a.p_didx[idx];
            const int pk = a.p_k[idx];
            s_d[t] = d;
            s_u[t] = (pk < 0) ? a.d_tok0[d] : a.cand_id[(size_t)(d - 1) * TOPK + pk];
        }
        else { s_d[t] = 0; s_u[t] = 0; }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_gp, b_pv;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_gp, c_pv;
    wmma::fill_fragment(c_gp, 0.f);
    wmma::fill_fragment(c_pv, 0.f);
    const __nv_bfloat16 z = __float2bfloat16(0.f);
    for (int c0 = 0; c0 < CODE_C; c0 += 64)
    {
        for (int ii = t; ii < 16 * 64; ii += 128)
        {
            const int m = ii >> 6, ci = ii & 63;
            s_cb[m][ci] = (m < m_cnt) ? a.cb[(size_t)s_u[m] * CODE_C + c0 + ci] : z;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 64; k += 16)
        {
            wmma::load_matrix_sync(a_frag, &s_cb[0][k], 64);
            wmma::load_matrix_sync(b_gp, a.gp + (size_t)n0 * CODE_C + c0 + k, CODE_C);
            wmma::mma_sync(c_gp, a_frag, b_gp, c_gp);
            wmma::load_matrix_sync(b_pv, a.prev + (size_t)n0 * CODE_C + c0 + k, CODE_C);
            wmma::mma_sync(c_pv, a_frag, b_pv, c_pv);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_gp[w], c_gp, 16, wmma::mem_row_major);
    wmma::store_matrix_sync(s_pv[w], c_pv, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt)
        {
            const int r = n0 + c;
            const float gp_s = CODE_SCALE * s_gp[w][ii];
            const float pv_s = CODE_SCALE * s_pv[w][ii];
            const float gate = 1.f / (1.f + __expf(-(a.gq_recv[(size_t)s_d[m] * CODE_R + r] + gp_s)));
            a.ref_m[(size_t)(idx0 + m) * CODE_R + r] = gate * pv_s;
        }
    }
}

// grid (CODE_R / 64, (N_PREDS_B + 15) / 16), block 128
__global__ void __launch_bounds__(128) k_ref_gm_b(const float* ref_m, const float* g_wlast, const int* meta, float* ref_gm)
{
    using namespace nvcuda;
    const int np = meta[3];
    const int idx0 = blockIdx.y * 16;
    if (idx0 >= np) return;
    __shared__ float s_a[16][32];
    __shared__ float s_b[32][64];
    __shared__ float s_c[4][256];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int n0 = blockIdx.x * 64;
    const int m_cnt = min(16, np - idx0);
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf;
    wmma::fill_fragment(cf, 0.f);
    for (int j0 = 0; j0 < CODE_R; j0 += 32)
    {
        for (int ii = t; ii < 16 * 32; ii += 128)
        {
            const int m = ii >> 5, ji = ii & 31;
            s_a[m][ji] = (m < m_cnt) ? ref_m[(size_t)(idx0 + m) * CODE_R + j0 + ji] : 0.f;
        }
        for (int ii = t; ii < 32 * 64; ii += 128)
        {
            const int ji = ii >> 6, ci = ii & 63;
            s_b[ji][ci] = g_wlast[(size_t)(j0 + ji) * CODE_R + n0 + ci];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k += 8)
        {
            wmma::load_matrix_sync(af, &s_a[0][k], 32);
            wmma::load_matrix_sync(bf, &s_b[k][w * 16], 64);
            wmma::mma_sync(cf, af, bf, cf);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_c[w], cf, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt) ref_gm[(size_t)(idx0 + m) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
    }
}

struct RefInvRmsBatchArgs
{
    const float *ref_m, *ref_gm, *wt_pre, *rms_buf, *norm2_pre;
    const int *p_didx, *d_row, *meta;
    float eps;
    float* inv_rms;
};
// grid N_PREDS_B, block 512
__global__ void __launch_bounds__(512) k_ref_inv_rms_b(RefInvRmsBatchArgs a)
{
    const int idx = blockIdx.x, r = threadIdx.x;
    if (idx >= a.meta[3]) return;
    __shared__ float sh1[16];
    __shared__ float sh2[16];
    const int d = a.p_didx[idx];
    const int row = a.d_row[d];
    const float mr = a.ref_m[(size_t)idx * CODE_R + r];
    const float m_G_m = block_sum512(mr * a.ref_gm[(size_t)idx * CODE_R + r], sh1);
    const float wt_m  = block_sum512(a.wt_pre[(size_t)d * CODE_R + r] * mr, sh2);
    if (r == 0)
    {
        const float rms_p = a.rms_buf[row];
        const float ss = a.norm2_pre[row] + 2.f * rms_p * wt_m + rms_p * rms_p * m_G_m;
        a.inv_rms[idx] = rsqrtf(fmaxf(ss, 0.f) * (1.f / HID) + a.eps);
    }
}

struct RefScoreBatchArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    unsigned* ticket;
    const int *cand_id, *d_row, *d_is_first, *d_pred0, *meta;
    const uint8_t* lm_head_p;
    const float* lm_head_rscale;
    int lm_head_codec;
    int vlo, vn;
    const __nv_bfloat16 *norm_w, *wlast;
    const float *pre_inj, *rms_buf, *ref_m, *ref_inv_rms;
    int *own_sk, *n_own;
    float *base_dot, *v_own, *u_part;
    int npb_eff;
};
// Stage 1: zero active send_slot (npb_eff * TOPK) and compact owned active (d, k). grid 1, block 512
__global__ void __launch_bounds__(512) k_ref_compact_own_b(RefScoreBatchArgs a)
{
    __shared__ uint8_t s_own[KB_MAX * TOPK];
    const u64 step = *a.stepp;
    const int t = threadIdx.x;
    const int npb_z = a.npb_eff > 0 ? a.npb_eff : N_PREDS_B;
    float* dst = reinterpret_cast<float*>(glue::send_slot(a.f, step, a.c));
    for (int i = t; i < npb_z * TOPK; i += 512) dst[i] = 0.f;
    const int n_sk = a.meta[2] * TOPK;
    for (int i = t; i < KB_MAX * TOPK; i += 512)
    {
        if (i < n_sk)
        {
            const int cid = a.cand_id[i];
            s_own[i] = (cid >= a.vlo && cid < a.vlo + a.vn) ? 1 : 0;
        }
        else s_own[i] = 0;
    }
    __syncthreads();
    if (t == 0)
    {
        int cnt = 0;
        for (int i = 0; i < n_sk; ++i)
            if (s_own[i]) a.own_sk[cnt++] = i;
        *a.n_own = cnt;
    }
    __threadfence_system();
}
// Stage 2: grid KB_MAX*TOPK, block 256
__global__ void __launch_bounds__(256) k_ref_dequant_own_b(RefScoreBatchArgs a)
{
    __shared__ float s_v[HID];
    __shared__ float sh[8];
    const int idx = blockIdx.x, t = threadIdx.x;
    if (idx >= *a.n_own) return;
    const int sk = a.own_sk[idx], d = sk / TOPK, cid = a.cand_id[sk];
    dequant_lm_head_row(a.lm_head_p, a.lm_head_rscale, a.lm_head_codec, cid - a.vlo, a.norm_w, s_v);
    __syncthreads();
    const float* pi = a.pre_inj + (size_t)a.d_row[d] * HID;
    float* vo = a.v_own + (size_t)idx * HID;
    float bacc = 0.f;
    for (int h = t; h < HID; h += 256)
    {
        const float vh = s_v[h];
        vo[h] = vh;
        bacc += pi[h] * vh;
    }
    const float bd = block_sum256(bacc, sh);
    if (t == 0) a.base_dot[idx] = bd;
}
// Stage 3: grid (CODE_R / 64, (KB_MAX*TOPK + 31) / 32, 4), block 128
__global__ void __launch_bounds__(128) k_ref_u_gemm_b(RefScoreBatchArgs a)
{
    using namespace nvcuda;
    const int n_own = *a.n_own;
    const int m0 = blockIdx.y * 32;
    if (m0 >= n_own) return;
    const int m_cnt = min(32, n_own - m0);
    const bool has1 = (m_cnt > 16);
    const int t = threadIdx.x, w = t >> 5, l = t & 31, sp = blockIdx.z;
    const int n0 = blockIdx.x * 64;
    const int h0 = sp * (HID / 4), h1 = h0 + (HID / 4);
    __shared__ float s_v[32][32];
    __shared__ float s_w[32][64];
    __shared__ float s_c[4][256];
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> af0, af1;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf0, cf1;
    wmma::fill_fragment(cf0, 0.f);
    wmma::fill_fragment(cf1, 0.f);
    for (int hb = h0; hb < h1; hb += 32)
    {
        #pragma unroll
        for (int ii = t; ii < 256; ii += 128)
        {
            const int m = ii >> 3, dh4 = (ii & 7) << 2;
            const float4 v4 = (m < m_cnt)
                ? *reinterpret_cast<const float4*>(a.v_own + (size_t)(m0 + m) * HID + hb + dh4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&s_v[m][dh4]) = v4;
        }
        #pragma unroll
        for (int ii = t; ii < 256; ii += 128)
        {
            const int dh = ii >> 3, ci8 = (ii & 7) << 3;
            const uint4 raw = *reinterpret_cast<const uint4*>(a.wlast + (size_t)(hb + dh) * CODE_R + n0 + ci8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            *reinterpret_cast<float4*>(&s_w[dh][ci8])     = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(&s_w[dh][ci8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k += 8)
        {
            wmma::load_matrix_sync(bf, &s_w[k][w * 16], 64);
            wmma::load_matrix_sync(af0, &s_v[0][k], 32);
            wmma::mma_sync(cf0, af0, bf, cf0);
            if (has1)
            {
                wmma::load_matrix_sync(af1, &s_v[16][k], 32);
                wmma::mma_sync(cf1, af1, bf, cf1);
            }
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s_c[w], cf0, 16, wmma::mem_row_major);
    __syncwarp();
    for (int ii = l; ii < 256; ii += 32)
    {
        const int m = ii >> 4, c = ii & 15;
        if (m < m_cnt) a.u_part[((size_t)sp * (KB_MAX * TOPK) + (m0 + m)) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
    }
    if (has1)
    {
        __syncwarp();
        wmma::store_matrix_sync(s_c[w], cf1, 16, wmma::mem_row_major);
        __syncwarp();
        for (int ii = l; ii < 256; ii += 32)
        {
            const int m = (ii >> 4) + 16, c = ii & 15;
            if (m < m_cnt) a.u_part[((size_t)sp * (KB_MAX * TOPK) + (m0 + m)) * CODE_R + n0 + w * 16 + c] = s_c[w][ii];
        }
    }
}
// Stage 4: grid KB_MAX*TOPK, block 256
__global__ void __launch_bounds__(256) k_ref_score_pub_b(RefScoreBatchArgs a)
{
    __shared__ float sh[8];
    const u64 step = *a.stepp;
    const int idx = blockIdx.x, t = threadIdx.x;
    if (idx < *a.n_own)
    {
        const int sk = a.own_sk[idx], d = sk / TOPK, k = sk % TOPK;
        const int n_p = a.d_is_first[d] ? 1 : TOPK;
        const int idx0 = a.d_pred0[d];
        float u0 = 0.f, u1 = 0.f;
        #pragma unroll
        for (int sp = 0; sp < 4; ++sp)
        {
            const float* up = a.u_part + ((size_t)sp * (KB_MAX * TOPK) + idx) * CODE_R;
            u0 += up[2 * t];
            u1 += up[2 * t + 1];
        }
        const float bd = a.base_dot[idx], rms_p = a.rms_buf[a.d_row[d]];
        float* dst = reinterpret_cast<float*>(glue::send_slot(a.f, step, a.c));
        for (int p = 0; p < n_p; ++p)
        {
            const float2 mp2 = reinterpret_cast<const float2*>(a.ref_m + (size_t)(idx0 + p) * CODE_R)[t];
            const float ddot = block_sum256(u0 * mp2.x + u1 * mp2.y, sh);
            if (t == 0)
                dst[(size_t)(idx0 + p) * TOPK + k] = (bd + rms_p * ddot) * a.ref_inv_rms[idx0 + p];
        }
    }
    __syncthreads();
    glue::publish(a.f, a.c, g6::coll_seq(step, a.c, a.f.ncoll), a.ticket);
}

// Parallel multi-session walk: grid 1, block 256 (8 warps = 1 warp per session si=0..S-1).
struct RefWalkBatchArgs
{
    g6::FabricDev f;
    const u64* stepp;
    int c;
    const int *meta, *cand_id, *d_row, *d_pred0, *tok;
    const float *cand_l, *lse_tail;
    float full_lp_w, lp_temp, disagree_pen, bb_blend, ent_w, markov_w;
    const glue::SampleRow* srow;
    DspBatchOut* out;
    bool refine;
    int npb_eff;
};
__global__ void __launch_bounds__(256) k_ref_walk_batch(RefWalkBatchArgs a)
{
    const u64 step = *a.stepp;
    const int t = threadIdx.x, si = t >> 5, l = t & 31;
    const int npb_w = a.npb_eff > 0 ? a.npb_eff : N_PREDS_B;
    if (a.refine && si == 0)
        glue::wait_peers(a.f, step, a.c, g6::coll_seq(step, a.c, a.f.ncoll), (size_t)npb_w * TOPK * 4, ERR);
    __syncthreads();
    const int S = a.meta[0], bs = a.meta[1];
    __shared__ float s_sc[SMAX][TOPK];
    __shared__ int s_bk[SMAX];
    if (si < S)
    {
        if (l == 0)
        {
            a.out->tok[si * B] = a.tok[si * bs];
            a.out->lp[si * B] = 0.f;
            s_bk[si] = 0;
        }
        __syncwarp();
        float prev_miss = 0.f;
        const int ks = bs - 1;
        for (int ls = 0; ls < ks; ++ls)
        {
            const int d = si * ks + ls;
            const int pidx = a.d_pred0[d] + (ls == 0 ? 0 : s_bk[si]);
            if (l < TOPK)
            {
                float sc = 0.f;
                if (a.refine)
                {
                    for (int p = 0; p < a.f.nr; ++p)
                        sc += __ldcv(reinterpret_cast<const float*>(glue::peer_slot(a.f, step, a.c, p)) + (size_t)pidx * TOPK + l);
                }
                else sc = a.cand_l[(size_t)d * TOPK + l];
                s_sc[si][l] = sc;
            }
            __syncwarp();
            if (l == 0)
            {
                const int row = a.d_row[d];
                const glue::SampleRow sr = a.srow[row];
                float best = -INFINITY;
                int bk = 0;
                for (int k = 0; k < TOPK; ++k)
                {
                    const int cid = a.cand_id[(size_t)d * TOPK + k];
                    const float v = sr.inv_temp == 0.f ? s_sc[si][k] : s_sc[si][k] * sr.inv_temp + glue::gumbel(sr, cid);
                    if (v > best || (v == best && cid < a.cand_id[(size_t)d * TOPK + bk])) { best = v; bk = k; }
                }
                const float inv_lt = (a.lp_temp > 0.f && a.lp_temp != 1.f) ? (1.f / a.lp_temp) : 1.f;
                float mx = -INFINITY, z = 0.f;
                for (int k = 0; k < TOPK; ++k) mx = fmaxf(mx, s_sc[si][k] * inv_lt);
                for (int k = 0; k < TOPK; ++k) z += expf(s_sc[si][k] * inv_lt - mx);
                float lp_val = s_sc[si][bk] * inv_lt - mx - logf(z);
                if (a.disagree_pen > 1.f && a.refine)
                {
                    int bb_bk = 0;
                    float bb_mx = a.cand_l[(size_t)d * TOPK];
                    for (int k = 1; k < TOPK; ++k)
                    {
                        const float cv = a.cand_l[(size_t)d * TOPK + k];
                        if (cv > bb_mx || (cv == bb_mx && a.cand_id[(size_t)d * TOPK + k] < a.cand_id[(size_t)d * TOPK + bb_bk]))
                        { bb_mx = cv; bb_bk = k; }
                    }
                    if (bk != bb_bk)
                    {
                        const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                        lp_val = logf(p / (p + (1.f - p) * a.disagree_pen));
                    }
                }
                if (a.lse_tail && a.full_lp_w > 0.f)
                {
                    const float lt = a.lse_tail[d];
                    if (isfinite(lt))
                    {
                        float mx0 = -INFINITY, zb = 0.f;
                        for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)d * TOPK + k]);
                        for (int k = 0; k < TOPK; ++k) zb += expf(a.cand_l[(size_t)d * TOPK + k] - mx0);
                        if (zb > 0.f) lp_val -= a.full_lp_w * log1pf(expf(fminf(lt - mx0, 40.f)) / zb);
                    }
                }
                if (a.bb_blend > 0.f && a.refine)
                {
                    float mx_bb = -INFINITY, zb_bb = 0.f;
                    for (int k = 0; k < TOPK; ++k) mx_bb = fmaxf(mx_bb, a.cand_l[(size_t)d * TOPK + k] * inv_lt);
                    for (int k = 0; k < TOPK; ++k) zb_bb += expf(a.cand_l[(size_t)d * TOPK + k] * inv_lt - mx_bb);
                    float bb_lp = a.cand_l[(size_t)d * TOPK + bk] * inv_lt - mx_bb - logf(zb_bb);
                    if (a.lse_tail)
                    {
                        const float lt = a.lse_tail[d];
                        if (isfinite(lt))
                        {
                            float mx0 = -INFINITY, z0 = 0.f;
                            for (int k = 0; k < TOPK; ++k) mx0 = fmaxf(mx0, a.cand_l[(size_t)d * TOPK + k]);
                            for (int k = 0; k < TOPK; ++k) z0 += expf(a.cand_l[(size_t)d * TOPK + k] - mx0);
                            if (z0 > 0.f) bb_lp -= log1pf(expf(fminf(lt - mx0, 40.f)) / z0);
                        }
                    }
                    lp_val = (1.f - a.bb_blend) * lp_val + a.bb_blend * bb_lp;
                }
                if (a.ent_w > 0.f)
                {
                    float ent = 0.f;
                    for (int k = 0; k < TOPK; ++k)
                    {
                        const float pk = expf(s_sc[si][k] * inv_lt - mx) / z;
                        if (pk > 1e-9f) ent -= pk * logf(pk);
                    }
                    const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                    lp_val = logf(p / (p + (1.f - p) * expf(a.ent_w * ent)));
                }
                if (a.markov_w > 0.f && ls > 0)
                {
                    const float p = fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                    lp_val = logf(p / (p + (1.f - p) * (1.f + a.markov_w * prev_miss)));
                }
                prev_miss = 1.f - fminf(fmaxf(expf(lp_val), 1e-6f), 1.f - 1e-6f);
                a.out->tok[si * B + 1 + ls] = a.cand_id[(size_t)d * TOPK + bk];
                a.out->lp[si * B + 1 + ls] = lp_val;
                s_bk[si] = bk;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    if (t == 0) __threadfence_system();
}

// Fill steps (prompt context from shared pf_feat, 16 rows per fill step)
__global__ void __launch_bounds__(128) k_fill_put(const __half* pf, const int* cell, int s, g6::FabricDev f, const u64* stepp, unsigned* ticket)
{
    const u64 step = *stepp;
    const int row0 = cell[C_POS0] - cell[C_LO], rows = cell[C_ROWS];
    constexpr int R16 = HID * 2 / 16;
    uint4* dst = reinterpret_cast<uint4*>(glue::send_slot(f, step, s));
    for (int i = threadIdx.x; i < B * R16; i += 128)
    {
        const int r = i / R16;
        dst[i] = r < rows ? reinterpret_cast<const uint4*>(pf + ((size_t)(row0 + r) * NT + s) * HID)[i % R16] : make_uint4(0u, 0u, 0u, 0u);
    }
    glue::publish(f, s, g6::coll_seq(step, s, f.ncoll), ticket);
}

__global__ void __launch_bounds__(256) k_fill_get(g6::FabricDev f, const u64* stepp, __half* feat)
{
    const u64 step = *stepp;
    const int r = blockIdx.y, s = blockIdx.z, c = blockIdx.x * 256 + threadIdx.x;
    float v = 0.f;
    for (int p = 0; p < f.nr; ++p)
        v += __half2float(__ushort_as_half(__ldcv(reinterpret_cast<const unsigned short*>(glue::peer_slot(f, step, s, p)) + (size_t)r * HID + c)));
    feat[((size_t)r * NT + s) * HID + c] = __float2half_rn(v);
}

// Fast BF=64 double-half pipelined prompt-fill kernels (2 halves x 32 rows across 10 tap + 2 fc collectives).
// Half 0 (c=0..4 -> c=10) overlaps RDMA with Half 1 (c=5..9 -> c=11); 100% bit-exact match with B=16 fill.
__global__ void __launch_bounds__(256) k_fill_copy32(const __half* pf, const int* cell, int h, g6::FabricDev f, const u64* stepp)
{
    const u64 step = *stepp;
    const int s = blockIdx.y, c = h * NT + s;
    const int row0 = cell[C_POS0] - cell[C_LO], rows = cell[C_ROWS];
    constexpr int R16 = HID * 2 / 16;
    uint4* dst = reinterpret_cast<uint4*>(glue::send_slot(f, step, c));
    for (int i = blockIdx.x * 256 + threadIdx.x; i < BF_H * R16; i += gridDim.x * 256)
    {
        const int r_loc = i / R16, r = h * BF_H + r_loc;
        dst[i] = r < rows ? reinterpret_cast<const uint4*>(pf + ((size_t)(row0 + r) * NT + s) * HID)[i % R16] : make_uint4(0u, 0u, 0u, 0u);
    }
}

__global__ void __launch_bounds__(32) k_fill_pub32(int h, g6::FabricDev f, const u64* stepp)
{
    const int c = h * NT + blockIdx.x;
    const u64 step = *stepp;
    glue::publish_after(f, c, g6::coll_seq(step, c, f.ncoll));
}

__global__ void __launch_bounds__(256) k_fill_get32(g6::FabricDev f, const u64* stepp, int h, __half* feat)
{
    const u64 step = *stepp;
    const int r_loc = blockIdx.y, s = blockIdx.z, col = blockIdx.x * 256 + threadIdx.x;
    const int c = h * NT + s;
    float v = 0.f;
    for (int p = 0; p < f.nr; ++p)
        v += __half2float(__ushort_as_half(__ldcv(reinterpret_cast<const unsigned short*>(glue::peer_slot(f, step, c, p)) + (size_t)r_loc * HID + col)));
    feat[((size_t)r_loc * NT + s) * HID + col] = __float2half_rn(v);
}

}   // namespace dspk

// ---------------------------------------------------------------- metadata & build
struct DspMeta
{
    int mask_id = 0, nr = 0, block = 0, layers = 0, window = 0;
    int tl[dsp::NT] = {};
    float theta = 0.f, eps = 0.f, br_eps = 1e-6f;
    int code_size = 0, code_rank = 0, refine_topk = 0, flags = 0;
};

inline DspMeta dsp_read_meta(const Find& find)
{
    const TensorRef t = find("D.meta");
    if (!t.p || t.nd != 1 || t.shape[0] != 13 + dsp::NT)
        die("dspine pack: D.meta missing or wrong length (want " + std::to_string(13 + dsp::NT) + ")");
    std::vector<int> v(t.shape[0]);
    G6RT_CK(cudaMemcpy(v.data(), t.p, v.size() * 4, cudaMemcpyDeviceToHost));
    DspMeta m;
    m.mask_id = v[0]; m.nr = v[1]; m.block = v[2]; m.layers = v[3]; m.window = v[4];
    for (int i = 0; i < dsp::NT; ++i) m.tl[i] = v[5 + i];
    const int* w = v.data() + 5 + dsp::NT;
    m.theta = (float)w[0];
    memcpy(&m.eps, &w[1], 4);
    m.code_size = w[2]; m.code_rank = w[3]; m.refine_topk = w[4];
    memcpy(&m.br_eps, &w[5], 4);
    m.flags = w[6];
    if (m.mask_id < 0 || m.mask_id >= glue::VOCAB) die("dspine pack: mask_id out of vocabulary");
    return m;
}

// Build DSpine runtime. Pass shared_feat / shared_pf from Dfl when running in tandem (zero duplicate tap RAM!).
inline void dsp_build(Dsp& D, const Model& main, const Find& find, const DspMeta& meta, const g6::FabricDev& f,
                      u64* stepp, cudaStream_t st, bool pf = false, __half* shared_feat = nullptr, __half* shared_pf = nullptr,
                      int nrings = 1, int conc_max = 0)
{
    using namespace dsp;
    static_assert(B <= MX, "DSpine B=16 requires MX >= 16 (DEC_S2 build)");
    if (!OK_NR) die("dspine: requires NKV % NR == 0 (TP=1/2/4/8)");
    if (meta.nr != g6nr::NR || (meta.block != B && meta.block != 8) || meta.layers < 1 || meta.layers > L_MAX || meta.window != WIN)
        die("dspine pack: incompatible ranks/block/layers/window");
    if (meta.code_size != CODE_C || meta.code_rank != CODE_R || (meta.refine_topk != 0 && meta.refine_topk != TOPK))
        die("dspine pack: incompatible bridge code_size/code_rank/refine_topk");
    D.nl = meta.layers;
    const int nc = 2 * D.nl + 3;
    if (f.ncoll < nc || f.stride < (size_t)B * HID * 2 + 8)
        die("dspine fabric: need at least " + std::to_string(nc) + " collectives and " + std::to_string((size_t)B * HID * 2 + 8) + " B slots");
    D.rank = main.rank; D.f = f; D.stepp = stepp;
    D.refine = (meta.flags & 2) != 0 && meta.refine_topk == TOPK;
    D.has_conv = (meta.flags & 4) != 0;
    D.mask_id = meta.mask_id; D.theta = meta.theta; D.eps = meta.eps; D.br_eps = meta.br_eps;
    for (int i = 0; i < NT; ++i) D.tlayer[i] = meta.tl[i];
    D.emb = main.emb;
    D.tickets = dmalloc<unsigned>(nc);
    D.agree_d = dmalloc<u64>(2);
    G6RT_CK(cudaMallocHost(&D.agree_h, 2 * sizeof(u64)));
    D.cell = dmalloc<int>(C_N);
    D.tok = dmalloc<int>(B);
    D.qpos = dmalloc<int>(B);
    D.srow = dmalloc<glue::SampleRow>(B);

    const int ntiles = g6mx::tiles(B); // 2 for B = 16
    auto frag = [&](int k) { return dmalloc<u32>((size_t)ntiles * (k / 16) * 64); };
    D.nrings = std::max(1, nrings);
    D.conc_max = conc_max >= 2 ? std::min(conc_max, SMAX) : 0;
    D.ring_lstride = (size_t)D.nl * NKR * RING * HD;
    if (shared_feat) { D.feat = shared_feat; D.owns_feat = false; }
    else { D.feat = dmalloc<__half>((size_t)(D.conc_max >= 2 ? MB : B) * NT * HID); D.owns_feat = true; }
    if (shared_pf) { D.pf_feat = shared_pf; D.owns_pf = false; }
    else if (pf) { D.pf_feat = dmalloc<__half>((size_t)WIN * NT * HID); D.owns_pf = true; }

    auto need_bf = [&](const std::string& name) { return find(name).shape[2] != 528; };
    const bool bf_feat = need_bf("D.fc.gv");
    bool bf_ctxn = false, bf_x = false, bf_xc = false, bf_ao = false, bf_act = false, bf_br = false;
    for (int j = 0; j < D.nl; ++j)
    {
        const std::string p_ = "D" + std::to_string(j) + ".";
        const bool kv_bf = need_bf(p_ + "kv.gv"), q_bf = need_bf(p_ + "q.gv"), gu_bf = need_bf(p_ + "gu.gv");
        bf_ctxn |= kv_bf;
        bf_ao |= need_bf(p_ + "o.gv");
        bf_act |= need_bf(p_ + "down.gv");
        bf_br |= need_bf(p_ + "write.gv");
        bf_x |= need_bf(p_ + "read.gv");
        if (D.has_conv) { bf_x |= need_bf(p_ + "aconv.gv") || need_bf(p_ + "mconv.gv"); bf_xc |= q_bf || kv_bf || gu_bf; }
        else bf_x |= q_bf || kv_bf || gu_bf;
    }
    D.xf_feat = frag(NT * HID); D.xb_feat = bf_feat ? frag(NT * HID) : nullptr;
    D.fco = dmalloc<float>((size_t)B * NFR);
    D.ctxn = dmalloc<__half>((size_t)B * HID);
    D.xf_ctxn = frag(HID); D.xb_ctxn = bf_ctxn ? frag(HID) : nullptr;
    D.kvc = dmalloc<__half>((size_t)D.nl * B * 2 * NKR * HD);
    D.kring = dmalloc<__half>((size_t)D.nrings * D.ring_lstride);
    D.vring = dmalloc<__half>((size_t)D.nrings * D.ring_lstride);
    D.resid = dmalloc<float>((size_t)B * HID);
    D.pre_inj = dmalloc<float>((size_t)B * HID);
    D.rms_buf = dmalloc<float>(B);
    D.norm2_pre = dmalloc<float>(B);
    D.x = dmalloc<__half>((size_t)B * HID);
    D.x_br = dmalloc<__half>((size_t)B * HID);
    D.xf_x = frag(HID); D.xb_x = bf_x ? frag(HID) : nullptr;
    if (D.has_conv) { D.xc = dmalloc<__half>((size_t)B * HID); D.xf_xc = frag(HID); D.xb_xc = bf_xc ? frag(HID) : nullptr; D.dlt_a = dmalloc<float>((size_t)B * CPO); D.dlt_m = dmalloc<float>((size_t)B * CPO); }
    D.q = dmalloc<__half>((size_t)B * NHR * HD);
    D.kvq = dmalloc<__half>((size_t)B * 2 * NKR * HD);
    D.qf = dmalloc<float>((size_t)B * NHR * HD);
    D.apart = dmalloc<float>((size_t)NHR * SPLIT * B * (HD + 4));
    D.ao = dmalloc<__half>((size_t)B * NHR * HD);
    D.xf_ao = frag(NHR * HD); D.xb_ao = bf_ao ? frag(NHR * HD) : nullptr;
    D.part = dmalloc<uint16_t>((size_t)B * HID);
    D.guo = dmalloc<__half>((size_t)B * 2 * NIR);
    D.act = dmalloc<__half>((size_t)B * NIR);
    D.xf_act = frag(NIR); D.xb_act = bf_act ? frag(NIR) : nullptr;
    D.br_read = dmalloc<float>((size_t)B * CODE_C);
    D.br_feat = dmalloc<float>((size_t)B * CODE_C);
    D.br_gm = dmalloc<__half>((size_t)B * CODE_R);
    D.xf_br = frag(CODE_R); D.xb_br = bf_br ? frag(CODE_R) : nullptr;
    D.br_delta = dmalloc<float>((size_t)B * HID);
    D.g_wlast = dmalloc<float>((size_t)CODE_R * CODE_R);
    D.g_wlast_bf = dmalloc<__nv_bfloat16>((size_t)CODE_R * CODE_R);
    D.cand_id = dmalloc<int>((size_t)K * TOPK);
    D.cand_l = dmalloc<float>((size_t)K * TOPK);
    D.lse_tail = dmalloc<float>(K);
    D.wt_pre = dmalloc<float>((size_t)K * CODE_R);
    D.gq_recv = dmalloc<float>((size_t)K * CODE_R);
    D.ref_m = dmalloc<float>((size_t)N_PREDS * CODE_R);
    D.ref_inv_rms = dmalloc<float>(N_PREDS);
    D.wt_part = dmalloc<float>((size_t)16 * K * CODE_R);
    D.ref_gm = dmalloc<float>((size_t)N_PREDS * CODE_R);
    D.ref_own_sk = dmalloc<int>(K * TOPK);
    D.ref_n_own = dmalloc<int>(1);
    D.ref_base_dot = dmalloc<float>(K * TOPK);
    D.ref_v_own = dmalloc<float>((size_t)K * TOPK * HID);
    D.ref_u_part = dmalloc<float>((size_t)4 * K * TOPK * CODE_R);
    D.xf_head = frag(HID);
    D.vlo = main.vlo; D.vn = main.vn;
    D.hlog = dmalloc<float>((size_t)B * D.vn);
    D.tok_out = dmalloc<int>(B);
    D.lp = dmalloc<float>(B);
    D.topp_miss = dmalloc<unsigned>(1);

    auto gv = [&](const std::string& name, int tpc, int ks, const u32* xf, const u32* xb, void* y, int odt, int K_, int O_, bind::Gv& g) {
        const TensorRef t = find(name);
        if (!t.p) die("dspine pack has no " + name);
        if (t.nd != 3 || (t.shape[2] != 528 && t.shape[2] != 512)) die("dspine pack: " + name + " is not a GEMV record");
        const int codec = t.shape[2] == 528 ? bind::MXFP8 : bind::BF16W;
        if (const char* e = bind::make_gv(as_bind(t), codec, tpc, ks, B, codec == bind::BF16W ? xb : xf, y, odt, g)) die(name + ": " + e);
        if (g.K != K_ || g.O != O_) die("dspine pack: " + name + " shape mismatch");
    };
    auto vec = [&](const std::string& name, long long n) {
        const TensorRef t = find(name);
        if (!t.p || !t.bf16) die("dspine pack has no BF16 " + name);
        long long c = 1;
        for (int i = 0; i < t.nd; ++i) c *= t.shape[i];
        if (c != n) die("dspine pack: " + name + " has " + std::to_string(c) + " values, want " + std::to_string(n));
        return static_cast<const __nv_bfloat16*>(t.p);
    };

    gv("D.fc.gv", 1, 16, D.xf_feat, D.xb_feat, D.fco, gv::O_F32, NT * HID, NFR, D.fc);
    D.hnorm = vec("D.hidden_norm", HID);
    D.norm = vec("D.norm", HID);
    for (int j = 0; j < D.nl; ++j)
    {
        DspLayer& y = D.ly[j];
        const std::string p = "D" + std::to_string(j) + ".";
        gv(p + "kv.gv", 1, 16, D.xf_ctxn, D.xb_ctxn, D.kvc + (size_t)j * B * 2 * NKR * HD, gv::O_F16, HID, 2 * NKR * HD, y.kvc);
        const u32* qxf = D.has_conv ? D.xf_xc : D.xf_x;
        const u32* qxb = D.has_conv ? D.xb_xc : D.xb_x;
        if (D.has_conv)
        {
            gv(p + "aconv.gv", 1, 16, D.xf_x, D.xb_x, D.dlt_a, gv::O_F32, HID, CPO, y.ac);
            gv(p + "mconv.gv", 1, 16, D.xf_x, D.xb_x, D.dlt_m, gv::O_F32, HID, CPO, y.mc);
            y.abase = vec(p + "aconv.base", 4 * HID);
            y.mbase = vec(p + "mconv.base", 4 * HID);
        }
        gv(p + "q.gv", 1, 16, qxf, qxb, D.q, gv::O_F16, HID, NHR * HD, y.q);
        gv(p + "kv.gv", 1, 16, qxf, qxb, D.kvq, gv::O_F16, HID, 2 * NKR * HD, y.kv);
        gv(p + "o.gv", 2, 8, D.xf_ao, D.xb_ao, D.part, gv::O_BF16, NHR * HD, HID, y.o);
        gv(p + "gu.gv", 2, 16, qxf, qxb, D.guo, gv::O_F16, HID, 2 * NIR, y.gu);
        gv(p + "down.gv", 2, 16, D.xf_act, D.xb_act, D.part, gv::O_BF16, NIR, HID, y.down);
        gv(p + "read.gv", 1, 16, D.xf_x, D.xb_x, D.br_read, gv::O_F32, HID, CODE_C, y.read);
        gv(p + "write.gv", 2, 8, D.xf_br, D.xb_br, D.br_delta, gv::O_F32, CODE_R, HID, y.write);
        y.in_norm = vec(p + "in_norm", HID);
        y.post_norm = vec(p + "post_norm", HID);
        y.q_norm = vec(p + "q_norm", HD);
        y.k_norm = vec(p + "k_norm", HD);
    }
    D.br_gq = vec("D.br.gq", (long long)CODE_R * CODE_C);
    D.br_gp = vec("D.br.gp", (long long)CODE_R * CODE_C);
    D.br_prev = vec("D.br.prev", (long long)CODE_R * CODE_C);
    D.br_gb = vec("D.br.gate_bias", CODE_R);
    D.br_wlast = vec("D.br.w_last", (long long)HID * CODE_R);
    D.br_cb = vec("D.br.codebook", (long long)glue::VOCAB * CODE_C);

    // Precompute G_wlast = W_last^T @ W_last [CODE_R][CODE_R] once
    dspk::k_precompute_gram<<<dim3(CODE_R / 16, CODE_R / 16), dim3(16, 16), 0, st>>>(D.br_wlast, D.g_wlast, D.g_wlast_bf);

#ifdef DEC_SLOT
    // Bit-exact DEC_SLOT direct-to-fabric for all 12 o_proj / down_proj GEMVs (eliminates 12x k_put_publish copies)
    if (D.f.send && D.f.nr > 1)
    {
        auto dslot_for = [&](int c) {
            dslot::Slot q;
            q.send = D.f.send; q.bell = D.f.doorbell; q.stepp = D.stepp;
            q.half = g6::fab_slot_base(D.f, D.f.ncoll); q.off = g6::fab_slot_base(D.f, c);
            q.ncoll = D.f.ncoll; q.c = c; q.ticket = D.tickets + c; q.xt = D.f.xt;
            return q;
        };
        for (int j = 0; j < D.nl; ++j)
        {
            D.ly[j].o.slot = dslot_for(1 + 2 * j);
            D.ly[j].down.slot = dslot_for(2 + 2 * j);
        }
    }
#endif

    // Aux stream + events for CUDA-graph parallel fork-join (attn q||kv+k_kv across all layers & exact refinement DAG)
    {
        G6RT_CK(cudaStreamCreateWithFlags(&D.ref_st, cudaStreamNonBlocking));
        G6RT_CK(cudaEventCreateWithFlags(&D.ref_fork, cudaEventDisableTiming));
        G6RT_CK(cudaEventCreateWithFlags(&D.ref_join, cudaEventDisableTiming));
    }

    // Fast BF=64 double-half pipelined prompt fill (zero extra weight RAM, zero extra fabric RAM, ~6.9 MiB scratch)
    D.fill_b = (D.pf_feat && D.f.send && D.f.ncoll >= 2 * NT + 2 && D.f.stride >= (size_t)BF_H * HID * 2 + 8) ? BF : B;
    if (D.fill_b == BF)
    {
        const int ftiles = g6mx::tiles(BF_H); // 4 for BF_H = 32
        auto ffrag = [&](int k) { return dmalloc<u32>((size_t)ftiles * (k / 16) * 64); };
        D.feat_fill = dmalloc<__half>((size_t)BF_H * NT * HID);
        D.xf_feat_fill = ffrag(NT * HID); D.xb_feat_fill = bf_feat ? ffrag(NT * HID) : nullptr;
        D.fco_fill = dmalloc<float>((size_t)BF * NFR);
        D.ctxn_fill = dmalloc<__half>((size_t)BF_H * HID);
        D.xf_ctxn_fill = ffrag(HID); D.xb_ctxn_fill = bf_ctxn ? ffrag(HID) : nullptr;
        D.kvc_fill = dmalloc<__half>((size_t)D.nl * BF_H * 2 * NKR * HD);
        auto gv_m = [&](const std::string& name, int tpc, int ks, int M_, const u32* xf, const u32* xb, void* y, int odt, int K_, int O_, bind::Gv& g) {
            const TensorRef t = find(name);
            const int codec = t.shape[2] == 528 ? bind::MXFP8 : bind::BF16W;
            if (const char* e = bind::make_gv(as_bind(t), codec, tpc, ks, M_, codec == bind::BF16W ? xb : xf, y, odt, g)) die(name + ": " + e);
            if (g.K != K_ || g.O != O_) die("dspine fill: " + name + " shape mismatch");
        };
        for (int h = 0; h < 2; ++h)
            gv_m("D.fc.gv", 1, 16, BF_H, D.xf_feat_fill, D.xb_feat_fill, D.fco_fill + (size_t)h * BF_H * NFR, gv::O_F32, NT * HID, NFR, D.fc_fill[h]);
        for (int j = 0; j < D.nl; ++j)
            gv_m("D" + std::to_string(j) + ".kv.gv", 1, 16, BF_H, D.xf_ctxn_fill, D.xb_ctxn_fill,
                 D.kvc_fill + (size_t)j * BF_H * 2 * NKR * HD, gv::O_F16, HID, 2 * NKR * HD, D.ly[j].kvc_fill);
    }

    // Target lm_head bound for M = B = 16
    bind::HeadTensors ht = main.head_t;
    ht.eh = bind::Tensor();
    bind::Scratch sc{};
    sc.xf_head = D.xf_head;
    bind::HeadIo io;
    io.h = D.x; io.logits = D.hlog;
    D.lm_head_p = static_cast<const uint8_t*>(ht.lm_head.p);
    D.lm_head_rscale = static_cast<const float*>(ht.lm_head_scale.p);
    D.lm_head_codec = ht.lm_head_scale.p ? bind::FP8R : (ht.lm_head.shape[2] == 528 ? bind::MXFP8 : bind::BF16W);
#if G6_MODEL_FLASH
    {
        D.head = bind::Head();
        D.head.M = B; D.head.vlo = main.vlo; D.head.vn = main.vn;
        if (const char* e = bind::make_gv(ht.lm_head, D.lm_head_codec, 1, 32, B, D.xf_head, D.hlog, gv::O_F32, D.head.lm_head, D.lm_head_rscale))
            die(std::string("dspine head: ") + e);
        bind::Xfrag& x = D.head.xf_h;
        x.on = 1; x.src = D.x; x.ld = HID; x.K = HID; x.M = B;
        (D.lm_head_codec == bind::BF16W ? x.bf16 : x.f16) = D.xf_head;
    }
#else
    if (D.lm_head_codec == bind::BF16W)
    {
        D.head = bind::Head();
        D.head.M = B; D.head.vlo = main.vlo; D.head.vn = main.vn;
        if (const char* e = bind::make_gv(ht.lm_head, bind::BF16W, 1, 32, B, D.xf_head, D.hlog, gv::O_F32, D.head.lm_head))
            die(std::string("dspine head bf16: ") + e);
        bind::Xfrag& x = D.head.xf_h;
        x.on = 1; x.src = D.x; x.ld = HID; x.K = HID; x.M = B; x.bf16 = D.xf_head;
    }
    else
    {
        if (const char* e = bind::make_head(ht, D.rank, B, sc, io, D.head)) die(std::string("dspine head: ") + e);
    }
#endif

    // GR8_S2_DSP_CONC: allocate M=32 batched concurrent scratch & shared-weight GEMV bindings (0 extra weight RAM)
    if (D.conc_max >= 2)
    {
        if (D.f.stride < (size_t)MB * HID * 2 + 8)
            die("dspine conc: drafter fabric slot too small for dsp::MB");
        DspBatch& B_ = D.b;
        B_.on = true;
        B_.meta = dmalloc<int>(5);
        B_.ctx_src = dmalloc<int>(MB); B_.ctx_pos = dmalloc<int>(MB); B_.ctx_ring = dmalloc<int>(MB);
        B_.tok = dmalloc<int>(MB); B_.qpos = dmalloc<int>(MB); B_.row_ring = dmalloc<int>(MB);
        B_.row_q0 = dmalloc<int>(MB); B_.row_lo = dmalloc<int>(MB); B_.row_loc = dmalloc<int>(MB);
        B_.is_anchor = dmalloc<uint8_t>(MB); B_.row_valid = dmalloc<uint8_t>(MB);
        B_.srow = dmalloc<glue::SampleRow>(MB);
        B_.d_row = dmalloc<int>(KB_MAX); B_.d_is_first = dmalloc<int>(KB_MAX);
        B_.d_tok0 = dmalloc<int>(KB_MAX); B_.d_pred0 = dmalloc<int>(KB_MAX);
        B_.p_didx = dmalloc<int>(N_PREDS_B); B_.p_k = dmalloc<int>(N_PREDS_B);

        const int btiles = g6mx::tiles(MB); // 4 for MB=32
        auto bfrag = [&](int k) { return dmalloc<u32>((size_t)btiles * (k / 16) * 64); };
        B_.feat_c = dmalloc<__half>((size_t)MB * NT * HID);
        B_.xf_feat = bfrag(NT * HID); B_.xb_feat = bf_feat ? bfrag(NT * HID) : nullptr;
        B_.fco = dmalloc<float>((size_t)MB * NFR);
        B_.ctxn = dmalloc<__half>((size_t)MB * HID);
        B_.xf_ctxn = bfrag(HID); B_.xb_ctxn = bf_ctxn ? bfrag(HID) : nullptr;
        B_.kvc = dmalloc<__half>((size_t)D.nl * MB * 2 * NKR * HD);
        B_.resid = dmalloc<float>((size_t)MB * HID);
        B_.pre_inj = dmalloc<float>((size_t)MB * HID);
        B_.rms_buf = dmalloc<float>(MB);
        B_.norm2_pre = dmalloc<float>(MB);
        B_.x = dmalloc<__half>((size_t)MB * HID);
        B_.x_br = dmalloc<__half>((size_t)MB * HID);
        B_.xf_x = bfrag(HID); B_.xb_x = bf_x ? bfrag(HID) : nullptr;
        if (D.has_conv)
        {
            B_.xc = dmalloc<__half>((size_t)MB * HID);
            B_.xf_xc = bfrag(HID); B_.xb_xc = bf_xc ? bfrag(HID) : nullptr;
            B_.dlt_a = dmalloc<float>((size_t)MB * CPO);
            B_.dlt_m = dmalloc<float>((size_t)MB * CPO);
        }
        B_.q = dmalloc<__half>((size_t)MB * NHR * HD);
        B_.kvq = dmalloc<__half>((size_t)MB * 2 * NKR * HD);
        B_.qf = dmalloc<float>((size_t)MB * NHR * HD);
        B_.apart = dmalloc<float>((size_t)NHR * SPLIT * MB * (HD + 4));
        B_.ao = dmalloc<__half>((size_t)MB * NHR * HD);
        B_.xf_ao = bfrag(NHR * HD); B_.xb_ao = bf_ao ? bfrag(NHR * HD) : nullptr;
        B_.part = dmalloc<uint16_t>((size_t)MB * HID);
        B_.guo = dmalloc<__half>((size_t)MB * 2 * NIR);
        B_.act = dmalloc<__half>((size_t)MB * NIR);
        B_.xf_act = bfrag(NIR); B_.xb_act = bf_act ? bfrag(NIR) : nullptr;
        B_.br_read = dmalloc<float>((size_t)MB * CODE_C);
        B_.br_feat = dmalloc<float>((size_t)MB * CODE_C);
        B_.br_gm = dmalloc<__half>((size_t)MB * CODE_R);
        B_.xf_br = bfrag(CODE_R); B_.xb_br = bf_br ? bfrag(CODE_R) : nullptr;
        B_.br_delta = dmalloc<float>((size_t)MB * HID);
        B_.xf_head = bfrag(HID);
        B_.hlog = dmalloc<float>((size_t)MB * D.vn);
        B_.cand_id = dmalloc<int>((size_t)KB_MAX * TOPK);
        B_.cand_l = dmalloc<float>((size_t)KB_MAX * TOPK);
        B_.lse_tail = dmalloc<float>(KB_MAX);
        B_.wt_pre = dmalloc<float>((size_t)KB_MAX * CODE_R);
        B_.wt_part = dmalloc<float>((size_t)16 * KB_MAX * CODE_R);
        B_.gq_recv = dmalloc<float>((size_t)KB_MAX * CODE_R);
        B_.ref_m = dmalloc<float>((size_t)N_PREDS_B * CODE_R);
        B_.ref_gm = dmalloc<float>((size_t)N_PREDS_B * CODE_R);
        B_.ref_inv_rms = dmalloc<float>(N_PREDS_B);
        B_.ref_own_sk = dmalloc<int>(KB_MAX * TOPK);
        B_.ref_n_own = dmalloc<int>(1);
        B_.ref_base_dot = dmalloc<float>(KB_MAX * TOPK);
        B_.ref_v_own = dmalloc<float>((size_t)KB_MAX * TOPK * HID);
        B_.ref_u_part = dmalloc<float>((size_t)4 * KB_MAX * TOPK * CODE_R);

        auto gvb = [&](const std::string& name, int tpc, int ks, const u32* xf, const u32* xb, void* y, int odt, int K_, int O_, bind::Gv& g) {
            const TensorRef t = find(name);
            const int codec = t.shape[2] == 528 ? bind::MXFP8 : bind::BF16W;
            if (const char* e = bind::make_gv(as_bind(t), codec, tpc, ks, MB, codec == bind::BF16W ? xb : xf, y, odt, g)) die("dspine conc " + name + ": " + e);
            if (g.K != K_ || g.O != O_) die("dspine conc: " + name + " shape mismatch");
        };
        gvb("D.fc.gv", 2, 8, B_.xf_feat, B_.xb_feat, B_.fco, gv::O_F32, NT * HID, NFR, B_.fc);
        for (int j = 0; j < D.nl; ++j)
        {
            DspBatchLayer& y = B_.ly[j];
            const std::string p = "D" + std::to_string(j) + ".";
            gvb(p + "kv.gv", 1, 16, B_.xf_ctxn, B_.xb_ctxn, B_.kvc + (size_t)j * MB * 2 * NKR * HD, gv::O_F16, HID, 2 * NKR * HD, y.kvc);
            const u32* qxf = D.has_conv ? B_.xf_xc : B_.xf_x;
            const u32* qxb = D.has_conv ? B_.xb_xc : B_.xb_x;
            if (D.has_conv)
            {
                gvb(p + "aconv.gv", 2, 8, B_.xf_x, B_.xb_x, B_.dlt_a, gv::O_F32, HID, CPO, y.ac);
                gvb(p + "mconv.gv", 2, 8, B_.xf_x, B_.xb_x, B_.dlt_m, gv::O_F32, HID, CPO, y.mc);
            }
            gvb(p + "q.gv", 2, 8, qxf, qxb, B_.q, gv::O_F16, HID, NHR * HD, y.q);
            gvb(p + "kv.gv", 1, 16, qxf, qxb, B_.kvq, gv::O_F16, HID, 2 * NKR * HD, y.kv);
            gvb(p + "o.gv", 4, 4, B_.xf_ao, B_.xb_ao, B_.part, gv::O_BF16, NHR * HD, HID, y.o);
            gvb(p + "gu.gv", 2, 8, qxf, qxb, B_.guo, gv::O_F16, HID, 2 * NIR, y.gu);
            gvb(p + "down.gv", 2, 4, B_.xf_act, B_.xb_act, B_.part, gv::O_BF16, NIR, HID, y.down);
            gvb(p + "read.gv", 2, 8, B_.xf_x, B_.xb_x, B_.br_read, gv::O_F32, HID, CODE_C, y.read);
            gvb(p + "write.gv", 2, 4, B_.xf_br, B_.xb_br, B_.br_delta, gv::O_F32, CODE_R, HID, y.write);
#ifdef DEC_SLOT
            if (D.f.send && D.f.nr > 1)
            {
                auto dslot_b = [&](int c) {
                    dslot::Slot q;
                    q.send = D.f.send; q.bell = D.f.doorbell; q.stepp = D.stepp;
                    q.half = g6::fab_slot_base(D.f, D.f.ncoll); q.off = g6::fab_slot_base(D.f, c);
                    q.ncoll = D.f.ncoll; q.c = c; q.ticket = D.tickets + c; q.xt = D.f.xt;
                    return q;
                };
                y.o.slot = dslot_b(1 + 2 * j);
                y.down.slot = dslot_b(2 + 2 * j);
            }
#endif
        }
        bind::Scratch scb{};
        scb.xf_head = B_.xf_head;
        bind::HeadIo iob;
        iob.h = B_.x; iob.logits = B_.hlog;
#if G6_MODEL_FLASH
        {
            B_.head = bind::Head();
            B_.head.M = MB; B_.head.vlo = main.vlo; B_.head.vn = main.vn;
            if (const char* e = bind::make_gv(ht.lm_head, D.lm_head_codec, 1, 32, MB, B_.xf_head, B_.hlog, gv::O_F32, B_.head.lm_head, D.lm_head_rscale))
                die(std::string("dspine conc head: ") + e);
            bind::Xfrag& x = B_.head.xf_h;
            x.on = 1; x.src = B_.x; x.ld = HID; x.K = HID; x.M = MB;
            (D.lm_head_codec == bind::BF16W ? x.bf16 : x.f16) = B_.xf_head;
        }
#else
        if (D.lm_head_codec == bind::BF16W)
        {
            B_.head = bind::Head();
            B_.head.M = MB; B_.head.vlo = main.vlo; B_.head.vn = main.vn;
            if (const char* e = bind::make_gv(ht.lm_head, bind::BF16W, 1, 32, MB, B_.xf_head, B_.hlog, gv::O_F32, B_.head.lm_head))
                die(std::string("dspine conc head bf16: ") + e);
            bind::Xfrag& x = B_.head.xf_h;
            x.on = 1; x.src = B_.x; x.ld = HID; x.K = HID; x.M = MB; x.bf16 = B_.xf_head;
        }
        else
        {
            if (const char* e = bind::make_head(ht, D.rank, MB, scb, iob, B_.head)) die(std::string("dspine conc head: ") + e);
        }
#endif
    }

    G6RT_CK(cudaStreamSynchronize(st));
    size_t wb = 0;
    auto gvb = [&](const bind::Gv& g) { wb += bind::gv_bytes(g); };
    gvb(D.fc);
    for (int j = 0; j < D.nl; ++j) { const DspLayer& y = D.ly[j]; gvb(y.kvc); gvb(y.q); gvb(y.o); gvb(y.gu); gvb(y.down); gvb(y.read); gvb(y.write); if (D.has_conv) { gvb(y.ac); gvb(y.mc); } }
    fprintf(stderr, "# rank %d: dspine L=%d B=%d fill_b=%d nrings=%d conc=%d drafter%s%s, records %.3f GB, ring %.1f MB, shared_taps=%d, %s\n",
            D.rank, D.nl, B, D.fill_b, D.nrings, D.conc_max, D.has_conv ? " + causal-conv" : "", D.refine ? " + exact-refine" : " (backbone-only)",
            wb / 1e9, 2.0 * D.nrings * D.nl * NKR * RING * HD * 2 / 1e6, (int)(!D.owns_feat),
            D.fc.codec == bind::MXFP8 ? "MXFP8" : "BF16");
}

// Optional GR8_DSP_HEAD_I4=1: rebind DSpine draft head to INT4 g32 records (reuses D.d.dh_i4 = 0 extra RAM!).
// Exact MXFP8 lm_head_p is kept untouched for top-16 Last-Write Refinement rescoring.
inline void dsp_head_i4(Dsp& D, const uint8_t* rec, int tpc, int ks,
                        const uint8_t* brec = nullptr, int btpc = 0, int bks = 0)
{
    bind::Tensor t;
    t.p = rec; t.nd = 3;
    t.shape[0] = D.vn / 16; t.shape[1] = HID / 32; t.shape[2] = head_i4::I4GR;
    if (const char* e = bind::make_gv(t, bind::INT4, tpc, ks, dsp::B, D.xf_head, D.hlog, gv::O_F32, D.head.lm_head))
        die(std::string("GR8_DSP_HEAD_I4: ") + e);
    if (D.head.lm_head.O != D.vn || D.head.lm_head.K != HID) die("GR8_DSP_HEAD_I4: INT4 head is not this rank's vocab slice");
    D.head.xf_h.f16 = D.xf_head; D.head.xf_h.bf16 = nullptr;
    const int use_bks = (brec && bks > 0) ? bks : ks;
    const int use_btpc = (brec && btpc > 0) ? btpc : tpc;
    if (D.b.on)
    {
        bind::Tensor bt = t;
        if (brec) bt.p = brec;
        if (const char* e = bind::make_gv(bt, bind::INT4, use_btpc, use_bks, dsp::MB, D.b.xf_head, D.b.hlog, gv::O_F32, D.b.head.lm_head))
            die(std::string("GR8_DSP_HEAD_I4 (conc): ") + e);
        D.b.head.xf_h.f16 = D.b.xf_head; D.b.head.xf_h.bf16 = nullptr;
    }
    fprintf(stderr, "# rank %d: GR8_DSP_HEAD_I4: DSpine draft head rebound to INT4 g32 records (solo ks=%d tpc=%d, conc ks=%d tpc=%d)\n",
            D.rank, ks, tpc, use_bks, use_btpc);
}


// Optional DSPINE_HEAD2=1: single-pass split-K=3 2-bit screen (reuses D.d.dh2 = 0 extra weight RAM) + exact MXFP8 top-64 rescore.
inline void dsp_head2(Dsp& D, const uint4* codes, const __half2* scales, cudaStream_t st)
{
    if (!codes || !scales || D.lm_head_codec != bind::MXFP8)
    {
        if (D.rank == 0) fprintf(stderr, "# rank 0: DSPINE_HEAD2 skipped (requires MXFP8 lm_head and GR8_DRAFT_HEAD2=1)\n");
        return;
    }
    constexpr int smem = dsp::K * (head2::K / 3 / 8) * 16; // 61,440 B (60 KB)
    G6RT_CK(cudaFuncSetAttribute(dspk::k_dsp_screen15_split3, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int dev = 0, sms = 0, per = 0;
    G6RT_CK(cudaGetDevice(&dev));
    G6RT_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    G6RT_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dspk::k_dsp_screen15_split3, 256, smem));
    D.h2_grid = std::max(1, std::min((D.vn + 7) / 8, std::max(1, (sms * std::max(1, per)) / 3)));
    D.h2_codes = codes;
    D.h2_scales = scales;
    D.h2_part = dmalloc<float>((size_t)3 * dsp::K * D.vn);
    D.h2_cand = dmalloc<int>((size_t)dsp::K * head2::SL);
    D.h2_cl = dmalloc<float>((size_t)dsp::K * head2::SL);
    D.h2_lse = dmalloc<float2>(dsp::K);
    D.head2_on = true;
    (void)st;
    fprintf(stderr, "# rank %d: DSPINE_HEAD2=1: 2-bit screen split-K=3 (grid %dx3, smem %d B, part %.2f MB) + exact MXFP8 top-%d rescore\n",
            D.rank, D.h2_grid, smem, 3.0 * dsp::K * D.vn * 4.0 / 1e6, head2::SL);
}

// Optional GR8_DSP_BODY_I4=1|2: convert DSpine MXFP8 body GEMVs to INT4 g32 at boot.
//   mode=1 (default selective): attn+mlp (kvc/kv/q/o/gu/down) INT4 g32, keeping fc/conv/bridge MXFP8 (zero tau loss!).
//   mode>=2 (full): all body GEMVs including fc/conv/bridge.
inline void dsp_body_i4(Dsp& D, cudaStream_t st, int mode = 1)
{
    size_t mx = 0, i4 = 0;
    auto cv = [&](bind::Gv& g) {
        if (!g.on || g.codec != bind::MXFP8) return;
        const size_t b = bind::gv_bytes(g), n = gv_to_i4(g, "GR8_DSP_BODY_I4", st);
        if (n) { mx += b; i4 += n; }
    };
    const bool do_fc = (mode == 2 || mode == 4 || mode == 5);
    const bool do_conv = (mode == 2 || mode == 5 || mode == 6);
    const bool do_rw = (mode == 2 || mode == 3);
    if (do_fc) { cv(D.fc); if (D.fill_b == dsp::BF) { cv(D.fc_fill[0]); cv(D.fc_fill[1]); } if (D.b.on) cv(D.b.fc); }
    for (int j = 0; j < D.nl; ++j)
    {
        DspLayer& y = D.ly[j];
        cv(y.kvc); if (D.fill_b == dsp::BF) cv(y.kvc_fill); cv(y.kv); cv(y.q); cv(y.o); cv(y.gu); cv(y.down);
        if (do_rw) { cv(y.read); cv(y.write); }
        if (do_conv && D.has_conv) { cv(y.ac); cv(y.mc); }
        if (D.b.on)
        {
            DspBatchLayer& yb = D.b.ly[j];
            cv(yb.kvc); cv(yb.kv); cv(yb.q); cv(yb.o); cv(yb.gu); cv(yb.down);
            if (do_rw) { cv(yb.read); cv(yb.write); }
            if (do_conv && D.has_conv) { cv(yb.ac); cv(yb.mc); }
        }
    }
    const char* tag = mode == 2 ? "all" : (mode == 3 ? "attn+mlp+rw" : (mode == 4 ? "attn+mlp+fc" : (mode == 5 ? "attn+mlp+fc+conv" : (mode == 6 ? "attn+mlp+conv" : "attn+mlp"))));
    fprintf(stderr, "# rank %d: GR8_DSP_BODY_I4=%d (%s): DSpine body INT4 g32 records, %.1f MB (MXFP8 %.1f MB)\n",
            D.rank, mode, tag, i4 / 1e6, mx / 1e6);
}

inline void dsp_l2pf_init(Dsp& D)
{
    if (D.l2pf_on || D.nl <= 0) return;
    // Internal DSpine RDMA wait TMA L2PF plans (active when GR8_L2PF!=0 && GR8_DSP_FUSE_WAIT=0)
    D.l2p.assign(2 * D.nl + 1, l2pf::Plan{});
    for (const bind::Gv* g : {&D.ly[0].kvc, &D.ly[0].o})
        if (g->on) D.l2p[0].add(l2pf::T_EH, g->w, bind::gv_bytes(*g));
    for (int j = 0; j < D.nl; ++j)
    {
        l2pf::Plan& pa = D.l2p[1 + 2 * j];
        if (D.has_conv && D.ly[j].mc.on) pa.add(l2pf::T_EH, D.ly[j].mc.w, bind::gv_bytes(D.ly[j].mc));
        if (D.ly[j].gu.on) pa.add(l2pf::T_EH, D.ly[j].gu.w, bind::gv_bytes(D.ly[j].gu));
        if (D.ly[j].down.on) pa.add(l2pf::T_EH, D.ly[j].down.w, bind::gv_bytes(D.ly[j].down));

        l2pf::Plan& pm = D.l2p[2 + 2 * j];
        if (D.ly[j].read.on) pm.add(l2pf::T_EH, D.ly[j].read.w, bind::gv_bytes(D.ly[j].read));
        if (D.ly[j].write.on) pm.add(l2pf::T_EH, D.ly[j].write.w, bind::gv_bytes(D.ly[j].write));
        if (j + 1 < D.nl)
        {
            if (D.has_conv && D.ly[j + 1].ac.on) pm.add(l2pf::T_XIN, D.ly[j + 1].ac.w, bind::gv_bytes(D.ly[j + 1].ac));
            if (D.ly[j + 1].q.on) pm.add(l2pf::T_XIN, D.ly[j + 1].q.w, bind::gv_bytes(D.ly[j + 1].q));
            if (D.ly[j + 1].kv.on) pm.add(l2pf::T_XIN, D.ly[j + 1].kv.w, bind::gv_bytes(D.ly[j + 1].kv));
        }
        else if (D.head.lm_head.on)
        {
            pm.add(l2pf::T_XIN, D.head.lm_head.w, bind::gv_bytes(D.head.lm_head));
        }
    }
    D.l2pf_on = true;
}

inline void l2pf_set_dsp_front(Dsp& D)
{
    l2pf::Plan P;
    if (D.fc.on) P.add(l2pf::T_EH, D.fc.w, bind::gv_bytes(D.fc));
    if (D.nl > 0)
    {
        for (const bind::Gv* g : {&D.ly[0].kvc, &D.ly[0].q, &D.ly[0].kv})
            if (g->on) P.add(l2pf::T_XIN, g->w, bind::gv_bytes(*g));
    }
    l2pf::Cfg& c = l2pf::cfg();
    c.dsp_front = P;
    c.dsp_front_on = true;
    dsp_l2pf_init(D);
    size_t n = 0;
    for (int t = 0; t < l2pf::NTG; ++t)
        for (int k = 0; k < 4; ++k) n += P.n[t][k];
    if (D.rank == 0)
        fprintf(stderr, "# rank 0: GR8_MTP_L2PF=%d: main head-merge tails prefetch DSpine front (%.1f MB: fc %.1f, L0), <= %.0f us (internal_l2pf=%d)\n",
                c.mtp, n / 1e6, D.fc.on ? bind::gv_bytes(D.fc) / 1e6 : 0.0, c.mtp_us, (!D.fuse_wait && D.l2pf_on && c.win) ? 1 : 0);
}

// ---------------------------------------------------------------- phases & steps
namespace dspk {
// E6: Cross-rank serving-path draft + K agreement check over fabf collective 0 (16 bytes).
// Each rank publishes its 64-bit FNV-1a hash of (M, tok[0..M-1], pos[0..M-1]) and verifies all NR peers match.
__global__ void __launch_bounds__(32) k_dsp_agree_pub(const u64* h, g6::FabricDev f, u64 step, unsigned* ticket)
{
    if (threadIdx.x == 0)
    {
        uint4* dst = reinterpret_cast<uint4*>(glue::send_slot(f, step, 0));
        const u64 v = h[0];
        *dst = make_uint4((unsigned)(v & 0xffffffffull), (unsigned)(v >> 32), 0x44535041u, 0u);
    }
    __syncwarp();
    glue::publish(f, 0, g6::coll_seq(step, 0, f.ncoll), ticket);
}
__global__ void __launch_bounds__(32) k_dsp_agree_chk(const u64* h, g6::FabricDev f, u64 step)
{
    glue::wait_peers(f, step, 0, g6::coll_seq(step, 0, f.ncoll), 16, dsp::ERR);
    if (threadIdx.x == 0)
    {
        const u64 mine = h[0];
        for (int p = 0; p < f.nr; ++p)
        {
            const uint4* slot = reinterpret_cast<const uint4*>(glue::peer_slot(f, step, 0, p));
            const unsigned lo = __ldcv(&slot->x);
            const unsigned hi = __ldcv(&slot->y);
            const unsigned mg = __ldcv(&slot->z);
            const u64 peer = ((u64)hi << 32) | (u64)lo;
            if (peer != mine || mg != 0x44535041u)
            {
                atomicCAS(f.error, 0u, 0x65AD0001u);
                break;
            }
        }
    }
}
} // namespace dspk

inline bool dsp_agree_check(Dsp& D, g6::Fabric& fabf, u64 step, u64 hash, cudaStream_t st)
{
    D.agree_h[0] = hash;
    D.agree_h[1] = 0;
    G6RT_CK(cudaMemcpyAsync(D.agree_d, D.agree_h, 16, cudaMemcpyHostToDevice, st));
    static const std::vector<uint32_t> sz16 = {16u};
    fabf.enqueue_step(step, sz16);
    dspk::k_dsp_agree_pub<<<1, 32, 0, st>>>(D.agree_d, D.f, step, D.tickets);
    dspk::k_dsp_agree_chk<<<1, 32, 0, st>>>(D.agree_d, D.f, step);
    G6RT_CK(cudaStreamSynchronize(st));
    if (*fabf.dev().error) return false;
    return fabf.wait_proxy_idle();
}

inline void dsp_xfrag_m(const __half* src, int M_, int K_, u32* f16, u32* b16, cudaStream_t st)
{
    bind::Xfrag a;
    a.on = 1; a.src = src; a.ld = K_; a.K = K_; a.M = M_; a.f16 = f16; a.bf16 = b16;
    bind::launch(a, st);
}

inline void dsp_xfrag(const __half* src, int K_, u32* f16, u32* b16, cudaStream_t st)
{
    dsp_xfrag_m(src, dsp::B, K_, f16, b16, st);
}

inline void dsp_put(Dsp& D, int c, cudaStream_t st, bool slotted = false)
{
#ifdef DEC_SLOT
    if (slotted)
    {
#if DEC_SLOT < 2
        k_put_publish<<<1, 128, 0, st>>>(nullptr, D.f, D.stepp, c, 0, D.tickets + c);
#endif
        return;
    }
#else
    (void)slotted;
#endif
    k_put_publish<<<16, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.part), D.f, D.stepp, c, dsp::B * (HID * 2 / 16), D.tickets + c);
}

inline void dsp_l2pf_win(const Dsp& D, int c, size_t bytes, cudaStream_t st, float us_budget = 0.f)
{
    const l2pf::Cfg& g = l2pf::cfg();
    if (D.fuse_wait || !D.l2pf_on || !g.armed || c < 0 || c >= (int)D.l2p.size()) return;
    l2pf::Stop s;
    s.f = D.f; s.c = c; s.payload = bytes; s.stepp = D.stepp;
    const float us = us_budget > 0.f ? us_budget : g.us[l2pf::W_M];
    l2pf::window_us(us, l2pf::T_EH, 140 + c, D.l2p[c], s, st);
}

inline void dsp_wait(Dsp& D, int c, size_t bytes, cudaStream_t st, float us_budget = 0.f)
{
    dsp_l2pf_win(D, c, bytes, st, us_budget);
    glue::k_wait_peers<<<1, 32, 0, st>>>(D.f, D.stepp, c, bytes, dsp::ERR);
}

inline size_t dsp_payload(const Dsp& D, int c)
{
    using namespace dsp;
    if (c == 0) return (size_t)B * NFR * 4;
    if (c == 2 * D.nl + 1) return (size_t)K * (TOPK + ((D.full_lp > 0.f || D.bb_blend > 0.f) ? 1 : 0)) * sizeof(dflk::Cand);
    if (c == 2 * D.nl + 2) return D.refine ? (size_t)N_PREDS * TOPK * 4 : 0;
    return (size_t)B * HID * 2;
}

inline std::vector<uint32_t> dsp_sizes(const Dsp& D, bool query)
{
    std::vector<uint32_t> v;
    const int nc = 2 * D.nl + 3;
    const int n = query ? (D.refine ? nc : nc - 1) : 1;
    for (int c = 0; c < n; ++c) v.push_back((uint32_t)dsp_payload(D, c));
    return v;
}

inline std::vector<uint32_t> dsp_fill_sizes(int fill_b = dsp::B)
{
    if (fill_b == dsp::BF)
    {
        std::vector<uint32_t> v(2 * dsp::NT, (uint32_t)(dsp::BF_H * HID * 2));
        v.push_back((uint32_t)(dsp::BF_H * dsp::NFR * 4));
        v.push_back((uint32_t)(dsp::BF_H * dsp::NFR * 4));
        return v;
    }
    std::vector<uint32_t> v(dsp::NT, (uint32_t)(dsp::B * HID * 2));
    v.push_back((uint32_t)(dsp::B * dsp::NFR * 4));
    return v;
}

inline void dsp_enqueue(g6::Fabric& f, u64 step, const std::vector<uint32_t>& sizes)
{
    f.enqueue_step(step, sizes);
}

inline void dsp_enqueue_skip0(g6::Fabric& f, u64 step, const std::vector<uint32_t>& sizes)
{
    g6::Fabric::Rs rs{};
    rs.skip = 1u;
    f.enqueue_step(step, sizes, rs);
}

inline void dsp_attn_pre(Dsp& D, int j, cudaStream_t st)
{
    using namespace dsp;
    DspLayer& y = D.ly[j];
#ifndef DEC_SLOT
    if (j == 0) dsp_xfrag(D.x, HID, D.xf_x, D.xb_x, st);
#endif
    if (D.has_conv)
    {
        bind::launch(y.ac, st);
        dspk::k_conv_xf<<<dim3(HID / 256, B), 256, 0, st>>>(D.x, D.dlt_a, y.abase, D.xc, D.xf_xc, D.xb_xc);
    }
    // 0-ULP bit-exact CUDA-graph fork-join: overlap y.kv + k_kv(query) on D.ref_st with y.q + k_q (and L0 fc RDMA)
    cudaStream_t bst = D.ref_st ? D.ref_st : st;
    if (D.ref_st)
    {
        G6RT_CK(cudaEventRecord(D.ref_fork, st));
        G6RT_CK(cudaStreamWaitEvent(bst, D.ref_fork, 0));
    }
    bind::launch(y.q, st);
    dspk::k_q<<<B, 128, 0, st>>>(D.q, y.q_norm, D.qpos, D.theta, D.eps, D.qf);
    bind::launch(y.kv, bst);
    dspk::KvArgs ka{};
    ka.src[0] = D.kvq; ka.knorm[0] = y.k_norm;
    ka.kr[0] = D.kring + (size_t)j * NKR * RING * HD; ka.vr[0] = D.vring + (size_t)j * NKR * RING * HD;
    ka.cell = D.cell; ka.qpos = D.qpos; ka.theta = D.theta; ka.eps = D.eps; ka.ctx = 0; ka.lstride = D.ring_lstride;
    dspk::k_kv<<<dim3(B, 1), 128, 0, bst>>>(ka);
}

inline void dsp_attn_post(Dsp& D, int j, cudaStream_t st)
{
    using namespace dsp;
    DspLayer& y = D.ly[j];
    if (D.ref_st)
    {
        G6RT_CK(cudaEventRecord(D.ref_join, D.ref_st));
        G6RT_CK(cudaStreamWaitEvent(st, D.ref_join, 0));
    }
    __half* kr = D.kring + (size_t)j * NKR * RING * HD;
    __half* vr = D.vring + (size_t)j * NKR * RING * HD;
    if (D.use_tc) dspk::k_attn_tc<<<dim3(NKR, SPLIT), (NHR / NKR) * 32, 0, st>>>(dspk::AttnArgs{D.qf, kr, vr, D.cell, D.apart, D.ring_lstride});
    else dspk::k_attn<<<dim3(NHR, SPLIT), 512, 0, st>>>(dspk::AttnArgs{D.qf, kr, vr, D.cell, D.apart, D.ring_lstride});
    dspk::k_attn_comb<<<dim3(NHR, B), 128, 0, st>>>(D.apart, D.ao, D.xf_ao, D.xb_ao);
    bind::launch(y.o, st);
#ifdef DEC_SLOT
    dsp_put(D, 1 + 2 * j, st, y.o.slot.send != nullptr);
#else
    dsp_put(D, 1 + 2 * j, st, false);
#endif
}

inline void dsp_attn(Dsp& D, int j, cudaStream_t st)
{
    dsp_attn_pre(D, j, st);
    dsp_attn_post(D, j, st);
}

inline void dsp_mlp(Dsp& D, int j, cudaStream_t st)
{
    using namespace dsp;
    DspLayer& y = D.ly[j];
    if (D.has_conv)
    {
        bind::launch(y.mc, st);
        dspk::k_conv_xf<<<dim3(HID / 256, B), 256, 0, st>>>(D.x, D.dlt_m, y.mbase, D.xc, D.xf_xc, D.xb_xc);
    }
    bind::launch(y.gu, st);
    dspk::k_silu_xf<<<dim3(NIR / 256, B), 256, 0, st>>>(D.guo, D.act, D.xf_act, D.xb_act);
    bind::launch(y.down, st);
#ifdef DEC_SLOT
    dsp_put(D, 2 + 2 * j, st, y.down.slot.send != nullptr);
#else
    dsp_put(D, 2 + 2 * j, st, false);
#endif
}

// Consume layer j's MLP all-reduce -> CodeBridge adjacent causal injection -> next RMSNorm -> D.x
inline void dsp_consume_mlp_bridge(Dsp& D, int j, const __nv_bfloat16* next_norm, cudaStream_t st)
{
    using namespace dsp;
    const int c = 2 + 2 * j;
    const size_t wb = dsp_payload(D, c);
    if (!D.fuse_wait) dsp_wait(D, c, wb, st);
    const bool is_last = (j == D.nl - 1);
    if (D.has_conv)
        dspk::k_ar_conv_pre_bridge<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
            dspk::ArConvPreBridgeArgs{D.f, D.stepp, c, D.dlt_m, D.ly[j].mbase, D.resid, is_last ? D.pre_inj : nullptr,
                                      D.rms_buf, is_last ? D.norm2_pre : nullptr, D.x_br, D.xf_x, D.xb_x, D.br_eps,
                                      D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
    else
        dspk::k_ar_pre_bridge<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
            dspk::ArPreBridgeArgs{D.f, D.stepp, c, D.resid, is_last ? D.pre_inj : nullptr, D.rms_buf,
                                  is_last ? D.norm2_pre : nullptr, D.x_br, D.xf_x, D.xb_x, D.br_eps,
                                  D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
    bind::launch(D.ly[j].read, st);
    dspk::k_code_norm<<<B, 256, 0, st>>>(D.br_read, D.br_feat, D.br_eps);
    if (D.use_tc) dspk::k_bridge_msg_tc<<<CODE_R / 64, 256, 0, st>>>(dspk::BridgeMsgArgs{D.br_feat, D.tok, D.br_cb, D.br_gq, D.br_gp, D.br_prev, D.br_gb, D.br_gm, D.xf_br, D.xb_br});
    else dspk::k_bridge_msg<<<CODE_R / 8, 256, 0, st>>>(dspk::BridgeMsgArgs{D.br_feat, D.tok, D.br_cb, D.br_gq, D.br_gp, D.br_prev, D.br_gb, D.br_gm, D.xf_br, D.xb_br});
    bind::launch(D.ly[j].write, st);
    const bool fuse_head_xf = is_last && !D.head2_on && D.head.xf_h.on;
    u32* wn_xf = is_last ? (fuse_head_xf ? D.head.xf_h.f16 : nullptr) : D.xf_x;
    u32* wn_xb = is_last ? (fuse_head_xf ? D.head.xf_h.bf16 : nullptr) : D.xb_x;
    dspk::k_write_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
        dspk::WriteNormArgs{D.resid, D.rms_buf, D.br_delta, next_norm, D.x, wn_xf, wn_xb, D.eps});
}

inline void dsp_ctx_store_layer(Dsp& D, int j, cudaStream_t st)
{
    using namespace dsp;
    bind::launch(D.ly[j].kvc, st);
    dspk::KvArgs ka{};
    ka.src[0] = D.kvc + (size_t)j * B * 2 * NKR * HD; ka.knorm[0] = D.ly[j].k_norm;
    ka.kr[0] = D.kring + (size_t)j * NKR * RING * HD; ka.vr[0] = D.vring + (size_t)j * NKR * RING * HD;
    ka.cell = D.cell; ka.qpos = D.qpos; ka.theta = D.theta; ka.eps = D.eps; ka.ctx = 1; ka.lstride = D.ring_lstride;
    dspk::k_kv<<<dim3(B, 1), 128, 0, st>>>(ka);
}

inline void dsp_ctx_store(Dsp& D, int c, cudaStream_t st)
{
    using namespace dsp;
    const size_t wb = (size_t)B * NFR * 4;
    if (!D.fuse_wait) dsp_wait(D, c, wb, st);
    dspk::k_ctx_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(dspk::CtxArgs{D.f, D.stepp, c, D.hnorm, D.ctxn, D.xf_ctxn, D.xb_ctxn, D.eps, D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
    dspk::KvArgs ka{};
    for (int j = 0; j < D.nl; ++j)
    {
        bind::launch(D.ly[j].kvc, st);
        ka.src[j] = D.kvc + (size_t)j * B * 2 * NKR * HD; ka.knorm[j] = D.ly[j].k_norm;
        ka.kr[j] = D.kring + (size_t)j * NKR * RING * HD; ka.vr[j] = D.vring + (size_t)j * NKR * RING * HD;
    }
    ka.cell = D.cell; ka.qpos = D.qpos; ka.theta = D.theta; ka.eps = D.eps; ka.ctx = 1; ka.lstride = D.ring_lstride;
    dspk::k_kv<<<dim3(B, D.nl), 128, 0, st>>>(ka);
}

inline void dsp_in(Dsp& D, cudaStream_t st)
{
    dspk::k_in<<<1, 128, 0, st>>>(dspk::InArgs{reinterpret_cast<const uint32_t*>(D.in), D.stepp, D.cell, D.tok, D.qpos, D.srow, D.mask_id});
}

// Phase p (0..NPH-1). query = false: context only (phases 0 and 1).
inline void dsp_phase(Dsp& D, int p, cudaStream_t st, bool query = true)
{
    using namespace dsp;
    if (p == 0)
    {
        dsp_in(D, st);
        dsp_xfrag(D.feat, NT * HID, D.xf_feat, D.xb_feat, st);
        bind::launch(D.fc, st);
        k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.fco), D.f, D.stepp, 0, (int)(dsp_payload(D, 0) / 16), D.tickets);
        if (query)
        {
            // R2v4 bit-exact RDMA overlap #1: hoist Layer 0 embed + conv + q/kv/q_rope under Collective 0 flight
            glue::EmbedArgs ea{D.emb_rows ? D.emb_rows : D.tok, D.emb, D.ly[0].in_norm, D.resid, D.x, D.eps};
#ifdef DEC_SLOT
            ea.M = B; ea.xf16 = D.xf_x; ea.xbf16 = D.xb_x;
#endif
            glue::k_embed_norm_1cta<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(ea);
            dsp_attn_pre(D, 0, st);
        }
        return;
    }
    if (p == 1)
    {
        if (!query)
        {
            dsp_ctx_store(D, 0, st);
            return;
        }
        // R2v4 bit-exact RDMA overlap #2: only store Layer 0 ctx KV before Layer 0 attn; pipeline Layers 1..L-1 kvc under attn ARs
        const size_t wb0 = (size_t)B * NFR * 4;
        if (!D.fuse_wait) dsp_wait(D, 0, wb0, st);
        dspk::k_ctx_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(dspk::CtxArgs{D.f, D.stepp, 0, D.hnorm, D.ctxn, D.xf_ctxn, D.xb_ctxn, D.eps, D.fuse_wait ? wb0 : 0, D.fuse_wait ? dsp::ERR : 0u});
        dsp_ctx_store_layer(D, 0, st);
        dsp_attn_post(D, 0, st);
        if (D.nl > 1) dsp_ctx_store_layer(D, 1, st);
        return;
    }
    if (p < 2 * D.nl + 1)
    {
        const int j = (p - 2) / 2;
        if (p % 2 == 0)
        {
            const size_t wb = dsp_payload(D, p - 1);
            if (!D.fuse_wait) dsp_wait(D, p - 1, wb, st);
            if (D.has_conv)
                dspk::k_ar_conv_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
                    dspk::ArConvNormArgs{D.f, D.stepp, p - 1, D.dlt_a, D.ly[j].abase, D.resid, D.ly[j].post_norm, D.x, D.xf_x, D.xb_x, D.eps,
                                         D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
            else
                dspk::k_ar_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
                    dspk::ArNormArgs{D.f, D.stepp, p - 1, D.resid, D.ly[j].post_norm, D.x, D.xf_x, D.xb_x, D.eps,
                                     D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
            dsp_mlp(D, j, st);
        }
        else
        {
            dsp_consume_mlp_bridge(D, j, D.ly[j + 1].in_norm, st);
            dsp_attn(D, j + 1, st);
            if (j + 2 < D.nl) dsp_ctx_store_layer(D, j + 2, st);
        }
        return;
    }
    if (p == 2 * D.nl + 1) // layer L-1 MLP + bridge -> final norm -> lm_head -> top-16 publish (c = 13) + hide wt_pre/gq_recv under RDMA!
    {
        dsp_consume_mlp_bridge(D, D.nl - 1, D.norm, st);
        if (D.head2_on)
        {
            constexpr int h2_smem = K * (head2::K / 3 / 8) * 16;
            dspk::k_dsp_screen15_split3<<<dim3(D.h2_grid, 3), 256, h2_smem, st>>>(D.h2_codes, D.h2_scales, D.x + HID, HID, D.h2_part, D.vn);
            const bool need_lse = (D.full_lp > 0.f || D.bb_blend > 0.f);
            dspk::k_dsp_screen_top_split3<<<K, 1024, 0, st>>>(D.h2_part, D.hlog, D.vn, D.h2_cand, need_lse ? D.h2_lse : nullptr);
            head2::k_rescore<<<dim3(K, head2::SL / 8), 256, 0, st>>>(D.lm_head_p, D.x + HID, HID, D.h2_cand, D.hlog, D.vn, D.h2_cl);
            dspk::k_dsp_head2_pub<<<K, 64, 0, st>>>(dflk::TopArgs{D.f, D.stepp, 2 * D.nl + 1, D.hlog, D.vn, D.vlo, D.vn, D.tickets + 2 * D.nl + 1}, D.h2_cand, D.h2_cl, need_lse, D.h2_lse);
        }
        else
        {
            // D.head.xf_h was already fused into final layer k_write_norm when D.head.xf_h.on
            bind::launch(D.head.lm_head, st);
            dspk::k_top_local_hist<<<K, 1024, 0, st>>>(dflk::TopArgs{D.f, D.stepp, 2 * D.nl + 1, D.hlog, D.vn, D.vlo, D.vn, D.tickets + 2 * D.nl + 1}, D.full_lp > 0.f || D.bb_blend > 0.f);
        }
        if (D.refine)
        {
            dspk::k_ref_wt_pre_part<<<dim3(CODE_R / 128, 16), 128, 0, st>>>(D.br_wlast, D.pre_inj, D.wt_part);
            dspk::k_ref_wt_pre_red<<<dim3(CODE_R / 128, K), 128, 0, st>>>(D.wt_part, D.wt_pre);
            dspk::k_ref_gq_recv<<<CODE_R / 8, 256, 0, st>>>(D.br_gq, D.br_gb, D.br_feat, D.gq_recv);
        }
        return;
    }
    if (p == 2 * D.nl + 2) // merge global top-16 -> exact parallel last-write refinement -> publish (c = 14)
    {
        const size_t wbt = dsp_payload(D, 2 * D.nl + 1);
        if (!D.fuse_wait) dsp_wait(D, 2 * D.nl + 1, wbt, st);
        dspk::k_top_merge<<<K, 32, 0, st>>>(dspk::TopMergeArgs{D.f, D.stepp, 2 * D.nl + 1, D.cand_id, D.cand_l, (D.full_lp > 0.f || D.bb_blend > 0.f) ? D.lse_tail : nullptr, D.fuse_wait ? wbt : 0, D.fuse_wait ? dsp::ERR : 0u});
        if (!D.refine) return;
        dspk::RefScoreArgs rsa{D.f, D.stepp, 2 * D.nl + 2, D.tickets + 2 * D.nl + 2, D.cand_id,
                               D.lm_head_p, D.lm_head_rscale, D.lm_head_codec, D.vlo, D.vn,
                               D.norm, D.br_wlast, D.pre_inj, D.rms_buf, D.ref_m, D.ref_inv_rms,
                               D.ref_own_sk, D.ref_n_own, D.ref_base_dot, D.ref_v_own, D.ref_u_part};
        // Parallel CUDA-graph DAG fork-join: Branch A (ref_m/ref_gm/inv_rms) || Branch B (compact/dequant/u_gemm)
        cudaStream_t bst = D.ref_st ? D.ref_st : st;
        if (D.ref_st)
        {
            G6RT_CK(cudaEventRecord(D.ref_fork, st));
            G6RT_CK(cudaStreamWaitEvent(bst, D.ref_fork, 0));
        }
        dspk::k_ref_msgs<<<dim3(CODE_R / 64, (N_PREDS + 15) / 16), 128, 0, st>>>(
            dspk::RefMsgArgs{D.tok, D.cand_id, D.br_cb, D.br_gp, D.br_prev, D.gq_recv, D.ref_m});
        dspk::k_ref_gm<<<dim3(CODE_R / 64, (N_PREDS + 15) / 16), 128, 0, st>>>(D.ref_m, D.g_wlast, D.ref_gm);
        dspk::k_ref_inv_rms<<<N_PREDS, 512, 0, st>>>(
            dspk::RefInvRmsArgs{D.ref_m, D.ref_gm, D.wt_pre, D.rms_buf, D.norm2_pre, D.eps, D.ref_inv_rms});
        dspk::k_ref_compact_own<<<1, 256, 0, bst>>>(rsa);
        dspk::k_ref_dequant_own<<<K * TOPK, 256, 0, bst>>>(rsa);
        dspk::k_ref_u_gemm<<<dim3(CODE_R / 64, (K * TOPK + 31) / 32, 4), 128, 0, bst>>>(rsa);
        if (D.ref_st)
        {
            G6RT_CK(cudaEventRecord(D.ref_join, bst));
            G6RT_CK(cudaStreamWaitEvent(st, D.ref_join, 0));
        }
        dspk::k_ref_score_pub<<<K * TOPK, 256, 0, st>>>(rsa);
        return;
    }
    // p == NC (15): wait refinement scores (if refine), 15-step exact walk, write DspOut
    dspk::RefWalkArgs rwa{D.f, D.stepp, 2 * D.nl + 2, D.cand_id, D.cand_l, (D.full_lp > 0.f || D.bb_blend > 0.f) ? D.lse_tail : nullptr, D.full_lp, D.lp_temp, D.tok, D.srow, D.tok_out, D.lp, D.out, D.refine, D.dp_temp, D.dp_gamma, D.disagree_pen, D.bb_blend, D.ent_w, D.markov_w};
    if (D.refine && D.dp_temp > 0.f)
        dspk::k_ref_walk_dp<<<1, 256, 0, st>>>(rwa);
    else
        dspk::k_ref_walk<<<1, 32, 0, st>>>(rwa);
}

// Zero-overhead-when-off sub-stage CUDA event profiler for DSpine (active only when GR8_DSP_TIMELOG=1 && GR8_DEC_EVPROF>0).
struct DspProf
{
    static constexpr int MAXE = 32;
    bool init = false;
    cudaEvent_t e[MAXE]{};
    int n = 0;
    int nl = 0;
    bool batched = false;
    void ensure() { if (init) return; for (int i = 0; i < MAXE; ++i) G6RT_CK(cudaEventCreate(&e[i])); init = true; }
    void begin(int nlayers, bool is_batch, cudaStream_t st) { ensure(); n = 0; nl = nlayers; batched = is_batch; mark(st); }
    void mark(cudaStream_t st) { if (n < MAXE) { G6RT_CK(cudaEventRecord(e[n], st)); ++n; } }
    float ms(int i0, int i1) const { float v = 0.f; G6RT_CK(cudaEventElapsedTime(&v, e[i0], e[i1])); return v; }
    void print(const char* tag, unsigned long long step, int S, int bs, int mb, double wall_ms) const
    {
        // Phase stamps: [0]=start, [1]=fc+a0_pre, [2]=ctx+a0_post,
        // for j=0..nl-1: [2+2j -> 3+2j]=wait_a+mlp_j, [3+2j -> 4+2j]=wait_m+br_j+(a_{j+1} or head+top_hist),
        // [2*nl+2 -> 2*nl+3]=wait_top+merge+refine, [2*nl+3 -> 2*nl+4]=walk.
        if (n < 2 * nl + 5) return;
        const float p0 = ms(0, 1);
        const float p1 = ms(1, 2);
        float mlp_sum = 0.f, bra_sum = 0.f;
        for (int j = 0; j < nl; ++j)
        {
            mlp_sum += ms(2 + 2 * j, 3 + 2 * j);
            if (j + 1 < nl) bra_sum += ms(3 + 2 * j, 4 + 2 * j);
        }
        const float br_head = ms(2 * nl + 1, 2 * nl + 2);
        const float top_ref = ms(2 * nl + 2, 2 * nl + 3);
        const float walk = ms(2 * nl + 3, 2 * nl + 4);
        const float gpu = ms(0, 2 * nl + 4);
        fprintf(stderr,
                "# dsp_prof %s step=%llu S=%d bs=%d mb=%d fc_a0pre=%.3f ctx_a0post=%.3f mlp6=%.3f br_a5=%.3f br_head=%.3f top_ref=%.3f walk=%.3f gpu=%.3f wall=%.3f host_gap=%.3f\n",
                tag, step, S, bs, mb, p0, p1, mlp_sum, bra_sum, br_head, top_ref, walk, gpu, wall_ms, wall_ms - gpu);
    }
};

inline void dsp_step(Dsp& D, cudaStream_t st, bool query = true, DspProf* prof = nullptr)
{
    const bool do_l2pf = query && !D.fuse_wait && D.l2pf_on && l2pf::cfg().win != 0;
    if (do_l2pf) l2pf::arm();
    if (prof) prof->begin(D.nl, false, st);
    for (int p = 0; p < (query ? (2 * D.nl + 4) : 2); ++p)
    {
        dsp_phase(D, p, st, query);
        if (prof) prof->mark(st);
    }
    if (do_l2pf) l2pf::join(st);
}

// ---------------------------------------------------------------- GR8_S2_DSP_CONC: dual-tier (B32 / B48) batched forward step
inline void dsp_launch_m(const bind::Gv& g, int m, cudaStream_t st)
{
    bind::Gv c = g;
    c.M = m;
    bind::launch(c, st);
}
inline size_t dsp_batch_payload(const Dsp& D, int c, int mb_eff = dsp::MB)
{
    using namespace dsp;
    const int kb = (mb_eff / 16) * K;
    const int npb = (mb_eff / 16) * N_PREDS;
    if (c == 0) return (size_t)mb_eff * NFR * 4;
    if (c == 2 * D.nl + 1) return (size_t)kb * (TOPK + ((D.full_lp > 0.f || D.bb_blend > 0.f) ? 1 : 0)) * sizeof(dflk::Cand);
    if (c == 2 * D.nl + 2) return D.refine ? (size_t)npb * TOPK * 4 : 0;
    return (size_t)mb_eff * HID * 2;
}
inline std::vector<uint32_t> dsp_batch_sizes(const Dsp& D, bool query, int mb_eff = dsp::MB)
{
    const int n = query ? (D.refine ? (2 * D.nl + 3) : (2 * D.nl + 2)) : 1;
    std::vector<uint32_t> s(n);
    for (int c = 0; c < n; ++c) s[c] = (uint32_t)dsp_batch_payload(D, c, mb_eff);
    return s;
}
inline void dsp_batch_put(Dsp& D, int c, cudaStream_t st, bool slotted = false, int mb_eff = dsp::MB)
{
    if (slotted) return;
    k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.b.part), D.f, D.stepp, c, (int)(dsp_batch_payload(D, c, mb_eff) / 16), D.tickets + c);
}
inline void dsp_batch_ctx_store_layer(Dsp& D, int j, cudaStream_t st, int mb_eff = dsp::MB)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    dsp_launch_m(B_.ly[j].kvc, mb_eff, st);
    dspk::KvBatchCtxArgs ka{};
    ka.src[0] = B_.kvc + (size_t)j * MB * 2 * NKR * HD;
    ka.knorm[0] = D.ly[j].k_norm;
    ka.kr[0] = D.kring + (size_t)j * NKR * RING * HD;
    ka.vr[0] = D.vring + (size_t)j * NKR * RING * HD;
    ka.ctx_pos = B_.ctx_pos; ka.ctx_ring = B_.ctx_ring; ka.meta = B_.meta;
    ka.theta = D.theta; ka.eps = D.eps; ka.lstride = D.ring_lstride;
    dspk::k_kv_batch_ctx<<<dim3(mb_eff, 1), 128, 0, st>>>(ka);
}
inline void dsp_batch_attn_pre(Dsp& D, int j, cudaStream_t st, int mb_eff = dsp::MB)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    DspBatchLayer& yb = B_.ly[j];
#ifndef DEC_SLOT
    if (j == 0) dsp_xfrag_m(B_.x, mb_eff, HID, B_.xf_x, B_.xb_x, st);
#endif
    if (D.has_conv)
    {
        dsp_launch_m(yb.ac, mb_eff, st);
        dspk::k_conv_xf<<<dim3(HID / 256, mb_eff), 256, 0, st>>>(B_.x, B_.dlt_a, D.ly[j].abase, B_.xc, B_.xf_xc, B_.xb_xc, B_.is_anchor);
    }
    cudaStream_t bst = D.ref_st ? D.ref_st : st;
    if (D.ref_st)
    {
        G6RT_CK(cudaEventRecord(D.ref_fork, st));
        G6RT_CK(cudaStreamWaitEvent(bst, D.ref_fork, 0));
    }
    dsp_launch_m(yb.q, mb_eff, st);
    dspk::k_q<<<mb_eff, 128, 0, st>>>(B_.q, D.ly[j].q_norm, B_.qpos, D.theta, D.eps, B_.qf);
    dsp_launch_m(yb.kv, mb_eff, bst);
    __half* kr_p = D.kring + (size_t)j * NKR * RING * HD;
    __half* vr_p = D.vring + (size_t)j * NKR * RING * HD;
    dspk::k_kv_batch_q<<<mb_eff, 128, 0, bst>>>(
        dspk::KvBatchQArgs{B_.kvq, D.ly[j].k_norm, kr_p, vr_p, B_.qpos, B_.row_ring, B_.row_valid, D.theta, D.eps, D.ring_lstride});
}
inline void dsp_batch_attn_post(Dsp& D, int j, cudaStream_t st, int mb_eff = dsp::MB)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    DspBatchLayer& yb = B_.ly[j];
    if (D.ref_st)
    {
        G6RT_CK(cudaEventRecord(D.ref_join, D.ref_st));
        G6RT_CK(cudaStreamWaitEvent(st, D.ref_join, 0));
    }
    __half* kr = D.kring + (size_t)j * NKR * RING * HD;
    __half* vr = D.vring + (size_t)j * NKR * RING * HD;
    if (D.use_tc)
    {
        dspk::k_attn_batch_tc<8><<<dim3(NKR, 8, mb_eff / 16), (NHR / NKR) * 32, 0, st>>>(
            dspk::AttnBatchArgs{B_.qf, kr, vr, B_.row_ring, B_.row_q0, B_.row_lo, B_.row_loc, B_.row_valid, B_.apart, D.ring_lstride});
        dspk::k_attn_comb_b_n<8><<<dim3(NHR, mb_eff), 128, 0, st>>>(B_.apart, B_.ao, B_.xf_ao, B_.xb_ao);
    }
    else
    {
        dspk::k_attn_batch<<<dim3(NHR, SPLIT, mb_eff / 16), 512, 0, st>>>(
            dspk::AttnBatchArgs{B_.qf, kr, vr, B_.row_ring, B_.row_q0, B_.row_lo, B_.row_loc, B_.row_valid, B_.apart, D.ring_lstride});
        dspk::k_attn_comb_b<<<dim3(NHR, mb_eff), 128, 0, st>>>(B_.apart, B_.ao, B_.xf_ao, B_.xb_ao);
    }
    dsp_launch_m(yb.o, mb_eff, st);
#ifdef DEC_SLOT
    dsp_batch_put(D, 1 + 2 * j, st, yb.o.slot.send != nullptr, mb_eff);
#else
    dsp_batch_put(D, 1 + 2 * j, st, false, mb_eff);
#endif
}
inline void dsp_batch_mlp(Dsp& D, int j, cudaStream_t st, int mb_eff = dsp::MB)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    DspBatchLayer& yb = B_.ly[j];
    if (D.has_conv)
    {
        dsp_launch_m(yb.mc, mb_eff, st);
        dspk::k_conv_xf<<<dim3(HID / 256, mb_eff), 256, 0, st>>>(B_.x, B_.dlt_m, D.ly[j].mbase, B_.xc, B_.xf_xc, B_.xb_xc, B_.is_anchor);
    }
    dsp_launch_m(yb.gu, mb_eff, st);
    dspk::k_silu_xf<<<dim3(NIR / 256, mb_eff), 256, 0, st>>>(B_.guo, B_.act, B_.xf_act, B_.xb_act);
    dsp_launch_m(yb.down, mb_eff, st);
#ifdef DEC_SLOT
    dsp_batch_put(D, 2 + 2 * j, st, yb.down.slot.send != nullptr, mb_eff);
#else
    dsp_batch_put(D, 2 + 2 * j, st, false, mb_eff);
#endif
}
inline void dsp_batch_consume_mlp_bridge(Dsp& D, int j, const __nv_bfloat16* next_norm, cudaStream_t st, int mb_eff = dsp::MB)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    const int c = 2 + 2 * j;
    const size_t wb = dsp_batch_payload(D, c, mb_eff);
    if (!D.fuse_wait) dsp_wait(D, c, wb, st);
    const bool is_last = (j == D.nl - 1);
    if (D.has_conv)
        dspk::k_ar_conv_pre_bridge<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
            dspk::ArConvPreBridgeArgs{D.f, D.stepp, c, B_.dlt_m, D.ly[j].mbase, B_.resid, is_last ? B_.pre_inj : nullptr,
                                      B_.rms_buf, is_last ? B_.norm2_pre : nullptr, B_.x_br, B_.xf_x, B_.xb_x, D.br_eps,
                                      D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u, B_.is_anchor});
    else
        dspk::k_ar_pre_bridge<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
            dspk::ArPreBridgeArgs{D.f, D.stepp, c, B_.resid, is_last ? B_.pre_inj : nullptr, B_.rms_buf,
                                  is_last ? B_.norm2_pre : nullptr, B_.x_br, B_.xf_x, B_.xb_x, D.br_eps,
                                  D.fuse_wait ? wb : 0, D.fuse_wait ? dsp::ERR : 0u});
    dsp_launch_m(B_.ly[j].read, mb_eff, st);
    dspk::k_code_norm<<<mb_eff, 256, 0, st>>>(B_.br_read, B_.br_feat, D.br_eps);
    {
        const dspk::BridgeMsgBatchArgs ba{B_.br_feat, B_.tok, B_.row_loc, B_.is_anchor, D.br_cb, D.br_gq, D.br_gp, D.br_prev, D.br_gb, B_.br_gm, B_.xf_br, B_.xb_br};
        if (D.use_tc && mb_eff == 48)      dspk::k_bridge_msg_batch_tc<3, 2><<<CODE_R / 16, 64, 0, st>>>(ba);
        else if (D.use_tc && mb_eff == 32) dspk::k_bridge_msg_batch_tc<2, 2><<<CODE_R / 16, 64, 0, st>>>(ba);
        else dspk::k_bridge_msg_batch<<<dim3(CODE_R / 8, mb_eff / 16), 256, 0, st>>>(ba);
    }
    dsp_launch_m(B_.ly[j].write, mb_eff, st);
    const bool fuse_head_xf = is_last && B_.head.xf_h.on;
    u32* wn_xf = is_last ? (fuse_head_xf ? B_.head.xf_h.f16 : nullptr) : B_.xf_x;
    u32* wn_xb = is_last ? (fuse_head_xf ? B_.head.xf_h.bf16 : nullptr) : B_.xb_x;
    dspk::k_write_norm<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
        dspk::WriteNormArgs{B_.resid, B_.rms_buf, B_.br_delta, next_norm, B_.x, wn_xf, wn_xb, D.eps, B_.is_anchor});
}
inline void dsp_batch_step(Dsp& D, cudaStream_t st, bool query = true, int mb_eff = dsp::MB, DspProf* prof = nullptr)
{
    using namespace dsp;
    DspBatch& B_ = D.b;
    const bool do_l2pf = query && !D.fuse_wait && D.l2pf_on && l2pf::cfg().win != 0;
    if (do_l2pf) l2pf::arm();
    if (prof) prof->begin(D.nl, true, st);
    const int kb = (mb_eff / 16) * K;
    const int npb = (mb_eff / 16) * N_PREDS;
    // Phase 0: unpack DspBatchIn + gather verified tap rows + fc + publish c=0
    dspk::k_in_batch<<<1, 128, 0, st>>>(dspk::BatchInArgs{
        reinterpret_cast<const uint32_t*>(B_.in), D.stepp, B_.meta,
        B_.ctx_src, B_.ctx_pos, B_.ctx_ring,
        B_.tok, B_.qpos, B_.row_ring, B_.row_q0, B_.row_lo, B_.row_loc,
        B_.is_anchor, B_.row_valid, B_.srow,
        B_.d_row, B_.d_is_first, B_.d_tok0, B_.d_pred0, B_.p_didx, B_.p_k, D.mask_id});
    dspk::k_xfrag_feat_b<<<dim3((NT * HID / 16 * 8 + 255) / 256, (mb_eff + 7) / 8), 256, 0, st>>>(
        D.feat, B_.ctx_src, B_.meta, mb_eff, B_.xf_feat, B_.xb_feat);
    dsp_launch_m(B_.fc, mb_eff, st);
    k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(B_.fco), D.f, D.stepp, 0, (int)(dsp_batch_payload(D, 0, mb_eff) / 16), D.tickets);
    if (query)
    {
        glue::EmbedArgs ea{B_.tok, D.emb, D.ly[0].in_norm, B_.resid, B_.x, D.eps};
#ifdef DEC_SLOT
        ea.M = mb_eff; ea.xf16 = B_.xf_x; ea.xbf16 = B_.xb_x;
#endif
        glue::k_embed_norm_1cta<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(ea);
        dsp_batch_attn_pre(D, 0, st, mb_eff);
    }
    if (prof) prof->mark(st);
    // Phase 1: wait c=0 -> ctx_norm -> kvc + kv store
    const size_t wb0 = dsp_batch_payload(D, 0, mb_eff);
    if (!D.fuse_wait) dsp_wait(D, 0, wb0, st);
    dspk::k_ctx_norm<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
        dspk::CtxArgs{D.f, D.stepp, 0, D.hnorm, B_.ctxn, B_.xf_ctxn, B_.xb_ctxn, D.eps, D.fuse_wait ? wb0 : 0, D.fuse_wait ? dsp::ERR : 0u});
    if (!query)
    {
        dspk::KvBatchCtxArgs ka{};
        for (int j = 0; j < D.nl; ++j)
        {
            dsp_launch_m(B_.ly[j].kvc, mb_eff, st);
            ka.src[j] = B_.kvc + (size_t)j * MB * 2 * NKR * HD;
            ka.knorm[j] = D.ly[j].k_norm;
            ka.kr[j] = D.kring + (size_t)j * NKR * RING * HD;
            ka.vr[j] = D.vring + (size_t)j * NKR * RING * HD;
        }
        ka.ctx_pos = B_.ctx_pos; ka.ctx_ring = B_.ctx_ring; ka.meta = B_.meta;
        ka.theta = D.theta; ka.eps = D.eps; ka.lstride = D.ring_lstride;
        dspk::k_kv_batch_ctx<<<dim3(mb_eff, D.nl), 128, 0, st>>>(ka);
        return;
    }
    dsp_batch_ctx_store_layer(D, 0, st, mb_eff);
    dsp_batch_attn_post(D, 0, st, mb_eff);
    if (D.nl > 1) dsp_batch_ctx_store_layer(D, 1, st, mb_eff);
    if (prof) prof->mark(st);
    for (int j = 0; j < D.nl; ++j)
    {
        const int ca = 1 + 2 * j;
        const size_t cab = dsp_batch_payload(D, ca, mb_eff);
        if (!D.fuse_wait) dsp_wait(D, ca, cab, st);
        if (D.has_conv)
            dspk::k_ar_conv_norm<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
                dspk::ArConvNormArgs{D.f, D.stepp, ca, B_.dlt_a, D.ly[j].abase, B_.resid, D.ly[j].post_norm, B_.x, B_.xf_x, B_.xb_x, D.eps,
                                     D.fuse_wait ? cab : 0, D.fuse_wait ? dsp::ERR : 0u, B_.is_anchor});
        else
            dspk::k_ar_norm<<<mb_eff, glue::RN_CL * glue::RN_T, 0, st>>>(
                dspk::ArNormArgs{D.f, D.stepp, ca, B_.resid, D.ly[j].post_norm, B_.x, B_.xf_x, B_.xb_x, D.eps,
                                 D.fuse_wait ? cab : 0, D.fuse_wait ? dsp::ERR : 0u});
        dsp_batch_mlp(D, j, st, mb_eff);
        if (prof) prof->mark(st);
        if (j + 1 < D.nl)
        {
            dsp_batch_consume_mlp_bridge(D, j, D.ly[j + 1].in_norm, st, mb_eff);
            dsp_batch_attn_pre(D, j + 1, st, mb_eff);
            dsp_batch_attn_post(D, j + 1, st, mb_eff);
            if (j + 2 < D.nl) dsp_batch_ctx_store_layer(D, j + 2, st, mb_eff);
            if (prof) prof->mark(st);
        }
    }
    // Final bridge -> norm -> lm_head (mb_eff) -> top-16 publish (c = 2L+1) + overlap wt_pre / gq_recv
    dsp_batch_consume_mlp_bridge(D, D.nl - 1, D.norm, st, mb_eff);
    dsp_launch_m(B_.head.lm_head, mb_eff, st);
    dspk::k_top_local_hist<<<kb, 1024, 0, st>>>(
        dflk::TopArgs{D.f, D.stepp, 2 * D.nl + 1, B_.hlog, D.vn, D.vlo, D.vn, D.tickets + 2 * D.nl + 1},
        D.full_lp > 0.f || D.bb_blend > 0.f, B_.d_row, B_.meta);
    if (D.refine)
    {
        const int nh = kb / K;
        bool launched_b = false;
        if constexpr (KB_MAX >= 2 * K)
        {
            if (nh == 2)
            {
                dspk::k_ref_wt_pre_part_b<2><<<dim3(CODE_R / 128, 16), 128, 0, st>>>(D.br_wlast, B_.pre_inj, B_.d_row, B_.meta, B_.wt_part);
                dspk::k_ref_wt_pre_red_b<<<dim3(CODE_R / 128, kb), 128, 0, st>>>(B_.wt_part, B_.wt_pre);
                dspk::k_ref_gq_recv_b<2><<<CODE_R / 8, 256, 0, st>>>(D.br_gq, D.br_gb, B_.br_feat, B_.d_row, B_.meta, B_.gq_recv);
                launched_b = true;
            }
        }
        if constexpr (KB_MAX >= 3 * K)
        {
            if (nh == 3)
            {
                dspk::k_ref_wt_pre_part_b<3><<<dim3(CODE_R / 128, 16), 128, 0, st>>>(D.br_wlast, B_.pre_inj, B_.d_row, B_.meta, B_.wt_part);
                dspk::k_ref_wt_pre_red_b<<<dim3(CODE_R / 128, kb), 128, 0, st>>>(B_.wt_part, B_.wt_pre);
                dspk::k_ref_gq_recv_b<3><<<CODE_R / 8, 256, 0, st>>>(D.br_gq, D.br_gb, B_.br_feat, B_.d_row, B_.meta, B_.gq_recv);
                launched_b = true;
            }
        }
        if (!launched_b)
        {
            dspk::k_ref_wt_pre_part_b<1><<<dim3(CODE_R / 128, 16, nh), 128, 0, st>>>(D.br_wlast, B_.pre_inj, B_.d_row, B_.meta, B_.wt_part);
            dspk::k_ref_wt_pre_red_b<<<dim3(CODE_R / 128, kb), 128, 0, st>>>(B_.wt_part, B_.wt_pre);
            dspk::k_ref_gq_recv_b<1><<<dim3(CODE_R / 8, nh), 256, 0, st>>>(D.br_gq, D.br_gb, B_.br_feat, B_.d_row, B_.meta, B_.gq_recv);
        }
    }
    if (prof) prof->mark(st);
    const size_t wbt = dsp_batch_payload(D, 2 * D.nl + 1, mb_eff);
    if (!D.fuse_wait) dsp_wait(D, 2 * D.nl + 1, wbt, st);
    dspk::k_top_merge<<<kb, 32, 0, st>>>(
        dspk::TopMergeArgs{D.f, D.stepp, 2 * D.nl + 1, B_.cand_id, B_.cand_l, (D.full_lp > 0.f || D.bb_blend > 0.f) ? B_.lse_tail : nullptr,
                           D.fuse_wait ? wbt : 0, D.fuse_wait ? dsp::ERR : 0u});
    if (D.refine)
    {
        dspk::RefScoreBatchArgs rsa{
            D.f, D.stepp, 2 * D.nl + 2, D.tickets + 2 * D.nl + 2,
            B_.cand_id, B_.d_row, B_.d_is_first, B_.d_pred0, B_.meta,
            D.lm_head_p, D.lm_head_rscale, D.lm_head_codec, D.vlo, D.vn,
            D.norm, D.br_wlast, B_.pre_inj, B_.rms_buf, B_.ref_m, B_.ref_inv_rms,
            B_.ref_own_sk, B_.ref_n_own, B_.ref_base_dot, B_.ref_v_own, B_.ref_u_part,
            npb};
        cudaStream_t bst = D.ref_st ? D.ref_st : st;
        if (D.ref_st)
        {
            G6RT_CK(cudaEventRecord(D.ref_fork, st));
            G6RT_CK(cudaStreamWaitEvent(bst, D.ref_fork, 0));
        }
        dspk::k_ref_msgs_b<<<dim3(CODE_R / 64, (npb + 15) / 16), 128, 0, st>>>(
            dspk::RefMsgBatchArgs{B_.cand_id, B_.d_tok0, B_.p_didx, B_.p_k, B_.meta, D.br_cb, D.br_gp, D.br_prev, B_.gq_recv, B_.ref_m});
        dspk::k_ref_gm_b<<<dim3(CODE_R / 64, (npb + 15) / 16), 128, 0, st>>>(B_.ref_m, D.g_wlast, B_.meta, B_.ref_gm);
        dspk::k_ref_inv_rms_b<<<npb, 512, 0, st>>>(
            dspk::RefInvRmsBatchArgs{B_.ref_m, B_.ref_gm, B_.wt_pre, B_.rms_buf, B_.norm2_pre, B_.p_didx, B_.d_row, B_.meta, D.eps, B_.ref_inv_rms});
        dspk::k_ref_compact_own_b<<<1, 512, 0, bst>>>(rsa);
        dspk::k_ref_dequant_own_b<<<kb * TOPK, 256, 0, bst>>>(rsa);
        dspk::k_ref_u_gemm_b<<<dim3(CODE_R / 64, (kb * TOPK + 31) / 32, 4), 128, 0, bst>>>(rsa);
        if (D.ref_st)
        {
            G6RT_CK(cudaEventRecord(D.ref_join, bst));
            G6RT_CK(cudaStreamWaitEvent(st, D.ref_join, 0));
        }
        dspk::k_ref_score_pub_b<<<kb * TOPK, 256, 0, st>>>(rsa);
    }
    if (prof) prof->mark(st);
    dspk::k_ref_walk_batch<<<1, 256, 0, st>>>(dspk::RefWalkBatchArgs{
        D.f, D.stepp, 2 * D.nl + 2, B_.meta, B_.cand_id, B_.d_row, B_.d_pred0, B_.tok,
        B_.cand_l, (D.full_lp > 0.f || D.bb_blend > 0.f) ? B_.lse_tail : nullptr,
        D.full_lp, D.lp_temp, D.disagree_pen, D.bb_blend, D.ent_w, D.markov_w,
        B_.srow, B_.out, D.refine, npb});
    if (prof) prof->mark(st);
    if (do_l2pf) l2pf::join(st);
}


// GR8_DSP_L75_PRE: async context pre-pass overlapped behind target layers 76..77 + head (1 collective c=0, row-independent B=16)
inline void dsp_pre_step(Dsp& D, cudaStream_t st)
{
    using namespace dsp;
    dspk::k_in_pre<<<1, 32, 0, st>>>(D.pre_in, D.stepp);
    dsp_xfrag(D.feat, NT * HID, D.xf_feat, D.xb_feat, st);
    bind::launch(D.fc, st);
    k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.fco), D.f, D.stepp, 0, (int)(dsp_payload(D, 0) / 16), D.tickets);
    const size_t wb0 = (size_t)B * NFR * 4;
    if (!D.fuse_wait) dsp_wait(D, 0, wb0, st);
    dspk::k_ctx_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
        dspk::CtxArgs{D.f, D.stepp, 0, D.hnorm, D.ctxn, D.xf_ctxn, D.xb_ctxn, D.eps, D.fuse_wait ? wb0 : 0, D.fuse_wait ? dsp::ERR : 0u});
    for (int j = 0; j < D.nl; ++j) bind::launch(D.ly[j].kvc, st);
}

inline void dsp_post_kv(Dsp& D, cudaStream_t st)
{
    using namespace dsp;
    dspk::KvArgs ka{};
    for (int j = 0; j < D.nl; ++j)
    {
        ka.src[j] = D.kvc + (size_t)j * B * 2 * NKR * HD; ka.knorm[j] = D.ly[j].k_norm;
        ka.kr[j] = D.kring + (size_t)j * NKR * RING * HD; ka.vr[j] = D.vring + (size_t)j * NKR * RING * HD;
    }
    ka.cell = D.cell; ka.qpos = D.qpos; ka.theta = D.theta; ka.eps = D.eps; ka.ctx = 1; ka.lstride = D.ring_lstride;
    dspk::k_kv<<<dim3(B, D.nl), 128, 0, st>>>(ka);
}

// GR8_DSP_L75_PRE: post-MAIN step consuming pre-computed D.kvc (query=false: 0 collectives ~0.02 ms; query=true: skips c=0, D.fc, k_ctx_norm, kvc)
inline void dsp_post_step(Dsp& D, cudaStream_t st, bool query = true)
{
    using namespace dsp;
    dsp_in(D, st);
    dsp_post_kv(D, st);
    if (!query) return;
    glue::EmbedArgs ea{D.emb_rows ? D.emb_rows : D.tok, D.emb, D.ly[0].in_norm, D.resid, D.x, D.eps};
#ifdef DEC_SLOT
    ea.M = B; ea.xf16 = D.xf_x; ea.xbf16 = D.xb_x;
#endif
    glue::k_embed_norm_1cta<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(ea);
    dsp_attn(D, 0, st);
    for (int j = 0; j < D.nl; ++j)
    {
        const int ca = 1 + 2 * j;
        const size_t cab = dsp_payload(D, ca);
        if (!D.fuse_wait) dsp_wait(D, ca, cab, st);
        if (D.has_conv)
            dspk::k_ar_conv_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
                dspk::ArConvNormArgs{D.f, D.stepp, ca, D.dlt_a, D.ly[j].abase, D.resid, D.ly[j].post_norm, D.x, D.xf_x, D.xb_x, D.eps,
                                     D.fuse_wait ? cab : 0, D.fuse_wait ? dsp::ERR : 0u});
        else
            dspk::k_ar_norm<<<B, glue::RN_CL * glue::RN_T, 0, st>>>(
                dspk::ArNormArgs{D.f, D.stepp, ca, D.resid, D.ly[j].post_norm, D.x, D.xf_x, D.xb_x, D.eps,
                                 D.fuse_wait ? cab : 0, D.fuse_wait ? dsp::ERR : 0u});
        dsp_mlp(D, j, st);
        if (j + 1 < D.nl)
        {
            dsp_consume_mlp_bridge(D, j, D.ly[j + 1].in_norm, st);
            dsp_attn(D, j + 1, st);
        }
    }
    dsp_phase(D, 2 * D.nl + 1, st, true);
    dsp_phase(D, 2 * D.nl + 2, st, true);
    dsp_phase(D, 2 * D.nl + 3, st, true);
}

constexpr bool dsp_delivered(int p, bool query, bool refine = true)
{
    if (!query) return p == 0;
    if (p < dsp::NC - 1) return true;
    return p == dsp::NC - 1 && refine;
}

constexpr int DSP_FILL_PH = 3;
inline void dsp_fill_phase(Dsp& D, int p, cudaStream_t st)
{
    using namespace dsp;
    if (D.fill_b == BF)
    {
        if (p == 0)
        {
            dsp_in(D, st);
            for (int h = 0; h < 2; ++h)
            {
                dspk::k_fill_copy32<<<dim3(8, NT), 256, 0, st>>>(D.pf_feat, D.cell, h, D.f, D.stepp);
                dspk::k_fill_pub32<<<NT, 32, 0, st>>>(h, D.f, D.stepp);
            }
            return;
        }
        if (p == 1)
        {
            for (int h = 0; h < 2; ++h)
            {
                for (int s = 0; s < NT; ++s) dsp_wait(D, h * NT + s, (size_t)BF_H * HID * 2, st);
                dspk::k_fill_get32<<<dim3(HID / 256, BF_H, NT), 256, 0, st>>>(D.f, D.stepp, h, D.feat_fill);
                dsp_xfrag_m(D.feat_fill, BF_H, NT * HID, D.xf_feat_fill, D.xb_feat_fill, st);
                bind::launch(D.fc_fill[h], st);
                k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.fco_fill + (size_t)h * BF_H * NFR),
                                                 D.f, D.stepp, 2 * NT + h, (int)((size_t)BF_H * NFR * 4 / 16), D.tickets + 2 * NT + h);
            }
            return;
        }
        for (int h = 0; h < 2; ++h)
        {
            const size_t wbf = (size_t)BF_H * NFR * 4;
            if (!D.fuse_wait) dsp_wait(D, 2 * NT + h, wbf, st);
            dspk::k_ctx_norm<<<BF_H, glue::RN_CL * glue::RN_T, 0, st>>>(
                dspk::CtxArgs{D.f, D.stepp, 2 * NT + h, D.hnorm, D.ctxn_fill, D.xf_ctxn_fill, D.xb_ctxn_fill, D.eps, D.fuse_wait ? wbf : 0, D.fuse_wait ? dsp::ERR : 0u});
            dspk::KvArgs ka{};
            for (int j = 0; j < D.nl; ++j)
            {
                bind::launch(D.ly[j].kvc_fill, st);
                ka.src[j] = D.kvc_fill + (size_t)j * BF_H * 2 * NKR * HD;
                ka.knorm[j] = D.ly[j].k_norm;
                ka.kr[j] = D.kring + (size_t)j * NKR * RING * HD;
                ka.vr[j] = D.vring + (size_t)j * NKR * RING * HD;
            }
            ka.cell = D.cell; ka.qpos = D.qpos; ka.theta = D.theta; ka.eps = D.eps; ka.ctx = 1; ka.row_off = h * BF_H; ka.lstride = D.ring_lstride;
            dspk::k_kv<<<dim3(BF_H, D.nl), 128, 0, st>>>(ka);
        }
        return;
    }
    if (p == 0)
    {
        dsp_in(D, st);
        for (int s = 0; s < NT; ++s) dspk::k_fill_put<<<1, 128, 0, st>>>(D.pf_feat, D.cell, s, D.f, D.stepp, D.tickets + s);
        return;
    }
    if (p == 1)
    {
        for (int s = 0; s < NT; ++s) dsp_wait(D, s, (size_t)B * HID * 2, st);
        dspk::k_fill_get<<<dim3(HID / 256, B, NT), 256, 0, st>>>(D.f, D.stepp, D.feat);
        dsp_xfrag(D.feat, NT * HID, D.xf_feat, D.xb_feat, st);
        bind::launch(D.fc, st);
        k_put_publish<<<8, 128, 0, st>>>(reinterpret_cast<const uint4*>(D.fco), D.f, D.stepp, NT, (int)((size_t)B * NFR * 4 / 16), D.tickets + NT);
        return;
    }
    dsp_ctx_store(D, NT, st);
}

inline void dsp_fill_step(Dsp& D, cudaStream_t st)
{
    for (int p = 0; p < DSP_FILL_PH; ++p) dsp_fill_phase(D, p, st);
}

// Standalone attach (when DSpine runs without DFlash2; in tandem mode DFlash2 owns the tap hooks on shared feat/pf_feat)
inline Dsp*& dsp_of(const Model& m)
{
    static Dsp* by_rank[8] = {};
    return by_rank[m.rank & 7];
}
inline void dsp_tap_launch(Model& m, int i, int M, cudaStream_t st)
{
    Dsp* D = dsp_of(m);
    for (int s = 0; s < dsp::NT; ++s)
        if (D->tlayer[s] == m.layers[i].l)
#if G6_MODEL_FLASH
            dflk::k_tap_mhc<<<dim3(HID / 256, M), 256, 0, st>>>(m.resid4, D->feat, s);
#else
            dflk::k_tap<<<dim3(HID / 256, M), 256, 0, st>>>(m.resid, D->feat, s);
#endif
}
inline void dsp_pf_tap_launch(Model& m, Prefill& P, int i, int M, cudaStream_t st)
{
    Dsp* D = dsp_of(m);
    if (!D->pf_feat || D->pf_hi <= D->pf_lo) return;
    for (int s = 0; s < dsp::NT; ++s)
    {
        if (D->tlayer[s] != m.layers[i].l) continue;
        const int r0 = P.rs ? pf_r0(M, P.f.rank, P.f.nr) : 0, rows = P.rs ? pf_rows(M, P.f.rank, P.f.nr) : P.f.rank == 0 ? M : 0;
        if (rows > 0) dflk::k_pf_tap<<<dim3(HID / 256, rows), 256, 0, st>>>(P.resid, P.pos, r0, D->pf_lo, D->pf_hi, D->pf_feat, s);
    }
}
inline void dsp_attach(Model& m, Dsp& D)
{
    for (int s = 0; s < dsp::NT; ++s)
    {
        bool found = false;
        for (const Layer& y : m.layers) found |= y.l == D.tlayer[s];
        if (!found) die("--dspine: target layer " + std::to_string(D.tlayer[s]) + " is not in --layers");
    }
    dsp_of(m) = &D;
    m.dfl_tap = dsp_tap_launch;
}

}   // namespace g6rt
