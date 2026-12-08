// Qwen3.8-Flash-Next MoE (Qwen4ExpTextSparseMoeBlock):
//   - 512 routed experts, top-10, EXP_I = 640 (5 x 128-col pmcgx blocks, exlr8-e4m3 v2 block-scale form)
//   - Full weight-paging support via engine/kernels/ptab.cuh (GR8_PTAB=0|1|2: OFF, IMAGE, SCATTER)
//   - Wide-load in-place K2/K3/K4 weight order (tr3_wide.cuh, GR8_QW38_WIDE=1) + grouped <=8-token MMA buckets
//   - Deterministic per-route reduction -> 0 byte diffs across GR8_PTAB=0/1/2 and m4sim == g6m4
//   - Exact router: logits = x @ W_router^T (FP32) -> softmax(FP32) -> topk(10) -> normalize -> BF16
//   - BF16 gated shared expert (640 channels, 32-aligned TP sharded):
//       sigmoid(x @ shared_expert_gate^T) * (down_proj(silu(gate_proj(x)) * up_proj(x)))
//   - Also supports BF16 routed experts for MTP layer L048 (mtp_exp.{gate_up, down}).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include "tr3.cuh"
#include "ptab.cuh"
#include "qw38_hc.cuh"
#include "qw38_fp8.cuh"
#include "../runtime/qw38_cpu_moe.h"

namespace qw38 {

struct MoeWeights {
    const __nv_bfloat16* router = nullptr;       // [512, 2560] BF16
    const __nv_bfloat16* sh_gate = nullptr;      // [sh_i, 2560] BF16
    const __nv_bfloat16* sh_up = nullptr;        // [sh_i, 2560] BF16
    const __nv_bfloat16* sh_down = nullptr;      // [2560, sh_i] BF16
    const __nv_bfloat16* sh_exp_gate = nullptr;  // [1, 2560] BF16 (scalar sigmoid gate)
    int sh_i = 0;                                // local shared intermediate width (640 / 320 / 224|192 / 160)
    Fp8Mat fp8_sh_gate, fp8_sh_up, fp8_sh_down;  // optional on-load FP8 shared expert weights

    // Routed experts: exlr8 v2 pmcgx (layers 0..47)
    bool is_tr3 = true;
    const uint8_t* t_fc1 = nullptr;
    const uint8_t* t_fc2 = nullptr;
    const long long* t_tab = nullptr;            // [rows, 6] (rows = 512 or 513)
    const long long* t_kmix = nullptr;           // [rows]
    const __half* t_sg = nullptr;                // [2, 2560] (in, out signs)
    const __half* t_v1b = nullptr;               // [n_blks, 2, 20] (gate/up block scales over HB=20)
    const __half* t_v2 = nullptr;                // [n_blks, 3, 128] (svh gate, svh up, suh down)
    const __half* t_v3b = nullptr;               // [n_blks, 20] (down svh block scales over HB=20)
    const uint8_t* const* t_ptab = nullptr;      // GR8_PTAB=1|2 per-layer fixed-address piece table!
    uint32_t* d_exp_hits = nullptr;              // optional [512] per-expert hit counter (Strata mode)
    int t_rows = 0;
    int t_eb = g6nr::EB;
    int fc1_wide = 0;
    int fc2_wide = 0;

    // Optional Strata-mode prefill double-buffered H2D cold-expert callback (M >= 32)
    void* strata_ctx = nullptr;
    int strata_li = -1;
    void (*strata_pf_fn)(void*, int, const MoeWeights&, struct MoeScratch&,
                         const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t) = nullptr;

    // Optional Strata-mode hybrid CPU AVX-512 cold-expert offload for decode (M <= 8)
    const uint8_t* d_is_cold = nullptr;          // [512] 1 = cold in host RAM, 0 = hot in VRAM
    qw38rt::CpuMoeBridge* cpu_bridge = nullptr;  // mapped pinned GPU<->CPU bridge (device pointer)
    float cpu_frac = 0.0f;                       // fraction of cold experts assigned to CPU

    // Routed experts: BF16 3D tensors (MTP layer L048)
    const __nv_bfloat16* mtp_gate_up = nullptr;  // [512, 2 * sh_i, 2560]
    const __nv_bfloat16* mtp_down = nullptr;     // [512, 2560, sh_i]
};

struct MoeScratch {
    float* router_logits = nullptr;    // [max_M, 512] FP32
    int* topk_idx = nullptr;           // [max_M, 10] INT32
    float* topk_w = nullptr;           // [max_M, 10] FP32
    // Grouped routing buffers for PMCGX routed experts:
    int* d_n_groups = nullptr;         // [1] INT32
    int* grp_exp = nullptr;            // [max_M * 10] INT32
    int* grp_cnt = nullptr;            // [max_M * 10] INT32
    int* grp_off = nullptr;            // [max_M * 10] INT32 (prefill compact group route offset)
    int* grp_routes = nullptr;         // [max_M * 10 * 8] INT32
    __half* x_had = nullptr;           // [max_M, 2560] FP16 (pre-rotated H128(x * t_sg_in) for prefill)
    // Per-route intermediate activations & outputs:
    float* fc1_part = nullptr;         // [8 * 10 * g6nr::EB * 2 * 2 * 128] FP32 (for M <= 8 KS=2 path)
    __half* fc1_act = nullptr;         // [max_M * 10, g6nr::EB, 128] FP16 (post silu(g)*u, H128(act*suh_d) ready!)
    float* fc2_part = nullptr;         // [max_M * 10, 2560] FP32 (deterministic per-route sum over b=0..nb-1)
    float* routed_acc = nullptr;       // [max_M, 2560] FP32 (MTP BF16 path)
    // Shared expert scratch:
    __nv_bfloat16* sh_gate_buf = nullptr; // [max_M, 640] BF16
    __nv_bfloat16* sh_up_buf = nullptr;   // [max_M, 640] BF16
    __nv_bfloat16* sh_out = nullptr;      // [max_M, 2560] BF16
    float* sh_scalar_gate = nullptr;      // [max_M] FP32
    // MTP BF16 expert scratch:
    __nv_bfloat16* mtp_gu_buf = nullptr;  // [max_M * 10, 2 * 640] BF16
    __nv_bfloat16* mtp_mid_buf = nullptr; // [max_M * 10, 640] BF16
    __nv_bfloat16* mtp_dn_buf = nullptr;  // [max_M * 10, 2560] BF16
    uint8_t* x8 = nullptr;                // shared MXFP8 A-record scratch (optional)
};

// Fused router [512, 2560] + shared scalar gate [1, 2560] for small decode batches (M <= 8).
// 4 warps/CTA = 4 rows/CTA -> 129 CTAs (rows 0..511 = router, row 512 = sh_exp_gate).
template <int MAX_M>
__global__ void k_qw38_router_and_shgate(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ router,
                                         const __nv_bfloat16* __restrict__ sh_exp_gate,
                                         float* __restrict__ router_logits,
                                         float* __restrict__ sh_scalar_gate,
                                         int M) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n > geom::NEXP) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(
        (n < geom::NEXP) ? (router + static_cast<size_t>(n) * geom::HID) : sh_exp_gate);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    constexpr int K8 = geom::HID >> 3; // 320
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = __ldg(wrow + i);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 av = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID)[i];
                acc[m] += dot_bf16x8(av, wv);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float tot = warp_sum(acc[m]);
            if (lane == 0) {
                if (n < geom::NEXP) router_logits[static_cast<size_t>(m) * geom::NEXP + n] = tot;
                else sh_scalar_gate[m] = tot;
            }
        }
    }
}

// Fused FP8/MXFP8 shared expert gate + up + silu*mul for small decode batches (M <= 20).
// 2 warps/CTA = 2 output channels/CTA -> 320 CTAs at TP=1, 160 at TP=2, 80 at TP=4 (2x SM fill + lower reg pressure).
template <int MAX_M, bool MX_SC = false>
__global__ void __launch_bounds__(64) k_fp8_sh_gate_up_silu(const __nv_bfloat16* __restrict__ x,
                                      const uint8_t* __restrict__ gq, const __half* __restrict__ gsc,
                                      const uint8_t* __restrict__ gmx,
                                      const uint8_t* __restrict__ uq, const __half* __restrict__ usc,
                                      const uint8_t* __restrict__ umx,
                                      __nv_bfloat16* __restrict__ out,
                                      int M, int sh_i) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 2 + warp;
    if (n >= sh_i) return;
    constexpr int K16 = geom::HID >> 4; // 160
    constexpr int NB = geom::HID >> 5;  // 80
    const uint4* grow = reinterpret_cast<const uint4*>(gq + static_cast<size_t>(n) * geom::HID);
    const uint4* urow = reinterpret_cast<const uint4*>(uq + static_cast<size_t>(n) * geom::HID);
    const size_t sbase = static_cast<size_t>(n) * NB;
    float ag[MAX_M], au[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int i = lane; i < K16; i += 32) {
        const uint4 gw = __ldg(grow + i);
        const uint4 uw = __ldg(urow + i);
        const float g_s = load_fp8_scale<MX_SC>(gsc, gmx, sbase + (i >> 1));
        const float u_s = load_fp8_scale<MX_SC>(usc, umx, sbase + (i >> 1));
        float2 wf[8];
        fp8x16_unpack(gw, g_s, wf);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* am = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID);
                ag[m] += dot_bf16x16_f2x8(am[2 * i], am[2 * i + 1], wf);
            }
        }
        fp8x16_unpack(uw, u_s, wf);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* am = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID);
                au[m] += dot_bf16x16_f2x8(am[2 * i], am[2 * i + 1], wf);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float g = __bfloat162float(__float2bfloat16(warp_sum(ag[m])));
            const float u = __bfloat162float(__float2bfloat16(warp_sum(au[m])));
            if (lane == 0) out[static_cast<size_t>(m) * sh_i + n] = __float2bfloat16(silu_f(g) * u);
        }
    }
}

template <int MAX_M>
inline void launch_fp8_sh_gate_up_silu(const __nv_bfloat16* x, const Fp8Mat& fg, const Fp8Mat& fu,
                                       __nv_bfloat16* out, int M, int sh_i, cudaStream_t st) {
    const int sgrid = (sh_i + 1) / 2;
    if (fg.mx_sc) k_fp8_sh_gate_up_silu<MAX_M, true><<<sgrid, 64, 0, st>>>(x, fg.q, fg.sc, fg.mx_sc, fu.q, fu.sc, fu.mx_sc, out, M, sh_i);
    else k_fp8_sh_gate_up_silu<MAX_M, false><<<sgrid, 64, 0, st>>>(x, fg.q, fg.sc, fg.mx_sc, fu.q, fu.sc, fu.mx_sc, out, M, sh_i);
}

// Fused shared expert gate + up + silu*mul for small decode batches (M <= 8).
// 2 warps/CTA = 2 output channels/CTA -> 320 CTAs at TP=1, 160 CTAs at TP=2, 80 CTAs at TP=4.
template <int MAX_M>
__global__ void __launch_bounds__(64) k_qw38_sh_gate_up_silu(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ sh_gate,
                                       const __nv_bfloat16* __restrict__ sh_up,
                                       __nv_bfloat16* __restrict__ out,
                                       int M, int sh_i) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 2 + warp;
    if (n >= sh_i) return;
    const uint4* grow = reinterpret_cast<const uint4*>(sh_gate + static_cast<size_t>(n) * geom::HID);
    const uint4* urow = reinterpret_cast<const uint4*>(sh_up + static_cast<size_t>(n) * geom::HID);
    float ag[MAX_M], au[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    constexpr int K8 = geom::HID >> 3; // 320
    for (int i = lane; i < K8; i += 32) {
        const uint4 gw = __ldg(grow + i);
        const uint4 uw = __ldg(urow + i);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 av = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * geom::HID)[i];
                ag[m] += dot_bf16x8(av, gw);
                au[m] += dot_bf16x8(av, uw);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float g = __bfloat162float(__float2bfloat16(warp_sum(ag[m])));
            const float u = __bfloat162float(__float2bfloat16(warp_sum(au[m])));
            if (lane == 0) out[static_cast<size_t>(m) * sh_i + n] = __float2bfloat16(silu_f(g) * u);
        }
    }
}

template <int MAX_M>
inline void launch_qw38_sh_gate_up_silu(const __nv_bfloat16* x, const __nv_bfloat16* sh_gate,
                                        const __nv_bfloat16* sh_up, __nv_bfloat16* out,
                                        int M, int sh_i, cudaStream_t st) {
    const int sgrid = (sh_i + 1) / 2;
    k_qw38_sh_gate_up_silu<MAX_M><<<sgrid, 64, 0, st>>>(x, sh_gate, sh_up, out, M, sh_i);
}

// Exact Qwen4ExpTextTopKRouter: softmax(FP32) over 512 logits -> top-10 -> normalize by sum -> round to BF16.
// Grid: (M), Block: 256 threads (each thread handles 2 experts: tid and tid + 256).
__global__ void k_qw38_router_topk10(const float* __restrict__ logits,
                                     int* __restrict__ topk_idx,
                                     float* __restrict__ topk_w, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * geom::NEXP;
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31, warp = tid >> 5;

    float v0 = row[tid];
    float v1 = row[tid + 256];
    float mx = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    const float rmax = sm[0];

    const float e0 = expf(v0 - rmax);
    const float e1 = expf(v1 - rmax);
    float sum = warp_sum(e0 + e1);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm[0] = 1.0f / t;
    }
    __syncthreads();
    const float inv_sum = sm[0];

    __shared__ float probs[geom::NEXP];
    probs[tid] = e0 * inv_sum;
    probs[tid + 256] = e1 * inv_sum;
    __syncthreads();

    __shared__ float sel_v[geom::TOPK];
    __shared__ int sel_i[geom::TOPK];
    for (int k = 0; k < geom::TOPK; ++k) {
        float p0 = probs[tid], p1 = probs[tid + 256];
        float bv = (p0 >= p1) ? p0 : p1;
        int bi = (p0 >= p1) ? tid : (tid + 256);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float wv[8];
        __shared__ int wi[8];
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0]; int mi = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < mi)) { mv = wv[w]; mi = wi[w]; }
            }
            sel_v[k] = mv;
            sel_i[k] = mi;
            probs[mi] = -1.0f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < geom::TOPK; ++k) wsum += sel_v[k];
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < geom::TOPK; ++k) {
            topk_idx[m * geom::TOPK + k] = sel_i[k];
            topk_w[m * geom::TOPK + k] = __bfloat162float(__float2bfloat16(sel_v[k] * inv));
        }
    }
}

// Group `n_routes = M * 10` routes by expert into chunks of <= 8 routes sharing the same expert.
// Single CTA of 512 threads (1 thread per expert), zero host sync!
__global__ void k_qw38_moe_build_groups(const int* __restrict__ topk_idx,
                                        int* __restrict__ d_n_groups,
                                        int* __restrict__ grp_exp,
                                        int* __restrict__ grp_cnt,
                                        int* __restrict__ grp_routes,
                                        int n_routes,
                                        uint32_t* __restrict__ d_exp_hits = nullptr) {
    const int tid = threadIdx.x; // 0..511 = expert id
    __shared__ int cnt[geom::NEXP];
    __shared__ int g_off[geom::NEXP];
    __shared__ int cur[geom::NEXP];

    cnt[tid] = 0;
    cur[tid] = 0;
    __syncthreads();

    for (int r = tid; r < n_routes; r += geom::NEXP) {
        atomicAdd(&cnt[topk_idx[r]], 1);
    }
    __syncthreads();
    if (d_exp_hits && cnt[tid] > 0) {
        d_exp_hits[tid] += static_cast<uint32_t>(cnt[tid]);
    }

    // Exclusive prefix sum of ceil(cnt[e] / 8) over 512 experts (16 warps x 32 lanes)
    const int ng = (cnt[tid] + 7) >> 3;
    const int lane = tid & 31, warp = tid >> 5;
    int val = ng;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    __shared__ int wsum[16];
    if (lane == 31) wsum[warp] = val;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int base = (warp > 0 ? wsum[warp - 1] : 0) + (val - ng);
    g_off[tid] = base;
    if (tid == geom::NEXP - 1) d_n_groups[0] = base + ng;

    // Emit group metadata for this expert
    const int c_tot = cnt[tid];
    for (int gi = 0; gi < ng; ++gi) {
        const int g = base + gi;
        const int rem = c_tot - gi * 8;
        grp_exp[g] = tid;
        grp_cnt[g] = (rem < 8) ? rem : 8;
    }
    __syncthreads();

    // Scatter routes into their expert's group slots
    for (int r = tid; r < n_routes; r += geom::NEXP) {
        const int e = topk_idx[r];
        const int pos = atomicAdd(&cur[e], 1);
        const int g = g_off[e] + (pos >> 3);
        grp_routes[g * 8 + (pos & 7)] = r;
    }
}

// Fast 1-token group builder for M == 1 (10 distinct experts -> 10 single-route groups, 1 warp!).
__global__ void k_qw38_moe_groups_m1(const int* __restrict__ topk_idx,
                                     int* __restrict__ d_n_groups,
                                     int* __restrict__ grp_exp,
                                     int* __restrict__ grp_cnt,
                                     int* __restrict__ grp_routes,
                                     uint32_t* __restrict__ d_exp_hits = nullptr) {
    const int k = threadIdx.x;
    if (k < geom::TOPK) {
        const int e = topk_idx[k];
        grp_exp[k] = e;
        grp_cnt[k] = 1;
        grp_routes[k * 8] = k;
        if (d_exp_hits) d_exp_hits[e] += 1u;
    }
    if (k == 0) d_n_groups[0] = geom::TOPK;
}

// =================================================================================================
// PMCGX Wide-Load & Stock-Order MMA Helpers (100% bit-exact with tr3.cuh / tr3_wide.cuh!)
// =================================================================================================
template <int BITS>
__device__ __forceinline__ void pmcgx_fc1_hb_stock(const uint8_t* mw, int hb, int warp, int lane,
                                                   const __half (&x_rot)[8][136], int cnt, float (&c)[4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const bool act = (row0 < cnt);
    const size_t tb = static_cast<size_t>(32 * BITS);
    Tr3Lane<BITS, true, TR3_PMCGX> tl;
    tl.init(lane);
    const int ks0 = hb * 8;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const uint8_t* tile = mw + (static_cast<size_t>(ks0 + p) * 8 + warp) * tb;
        const u32 raw = tl.loadw(tile, lane);
        u32 f0[2], f1[2];
        tl.decodew(raw, f0, f1);
        const u32 b0 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + p * 16 + 2 * col) : 0u;
        const u32 b1 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + p * 16 + 2 * col + 8) : 0u;
        mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
    }
}

template <int BITS>
__device__ __forceinline__ void pmcgx_fc1_hb_wide(const uint8_t* mw, int hb, int warp, int lane,
                                                  const __half (&x_rot)[8][136], int cnt, float (&c)[4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const bool act = (row0 < cnt);
    const int prev_lane = (lane + 31) & 31;
    if constexpr (BITS == 4) {
        const uint8_t* g4 = mw + static_cast<size_t>(hb) * TR4W_GROUP + (warp * 2) * 512 + lane * 16;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 wh = tr4w_ld128(g4 + h * 512);
            const u32 w[4] = {wh.x, wh.y, wh.z, wh.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const u32 ch = w[p];
                const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
                u32 f0[2], f1[2];
                Tr3Lane<4, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << 32) | ch, 28, f0, f1);
                const int kp = h * 4 + p;
                const u32 b0 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + kp * 16 + 2 * col) : 0u;
                const u32 b1 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + kp * 16 + 2 * col + 8) : 0u;
                mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
            }
        }
    } else {
        const uint8_t* g0 = mw + static_cast<size_t>(hb) * (2048 * BITS) + static_cast<size_t>(warp) * 256 + lane * 8;
        u64 w[3] = {0, 0, 0};
        #pragma unroll
        for (int n = 0; n < BITS; ++n) w[n] = ld_nc64(g0 + n * 2048);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const u32 ch = trw_chunk<BITS>(w, p);
            const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
            u32 f0[2], f1[2];
            Tr3Lane<BITS, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << (8 * BITS)) | ch, 7 * BITS, f0, f1);
            const u32 b0 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + p * 16 + 2 * col) : 0u;
            const u32 b1 = act ? *reinterpret_cast<const u32*>(x_rot[row0] + p * 16 + 2 * col + 8) : 0u;
            mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
        }
    }
}

__device__ __forceinline__ void pmcgx_fc1_hb(const uint8_t* mw, int bits, int wide, int hb, int warp, int lane,
                                             const __half (&x_rot)[8][136], int cnt, float (&c)[4]) {
    if (wide) {
        if (bits == 3) pmcgx_fc1_hb_wide<3>(mw, hb, warp, lane, x_rot, cnt, c);
        else if (bits == 4) pmcgx_fc1_hb_wide<4>(mw, hb, warp, lane, x_rot, cnt, c);
        else pmcgx_fc1_hb_wide<2>(mw, hb, warp, lane, x_rot, cnt, c);
    } else {
        if (bits == 3) pmcgx_fc1_hb_stock<3>(mw, hb, warp, lane, x_rot, cnt, c);
        else if (bits == 4) pmcgx_fc1_hb_stock<4>(mw, hb, warp, lane, x_rot, cnt, c);
        else pmcgx_fc1_hb_stock<2>(mw, hb, warp, lane, x_rot, cnt, c);
    }
}

template <int BITS>
__device__ __forceinline__ void pmcgx_fc2_ntile_stock(const uint8_t* mw, int n_tile, int lane,
                                                      const __half (&x2)[8][136], int cnt, float (&c)[4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const bool act = (row0 < cnt);
    const size_t tb = static_cast<size_t>(32 * BITS);
    Tr3Lane<BITS, true, TR3_PMCGX> tl;
    tl.init(lane);
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint8_t* tile = mw + (static_cast<size_t>(n_tile) * 8 + ks) * tb;
        const u32 raw = tl.loadw(tile, lane);
        u32 f0[2], f1[2];
        tl.decodew(raw, f0, f1);
        const u32 b0 = act ? *reinterpret_cast<const u32*>(x2[row0] + ks * 16 + 2 * col) : 0u;
        const u32 b1 = act ? *reinterpret_cast<const u32*>(x2[row0] + ks * 16 + 2 * col + 8) : 0u;
        mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
    }
}

template <int BITS>
__device__ __forceinline__ void pmcgx_fc2_ntile_wide(const uint8_t* mw, int n_tile, int lane,
                                                     const __half (&x2)[8][136], int cnt, float (&c)[4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const bool act = (row0 < cnt);
    const int prev_lane = (lane + 31) & 31;
    if constexpr (BITS == 4) {
        const uint8_t* wg4 = mw + static_cast<size_t>(n_tile) * TR4W_NT + lane * 16;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 wh = tr4w_ld128(wg4 + h * 512);
            const u32 w[4] = {wh.x, wh.y, wh.z, wh.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const u32 ch = w[p];
                const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
                u32 f0[2], f1[2];
                Tr3Lane<4, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << 32) | ch, 28, f0, f1);
                const int ks = h * 4 + p;
                const u32 b0 = act ? *reinterpret_cast<const u32*>(x2[row0] + ks * 16 + 2 * col) : 0u;
                const u32 b1 = act ? *reinterpret_cast<const u32*>(x2[row0] + ks * 16 + 2 * col + 8) : 0u;
                mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
            }
        }
    } else {
        const uint8_t* wg = mw + static_cast<size_t>(n_tile) * (8 * 32 * BITS) + lane * 8;
        u64 w[3] = {0, 0, 0};
        #pragma unroll
        for (int n = 0; n < BITS; ++n) w[n] = ld_nc64(wg + n * 256);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const u32 ch = trw_chunk<BITS>(w, p);
            const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
            u32 f0[2], f1[2];
            Tr3Lane<BITS, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << (8 * BITS)) | ch, 7 * BITS, f0, f1);
            const u32 b0 = act ? *reinterpret_cast<const u32*>(x2[row0] + p * 16 + 2 * col) : 0u;
            const u32 b1 = act ? *reinterpret_cast<const u32*>(x2[row0] + p * 16 + 2 * col + 8) : 0u;
            mma16816(c, f0[0], f1[0], f0[1], f1[1], b0, b1);
        }
    }
}

__device__ __forceinline__ void pmcgx_fc2_ntile(const uint8_t* mw, int bits, int wide, int n_tile, int lane,
                                                const __half (&x2)[8][136], int cnt, float (&c)[4]) {
    if (wide) {
        if (bits == 3) pmcgx_fc2_ntile_wide<3>(mw, n_tile, lane, x2, cnt, c);
        else if (bits == 4) pmcgx_fc2_ntile_wide<4>(mw, n_tile, lane, x2, cnt, c);
        else pmcgx_fc2_ntile_wide<2>(mw, n_tile, lane, x2, cnt, c);
    } else {
        if (bits == 3) pmcgx_fc2_ntile_stock<3>(mw, n_tile, lane, x2, cnt, c);
        else if (bits == 4) pmcgx_fc2_ntile_stock<4>(mw, n_tile, lane, x2, cnt, c);
        else pmcgx_fc2_ntile_stock<2>(mw, n_tile, lane, x2, cnt, c);
    }
}

// =================================================================================================
// Grouped FC1 Path 1 (Small M <= 8, KS = 2, separate gate/up CTAs -> saturates all 48 SMs on TP=1..4!)
// Reads pre-rotated x_had = H128(x * t_sg) ONCE per token (eliminates ~100x redundant had128!).
// Grid: (grid_G * eb * 4), Block: 256 (8 warps = 8 n-tiles).
// =================================================================================================
__global__ void __launch_bounds__(256) k_qw38_moe_fc1_ks2(
    const __half* __restrict__ x_had,
    const int* __restrict__ d_n_groups,
    const int* __restrict__ grp_exp,
    const int* __restrict__ grp_cnt,
    const int* __restrict__ grp_routes,
    const long long* __restrict__ t_tab,
    const long long* __restrict__ t_kmix,
    const uint8_t* __restrict__ t_fc1,
    const uint8_t* const* __restrict__ t_ptab,
    const __half* __restrict__ t_v1b,
    float* __restrict__ fc1_part,
    int eb, int wide) {
    const int idx = blockIdx.x;
    const int ks = idx & 1;
    const int mat = (idx >> 1) & 1;
    const int rem = idx >> 2;
    const int b = rem % eb;
    const int g = rem / eb;
    if (g >= d_n_groups[0]) return;

    const int e = grp_exp[g];
    const long long* tr = t_tab + 6 * e;
    if (b >= static_cast<int>(tr[3])) return;

    const int cnt = grp_cnt[g];
    const size_t brow = static_cast<size_t>(tr[2]) + b;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_tok[8];
    __shared__ int s_route[8];
    if (tid < cnt) {
        const int r = grp_routes[g * 8 + tid];
        s_route[tid] = r;
        s_tok[tid] = r / geom::TOPK;
    }
    __syncthreads();

    const uint8_t* mw = nullptr;
    const int bits = tr3_fc1_unit(t_fc1, t_ptab, t_kmix, e, tr, 2 * b + mat, mw);

    __shared__ __half x_rot[8][136];
    float c[4] = {0.f, 0.f, 0.f, 0.f};

    const int hb0 = ks * (geom::HB / 2);
    const int hb1 = hb0 + (geom::HB / 2);
    for (int hb = hb0; hb < hb1; ++hb) {
        if (warp < cnt) {
            const float bscale = __half2float(t_v1b[(brow * 2 + mat) * geom::HB + hb]);
            const __half2 bsh = __float2half2_rn(bscale);
            const uint2 xv = *reinterpret_cast<const uint2*>(
                x_had + (static_cast<size_t>(s_tok[warp]) * geom::HB + hb) * 128 + lane * 4);
            uint2 ov;
            *reinterpret_cast<__half2*>(&ov.x) = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), bsh);
            *reinterpret_cast<__half2*>(&ov.y) = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), bsh);
            *reinterpret_cast<uint2*>(x_rot[warp] + lane * 4) = ov;
        }
        __syncthreads();
        pmcgx_fc1_hb(mw, bits, wide, hb, warp, lane, x_rot, cnt, c);
        __syncthreads();
    }

    const int row0 = lane >> 2, col = lane & 3;
    const int t0 = 2 * col, t1 = 2 * col + 1;
    if (t0 < cnt) {
        const size_t base = (((static_cast<size_t>(s_route[t0]) * eb + b) * 2 + mat) * 2 + ks) * 128;
        fc1_part[base + warp * 16 + row0] = c[0];
        fc1_part[base + warp * 16 + row0 + 8] = c[2];
    }
    if (t1 < cnt) {
        const size_t base = (((static_cast<size_t>(s_route[t1]) * eb + b) * 2 + mat) * 2 + ks) * 128;
        fc1_part[base + warp * 16 + row0] = c[1];
        fc1_part[base + warp * 16 + row0 + 8] = c[3];
    }
}

// Epilogue for KS=2 FC1: sum 2 splits -> had128 * svh -> silu(g)*u * suh_d -> had128 -> fc1_act.
// Grid: (M * TOPK * eb), Block: 32 (1 warp per (route, b)).
__global__ void k_qw38_moe_fc1_epilogue_ks2(const float* __restrict__ fc1_part,
                                            const int* __restrict__ topk_idx,
                                            const long long* __restrict__ t_tab,
                                            const __half* __restrict__ t_v2,
                                            __half* __restrict__ fc1_act,
                                            int M, int eb,
                                            const uint8_t* __restrict__ route_on_cpu = nullptr) {
    const int idx = blockIdx.x;
    const int b = idx % eb;
    const int route = idx / eb;
    if (route >= M * geom::TOPK) return;
    if (route_on_cpu && route_on_cpu[route]) return;
    const int e = topk_idx[route];
    const long long* tr = t_tab + 6 * e;
    if (b >= static_cast<int>(tr[3])) return;

    const size_t brow = static_cast<size_t>(tr[2]) + b;
    const int lane = threadIdx.x;
    const size_t gbase = ((static_cast<size_t>(route) * eb + b) * 2 + 0) * 2 * 128;
    const size_t ubase = ((static_cast<size_t>(route) * eb + b) * 2 + 1) * 2 * 128;

    const float4 g0 = *reinterpret_cast<const float4*>(fc1_part + gbase + lane * 4);
    const float4 g1 = *reinterpret_cast<const float4*>(fc1_part + gbase + 128 + lane * 4);
    const float4 u0 = *reinterpret_cast<const float4*>(fc1_part + ubase + lane * 4);
    const float4 u1 = *reinterpret_cast<const float4*>(fc1_part + ubase + 128 + lane * 4);

    float vg[4] = {__half2float(__float2half_rn(g0.x + g1.x)), __half2float(__float2half_rn(g0.y + g1.y)),
                   __half2float(__float2half_rn(g0.z + g1.z)), __half2float(__float2half_rn(g0.w + g1.w))};
    float vu[4] = {__half2float(__float2half_rn(u0.x + u1.x)), __half2float(__float2half_rn(u0.y + u1.y)),
                   __half2float(__float2half_rn(u0.z + u1.z)), __half2float(__float2half_rn(u0.w + u1.w))};
    had128(vg, lane);
    had128(vu, lane);

    const __half* svh_g = t_v2 + (brow * 3 + 0) * 128 + lane * 4;
    const __half* svh_u = t_v2 + (brow * 3 + 1) * 128 + lane * 4;
    const __half* suh_d = t_v2 + (brow * 3 + 2) * 128 + lane * 4;
    float va[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = __half2float(__float2half_rn(vg[i] * __half2float(svh_g[i])));
        const float u = __half2float(__float2half_rn(vu[i] * __half2float(svh_u[i])));
        const float act = __half2float(__float2half_rn(silu_f(g) * u));
        va[i] = act * __half2float(suh_d[i]);
    }
    had128(va, lane);
    __half* dst = fc1_act + (static_cast<size_t>(route) * eb + b) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(va[i]);
}

// =================================================================================================
// Grouped FC1 Path 2 (M = 9..31): 1 CTA per (group, b), <= 8 tokens per weight load, reads pre-rotated x_had!
// Grid: (grid_G * eb), Block: 256 (8 warps = 8 n-tiles). Zero fc1_part HBM traffic!
// =================================================================================================
__global__ void __launch_bounds__(256) k_qw38_moe_fc1_grp(
    const __half* __restrict__ x_had,
    const int* __restrict__ d_n_groups,
    const int* __restrict__ grp_exp,
    const int* __restrict__ grp_cnt,
    const int* __restrict__ grp_routes,
    const long long* __restrict__ t_tab,
    const long long* __restrict__ t_kmix,
    const uint8_t* __restrict__ t_fc1,
    const uint8_t* const* __restrict__ t_ptab,
    const __half* __restrict__ t_v1b,
    const __half* __restrict__ t_v2,
    __half* __restrict__ fc1_act,
    int eb, int wide) {
    const int idx = blockIdx.x;
    const int b = idx % eb;
    const int g = idx / eb;
    if (g >= d_n_groups[0]) return;

    const int e = grp_exp[g];
    const long long* tr = t_tab + 6 * e;
    if (b >= static_cast<int>(tr[3])) return;

    const int cnt = grp_cnt[g];
    const size_t brow = static_cast<size_t>(tr[2]) + b;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2, col = lane & 3;

    __shared__ int s_tok[8];
    __shared__ int s_route[8];
    if (tid < cnt) {
        const int r = grp_routes[g * 8 + tid];
        s_route[tid] = r;
        s_tok[tid] = r / geom::TOPK;
    }
    __syncthreads();

    __shared__ __half x_rot[8][136];
    __shared__ float y_gate[8][128];
    __shared__ float y_up[8][128];

    for (int mat = 0; mat < 2; ++mat) {
        const uint8_t* mw = nullptr;
        const int bits = tr3_fc1_unit(t_fc1, t_ptab, t_kmix, e, tr, 2 * b + mat, mw);
        float c[4] = {0.f, 0.f, 0.f, 0.f};

        for (int hb = 0; hb < geom::HB; ++hb) {
            if (warp < cnt) {
                const float bscale = __half2float(t_v1b[(brow * 2 + mat) * geom::HB + hb]);
                const __half2 bsh = __float2half2_rn(bscale);
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x_had + (static_cast<size_t>(s_tok[warp]) * geom::HB + hb) * 128 + lane * 4);
                uint2 ov;
                *reinterpret_cast<__half2*>(&ov.x) = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), bsh);
                *reinterpret_cast<__half2*>(&ov.y) = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), bsh);
                *reinterpret_cast<uint2*>(x_rot[warp] + lane * 4) = ov;
            }
            __syncthreads();
            pmcgx_fc1_hb(mw, bits, wide, hb, warp, lane, x_rot, cnt, c);
            __syncthreads();
        }

        float (*ydst)[128] = (mat == 0) ? y_gate : y_up;
        const int t0 = 2 * col, t1 = 2 * col + 1;
        if (t0 < cnt) {
            ydst[t0][warp * 16 + row0] = __half2float(__float2half_rn(c[0]));
            ydst[t0][warp * 16 + row0 + 8] = __half2float(__float2half_rn(c[2]));
        }
        if (t1 < cnt) {
            ydst[t1][warp * 16 + row0] = __half2float(__float2half_rn(c[1]));
            ydst[t1][warp * 16 + row0 + 8] = __half2float(__float2half_rn(c[3]));
        }
        __syncthreads();
    }

    if (warp < cnt) {
        float vg[4], vu[4];
        const __half* svh_g = t_v2 + (brow * 3 + 0) * 128 + lane * 4;
        const __half* svh_u = t_v2 + (brow * 3 + 1) * 128 + lane * 4;
        const __half* suh_d = t_v2 + (brow * 3 + 2) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vg[i] = y_gate[warp][lane * 4 + i];
            vu[i] = y_up[warp][lane * 4 + i];
        }
        had128(vg, lane);
        had128(vu, lane);
        float va[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = __half2float(__float2half_rn(vg[i] * __half2float(svh_g[i])));
            const float u = __half2float(__float2half_rn(vu[i] * __half2float(svh_u[i])));
            const float act = __half2float(__float2half_rn(silu_f(g) * u));
            va[i] = act * __half2float(suh_d[i]);
        }
        had128(va, lane);
        __half* dst = fc1_act + (static_cast<size_t>(s_route[warp]) * eb + b) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(va[i]);
    }
}

// =================================================================================================
// Unified Grouped FC2 (down projection): 1 CTA per (group g, hb in 0..19).
// Loops b = 0..nb-1 in exact ascending order, loading each wide n-tile ONCE for all <= 8 tokens,
// accumulating sum_b(rw * y_b) in registers and writing fc2_part[route, hb*128..+127] ONCE (5x less HBM!).
// =================================================================================================
__global__ void __launch_bounds__(256) k_qw38_moe_fc2_grp(
    const __half* __restrict__ fc1_act,
    const int* __restrict__ d_n_groups,
    const int* __restrict__ grp_exp,
    const int* __restrict__ grp_cnt,
    const int* __restrict__ grp_routes,
    const float* __restrict__ topk_w,
    const long long* __restrict__ t_tab,
    const uint8_t* __restrict__ t_fc2,
    const uint8_t* const* __restrict__ t_ptab,
    const __half* __restrict__ t_sg,
    const __half* __restrict__ t_v3b,
    float* __restrict__ fc2_part,
    int eb, int wide) {
    const int idx = blockIdx.x;
    const int hb = idx % geom::HB;
    const int g = idx / geom::HB;
    if (g >= d_n_groups[0]) return;

    const int e = grp_exp[g];
    const long long* tr = t_tab + 6 * e;
    const int nb = static_cast<int>(tr[3]);
    const int bits = static_cast<int>(tr[4]);
    const int cnt = grp_cnt[g];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2, col = lane & 3;
    const int n_tile = hb * 8 + warp;

    __shared__ int s_route[8];
    __shared__ float s_rw[8];
    if (tid < cnt) {
        const int r = grp_routes[g * 8 + tid];
        s_route[tid] = r;
        s_rw[tid] = topk_w[r];
    }
    __syncthreads();

    float sg_v[4];
    if (warp < cnt) {
        const __half* sgp = t_sg + geom::HID + hb * 128 + lane * 4;
        const uint2 sv = *reinterpret_cast<const uint2*>(sgp);
        const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        sg_v[0] = sf0.x; sg_v[1] = sf0.y; sg_v[2] = sf1.x; sg_v[3] = sf1.y;
    }

    __shared__ __half x2_sm[g6nr::EB][8][136];
    __shared__ float y_raw[8][128];

    // Preload all nb <= g6nr::EB blocks of fc1_act into smem ONCE -> ZERO __syncthreads() in b-loop!
    if (warp < cnt) {
        const size_t rbase = static_cast<size_t>(s_route[warp]) * eb;
        for (int b = 0; b < nb; ++b) {
            const __half* x2 = fc1_act + (rbase + b) * 128 + lane * 4;
            *reinterpret_cast<uint2*>(x2_sm[b][warp] + lane * 4) = *reinterpret_cast<const uint2*>(x2);
        }
    }
    __syncthreads();

    // Fuse b-loop in Hadamard space BEFORE a single had128 (5x fewer had128 & 5x fewer barriers!)
    float c_tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* mw = tr3_fc2_block(t_fc2, t_ptab, e, tr, b, bits);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        pmcgx_fc2_ntile(mw, bits, wide, n_tile, lane, x2_sm[b], cnt, c);
        const size_t brow = static_cast<size_t>(tr[2]) + b;
        const float bscale = __half2float(t_v3b[brow * geom::HB + hb]);
        c_tot[0] = fmaf(c[0], bscale, c_tot[0]);
        c_tot[1] = fmaf(c[1], bscale, c_tot[1]);
        c_tot[2] = fmaf(c[2], bscale, c_tot[2]);
        c_tot[3] = fmaf(c[3], bscale, c_tot[3]);
    }

    const int t0 = 2 * col, t1 = 2 * col + 1;
    if (t0 < cnt) {
        y_raw[t0][warp * 16 + row0] = c_tot[0];
        y_raw[t0][warp * 16 + row0 + 8] = c_tot[2];
    }
    if (t1 < cnt) {
        y_raw[t1][warp * 16 + row0] = c_tot[1];
        y_raw[t1][warp * 16 + row0 + 8] = c_tot[3];
    }
    __syncthreads();

    if (warp < cnt) {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = y_raw[warp][lane * 4 + i];
        had128(v, lane);
        const float rw = s_rw[warp];
        float* dst = fc2_part + static_cast<size_t>(s_route[warp]) * geom::HID + hb * 128 + lane * 4;
        *reinterpret_cast<float4*>(dst) = make_float4(
            rw * (v[0] * sg_v[0]), rw * (v[1] * sg_v[1]),
            rw * (v[2] * sg_v[2]), rw * (v[3] * sg_v[3]));
    }
}

// Multi-CTA deterministic vectorized reduction of per-route fc2_part[m*10 + 0..9] + sigmoid(sh_scalar_gate) * sh_out -> out_part [M, 2560] BF16.
// Hybrid variant: reads CPU-computed cold routes from mapped pinned `cpu_fc2_part` via __ldcv!
__global__ void __launch_bounds__(64) k_qw38_moe_combine_det_m10_hybrid(
    const float* __restrict__ fc2_part,
    const float* __restrict__ cpu_fc2_part,
    const uint8_t* __restrict__ route_on_cpu,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_scalar_gate,
    __nv_bfloat16* __restrict__ out_part,
    int M) {
    const int m = blockIdx.x / 10;
    const int blk = blockIdx.x % 10;
    if (m >= M) return;
    const int i = blk * 64 + threadIdx.x; // 0..639 (each = 4 dims -> 2560 exact)
    const float sg = sigmoid_f(sh_scalar_gate[m]);
    const __nv_bfloat16* s = sh_out + static_cast<size_t>(m) * geom::HID;
    __nv_bfloat16* o = out_part + static_cast<size_t>(m) * geom::HID;
    const int r0 = m * geom::TOPK;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < geom::TOPK; ++k) {
        const int r = r0 + k;
        float4 v;
        if (route_on_cpu[r]) {
            const uint4 raw = __ldcv(reinterpret_cast<const uint4*>(cpu_fc2_part + static_cast<size_t>(r) * geom::HID) + i);
            v = *reinterpret_cast<const float4*>(&raw);
        } else {
            v = reinterpret_cast<const float4*>(fc2_part + static_cast<size_t>(r) * geom::HID)[i];
        }
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    const uint2 sv = reinterpret_cast<const uint2*>(s)[i];
    const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    const float s0 = __bfloat162float(__float2bfloat16(sg * sf0.x));
    const float s1 = __bfloat162float(__float2bfloat16(sg * sf0.y));
    const float s2 = __bfloat162float(__float2bfloat16(sg * sf1.x));
    const float s3 = __bfloat162float(__float2bfloat16(sg * sf1.y));
    uint2 ov;
    *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(acc.x + s0, acc.y + s1);
    *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(acc.z + s2, acc.w + s3);
    reinterpret_cast<uint2*>(o)[i] = ov;
}

// Single-thread GPU wait for CPU worker pool completion on current layer (skipped in ~0.2 us when cpu_n_groups == 0).
__global__ void k_qw38_cpu_moe_wait(qw38rt::CpuMoeBridge* bridge) {
    if (bridge->cpu_n_groups <= 0) return;
    const uint32_t target = bridge->step_counter;
    const uint32_t* dp = const_cast<const uint32_t*>(reinterpret_cast<const volatile uint32_t*>(&bridge->done_seq));
    for (;;) {
        uint32_t v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(dp) : "memory");
        if (v == target) break;
    }
}

// Pre-rotate x_had = H128(x * t_sg_in) and mirror to mapped pinned bridge->x_had in one pass.
__global__ void k_qw38_moe_prerot_x_bridge(const __nv_bfloat16* __restrict__ x_in,
                                           const __half* __restrict__ t_sg,
                                           __half* __restrict__ x_had,
                                           uint16_t* __restrict__ bridge_x_had,
                                           int M) {
    const int idx = blockIdx.x;
    const int hb = idx % geom::HB;
    const int t = idx / geom::HB;
    if (t >= M) return;
    const int lane = threadIdx.x;
    const __nv_bfloat16* xh = x_in + static_cast<size_t>(t) * geom::HID + hb * 128 + lane * 4;
    const uint2 xv = *reinterpret_cast<const uint2*>(xh);
    const uint2 sv = *reinterpret_cast<const uint2*>(t_sg + hb * 128 + lane * 4);
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    float vx[4] = {xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y};
    had128(vx, lane);
    uint2 ov;
    *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(vx[0], vx[1]);
    *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(vx[2], vx[3]);
    const size_t off = (static_cast<size_t>(t) * geom::HB + hb) * 128 + lane * 4;
    *reinterpret_cast<uint2*>(x_had + off) = ov;
    *reinterpret_cast<uint2*>(bridge_x_had + off) = ov;
}

// Hybrid GPU/CPU group builder (1 CTA of 512 threads): splits cold experts between CPU AVX-512 & GPU PCIe,
// writes CPU group metadata into mapped pinned `bridge`, and rings `bridge->go_seq` with system release fence!
__global__ void k_qw38_moe_build_groups_hybrid(
    const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint8_t* __restrict__ d_is_cold,
    int* __restrict__ d_n_groups,
    int* __restrict__ grp_exp,
    int* __restrict__ grp_cnt,
    int* __restrict__ grp_routes,
    qw38rt::CpuMoeBridge* bridge,
    int li, int M, float cpu_frac,
    uint32_t* __restrict__ d_exp_hits) {
    const int tid = threadIdx.x; // 0..511
    const int n_routes = M * geom::TOPK;
    const int lane = tid & 31, warp = tid >> 5;

    __shared__ int cnt[geom::NEXP];
    __shared__ int g_off[geom::NEXP];
    __shared__ int c_off[geom::NEXP];
    __shared__ int cur[geom::NEXP];
    __shared__ uint8_t s_to_cpu[geom::NEXP];
    __shared__ int wsum[16];

    cnt[tid] = 0;
    cur[tid] = 0;
    s_to_cpu[tid] = 0;
    __syncthreads();

    for (int r = tid; r < n_routes; r += geom::NEXP) {
        atomicAdd(&cnt[topk_idx[r]], 1);
    }
    __syncthreads();
    const int c_tot = cnt[tid];
    if (d_exp_hits && c_tot > 0) {
        d_exp_hits[tid] += static_cast<uint32_t>(c_tot);
    }

    // 1. Priority-ranked active cold experts: c_tot == 1 first, then c_tot == 2, then c_tot >= 3 as fallback
    //    (keeps CPU on cheapest single/dual-token cold experts first, while never starving CPU when GPU UVA would stall!)
    const int is_cold_m1 = (c_tot == 1 && d_is_cold[tid] != 0) ? 1 : 0;
    const int is_cold_m2 = (c_tot == 2 && d_is_cold[tid] != 0) ? 1 : 0;
    const int is_cold_m3 = (c_tot >= 3 && d_is_cold[tid] != 0) ? 1 : 0;
    const int is_act_cold = (c_tot > 0 && d_is_cold[tid] != 0) ? 1 : 0;
    __shared__ int s_n_m1;
    __shared__ int s_n_m2;
    __shared__ int s_n_m3;

    // Exclusive prefix sum of c_tot == 1 cold experts
    int cr1 = is_cold_m1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, cr1, off);
        if (lane >= off) cr1 += n;
    }
    if (lane == 31) wsum[warp] = cr1;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int rank_m1 = (warp > 0 ? wsum[warp - 1] : 0) + (cr1 - is_cold_m1);
    if (tid == geom::NEXP - 1) s_n_m1 = rank_m1 + is_cold_m1;
    __syncthreads();

    // Exclusive prefix sum of c_tot == 2 cold experts
    int cr2 = is_cold_m2;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, cr2, off);
        if (lane >= off) cr2 += n;
    }
    if (lane == 31) wsum[warp] = cr2;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int rank_m2 = (warp > 0 ? wsum[warp - 1] : 0) + (cr2 - is_cold_m2);
    if (tid == geom::NEXP - 1) s_n_m2 = rank_m2 + is_cold_m2;
    __syncthreads();

    // Exclusive prefix sum of c_tot >= 3 cold experts
    int cr3 = is_cold_m3;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, cr3, off);
        if (lane >= off) cr3 += n;
    }
    if (lane == 31) wsum[warp] = cr3;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int rank_m3 = (warp > 0 ? wsum[warp - 1] : 0) + (cr3 - is_cold_m3);
    if (tid == geom::NEXP - 1) s_n_m3 = rank_m3 + is_cold_m3;
    __syncthreads();

    const int n_m1 = s_n_m1;
    const int n_m2 = s_n_m2;
    const int n_cold = n_m1 + n_m2 + s_n_m3;
    int n_cpu = 0;
    bool to_cpu = false;
    if (n_cold > 0) {
        if (cpu_frac >= 0.999f) {
            to_cpu = (is_act_cold != 0);
        } else {
            if (n_cold == 1) {
                // Single cold expert: CPU hides behind GPU hot experts whenever c_tot <= 2!
                n_cpu = (n_m1 + n_m2 >= 1) ? 1 : 0;
            } else {
                // Balance live DDR5-shared CPU (~70 us/exp) vs GPU PCIe UVA (~130 us/exp):
                // at cpu_frac=0.68, +0.25 bias yields optimal (2+0, 2+1, 3+1, 4+1, 4+2, 5+2, 6+2) for N=2..8!
                n_cpu = min(n_cold, max(1, __float2int_rn(static_cast<float>(n_cold) * cpu_frac + 0.25f)));
            }
            if (is_cold_m1) to_cpu = (rank_m1 < n_cpu);
            else if (is_cold_m2) to_cpu = (n_m1 + rank_m2 < n_cpu);
            else if (is_cold_m3) to_cpu = (n_m1 + n_m2 + rank_m3 < n_cpu);
        }
    }
    s_to_cpu[tid] = to_cpu ? 1 : 0;

    // 2. Exclusive prefix sum for GPU groups
    const int ng = (c_tot + 7) >> 3;
    const int g_ng = to_cpu ? 0 : ng;
    int gv = g_ng;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, gv, off);
        if (lane >= off) gv += n;
    }
    if (lane == 31) wsum[warp] = gv;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int g_base = (warp > 0 ? wsum[warp - 1] : 0) + (gv - g_ng);
    g_off[tid] = g_base;
    if (tid == geom::NEXP - 1) d_n_groups[0] = g_base + g_ng;

    // 3. Exclusive prefix sum for CPU groups
    const int c_ng = to_cpu ? ng : 0;
    int cv = c_ng;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, cv, off);
        if (lane >= off) cv += n;
    }
    if (lane == 31) wsum[warp] = cv;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 16) ? wsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) wsum[lane] = wv;
    }
    __syncthreads();
    const int c_base = (warp > 0 ? wsum[warp - 1] : 0) + (cv - c_ng);
    c_off[tid] = c_base;
    if (tid == geom::NEXP - 1) bridge->cpu_n_groups = c_base + c_ng;

    // Emit group metadata
    if (!to_cpu) {
        for (int gi = 0; gi < g_ng; ++gi) {
            const int g = g_base + gi;
            const int rem = c_tot - gi * 8;
            grp_exp[g] = tid;
            grp_cnt[g] = (rem < 8) ? rem : 8;
        }
    } else {
        for (int gi = 0; gi < c_ng; ++gi) {
            const int g = c_base + gi;
            const int rem = c_tot - gi * 8;
            bridge->cpu_grp_exp[g] = tid;
            bridge->cpu_grp_cnt[g] = (rem < 8) ? rem : 8;
        }
    }
    __syncthreads();

    // Scatter routes to GPU or CPU lists
    for (int r = tid; r < n_routes; r += geom::NEXP) {
        const int e = topk_idx[r];
        const int pos = atomicAdd(&cur[e], 1);
        if (s_to_cpu[e]) {
            const int g = c_off[e] + (pos >> 3);
            bridge->cpu_grp_routes[g * 8 + (pos & 7)] = r;
            bridge->route_on_cpu[r] = 1;
            bridge->topk_w[r] = topk_w[r];
        } else {
            const int g = g_off[e] + (pos >> 3);
            grp_routes[g * 8 + (pos & 7)] = r;
            bridge->route_on_cpu[r] = 0;
        }
    }
    __syncthreads();

    // Ring CPU doorbell ONLY if there is CPU work!
    if (tid == 0 && bridge->cpu_n_groups > 0) {
        bridge->cur_layer = li;
        bridge->cur_M = M;
        const uint32_t seq = bridge->step_counter + 1u;
        bridge->step_counter = seq;
        __threadfence_system();
        uint32_t* gp = const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&bridge->go_seq));
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(gp), "r"(seq) : "memory");
    }
}

// Multi-CTA deterministic vectorized reduction of per-route fc2_part[m*10 + 0..9] + sigmoid(sh_scalar_gate) * sh_out -> out_part [M, 2560] BF16.
// Grid: (M * 10), Block: 64 -> 10 * 64 * 4 = 2560 EXACT (10x SM parallelism at M=1, zero loop, bit-exact!).
__global__ void __launch_bounds__(64) k_qw38_moe_combine_det_m10(const float* __restrict__ fc2_part,
                                                                 const __nv_bfloat16* __restrict__ sh_out,
                                                                 const float* __restrict__ sh_scalar_gate,
                                                                 __nv_bfloat16* __restrict__ out_part,
                                                                 int M) {
    const int m = blockIdx.x / 10;
    const int blk = blockIdx.x % 10;
    if (m >= M) return;
    const int i = blk * 64 + threadIdx.x; // 0..639 (each = 4 dims -> 2560 exact)
    const float sg = sigmoid_f(sh_scalar_gate[m]);
    const __nv_bfloat16* s = sh_out + static_cast<size_t>(m) * geom::HID;
    __nv_bfloat16* o = out_part + static_cast<size_t>(m) * geom::HID;
    const float* base = fc2_part + static_cast<size_t>(m * geom::TOPK) * geom::HID;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < geom::TOPK; ++k) {
        const float4 v = reinterpret_cast<const float4*>(base + static_cast<size_t>(k) * geom::HID)[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    const uint2 sv = reinterpret_cast<const uint2*>(s)[i];
    const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    const float s0 = __bfloat162float(__float2bfloat16(sg * sf0.x));
    const float s1 = __bfloat162float(__float2bfloat16(sg * sf0.y));
    const float s2 = __bfloat162float(__float2bfloat16(sg * sf1.x));
    const float s3 = __bfloat162float(__float2bfloat16(sg * sf1.y));
    uint2 ov;
    *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(acc.x + s0, acc.y + s1);
    *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(acc.z + s2, acc.w + s3);
    reinterpret_cast<uint2*>(o)[i] = ov;
}

// Deterministic vectorized reduction of per-route fc2_part[m*10 + 0..9] + sigmoid(sh_scalar_gate) * sh_out -> out_part [M, 2560] BF16.
__global__ void k_qw38_moe_combine_det(const float* __restrict__ fc2_part,
                                       const __nv_bfloat16* __restrict__ sh_out,
                                       const float* __restrict__ sh_scalar_gate,
                                       __nv_bfloat16* __restrict__ out_part,
                                       int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float sg = sigmoid_f(sh_scalar_gate[m]);
    const __nv_bfloat16* s = sh_out + static_cast<size_t>(m) * geom::HID;
    __nv_bfloat16* o = out_part + static_cast<size_t>(m) * geom::HID;
    const float* base = fc2_part + static_cast<size_t>(m * geom::TOPK) * geom::HID;

    constexpr int D4 = geom::HID >> 2; // 640
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < geom::TOPK; ++k) {
            const float4 v = reinterpret_cast<const float4*>(base + static_cast<size_t>(k) * geom::HID)[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        const uint2 sv = reinterpret_cast<const uint2*>(s)[i];
        const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        const float s0 = __bfloat162float(__float2bfloat16(sg * sf0.x));
        const float s1 = __bfloat162float(__float2bfloat16(sg * sf0.y));
        const float s2 = __bfloat162float(__float2bfloat16(sg * sf1.x));
        const float s3 = __bfloat162float(__float2bfloat16(sg * sf1.y));
        uint2 ov;
        *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(acc.x + s0, acc.y + s1);
        *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(acc.z + s2, acc.w + s3);
        reinterpret_cast<uint2*>(o)[i] = ov;
    }
}

// =================================================================================================
// Prefill Wide-Load Grouped PMCGX MoE (M >= 32, wide == 1):
//   1. k_qw38_moe_prerot_x: pre-rotate H128(x * t_sg_in) ONCE per token (saves 19x redundant had128)
//   2. k_qw38_moe_build_groups_pf<PF_GRP>: pack routes into <= PF_GRP groups (32 for eb<=4, 16 for eb>4)
//   3. k_qw38_moe_fc1_pf_wide<PF_GRP>: 2-pass wide FC1 (4x weight reuse per load vs 8-row groups)
//   4. k_qw38_moe_fc2_multi_hb_dyn<PF_GRP, HB_PER_CTA>: multi-HB FC2 loading fc1_act ONCE into dyn smem,
//      fusing b-loop before single had128 via 2.2 KB y_raw[8][136] slice buffer, writing FP16 fc2_part_h
//   5. k_qw38_moe_combine_det_h16: deterministic FP16 route reduction + gated shared expert
// =================================================================================================
template <int PF_GRP>
__global__ void k_qw38_moe_build_groups_pf(const int* __restrict__ topk_idx,
                                           int* __restrict__ d_n_groups,
                                           int* __restrict__ grp_exp,
                                           int* __restrict__ grp_cnt,
                                           int* __restrict__ grp_off,
                                           int* __restrict__ grp_routes,
                                           int n_routes) {
    constexpr int NE = geom::NEXP;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31, warp = tid >> 5;

    __shared__ int cnt[NE];
    __shared__ int g_off[NE];
    __shared__ int r_off[NE];
    __shared__ int cur[NE];
    __shared__ int gwsum[16];
    __shared__ int rwsum[16];

    cnt[tid] = 0;
    cur[tid] = 0;
    __syncthreads();

    for (int r = tid; r < n_routes; r += NE) {
        atomicAdd(&cnt[topk_idx[r]], 1);
    }
    __syncthreads();

    const int c = cnt[tid];
    const int ng = (c + PF_GRP - 1) / PF_GRP;

    // Exclusive prefix sums of ng and c across 512 experts (16 warps x 32 lanes)
    int gval = ng, rval = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int gn = __shfl_up_sync(0xffffffffu, gval, off);
        const int rn = __shfl_up_sync(0xffffffffu, rval, off);
        if (lane >= off) { gval += gn; rval += rn; }
    }
    if (lane == 31) { gwsum[warp] = gval; rwsum[warp] = rval; }
    __syncthreads();
    if (warp == 0) {
        int gw = (lane < 16) ? gwsum[lane] : 0;
        int rw = (lane < 16) ? rwsum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int gn = __shfl_up_sync(0xffffffffu, gw, off);
            const int rn = __shfl_up_sync(0xffffffffu, rw, off);
            if (lane >= off) { gw += gn; rw += rn; }
        }
        if (lane < 16) { gwsum[lane] = gw; rwsum[lane] = rw; }
    }
    __syncthreads();

    const int gb = (warp > 0 ? gwsum[warp - 1] : 0) + (gval - ng);
    const int rb = (warp > 0 ? rwsum[warp - 1] : 0) + (rval - c);
    g_off[tid] = gb;
    r_off[tid] = rb;
    if (tid == NE - 1) d_n_groups[0] = gb + ng;

    for (int k = 0; k < ng; ++k) {
        const int g = gb + k;
        grp_exp[g] = tid;
        grp_off[g] = rb + k * PF_GRP;
        grp_cnt[g] = min(PF_GRP, c - k * PF_GRP);
    }
    __syncthreads();

    for (int r = tid; r < n_routes; r += NE) {
        const int e = topk_idx[r];
        const int pos = atomicAdd(&cur[e], 1);
        grp_routes[r_off[e] + pos] = r;
    }
}

__global__ void k_qw38_moe_prerot_x(const __nv_bfloat16* __restrict__ x_in,
                                    const __half* __restrict__ t_sg,
                                    __half* __restrict__ x_had,
                                    int M) {
    const int idx = blockIdx.x;
    const int hb = idx % geom::HB;
    const int t = idx / geom::HB;
    if (t >= M) return;
    const int lane = threadIdx.x;
    const __nv_bfloat16* xh = x_in + static_cast<size_t>(t) * geom::HID + hb * 128 + lane * 4;
    const uint2 xv = *reinterpret_cast<const uint2*>(xh);
    const uint2 sv = *reinterpret_cast<const uint2*>(t_sg + hb * 128 + lane * 4);
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    float vx[4] = {xf0.x * sf0.x, xf0.y * sf0.y, xf1.x * sf1.x, xf1.y * sf1.y};
    had128(vx, lane);
    uint2 ov;
    *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(vx[0], vx[1]);
    *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(vx[2], vx[3]);
    *reinterpret_cast<uint2*>(x_had + (static_cast<size_t>(t) * geom::HB + hb) * 128 + lane * 4) = ov;
}

template <int BITS, int PF_SLICES, int PF_GRP>
__device__ __forceinline__ void pmcgx_fc1_hb_wide_pf(const uint8_t* mw, int hb, int warp, int lane,
                                                     const __half (&x_rot)[PF_GRP][136], int cnt, int ns,
                                                     float (&c)[PF_SLICES][4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const int prev_lane = (lane + 31) & 31;
    if constexpr (BITS == 4) {
        const uint8_t* g4 = mw + static_cast<size_t>(hb) * TR4W_GROUP + (warp * 2) * 512 + lane * 16;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 wh = tr4w_ld128(g4 + h * 512);
            const u32 w[4] = {wh.x, wh.y, wh.z, wh.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const u32 ch = w[p];
                const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
                u32 f0[2], f1[2];
                Tr3Lane<4, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << 32) | ch, 28, f0, f1);
                const int kp = h * 4 + p;
                #pragma unroll
                for (int s = 0; s < PF_SLICES; ++s) {
                    if (s < ns) {
                        const int r = s * 8 + row0;
                        const u32 b0 = (r < cnt) ? *reinterpret_cast<const u32*>(x_rot[r] + kp * 16 + 2 * col) : 0u;
                        const u32 b1 = (r < cnt) ? *reinterpret_cast<const u32*>(x_rot[r] + kp * 16 + 2 * col + 8) : 0u;
                        mma16816(c[s], f0[0], f1[0], f0[1], f1[1], b0, b1);
                    }
                }
            }
        }
    } else {
        const uint8_t* g0 = mw + static_cast<size_t>(hb) * (2048 * BITS) + static_cast<size_t>(warp) * 256 + lane * 8;
        u64 w[3] = {0, 0, 0};
        #pragma unroll
        for (int n = 0; n < BITS; ++n) w[n] = ld_nc64(g0 + n * 2048);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const u32 ch = trw_chunk<BITS>(w, p);
            const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
            u32 f0[2], f1[2];
            Tr3Lane<BITS, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << (8 * BITS)) | ch, 7 * BITS, f0, f1);
            #pragma unroll
            for (int s = 0; s < PF_SLICES; ++s) {
                if (s < ns) {
                    const int r = s * 8 + row0;
                    const u32 b0 = (r < cnt) ? *reinterpret_cast<const u32*>(x_rot[r] + p * 16 + 2 * col) : 0u;
                    const u32 b1 = (r < cnt) ? *reinterpret_cast<const u32*>(x_rot[r] + p * 16 + 2 * col + 8) : 0u;
                    mma16816(c[s], f0[0], f1[0], f0[1], f1[1], b0, b1);
                }
            }
        }
    }
}

template <int PF_SLICES, int PF_GRP>
__device__ __forceinline__ void pmcgx_fc1_hb_wide_pf_disp(const uint8_t* mw, int bits, int hb, int warp, int lane,
                                                          const __half (&x_rot)[PF_GRP][136], int cnt, int ns,
                                                          float (&c)[PF_SLICES][4]) {
    if (bits == 3) pmcgx_fc1_hb_wide_pf<3, PF_SLICES, PF_GRP>(mw, hb, warp, lane, x_rot, cnt, ns, c);
    else if (bits == 4) pmcgx_fc1_hb_wide_pf<4, PF_SLICES, PF_GRP>(mw, hb, warp, lane, x_rot, cnt, ns, c);
    else pmcgx_fc1_hb_wide_pf<2, PF_SLICES, PF_GRP>(mw, hb, warp, lane, x_rot, cnt, ns, c);
}

template <int PF_GRP>
__global__ void __launch_bounds__(256, 2) k_qw38_moe_fc1_pf_wide(
    const __half* __restrict__ x_had,
    const int* __restrict__ d_n_groups,
    const int* __restrict__ grp_exp,
    const int* __restrict__ grp_cnt,
    const int* __restrict__ grp_off,
    const int* __restrict__ grp_routes,
    const long long* __restrict__ t_tab,
    const long long* __restrict__ t_kmix,
    const uint8_t* __restrict__ t_fc1,
    const uint8_t* const* __restrict__ t_ptab,
    const __half* __restrict__ t_v1b,
    const __half* __restrict__ t_v2,
    __half* __restrict__ fc1_act,
    int eb) {
    constexpr int PF_SLICES = PF_GRP / 8;
    const int idx = blockIdx.x;
    const int b = idx % eb;
    const int g = idx / eb;
    if (g >= d_n_groups[0]) return;

    const int e = grp_exp[g];
    const long long* tr = t_tab + 6 * e;
    if (b >= static_cast<int>(tr[3])) return;

    const int cnt = grp_cnt[g];
    const int ns = (cnt + 7) >> 3;
    const int roff = grp_off[g];
    const size_t brow = static_cast<size_t>(tr[2]) + b;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2, col = lane & 3;

    __shared__ int s_tok[PF_GRP];
    __shared__ int s_route[PF_GRP];
    if (tid < cnt) {
        const int r = grp_routes[roff + tid];
        s_route[tid] = r;
        s_tok[tid] = r / geom::TOPK;
    }
    __syncthreads();

    __shared__ __half x_rot[PF_GRP][136];
    __shared__ __half y_gate[PF_GRP][136];

    // Pass 0: GATE
    {
        const uint8_t* mw = nullptr;
        const int bits = tr3_fc1_unit(t_fc1, t_ptab, t_kmix, e, tr, 2 * b + 0, mw);
        float c[PF_SLICES][4];
        #pragma unroll
        for (int s = 0; s < PF_SLICES; ++s) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;

        for (int hb = 0; hb < geom::HB; ++hb) {
            const float bscale = __half2float(t_v1b[(brow * 2 + 0) * geom::HB + hb]);
            const __half2 bsh = __float2half2_rn(bscale);
            for (int r = warp; r < cnt; r += 8) {
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x_had + (static_cast<size_t>(s_tok[r]) * geom::HB + hb) * 128 + lane * 4);
                uint2 ov;
                *reinterpret_cast<__half2*>(&ov.x) = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), bsh);
                *reinterpret_cast<__half2*>(&ov.y) = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), bsh);
                *reinterpret_cast<uint2*>(x_rot[r] + lane * 4) = ov;
            }
            __syncthreads();
            pmcgx_fc1_hb_wide_pf_disp<PF_SLICES, PF_GRP>(mw, bits, hb, warp, lane, x_rot, cnt, ns, c);
            __syncthreads();
        }

        #pragma unroll
        for (int s = 0; s < PF_SLICES; ++s) {
            if (s < ns) {
                const int t0 = s * 8 + 2 * col, t1 = t0 + 1;
                if (t0 < cnt) {
                    y_gate[t0][warp * 16 + row0] = __float2half_rn(c[s][0]);
                    y_gate[t0][warp * 16 + row0 + 8] = __float2half_rn(c[s][2]);
                }
                if (t1 < cnt) {
                    y_gate[t1][warp * 16 + row0] = __float2half_rn(c[s][1]);
                    y_gate[t1][warp * 16 + row0 + 8] = __float2half_rn(c[s][3]);
                }
            }
        }
        __syncthreads();

        const uint2 sgv = *reinterpret_cast<const uint2*>(t_v2 + (brow * 3 + 0) * 128 + lane * 4);
        const float2 sg0 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.x));
        const float2 sg1 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.y));
        for (int r = warp; r < cnt; r += 8) {
            const uint2 yv = *reinterpret_cast<const uint2*>(y_gate[r] + lane * 4);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&yv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&yv.y));
            float vg[4] = {f0.x, f0.y, f1.x, f1.y};
            had128(vg, lane);
            uint2 ov;
            *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(vg[0] * sg0.x, vg[1] * sg0.y);
            *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(vg[2] * sg1.x, vg[3] * sg1.y);
            *reinterpret_cast<uint2*>(y_gate[r] + lane * 4) = ov;
        }
        __syncthreads();
    }

    // Pass 1: UP + silu(gate)*up * suh_d -> had128 -> fc1_act
    {
        const uint8_t* mw = nullptr;
        const int bits = tr3_fc1_unit(t_fc1, t_ptab, t_kmix, e, tr, 2 * b + 1, mw);
        float c[PF_SLICES][4];
        #pragma unroll
        for (int s = 0; s < PF_SLICES; ++s) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;

        for (int hb = 0; hb < geom::HB; ++hb) {
            const float bscale = __half2float(t_v1b[(brow * 2 + 1) * geom::HB + hb]);
            const __half2 bsh = __float2half2_rn(bscale);
            for (int r = warp; r < cnt; r += 8) {
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x_had + (static_cast<size_t>(s_tok[r]) * geom::HB + hb) * 128 + lane * 4);
                uint2 ov;
                *reinterpret_cast<__half2*>(&ov.x) = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), bsh);
                *reinterpret_cast<__half2*>(&ov.y) = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), bsh);
                *reinterpret_cast<uint2*>(x_rot[r] + lane * 4) = ov;
            }
            __syncthreads();
            pmcgx_fc1_hb_wide_pf_disp<PF_SLICES, PF_GRP>(mw, bits, hb, warp, lane, x_rot, cnt, ns, c);
            __syncthreads();
        }

        #pragma unroll
        for (int s = 0; s < PF_SLICES; ++s) {
            if (s < ns) {
                const int t0 = s * 8 + 2 * col, t1 = t0 + 1;
                if (t0 < cnt) {
                    x_rot[t0][warp * 16 + row0] = __float2half_rn(c[s][0]);
                    x_rot[t0][warp * 16 + row0 + 8] = __float2half_rn(c[s][2]);
                }
                if (t1 < cnt) {
                    x_rot[t1][warp * 16 + row0] = __float2half_rn(c[s][1]);
                    x_rot[t1][warp * 16 + row0 + 8] = __float2half_rn(c[s][3]);
                }
            }
        }
        __syncthreads();

        const uint2 suv = *reinterpret_cast<const uint2*>(t_v2 + (brow * 3 + 1) * 128 + lane * 4);
        const uint2 sdv = *reinterpret_cast<const uint2*>(t_v2 + (brow * 3 + 2) * 128 + lane * 4);
        const float2 su0 = __half22float2(*reinterpret_cast<const __half2*>(&suv.x));
        const float2 su1 = __half22float2(*reinterpret_cast<const __half2*>(&suv.y));
        const float2 sd0 = __half22float2(*reinterpret_cast<const __half2*>(&sdv.x));
        const float2 sd1 = __half22float2(*reinterpret_cast<const __half2*>(&sdv.y));
        const float su[4] = {su0.x, su0.y, su1.x, su1.y};
        const float sd[4] = {sd0.x, sd0.y, sd1.x, sd1.y};

        for (int r = warp; r < cnt; r += 8) {
            const uint2 uv = *reinterpret_cast<const uint2*>(x_rot[r] + lane * 4);
            const float2 uf0 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
            const float2 uf1 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));
            float vu[4] = {uf0.x, uf0.y, uf1.x, uf1.y};
            had128(vu, lane);

            const uint2 gv = *reinterpret_cast<const uint2*>(y_gate[r] + lane * 4);
            const float2 gf0 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
            const float2 gf1 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
            const float g_arr[4] = {gf0.x, gf0.y, gf1.x, gf1.y};

            float va[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float u = __half2float(__float2half_rn(vu[i] * su[i]));
                const float act = __half2float(__float2half_rn(silu_f(g_arr[i]) * u));
                va[i] = act * sd[i];
            }
            had128(va, lane);
            __half* dst = fc1_act + (static_cast<size_t>(s_route[r]) * eb + b) * 128 + lane * 4;
            uint2 ov;
            *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(va[0], va[1]);
            *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(va[2], va[3]);
            *reinterpret_cast<uint2*>(dst) = ov;
        }
    }
}

template <int BITS, int PF_SLICES, int X2_STRIDE>
__device__ __forceinline__ void pmcgx_fc2_ntile_wide_pf(const uint8_t* mw, int n_tile, int lane,
                                                        const __half* x2_b_base, int cnt, int ns,
                                                        float (&c)[PF_SLICES][4]) {
    const int row0 = lane >> 2, col = lane & 3;
    const int prev_lane = (lane + 31) & 31;
    if constexpr (BITS == 4) {
        const uint8_t* wg4 = mw + static_cast<size_t>(n_tile) * TR4W_NT + lane * 16;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 wh = tr4w_ld128(wg4 + h * 512);
            const u32 w[4] = {wh.x, wh.y, wh.z, wh.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const u32 ch = w[p];
                const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
                u32 f0[2], f1[2];
                Tr3Lane<4, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << 32) | ch, 28, f0, f1);
                const int ks = h * 4 + p;
                #pragma unroll
                for (int s = 0; s < PF_SLICES; ++s) {
                    if (s < ns) {
                        const int r = s * 8 + row0;
                        const __half* xr = x2_b_base + r * X2_STRIDE + ks * 16 + 2 * col;
                        const u32 b0 = (r < cnt) ? *reinterpret_cast<const u32*>(xr) : 0u;
                        const u32 b1 = (r < cnt) ? *reinterpret_cast<const u32*>(xr + 8) : 0u;
                        mma16816(c[s], f0[0], f1[0], f0[1], f1[1], b0, b1);
                    }
                }
            }
        }
    } else {
        const uint8_t* wg = mw + static_cast<size_t>(n_tile) * (8 * 32 * BITS) + lane * 8;
        u64 w[3] = {0, 0, 0};
        #pragma unroll
        for (int n = 0; n < BITS; ++n) w[n] = ld_nc64(wg + n * 256);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const u32 ch = trw_chunk<BITS>(w, p);
            const u32 pc = __shfl_sync(0xffffffffu, ch, prev_lane);
            u32 f0[2], f1[2];
            Tr3Lane<BITS, true, TR3_PMCGX>::decode_m((static_cast<u64>(pc) << (8 * BITS)) | ch, 7 * BITS, f0, f1);
            #pragma unroll
            for (int s = 0; s < PF_SLICES; ++s) {
                if (s < ns) {
                    const int r = s * 8 + row0;
                    const __half* xr = x2_b_base + r * X2_STRIDE + p * 16 + 2 * col;
                    const u32 b0 = (r < cnt) ? *reinterpret_cast<const u32*>(xr) : 0u;
                    const u32 b1 = (r < cnt) ? *reinterpret_cast<const u32*>(xr + 8) : 0u;
                    mma16816(c[s], f0[0], f1[0], f0[1], f1[1], b0, b1);
                }
            }
        }
    }
}

template <int PF_SLICES, int X2_STRIDE>
__device__ __forceinline__ void pmcgx_fc2_ntile_wide_pf_disp(const uint8_t* mw, int bits, int n_tile, int lane,
                                                             const __half* x2_b_base, int cnt, int ns,
                                                             float (&c)[PF_SLICES][4]) {
    if (bits == 3) pmcgx_fc2_ntile_wide_pf<3, PF_SLICES, X2_STRIDE>(mw, n_tile, lane, x2_b_base, cnt, ns, c);
    else if (bits == 4) pmcgx_fc2_ntile_wide_pf<4, PF_SLICES, X2_STRIDE>(mw, n_tile, lane, x2_b_base, cnt, ns, c);
    else pmcgx_fc2_ntile_wide_pf<2, PF_SLICES, X2_STRIDE>(mw, n_tile, lane, x2_b_base, cnt, ns, c);
}

template <int PF_GRP, int HB_PER_CTA>
__global__ void __launch_bounds__(256) k_qw38_moe_fc2_multi_hb_dyn(
    const __half* __restrict__ fc1_act,
    const int* __restrict__ d_n_groups,
    const int* __restrict__ grp_exp,
    const int* __restrict__ grp_cnt,
    const int* __restrict__ grp_off,
    const int* __restrict__ grp_routes,
    const float* __restrict__ topk_w,
    const long long* __restrict__ t_tab,
    const uint8_t* __restrict__ t_fc2,
    const uint8_t* const* __restrict__ t_ptab,
    const __half* __restrict__ t_sg,
    const __half* __restrict__ t_v3b,
    __half* __restrict__ fc2_part_h,
    int eb) {
    constexpr int PF_SLICES = PF_GRP / 8;
    constexpr int N_HB_GROUPS = geom::HB / HB_PER_CTA;
    constexpr int X2_STRIDE = 136;
    const int idx = blockIdx.x;
    const int hbg = idx % N_HB_GROUPS;
    const int g = idx / N_HB_GROUPS;
    if (g >= d_n_groups[0]) return;

    const int e = grp_exp[g];
    const long long* tr = t_tab + 6 * e;
    const int nb = static_cast<int>(tr[3]);
    const int bits = static_cast<int>(tr[4]);
    const int cnt = grp_cnt[g];
    const int ns = (cnt + 7) >> 3;
    const int roff = grp_off[g];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2, col = lane & 3;

    __shared__ int s_route[PF_GRP];
    __shared__ float s_rw[PF_GRP];
    __shared__ __half y_raw[8][136];
    extern __shared__ __half x2_dyn[];

    if (tid < cnt) {
        const int r = grp_routes[roff + tid];
        s_route[tid] = r;
        s_rw[tid] = topk_w[r];
    }
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
        __half* xb = x2_dyn + b * (PF_GRP * X2_STRIDE);
        for (int r = warp; r < cnt; r += 8) {
            const __half* src = fc1_act + (static_cast<size_t>(s_route[r]) * eb + b) * 128 + lane * 4;
            *reinterpret_cast<uint2*>(xb + r * X2_STRIDE + lane * 4) = *reinterpret_cast<const uint2*>(src);
        }
    }
    __syncthreads();

    const int hb0 = hbg * HB_PER_CTA;
    for (int hi = 0; hi < HB_PER_CTA; ++hi) {
        const int hb = hb0 + hi;
        const int n_tile = hb * 8 + warp;

        float c_tot[PF_SLICES][4];
        #pragma unroll
        for (int s = 0; s < PF_SLICES; ++s) c_tot[s][0] = c_tot[s][1] = c_tot[s][2] = c_tot[s][3] = 0.f;

        for (int b = 0; b < nb; ++b) {
            const uint8_t* mw = tr3_fc2_block(t_fc2, t_ptab, e, tr, b, bits);
            float cb[PF_SLICES][4];
            #pragma unroll
            for (int s = 0; s < PF_SLICES; ++s) cb[s][0] = cb[s][1] = cb[s][2] = cb[s][3] = 0.f;
            pmcgx_fc2_ntile_wide_pf_disp<PF_SLICES, X2_STRIDE>(
                mw, bits, n_tile, lane, x2_dyn + b * (PF_GRP * X2_STRIDE), cnt, ns, cb);
            const size_t brow = static_cast<size_t>(tr[2]) + b;
            const float bscale = __half2float(t_v3b[brow * geom::HB + hb]);
            #pragma unroll
            for (int s = 0; s < PF_SLICES; ++s) {
                c_tot[s][0] += cb[s][0] * bscale;
                c_tot[s][1] += cb[s][1] * bscale;
                c_tot[s][2] += cb[s][2] * bscale;
                c_tot[s][3] += cb[s][3] * bscale;
            }
        }

        const uint2 sv = *reinterpret_cast<const uint2*>(t_sg + geom::HID + hb * 128 + lane * 4);
        const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        const float sg_v[4] = {sf0.x, sf0.y, sf1.x, sf1.y};

        for (int s = 0; s < ns; ++s) {
            const int t0 = s * 8 + 2 * col, t1 = t0 + 1;
            if (t0 < cnt) {
                y_raw[2 * col][warp * 16 + row0] = __float2half_rn(c_tot[s][0]);
                y_raw[2 * col][warp * 16 + row0 + 8] = __float2half_rn(c_tot[s][2]);
            }
            if (t1 < cnt) {
                y_raw[2 * col + 1][warp * 16 + row0] = __float2half_rn(c_tot[s][1]);
                y_raw[2 * col + 1][warp * 16 + row0 + 8] = __float2half_rn(c_tot[s][3]);
            }
            __syncthreads();

            const int r = s * 8 + warp;
            if (r < cnt) {
                const uint2 yv = *reinterpret_cast<const uint2*>(y_raw[warp] + lane * 4);
                const float2 yf0 = __half22float2(*reinterpret_cast<const __half2*>(&yv.x));
                const float2 yf1 = __half22float2(*reinterpret_cast<const __half2*>(&yv.y));
                float v[4] = {yf0.x, yf0.y, yf1.x, yf1.y};
                had128(v, lane);
                const float rw = s_rw[r];
                __half* dst = fc2_part_h + static_cast<size_t>(s_route[r]) * geom::HID + hb * 128 + lane * 4;
                uint2 ov;
                *reinterpret_cast<__half2*>(&ov.x) = __floats2half2_rn(rw * v[0] * sg_v[0], rw * v[1] * sg_v[1]);
                *reinterpret_cast<__half2*>(&ov.y) = __floats2half2_rn(rw * v[2] * sg_v[2], rw * v[3] * sg_v[3]);
                *reinterpret_cast<uint2*>(dst) = ov;
            }
            __syncthreads();
        }
    }
}

// Scatter CPU-computed FP16 prefill cold-expert route outputs from mapped pinned buffer into sc.fc2_part (__half).
// Grid: (n_cpu_routes), Block: 320 (each thread copies 1 uint4 = 8 halfs = 16 B -> 320 * 8 = 2560 = geom::HID).
__global__ void k_qw38_pf_scatter_cpu_fc2(const __half* __restrict__ src_rows,
                                          const int* __restrict__ route_ids,
                                          __half* __restrict__ fc2_part_h,
                                          int n_rows) {
    const int i = blockIdx.x;
    if (i >= n_rows) return;
    const int r = __ldcv(route_ids + i);
    const int tid = threadIdx.x; // 0..319
    const uint4* src4 = reinterpret_cast<const uint4*>(src_rows + static_cast<size_t>(i) * geom::HID);
    uint4* dst4 = reinterpret_cast<uint4*>(fc2_part_h + static_cast<size_t>(r) * geom::HID);
    dst4[tid] = __ldcv(src4 + tid);
}

__global__ void k_qw38_moe_combine_det_h16(const __half* __restrict__ fc2_part_h,
                                           const __nv_bfloat16* __restrict__ sh_out,
                                           const float* __restrict__ sh_scalar_gate,
                                           __nv_bfloat16* __restrict__ out_part,
                                           int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float sg = sigmoid_f(sh_scalar_gate[m]);
    const __nv_bfloat16* s = sh_out + static_cast<size_t>(m) * geom::HID;
    __nv_bfloat16* o = out_part + static_cast<size_t>(m) * geom::HID;
    const __half* base = fc2_part_h + static_cast<size_t>(m * geom::TOPK) * geom::HID;

    constexpr int D4 = geom::HID >> 2;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k = 0; k < geom::TOPK; ++k) {
            const uint2 v = reinterpret_cast<const uint2*>(base + static_cast<size_t>(k) * geom::HID)[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            acc[0] += f0.x; acc[1] += f0.y; acc[2] += f1.x; acc[3] += f1.y;
        }
        const uint2 sv = reinterpret_cast<const uint2*>(s)[i];
        const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        const float s0 = __bfloat162float(__float2bfloat16(sg * sf0.x));
        const float s1 = __bfloat162float(__float2bfloat16(sg * sf0.y));
        const float s2 = __bfloat162float(__float2bfloat16(sg * sf1.x));
        const float s3 = __bfloat162float(__float2bfloat16(sg * sf1.y));
        uint2 ov;
        *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __floats2bfloat162_rn(acc[0] + s0, acc[1] + s1);
        *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __floats2bfloat162_rn(acc[2] + s2, acc[3] + s3);
        reinterpret_cast<uint2*>(o)[i] = ov;
    }
}

template <int PF_GRP, int HB_PER_CTA>
inline void launch_moe_pf_wide(const MoeWeights& w, MoeScratch& sc, const __nv_bfloat16* x,
                               __nv_bfloat16* out_part, int M, cudaStream_t st) {
    const int n_routes = M * geom::TOPK;
    const int grid_G = std::min(n_routes, geom::NEXP + (n_routes + PF_GRP - 1) / PF_GRP);
    constexpr int N_HBG = geom::HB / HB_PER_CTA;
    const size_t fc2_smem = static_cast<size_t>(w.t_eb) * PF_GRP * 136 * sizeof(__half);
    if (fc2_smem > 40000) {
        cudaFuncSetAttribute(k_qw38_moe_fc2_multi_hb_dyn<PF_GRP, HB_PER_CTA>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fc2_smem));
    }
    __half* fc2_part_h = reinterpret_cast<__half*>(sc.fc2_part);
    k_qw38_moe_prerot_x<<<M * geom::HB, 32, 0, st>>>(x, w.t_sg, sc.x_had, M);
    k_qw38_moe_build_groups_pf<PF_GRP><<<1, geom::NEXP, 0, st>>>(
        sc.topk_idx, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_off, sc.grp_routes, n_routes);
    k_qw38_moe_fc1_pf_wide<PF_GRP><<<grid_G * w.t_eb, 256, 0, st>>>(
        sc.x_had, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_off, sc.grp_routes,
        w.t_tab, w.t_kmix, w.t_fc1, w.t_ptab, w.t_v1b, w.t_v2, sc.fc1_act, w.t_eb);
    k_qw38_moe_fc2_multi_hb_dyn<PF_GRP, HB_PER_CTA><<<grid_G * N_HBG, 256, fc2_smem, st>>>(
        sc.fc1_act, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_off, sc.grp_routes,
        sc.topk_w, w.t_tab, w.t_fc2, w.t_ptab, w.t_sg, w.t_v3b, fc2_part_h, w.t_eb);
    k_qw38_moe_combine_det_h16<<<M, 256, 0, st>>>(fc2_part_h, sc.sh_out, sc.sh_scalar_gate, out_part, M);
}

template <int PF_GRP, int HB_PER_CTA>
inline void launch_moe_pf_wide_batch(const MoeWeights& w, MoeScratch& sc,
                                     const int* d_n_groups, const int* grp_exp,
                                     const int* grp_cnt, const int* grp_off,
                                     const uint8_t* const* t_ptab, int grid_G, cudaStream_t st) {
    if (grid_G <= 0) return;
    constexpr int N_HBG = geom::HB / HB_PER_CTA;
    const size_t fc2_smem = static_cast<size_t>(w.t_eb) * PF_GRP * 136 * sizeof(__half);
    if (fc2_smem > 40000) {
        cudaFuncSetAttribute(k_qw38_moe_fc2_multi_hb_dyn<PF_GRP, HB_PER_CTA>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(fc2_smem));
    }
    __half* fc2_part_h = reinterpret_cast<__half*>(sc.fc2_part);
    k_qw38_moe_fc1_pf_wide<PF_GRP><<<grid_G * w.t_eb, 256, 0, st>>>(
        sc.x_had, d_n_groups, grp_exp, grp_cnt, grp_off, sc.grp_routes,
        w.t_tab, w.t_kmix, w.t_fc1, t_ptab, w.t_v1b, w.t_v2, sc.fc1_act, w.t_eb);
    k_qw38_moe_fc2_multi_hb_dyn<PF_GRP, HB_PER_CTA><<<grid_G * N_HBG, 256, fc2_smem, st>>>(
        sc.fc1_act, d_n_groups, grp_exp, grp_cnt, grp_off, sc.grp_routes,
        sc.topk_w, w.t_tab, w.t_fc2, t_ptab, w.t_sg, w.t_v3b, fc2_part_h, w.t_eb);
}

// Shared expert activation: sh_gate = bf16(silu(sh_gate) * sh_up) (for large M > 8 cuBLAS path)
__global__ void k_silu_mul_bf16(__nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        gate[i] = __float2bfloat16(silu_f(g) * u);
    }
}

// Combine routed_acc (FP32) + sigmoid(sh_scalar_gate) * sh_out (BF16) -> out_part [M, 2560] BF16 (MTP path)
__global__ void k_qw38_moe_combine(const float* __restrict__ routed_acc,
                                   const __nv_bfloat16* __restrict__ sh_out,
                                   const float* __restrict__ sh_scalar_gate,
                                   __nv_bfloat16* __restrict__ out_part, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float sg = sigmoid_f(sh_scalar_gate[m]);
    const float* r = routed_acc + static_cast<size_t>(m) * geom::HID;
    const __nv_bfloat16* s = sh_out + static_cast<size_t>(m) * geom::HID;
    __nv_bfloat16* o = out_part + static_cast<size_t>(m) * geom::HID;
    for (int d = threadIdx.x; d < geom::HID; d += blockDim.x) {
        const float sv = __bfloat162float(__float2bfloat16(sg * __bfloat162float(s[d])));
        o[d] = __float2bfloat16(r[d] + sv);
    }
}

// MTP BF16 routed expert gather-activate-add (for layer L048 where experts are BF16 3D tensors)
__global__ void k_qw38_mtp_exp_act_add(const __nv_bfloat16* __restrict__ gu_out,
                                       __nv_bfloat16* __restrict__ mid_out,
                                       int sh_i) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < sh_i) {
        const float g = __bfloat162float(gu_out[i]);
        const float u = __bfloat162float(gu_out[sh_i + i]);
        mid_out[i] = __float2bfloat16(silu_f(g) * u);
    }
}

__global__ void k_qw38_mtp_exp_accum(const __nv_bfloat16* __restrict__ dn_out,
                                     const float* __restrict__ topk_w,
                                     float* __restrict__ routed_acc,
                                     int route, int m) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < geom::HID) {
        routed_acc[static_cast<size_t>(m) * geom::HID + d] += topk_w[route] * __bfloat162float(dn_out[d]);
    }
}

// Execute one Qwen3.8 MoE block (512 routed + gated shared expert) -> out_part [M, 2560] BF16.
inline void moe_forward(cublasHandle_t blas, const MoeWeights& w, MoeScratch& sc,
                        const __nv_bfloat16* x, __nv_bfloat16* out_part, int M, cudaStream_t st) {
    const bool use_cpu_hybrid = (M <= 8 && w.is_tr3 && w.cpu_bridge && w.d_is_cold && w.cpu_frac > 0.0f && sc.fc1_part);
    if (use_cpu_hybrid) {
        const int rgrid = (geom::NEXP + 1 + 3) / 4;
        // 1. Router + topk + x_had mirror + hybrid CPU/GPU group split FIRST so CPU starts cold experts IMMEDIATELY!
        if (M == 1) k_qw38_router_and_shgate<1><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
        else if (M <= 4) k_qw38_router_and_shgate<4><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
        else k_qw38_router_and_shgate<8><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
        k_qw38_router_topk10<<<M, 256, 0, st>>>(sc.router_logits, sc.topk_idx, sc.topk_w, M);
        k_qw38_moe_prerot_x_bridge<<<M * geom::HB, 32, 0, st>>>(x, w.t_sg, sc.x_had, w.cpu_bridge->x_had, M);
        const int n_routes = M * geom::TOPK;
        const int grid_G = std::min(n_routes, geom::NEXP + (n_routes + 7) / 8);
        k_qw38_moe_build_groups_hybrid<<<1, geom::NEXP, 0, st>>>(
            sc.topk_idx, sc.topk_w, w.d_is_cold,
            sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
            w.cpu_bridge, w.strata_li, M, w.cpu_frac, w.d_exp_hits);

        // 2. Overlap GPU shared expert + ALL VRAM-hot + GPU-PCIe cold experts behind CPU AVX-512 cold experts!
        if (M == 1) {
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<1>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<1>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else if (M <= 4) {
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<4>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<4>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else {
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<8>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<8>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        }
        if (w.fp8_sh_down.q) launch_fp8_gemv_smallm<false>(sc.sh_gate_buf, w.fp8_sh_down, sc.sh_out, M, st);
        else launch_bf16_gemv_smallm<false>(sc.sh_gate_buf, w.sh_down, sc.sh_out, M, geom::HID, w.sh_i, st);

        k_qw38_moe_fc1_ks2<<<grid_G * w.t_eb * 4, 256, 0, st>>>(
            sc.x_had, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
            w.t_tab, w.t_kmix, w.t_fc1, w.t_ptab, w.t_v1b, sc.fc1_part, w.t_eb, w.fc1_wide);
        k_qw38_moe_fc1_epilogue_ks2<<<n_routes * w.t_eb, 32, 0, st>>>(
            sc.fc1_part, sc.topk_idx, w.t_tab, w.t_v2, sc.fc1_act, M, w.t_eb, w.cpu_bridge->route_on_cpu);
        k_qw38_moe_fc2_grp<<<grid_G * geom::HB, 256, 0, st>>>(
            sc.fc1_act, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
            sc.topk_w, w.t_tab, w.t_fc2, w.t_ptab, w.t_sg, w.t_v3b, sc.fc2_part, w.t_eb, w.fc2_wide);

        // 3. Synchronize CPU cold experts (instant if 0 CPU groups) and deterministically combine!
        k_qw38_cpu_moe_wait<<<1, 1, 0, st>>>(w.cpu_bridge);
        k_qw38_moe_combine_det_m10_hybrid<<<M * 10, 64, 0, st>>>(
            sc.fc2_part, w.cpu_bridge->cpu_fc2_part, w.cpu_bridge->route_on_cpu,
            sc.sh_out, sc.sh_scalar_gate, out_part, M);
        return;
    }

    // 1. Router logits (exact BF16) + shared expert (MXFP8 TC for M >= 16, coalesced FP8/BF16 GEMV for small M)
    const bool use_sh_mx = (M >= qw38_mx_min_m() && w.fp8_sh_gate.mx_sc && w.fp8_sh_up.mx_sc && w.fp8_sh_down.mx_sc && sc.x8);
    if (use_sh_mx) {
        if (M <= 20) {
            const int rgrid = (geom::NEXP + 1 + 3) / 4;
            if (M <= 16) k_qw38_router_and_shgate<16><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            else k_qw38_router_and_shgate<20><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
        } else {
            cublasSetStream(blas, st);
            gemm_bf16_nt_f32(blas, M, geom::NEXP, geom::HID, x, w.router, sc.router_logits);
            gemm_bf16_nt_f32(blas, M, 1, geom::HID, x, w.sh_exp_gate, sc.sh_scalar_gate);
        }
        k_qw38_router_topk10<<<M, 256, 0, st>>>(sc.router_logits, sc.topk_idx, sc.topk_w, M);
        qw38_bf16_to_mx8(x, sc.x8, M, geom::HID, st);
        qw38_gemm_mx8_nt<false>(sc.x8, w.fp8_sh_gate, sc.sh_gate_buf, M, st);
        qw38_gemm_mx8_nt<false>(sc.x8, w.fp8_sh_up, sc.sh_up_buf, M, st);
        {
            const int n = M * w.sh_i;
            k_silu_mul_bf16<<<(n + 255) / 256, 256, 0, st>>>(sc.sh_gate_buf, sc.sh_up_buf, n);
        }
        qw38_bf16_to_mx8(sc.sh_gate_buf, sc.x8, M, w.sh_i, st);
        qw38_gemm_mx8_nt<false>(sc.x8, w.fp8_sh_down, sc.sh_out, M, st);
    } else if ((M <= 20 && w.fp8_sh_gate.q) || M <= 8) {
        const int rgrid = (geom::NEXP + 1 + 3) / 4; // 129 CTAs
        if (M == 1) {
            k_qw38_router_and_shgate<1><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<1>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<1>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else if (M <= 4) {
            k_qw38_router_and_shgate<4><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<4>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<4>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else if (M <= 8) {
            k_qw38_router_and_shgate<8><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            if (w.fp8_sh_gate.q) launch_fp8_sh_gate_up_silu<8>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
            else launch_qw38_sh_gate_up_silu<8>(x, w.sh_gate, w.sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else if (M <= 12) {
            k_qw38_router_and_shgate<12><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            launch_fp8_sh_gate_up_silu<12>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else if (M <= 16) {
            k_qw38_router_and_shgate<16><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            launch_fp8_sh_gate_up_silu<16>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        } else {
            k_qw38_router_and_shgate<20><<<rgrid, 128, 0, st>>>(x, w.router, w.sh_exp_gate, sc.router_logits, sc.sh_scalar_gate, M);
            launch_fp8_sh_gate_up_silu<20>(x, w.fp8_sh_gate, w.fp8_sh_up, sc.sh_gate_buf, M, w.sh_i, st);
        }
        k_qw38_router_topk10<<<M, 256, 0, st>>>(sc.router_logits, sc.topk_idx, sc.topk_w, M);
        if (w.fp8_sh_down.q) launch_fp8_gemv_smallm<false>(sc.sh_gate_buf, w.fp8_sh_down, sc.sh_out, M, st);
        else launch_bf16_gemv_smallm<false>(sc.sh_gate_buf, w.sh_down, sc.sh_out, M, geom::HID, w.sh_i, st);
    } else {
        cublasSetStream(blas, st);
        gemm_bf16_nt_f32(blas, M, geom::NEXP, geom::HID, x, w.router, sc.router_logits);
        k_qw38_router_topk10<<<M, 256, 0, st>>>(sc.router_logits, sc.topk_idx, sc.topk_w, M);
        gemm_bf16_nt(blas, M, w.sh_i, geom::HID, x, w.sh_gate, sc.sh_gate_buf);
        gemm_bf16_nt(blas, M, w.sh_i, geom::HID, x, w.sh_up, sc.sh_up_buf);
        {
            const int n = M * w.sh_i;
            k_silu_mul_bf16<<<(n + 255) / 256, 256, 0, st>>>(sc.sh_gate_buf, sc.sh_up_buf, n);
        }
        gemm_bf16_nt(blas, M, geom::HID, w.sh_i, sc.sh_gate_buf, w.sh_down, sc.sh_out);
        gemm_bf16_nt_f32(blas, M, 1, geom::HID, x, w.sh_exp_gate, sc.sh_scalar_gate);
    }

    // 2. Routed experts + 3. Combine routed + gated shared -> out_part [M, 2560] BF16
    if (w.is_tr3) {
        if (M >= 32 && w.fc1_wide && w.fc2_wide && sc.grp_off && sc.x_had) {
            if (w.strata_pf_fn && w.strata_ctx) {
                w.strata_pf_fn(w.strata_ctx, w.strata_li, w, sc, x, out_part, M, st);
                return;
            }
            if (M >= 128 && w.t_eb <= 5) launch_moe_pf_wide<32, 10>(w, sc, x, out_part, M, st);
            else launch_moe_pf_wide<16, 10>(w, sc, x, out_part, M, st);
            return;
        }
        const int n_routes = M * geom::TOPK;
        int grid_G = 0;
        if (M == 1) {
            k_qw38_moe_groups_m1<<<1, 32, 0, st>>>(sc.topk_idx, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes, w.d_exp_hits);
            grid_G = geom::TOPK;
        } else {
            k_qw38_moe_build_groups<<<1, geom::NEXP, 0, st>>>(
                sc.topk_idx, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes, n_routes, w.d_exp_hits);
            grid_G = std::min(n_routes, geom::NEXP + (n_routes + 7) / 8);
        }

        k_qw38_moe_prerot_x<<<M * geom::HB, 32, 0, st>>>(x, w.t_sg, sc.x_had, M);
        if (M <= 8 && sc.fc1_part) {
            k_qw38_moe_fc1_ks2<<<grid_G * w.t_eb * 4, 256, 0, st>>>(
                sc.x_had, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
                w.t_tab, w.t_kmix, w.t_fc1, w.t_ptab, w.t_v1b, sc.fc1_part, w.t_eb, w.fc1_wide);
            k_qw38_moe_fc1_epilogue_ks2<<<n_routes * w.t_eb, 32, 0, st>>>(
                sc.fc1_part, sc.topk_idx, w.t_tab, w.t_v2, sc.fc1_act, M, w.t_eb);
        } else {
            k_qw38_moe_fc1_grp<<<grid_G * w.t_eb, 256, 0, st>>>(
                sc.x_had, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
                w.t_tab, w.t_kmix, w.t_fc1, w.t_ptab, w.t_v1b, w.t_v2, sc.fc1_act, w.t_eb, w.fc1_wide);
        }

        k_qw38_moe_fc2_grp<<<grid_G * geom::HB, 256, 0, st>>>(
            sc.fc1_act, sc.d_n_groups, sc.grp_exp, sc.grp_cnt, sc.grp_routes,
            sc.topk_w, w.t_tab, w.t_fc2, w.t_ptab, w.t_sg, w.t_v3b, sc.fc2_part, w.t_eb, w.fc2_wide);

        k_qw38_moe_combine_det_m10<<<M * 10, 64, 0, st>>>(sc.fc2_part, sc.sh_out, sc.sh_scalar_gate, out_part, M);
    } else if (w.mtp_gate_up && w.mtp_down) {
        cublasSetStream(blas, st);
        cudaMemsetAsync(sc.routed_acc, 0, static_cast<size_t>(M) * geom::HID * sizeof(float), st);
        std::vector<int> h_idx(static_cast<size_t>(M) * geom::TOPK);
        cudaMemcpyAsync(h_idx.data(), sc.topk_idx, h_idx.size() * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x + static_cast<size_t>(m) * geom::HID;
            for (int k = 0; k < geom::TOPK; ++k) {
                const int route = m * geom::TOPK + k;
                const int e = h_idx[static_cast<size_t>(route)];
                const __nv_bfloat16* gu_w = w.mtp_gate_up + static_cast<size_t>(e) * (2 * w.sh_i) * geom::HID;
                const __nv_bfloat16* dn_w = w.mtp_down + static_cast<size_t>(e) * geom::HID * w.sh_i;
                gemm_bf16_nt(blas, 1, 2 * w.sh_i, geom::HID, xm, gu_w, sc.mtp_gu_buf);
                k_qw38_mtp_exp_act_add<<<(w.sh_i + 255) / 256, 256, 0, st>>>(sc.mtp_gu_buf, sc.mtp_mid_buf, w.sh_i);
                gemm_bf16_nt(blas, 1, geom::HID, w.sh_i, sc.mtp_mid_buf, dn_w, sc.mtp_dn_buf);
                k_qw38_mtp_exp_accum<<<(geom::HID + 255) / 256, 256, 0, st>>>(sc.mtp_dn_buf, sc.topk_w, sc.routed_acc, route, m);
            }
        }
        k_qw38_moe_combine<<<M, 256, 0, st>>>(sc.routed_acc, sc.sh_out, sc.sh_scalar_gate, out_part, M);
    } else {
        cudaMemsetAsync(sc.routed_acc, 0, static_cast<size_t>(M) * geom::HID * sizeof(float), st);
        k_qw38_moe_combine<<<M, 256, 0, st>>>(sc.routed_acc, sc.sh_out, sc.sh_scalar_gate, out_part, M);
    }
}

} // namespace qw38
