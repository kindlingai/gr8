// Native mixed-format dense linear dispatch for Drama 3 (g6tts --weight-mode native).
// Reuses `engine/embed/embed_gemm.cuh` kernels directly on BF16 activations (zero FP16<->BF16 conversion
// overhead!) for Trellis K4 (mcg), INT4, and BF16 without modifying `embed_gemm.cuh`, and adds Drama 3-specific
// FP8_ROW -> FP32/BF16 kernels (supporting arbitrary/odd N such as 4097-row sliced `lm_head` and 1024-row
// residual codebook heads) plus FP8_ROW backbone embedding gather.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../embed/embed_gemm.cuh"
#include "tts_config.h"

namespace g6tts {

using bf16 = __nv_bfloat16;

// Exact round-to-BF16 in FP32 value space (matches upstream fish-speech BF16 tensor ops).
__device__ __forceinline__ float tts_rbf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// ------------------------------------------------------------------------------------------------ Store & scaling helpers

__global__ void k_tts_bf16_to_f32_store(const bf16* __restrict__ src, float* __restrict__ dst, size_t n, int add_res) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(src[i]);
    if (add_res) dst[i] += v;
    else dst[i] = v;
}

__global__ void k_tts_bf16_to_f32_store_scaled(const bf16* __restrict__ src,
                                               const float* __restrict__ row_scale,
                                               float* __restrict__ dst,
                                               int M, int N, int add_res) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = size_t(M) * size_t(N);
    if (i >= n) return;
    const int m = static_cast<int>(i / size_t(N));
    const float v = __bfloat162float(src[i]) * row_scale[m];
    if (add_res) dst[i] += v;
    else dst[i] = v;
}

// BF16 residual update: dst[i] = add_res ? rbf16(dst[i] + bf16(src[i])) : bf16(src[i]).
__global__ void k_tts_res_update_bf16(const bf16* __restrict__ src, float* __restrict__ dst, size_t n, int add_res) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(src[i]);
    dst[i] = add_res ? tts_rbf16(dst[i] + v) : v;
}

// Lossless BF16 <-> FP32 conversion helpers for RefF32 exact-weight verification mode.
__global__ void k_tts_bf16_to_f32_buf(const bf16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __bfloat162float(src[i]);
}

__global__ void k_tts_f32_to_bf16_buf(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16_rn(src[i]);
}

// Bit-exact Parseval-bounded (`suh`-aware) power-of-two per-row dynamic scaling for Trellis K4 activations:
// By Parseval's theorem, ||H128(u)||_2 = ||u||_2, so max_j |H128(u)_j| <= ||u||_2 for every 128-element block u.
// Measuring bm = max_{kb} ||X[m, kb*128..] * max(|suh0..2|)||_2 guarantees ZERO FP16 overflow when bm <= 32768
// while leaving normal/moderate rows completely unscaled (s=1) so small channels never underflow into FP16 subnormals!
// Grid: (M), Block: 256 (8 warps; each warp reduces full 128-element blocks).
__global__ void k_tts_row_scale_pow2_bf16(const bf16* __restrict__ X,
                                          const __half* __restrict__ suh0,
                                          const __half* __restrict__ suh1,
                                          const __half* __restrict__ suh2,
                                          bf16* __restrict__ X_scaled,
                                          float* __restrict__ row_scale,
                                          int M, int K) {
    __shared__ float red[8];
    __shared__ float s_inv;
    const int m = blockIdx.x;
    if (m >= M) return;
    const bf16* xr = X + size_t(m) * K;
    bf16* yr = X_scaled + size_t(m) * K;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    float max_l2_sq = 0.0f;
    for (int kb = warp; kb < nblk; kb += 8) {
        float bsq = 0.0f;
        const int base = kb * 128 + lane * 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int k = base + e;
            const float xv = __bfloat162float(xr[k]);
            float sm = suh0 ? fabsf(__half2float(suh0[k])) : 1.0f;
            if (suh1) sm = fmaxf(sm, fabsf(__half2float(suh1[k])));
            if (suh2) sm = fmaxf(sm, fabsf(__half2float(suh2[k])));
            const float t = xv * sm;
            bsq += t * t;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsq += __shfl_xor_sync(0xffffffffu, bsq, off);
        max_l2_sq = fmaxf(max_l2_sq, bsq);
    }
    if (lane == 0) red[warp] = max_l2_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float bsq_max = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsq_max = fmaxf(bsq_max, __shfl_xor_sync(0xffffffffu, bsq_max, off));
        if (threadIdx.x == 0) {
            const float bm = sqrtf(bsq_max);
            if (bm > 32768.0f && isfinite(bm)) {
                int exp_i = 0;
                (void)frexpf(bm, &exp_i);
                // bm in [0.5, 1) * 2^exp_i => p = exp_i - 15 puts bm / 2^p in [16384.0, 32768.0) (< 65504 FP16 max)
                const int p = exp_i - 15;
                row_scale[m] = ldexpf(1.0f, p);
                s_inv = ldexpf(1.0f, -p);
            } else if (bm > 0.0f && bm < 0.0625f && isfinite(bm)) {
                int exp_i = 0;
                (void)frexpf(bm, &exp_i);
                const int p = exp_i - 1;
                row_scale[m] = ldexpf(1.0f, p);
                s_inv = ldexpf(1.0f, -p);
            } else {
                row_scale[m] = 1.0f;
                s_inv = 1.0f;
            }
        }
    }
    __syncthreads();
    const float inv = s_inv;
    for (int k = threadIdx.x; k < K; k += 256) {
        yr[k] = __float2bfloat16_rn(__bfloat162float(xr[k]) * inv);
    }
}

// Bit-exact power-of-two per-row unscaling in-place on BF16 output Y[M, N].
// Early-exits on rows with `row_scale[m] == 1.0f` (>99.9% of rows), eliminating ~200 DRAM read/write sweeps/step.
__global__ void k_tts_row_unscale_bf16(bf16* __restrict__ Y,
                                       const float* __restrict__ row_scale,
                                       int M, int N) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = size_t(M) * size_t(N);
    if (i >= n) return;
    const int m = static_cast<int>(i / size_t(N));
    const float s = row_scale[m];
    if (s == 1.0f) return;
    Y[i] = __float2bfloat16_rn(__bfloat162float(Y[i]) * s);
}

// Fused Parseval-bounded power-of-two dynamic row scaling + Multi-Output H128 rotation into FP16 A-fragments.
// Eliminates separate `k_tts_row_scale_pow2_bf16` + `d_x_scaled` DRAM round-trip across ALL Trellis projections!
// Grid: (M), Block: 256 (8 warps; each warp handles strided 128-elem K blocks for row `m`).
template <int N_OUT>
__global__ void __launch_bounds__(256) k_tts_scale_rot_h16_row(
    const bf16* __restrict__ X,
    const __half* __restrict__ suh0,
    const __half* __restrict__ suh1,
    const __half* __restrict__ suh2,
    uint8_t* __restrict__ dst0,
    uint8_t* __restrict__ dst1,
    uint8_t* __restrict__ dst2,
    float* __restrict__ row_scale,
    int M, int K) {
    __shared__ float red[8];
    __shared__ float s_inv;
    const int m = blockIdx.x;
    if (m >= M) return;
    const bf16* xr = X + size_t(m) * K;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const int K16 = K >> 4;

    float max_l2_sq = 0.0f;
    for (int kb = warp; kb < nblk; kb += 8) {
        const int base = kb * 128 + lane * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + base);
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float xf[4] = {x01.x, x01.y, x23.x, x23.y};
        float sm[4] = {1.f, 1.f, 1.f, 1.f};
        if (suh0) {
            const uint2 s0 = *reinterpret_cast<const uint2*>(suh0 + base);
            const float2 a = __half22float2(g6emb::emb_as_h2(s0.x));
            const float2 b = __half22float2(g6emb::emb_as_h2(s0.y));
            sm[0] = fabsf(a.x); sm[1] = fabsf(a.y); sm[2] = fabsf(b.x); sm[3] = fabsf(b.y);
        }
        if constexpr (N_OUT >= 2) {
            if (suh1) {
                const uint2 s1 = *reinterpret_cast<const uint2*>(suh1 + base);
                const float2 a = __half22float2(g6emb::emb_as_h2(s1.x));
                const float2 b = __half22float2(g6emb::emb_as_h2(s1.y));
                sm[0] = fmaxf(sm[0], fabsf(a.x)); sm[1] = fmaxf(sm[1], fabsf(a.y));
                sm[2] = fmaxf(sm[2], fabsf(b.x)); sm[3] = fmaxf(sm[3], fabsf(b.y));
            }
        }
        if constexpr (N_OUT >= 3) {
            if (suh2) {
                const uint2 s2 = *reinterpret_cast<const uint2*>(suh2 + base);
                const float2 a = __half22float2(g6emb::emb_as_h2(s2.x));
                const float2 b = __half22float2(g6emb::emb_as_h2(s2.y));
                sm[0] = fmaxf(sm[0], fabsf(a.x)); sm[1] = fmaxf(sm[1], fabsf(a.y));
                sm[2] = fmaxf(sm[2], fabsf(b.x)); sm[3] = fmaxf(sm[3], fabsf(b.y));
            }
        }
        float bsq = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float t = xf[e] * sm[e];
            bsq = fmaf(t, t, bsq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsq += __shfl_xor_sync(0xffffffffu, bsq, off);
        max_l2_sq = fmaxf(max_l2_sq, bsq);
    }
    if (lane == 0) red[warp] = max_l2_sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float bsq_max = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsq_max = fmaxf(bsq_max, __shfl_xor_sync(0xffffffffu, bsq_max, off));
        if (threadIdx.x == 0) {
            const float bm = sqrtf(bsq_max);
            if (bm > 32768.0f && isfinite(bm)) {
                int exp_i = 0;
                (void)frexpf(bm, &exp_i);
                const int p = exp_i - 15;
                row_scale[m] = ldexpf(1.0f, p);
                s_inv = ldexpf(1.0f, -p);
            } else if (bm > 0.0f && bm < 0.0625f && isfinite(bm)) {
                int exp_i = 0;
                (void)frexpf(bm, &exp_i);
                const int p = exp_i - 1;
                row_scale[m] = ldexpf(1.0f, p);
                s_inv = ldexpf(1.0f, -p);
            } else {
                row_scale[m] = 1.0f;
                s_inv = 1.0f;
            }
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const int mb = m >> 4;
    const int lr = m & 15;
    const __half* suhs[3] = {suh0, suh1, suh2};
    uint8_t* dsts[3] = {dst0, dst1, dst2};

    for (int kb = warp; kb < nblk; kb += 8) {
        const int base = kb * 128 + lane * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(xr + base);
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float xs0 = x01.x * inv, xs1 = x01.y * inv, xs2 = x23.x * inv, xs3 = x23.y * inv;
        #pragma unroll
        for (int o = 0; o < N_OUT; ++o) {
            const uint2 sr = *reinterpret_cast<const uint2*>(suhs[o] + base);
            const float2 s01 = __half22float2(g6emb::emb_as_h2(sr.x));
            const float2 s23 = __half22float2(g6emb::emb_as_h2(sr.y));
            float v[4] = {xs0 * s01.x, xs1 * s01.y, xs2 * s23.x, xs3 * s23.y};
            g6emb::emb_had128(v, lane);
            g6emb::emb_store_h16_row(v, lane, lr, true, mb, K16, kb * 8, dsts[o]);
        }
    }
}

// True FP32-output Split-K reducer + H128 * svh * row_scale (+ optional FP32 residual add) for Trellis K4.
// Eliminates intermediate BF16 output quantization on >65504 residual projections (e.g. tower `w2`).
// Grid: (NB = N / 128, ceil(M / 8)), Block: 256 (8 warps, 1 warp per output row).
__global__ void __launch_bounds__(256) k_tts_splitk_reduce_f32_scaled(
    const float* __restrict__ partials,
    const __half* __restrict__ svh,
    const float* __restrict__ row_scale,
    float* __restrict__ y,
    int M, int N, int ks_parts, int add_res) {
    const int bx = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    if (row >= M) return;

    const int c0 = bx * 128;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    const float* base = partials + size_t(bx) * ks_parts * size_t(M) * 128 + size_t(row) * 128 + lane * 4;
    for (int kp = 0; kp < ks_parts; ++kp) {
        const float4 p = *reinterpret_cast<const float4*>(base + size_t(kp) * size_t(M) * 128);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    g6emb::emb_had128(v, lane);
    const uint2 sr = *reinterpret_cast<const uint2*>(svh + c0 + lane * 4);
    const float2 s01 = __half22float2(g6emb::emb_as_h2(sr.x));
    const float2 s23 = __half22float2(g6emb::emb_as_h2(sr.y));
    const float rsc = row_scale[row];
    v[0] = v[0] * s01.x * rsc;
    v[1] = v[1] * s01.y * rsc;
    v[2] = v[2] * s23.x * rsc;
    v[3] = v[3] * s23.y * rsc;
    float* dst = y + size_t(row) * N + c0 + lane * 4;
    if (add_res) {
        float4 cur = *reinterpret_cast<const float4*>(dst);
        cur.x += v[0]; cur.y += v[1]; cur.z += v[2]; cur.w += v[3];
        *reinterpret_cast<float4*>(dst) = cur;
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Exact FP32-dequant, FP32-output INT4 g32 GEMM: Y[M, N] = (add_res ? Y : 0) + X[M, K] @ dequant_f32(q4, s4)^T.
// Avoids both BF16 weight rounding and BF16 output quantization on residual projections (e.g. o_proj, out_proj, sh0.w2).
// Grid: (ceil(N / 4), ceil(M / 8)), Block: 128 (4 warps, 1 warp per output row).
__global__ void __launch_bounds__(128) k_tts_int4_gemm_f32(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ q4,
    const __half* __restrict__ s4,
    float* __restrict__ Y,
    int M, int N, int K, int add_res) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int mcnt = min(8, M - m0);

    const int K32 = K >> 5;
    const uint4* qrow = reinterpret_cast<const uint4*>(q4 + size_t(n) * (K >> 1));
    const __half* srow = s4 + size_t(n) * K32;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g = lane; g < K32; g += 32) {
        const float sc = __half2float(srow[g]);
        const uint4 qv = __ldg(qrow + g);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        float wf[32];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = qw[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (word >> (b * 8)) & 0xffu;
                wf[w * 8 + b * 2 + 0] = static_cast<float>(static_cast<int>(byte & 15u) - 8);
                wf[w * 8 + b * 2 + 1] = static_cast<float>(static_cast<int>(byte >> 4) - 8);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mcnt) {
                const uint4* xm = reinterpret_cast<const uint4*>(X + size_t(m0 + m) * K + size_t(g) * 32);
                float gs = 0.f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint4 xv = xm[u];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    const int base = u * 8;
                    gs = fmaf(f0.x, wf[base + 0], fmaf(f0.y, wf[base + 1], gs));
                    gs = fmaf(f1.x, wf[base + 2], fmaf(f1.y, wf[base + 3], gs));
                    gs = fmaf(f2.x, wf[base + 4], fmaf(f2.y, wf[base + 5], gs));
                    gs = fmaf(f3.x, wf[base + 6], fmaf(f3.y, wf[base + 7], gs));
                }
                acc[m] = fmaf(gs, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mcnt) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                const size_t idx = size_t(m0 + m) * N + n;
                if (add_res) Y[idx] += v;
                else Y[idx] = v;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ FP8_ROW kernels

// Native FP8_ROW backbone embedding lookup + semantic codebook c1 mix (/ sqrt(2)) into BF16-rounded FP32 residual.
// Grid: (M), Block: 256.
__global__ void k_backbone_embed_fp8(const int32_t* __restrict__ rows,
                                     const uint8_t* __restrict__ embed_fp8,
                                     const float* __restrict__ embed_scale,
                                     const bf16* __restrict__ cb_embed,
                                     float* __restrict__ out_f32,
                                     int M, int H, int rw,
                                     int sem0, int sem1, int cb_vocab) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t* row = rows + size_t(m) * rw;
    const int main_id = row[0];
    const bool is_sem = (main_id >= sem0 && main_id <= sem1);
    const int c1 = is_sem ? max(0, min(row[2], cb_vocab - 1)) : 0;
    const uint8_t* te_q = embed_fp8 + size_t(main_id) * H;
    const float sc = embed_scale[main_id];
    const bf16* ce = cb_embed + size_t(cb_vocab + c1) * H;
    float* dst = out_f32 + size_t(m) * H;
    constexpr float inv_sqrt2 = 0.7071067811865475f;

    for (int d = threadIdx.x * 2; d < H; d += blockDim.x * 2) {
        const uint16_t raw = *reinterpret_cast<const uint16_t*>(te_q + d);
        uint32_t h2 = 0;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw));
        const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float v0 = fv.x * sc;
        float v1 = fv.y * sc;
        if (is_sem) {
            v0 = (v0 + __bfloat162float(ce[d])) * inv_sqrt2;
            v1 = (v1 + __bfloat162float(ce[d + 1])) * inv_sqrt2;
        }
        dst[d] = tts_rbf16(v0);
        dst[d + 1] = tts_rbf16(v1);
    }
}

// Exact FP32 backbone embedding lookup (for WeightMode::RefF32 verification).
__global__ void k_backbone_embed_f32(const int32_t* __restrict__ rows,
                                     const float* __restrict__ embed_f32,
                                     const bf16* __restrict__ cb_embed,
                                     float* __restrict__ out_f32,
                                     int M, int H, int rw,
                                     int sem0, int sem1, int cb_vocab) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t* row = rows + size_t(m) * rw;
    const int main_id = row[0];
    const bool is_sem = (main_id >= sem0 && main_id <= sem1);
    const int c1 = is_sem ? max(0, min(row[2], cb_vocab - 1)) : 0;
    const float* te = embed_f32 + size_t(main_id) * H;
    const bf16* ce = cb_embed + size_t(cb_vocab + c1) * H;
    float* dst = out_f32 + size_t(m) * H;
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = te[d];
        if (is_sem) {
            v = (v + __bfloat162float(ce[d])) * inv_sqrt2;
        }
        dst[d] = tts_rbf16(v);
    }
}

// Non-coherent streaming loads bypassing L1 for weight streams (Trellis K4 / INT4 / FP8_ROW).
__device__ __forceinline__ uint4 tts_dense_ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t tts_dense_ld_nc_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// ------------------------------------------------------------------------------------------------ Small-M (M <= 8) Trellis K4 Split-K kernels

// Descriptor for fused 1/2/3-matrix Trellis K4 M <= 8 Split-K projections (same K, independent suh/x_h16/tw/svh/y).
struct TtsMultiTr4Desc {
    const uint8_t* x_h16[3];
    const uint8_t* tw[3];
    const __half* svh[3];
    bf16* y[3];
    int N[3];
    int nb_end[3];
    int64_t sB[3];
    int64_t sG[3];
};

// Zero-SMEM, zero-barrier, register-decode Split-K Trellis K4 kernel for decode batches M <= 8.
// Replaces g6embed's 35 KiB SMEM BM=4 prefill TensorCore kernel (which stalls at 2 CTAs/SM and 1.5 waves on
// NB=72 tower.wqkv / attn.qkv) with 4-6 CTAs/SM streaming 4x128B L1::no_allocate loads per warp, 1-cycle
// warp-shuffle trellis overlap decode (bit-exact EmbTr3Lane4<true>), and L1-cached x_h16 broadcast!
// Grid: (total_NB, ks_parts), Block: 256 (8 warps = 8 trellis tiles c=0..7 covering 128 output cols).
template <int MAX_M, int N_MAT>
__global__ void __launch_bounds__(256, 4) k_tts_tr4_m8_splitk(
    TtsMultiTr4Desc d,
    float* __restrict__ partials,
    int M, int K, int ks_parts) {
    const int bx = blockIdx.x;
    const int kp = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..7 -> tile c within 128-col output block
    const int lane = threadIdx.x & 31; // 0..31 -> r8 = lane>>2 (0..7), q = lane&3 (0..3)
    const int r8 = lane >> 2;
    const int q = lane & 3;
    const int prev_lane = (lane + 31) & 31;

    const int nunits = K >> 6; // 64-K units (4 consecutive k16 steps inside one 128-K super-block)
    const int u_per = (nunits + ks_parts - 1) / ks_parts;
    const int u_lo = kp * u_per;
    const int u_hi = min(nunits, u_lo + u_per);

    int mi = 0;
    if constexpr (N_MAT >= 2) {
        if (bx >= d.nb_end[0]) mi = 1;
    }
    if constexpr (N_MAT >= 3) {
        if (bx >= d.nb_end[1]) mi = 2;
    }
    const int lbx = (mi == 0) ? bx : (bx - d.nb_end[mi - 1]);
    const uint8_t* tw_bx = d.tw[mi] + int64_t(lbx) * d.sB[mi];
    const int64_t sG = d.sG[mi];
    const uint4* x_h16_u4 = reinterpret_cast<const uint4*>(d.x_h16[mi]);

    g6emb::EmbTr3Lane4<true> tl;
    tl.init(lane);

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int u = u_lo; u < u_hi; ++u) {
        const int g = u >> 1;
        const int j0 = (u & 1) << 2;
        const uint8_t* tw_u = tw_bx + int64_t(g) * sG + int64_t(j0 * 8 + warp) * 128;

        // Issue all 4 coalesced 128-byte non-allocating streaming weight loads up front to hide LPDDR5X latency!
        uint32_t cur[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            cur[s] = tts_dense_ld_nc_u32(tw_u + s * 1024 + lane * 4);
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t prev = __shfl_sync(0xffffffffu, cur[s], prev_lane);
            uint32_t f0[2], f1[2];
            tl.decode(prev, cur[s], f0, f1);
            const float2 w00 = __half22float2(g6emb::emb_as_h2(f0[0]));
            const float2 w01 = __half22float2(g6emb::emb_as_h2(f0[1]));
            const float2 w10 = __half22float2(g6emb::emb_as_h2(f1[0]));
            const float2 w11 = __half22float2(g6emb::emb_as_h2(f1[1]));
            const uint4* x_ks = x_h16_u4 + size_t(u * 4 + s) * 32;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 xv = x_ks[m * 4 + q];
                    const float2 x0 = __half22float2(g6emb::emb_as_h2(xv.x));
                    const float2 x1 = __half22float2(g6emb::emb_as_h2(xv.z));
                    acc0[m] = fmaf(x0.x, w00.x, fmaf(x0.y, w00.y, fmaf(x1.x, w01.x, fmaf(x1.y, w01.y, acc0[m]))));
                    acc1[m] = fmaf(x0.x, w10.x, fmaf(x0.y, w10.y, fmaf(x1.x, w11.x, fmaf(x1.y, w11.y, acc1[m]))));
                }
            }
        }
    }

    // 4-lane reduction over q = 0..3 (covers all 16 K elements per ks step) -> coalesced partial write.
    float* p_base = partials + (size_t(bx) * ks_parts + kp) * size_t(M) * 128;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
            if (q == 0) {
                float* dst = p_base + size_t(m) * 128;
                dst[warp * 16 + r8] = v0;
                dst[warp * 16 + r8 + 8] = v1;
            }
        }
    }
}

// Split-K reducer + H128 * svh * row_scale -> BF16 for 1/2/3 Trellis K4 matrices (M <= 8).
// Fuses `row_scale` inline, completely eliminating separate `k_tts_row_unscale_bf16` sweeps!
// Grid: (total_NB), Block: 256 (8 warps = rows 0..7).
template <int N_MAT>
__global__ void __launch_bounds__(256) k_tts_tr4_splitk_reduce_bf16_multi(
    TtsMultiTr4Desc d,
    const float* __restrict__ partials,
    const float* __restrict__ row_scale,
    int M, int ks_parts) {
    const int bx = blockIdx.x;
    const int row = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;

    int mi = 0;
    if constexpr (N_MAT >= 2) {
        if (bx >= d.nb_end[0]) mi = 1;
    }
    if constexpr (N_MAT >= 3) {
        if (bx >= d.nb_end[1]) mi = 2;
    }
    const int lbx = (mi == 0) ? bx : (bx - d.nb_end[mi - 1]);
    const int c0 = lbx * 128;

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    const float* base = partials + size_t(bx) * ks_parts * size_t(M) * 128 + size_t(row) * 128 + lane * 4;
    for (int kp = 0; kp < ks_parts; ++kp) {
        const float4 p = *reinterpret_cast<const float4*>(base + size_t(kp) * size_t(M) * 128);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    g6emb::emb_had128(v, lane);

    const uint2 sr = *reinterpret_cast<const uint2*>(d.svh[mi] + c0 + lane * 4);
    const float2 s01 = __half22float2(g6emb::emb_as_h2(sr.x));
    const float2 s23 = __half22float2(g6emb::emb_as_h2(sr.y));
    const float rsc = row_scale[row];
    v[0] = v[0] * s01.x * rsc;
    v[1] = v[1] * s01.y * rsc;
    v[2] = v[2] * s23.x * rsc;
    v[3] = v[3] * s23.y * rsc;

    *reinterpret_cast<uint2*>(d.y[mi] + size_t(row) * d.N[mi] + c0 + lane * 4) =
        make_uint2(g6emb::emb_pack_bf2(v[0], v[1]), g6emb::emb_pack_bf2(v[2], v[3]));
}

inline int pick_tr4_m8_ks(int total_NB, int M, int K, size_t acc_floats) {
    const int nunits = K >> 6; // 64-K units (32 for K=2048, 64 for K=4096, 96 for K=6144)
    if (nunits <= 1 || total_NB <= 0) return 1;
    int ks = ((M <= 2 ? 288 : 192) + total_NB - 1) / total_NB;
    // Exact 48-SM wave multiples for hot Drama 3 shapes (NB=72 tower.wqkv/attn.qkv, NB=96 dual, NB=16 o_proj/w2).
    if (total_NB == 72) {
        ks = (nunits >= 32) ? 4 : 2; // 288 = 6x48 SMs (zero tail wave!)
    } else if (total_NB == 96) {
        ks = (nunits >= 32) ? 2 : 1; // 192 = 4x48 SMs
    } else if (total_NB == 16 && nunits >= 64) {
        ks = (nunits == 96) ? 12 : 16; // 192 = 4x48 (K=6144 exact) / 256 (K=4096 exact)
    }
    ks = std::min(ks, std::max(1, nunits / 4));
    const size_t max_ks = std::max<size_t>(1, acc_floats / (size_t(total_NB) * size_t(M) * 128));
    ks = std::max(1, std::min(ks, static_cast<int>(max_ks)));
    // Clamp to guarantee zero empty Split-K partitions!
    const int u_per = (nunits + ks - 1) / ks;
    ks = (nunits + u_per - 1) / u_per;
    return std::max(1, ks);
}

template <int N_MAT>
inline void launch_tr4_m8_splitk_partials(const TtsMultiTr4Desc& d, float* partials,
                                          int total_NB, int M, int K, int ks, cudaStream_t st) {
    const dim3 grid(total_NB, ks);
    if (M <= 1) {
        k_tts_tr4_m8_splitk<1, N_MAT><<<grid, 256, 0, st>>>(d, partials, M, K, ks);
    } else if (M <= 2) {
        k_tts_tr4_m8_splitk<2, N_MAT><<<grid, 256, 0, st>>>(d, partials, M, K, ks);
    } else if (M <= 4) {
        k_tts_tr4_m8_splitk<4, N_MAT><<<grid, 256, 0, st>>>(d, partials, M, K, ks);
    } else {
        k_tts_tr4_m8_splitk<8, N_MAT><<<grid, 256, 0, st>>>(d, partials, M, K, ks);
    }
}

// Fast M==1 SMEM-cached FP8_ROW GEMV (`lm_head` [4097, 2048] and 9 residual heads [1024, 2048]).
// Caches X[0, 0..K-1] (4 KiB for K=2048) in SMEM once per 8-warp block and streams FP8 weights via L1::no_allocate.
// Grid: (ceil(N / 8)), Block: 256 (8 warps, 1 warp per output row).
__global__ void __launch_bounds__(256) k_tts_fp8_row_gemv_f32(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ Wq,
    const float* __restrict__ Wsc,
    float* __restrict__ Y,
    int N, int K, int add_res) {
    __shared__ uint4 s_x[256]; // 4 KiB = 2048 BF16 elements
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 8 + warp;
    if (tid * 8 < K) {
        s_x[tid] = reinterpret_cast<const uint4*>(X)[tid];
    }
    __syncthreads();
    if (n >= N) return;

    const uint8_t* wrow = Wq + size_t(n) * K;
    const int K16 = K >> 4;
    float acc = 0.0f;

    #pragma unroll 4
    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = tts_dense_ld_nc_v4(wrow + size_t(i) * 16);
        const uint4 x0 = s_x[2 * i + 0];
        const uint4 x1 = s_x[2 * i + 1];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint32_t xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint16_t lo = static_cast<uint16_t>(words[w] & 0xffffu);
            const uint16_t hi = static_cast<uint16_t>(words[w] >> 16);
            uint32_t h0 = 0, h1 = 0;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            const float2 xv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * w + 0]));
            const float2 xv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[2 * w + 1]));
            acc = fmaf(xv0.x, wf0.x, fmaf(xv0.y, wf0.y, fmaf(xv1.x, wf1.x, fmaf(xv1.y, wf1.y, acc))));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const float out_v = acc * Wsc[n];
        if (add_res) Y[n] += out_v;
        else Y[n] = out_v;
    }
}

// Exact FP8_ROW GEMM: Y[M, N] (FP32) = (add_res ? Y : 0) + X[M, K] (BF16) @ (Wq[N, K] * Wsc[N])^T.
// Supports arbitrary N (including odd N = 4097 for sliced lm_head, N = 1024 for residual heads, N = 1)
// and any K divisible by 16. Grid: (ceil(N / 8), ceil(M / 8)), Block: 256 (8 warps, 1 warp per output row).
__global__ void __launch_bounds__(256) k_tts_fp8_row_gemm_f32(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ Wq,
    const float* __restrict__ Wsc,
    float* __restrict__ Y,
    int M, int N, int K, int add_res) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int mcnt = min(8, M - m0);

    const uint8_t* wrow = Wq + size_t(n) * K;
    const int K16 = K >> 4;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = tts_dense_ld_nc_v4(wrow + size_t(i) * 16);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float2 wf[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint16_t lo = static_cast<uint16_t>(words[w] & 0xffffu);
            const uint16_t hi = static_cast<uint16_t>(words[w] >> 16);
            uint32_t h0 = 0, h1 = 0;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
            wf[w * 2 + 0] = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            wf[w * 2 + 1] = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mcnt) {
                const uint4* xm = reinterpret_cast<const uint4*>(X + size_t(m0 + m) * K);
                const uint4 x0 = xm[2 * i + 0];
                const uint4 x1 = xm[2 * i + 1];
                const uint32_t xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float s = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[u]));
                    s = fmaf(xv.x, wf[u].x, fmaf(xv.y, wf[u].y, s));
                }
                acc[m] += s;
            }
        }
    }

    const float sc = Wsc[n];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mcnt) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                const size_t idx = size_t(m0 + m) * N + n;
                if (add_res) Y[idx] += v * sc;
                else Y[idx] = v * sc;
            }
        }
    }
}

// Exact FP8_ROW GEMM with BF16 output (for non-128-aligned dense projections if any fall back to FP8_ROW).
__global__ void __launch_bounds__(128) k_tts_fp8_row_gemm_bf16(
    const bf16* __restrict__ X,
    const uint8_t* __restrict__ Wq,
    const float* __restrict__ Wsc,
    bf16* __restrict__ Y,
    int M, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * 8;
    if (n >= N || m0 >= M) return;
    const int mcnt = min(8, M - m0);

    const uint4* wrow = reinterpret_cast<const uint4*>(Wq + size_t(n) * K);
    const int K16 = K >> 4;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = __ldg(wrow + i);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float2 wf[8];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint16_t lo = static_cast<uint16_t>(words[w] & 0xffffu);
            const uint16_t hi = static_cast<uint16_t>(words[w] >> 16);
            uint32_t h0 = 0, h1 = 0;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
            wf[w * 2 + 0] = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            wf[w * 2 + 1] = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < mcnt) {
                const uint4* xm = reinterpret_cast<const uint4*>(X + size_t(m0 + m) * K);
                const uint4 x0 = xm[2 * i + 0];
                const uint4 x1 = xm[2 * i + 1];
                const uint32_t xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float s = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xs[u]));
                    s = fmaf(xv.x, wf[u].x, fmaf(xv.y, wf[u].y, s));
                }
                acc[m] += s;
            }
        }
    }

    const float sc = Wsc[n];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < mcnt) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) Y[size_t(m0 + m) * N + n] = __float2bfloat16_rn(v * sc);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Workspace & dispatch

struct DenseWorkspace {
    bool initialized = false;
    g6emb::GemmWorkspace emb_ws;
    bf16* d_y0_bf16 = nullptr;   // [max_M, 9216] scratch for Trellis/INT4 -> FP32 store
    bf16* d_x_scaled = nullptr;  // [max_M, 6144] power-of-two scaled activations for FP16-safe Trellis K4
    float* d_row_scale = nullptr;// [max_M] exact power-of-two row scales
    size_t scratch_bytes = 0;

    ~DenseWorkspace() { release(); }

    void release() {
        if (d_y0_bf16) { cudaFree(d_y0_bf16); d_y0_bf16 = nullptr; }
        if (d_x_scaled) { cudaFree(d_x_scaled); d_x_scaled = nullptr; }
        if (d_row_scale) { cudaFree(d_row_scale); d_row_scale = nullptr; }
        emb_ws.release();
        scratch_bytes = 0;
        initialized = false;
    }

    void init(int max_M) {
        release();
        const int M_cap = std::max(16, max_M);
        // Reserve 3x x_rot for fused triple Trellis K4 GEMMs (Q+K+V) up to K=6144.
        emb_ws.init(M_cap * 3, 6144, size_t(8) << 20);
        const size_t nb_y = size_t(M_cap) * 9216 * sizeof(bf16);
        const size_t nb_x = size_t(M_cap) * 6144 * sizeof(bf16);
        const size_t nb_s = size_t(M_cap) * sizeof(float);
        if (cudaMalloc(&d_y0_bf16, nb_y) != cudaSuccess ||
            cudaMalloc(&d_x_scaled, nb_x) != cudaSuccess ||
            cudaMalloc(&d_row_scale, nb_s) != cudaSuccess) {
            release();
            throw std::runtime_error("g6tts DenseWorkspace: cudaMalloc failed");
        }
        // Zero-initialize x_rot once so padding rows >= M in m16n8k16 tiles never contain uninitialized NaNs.
        if (emb_ws.x_rot && emb_ws.x_rot_bytes > 0) {
            cudaMemset(emb_ws.x_rot, 0, emb_ws.x_rot_bytes);
        }
        scratch_bytes = nb_y + nb_x + nb_s;
        initialized = true;
    }
};

// Native linear projection with BF16 output: Y[M, W.out] = X[M, W.inp] @ W^T.
inline void tts_native_linear_bf16(const bf16* X, const g6emb::DevMatrix& W, bf16* Y,
                                   int M, DenseWorkspace& ws, cublasHandle_t blas, cudaStream_t st) {
    if (M <= 0) return;
    if (W.fmt == g6emb::FMT_FP8_ROW) {
        const dim3 grid((W.out + 3) / 4, (M + 7) / 8);
        k_tts_fp8_row_gemm_bf16<<<grid, 128, 0, st>>>(X, W.data, W.scale, Y, M, W.out, W.inp);
        return;
    }
    if (W.fmt == g6emb::FMT_BF16) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(blas, st);
        cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W.out, M, W.inp,
                                        &alpha, W.bf16, CUDA_R_16BF, W.inp,
                                        X, CUDA_R_16BF, W.inp,
                                        &beta, Y, CUDA_R_16BF, W.out,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("tts_native_linear_bf16: cublasGemmEx failed");
        return;
    }
    if (W.fmt == g6emb::FMT_TRELLIS) {
        k_tts_scale_rot_h16_row<1><<<M, 256, 0, st>>>(
            X, W.suh, nullptr, nullptr, ws.emb_ws.x_rot, nullptr, nullptr, ws.d_row_scale, M, W.inp);
        if (M <= 8 && (W.inp & 127) == 0 && (W.out & 127) == 0) {
            const int NB = W.out / 128;
            const int ks = pick_tr4_m8_ks(NB, M, W.inp, ws.emb_ws.acc_floats);
            TtsMultiTr4Desc d{};
            d.x_h16[0] = ws.emb_ws.x_rot;
            d.tw[0] = W.data;
            d.svh[0] = W.svh;
            d.y[0] = Y;
            d.N[0] = W.out;
            d.nb_end[0] = NB;
            d.sB[0] = W.sB;
            d.sG[0] = W.sG;
            launch_tr4_m8_splitk_partials<1>(d, ws.emb_ws.f32_acc, NB, M, W.inp, ks, st);
            k_tts_tr4_splitk_reduce_bf16_multi<1><<<NB, 256, 0, st>>>(
                d, ws.emb_ws.f32_acc, ws.d_row_scale, M, ks);
            return;
        }
        g6emb::launch_trellis_with_rot(W, nullptr, Y, M, false, ws.emb_ws, st);
        const size_t y_n = size_t(M) * W.out;
        k_tts_row_unscale_bf16<<<static_cast<unsigned>((y_n + 255) / 256), 256, 0, st>>>(Y, ws.d_row_scale, M, W.out);
        return;
    }
    g6emb::linear_forward(X, W, nullptr, Y, M, false, ws.emb_ws, st);
}

// Runs Split-K FP32 Trellis projection using already-rotated `ws.emb_ws.x_rot` and `ws.d_row_scale` (for M <= 64).
inline void tts_native_trellis_f32_from_rot(const g6emb::DevMatrix& W, float* Y,
                                            int M, bool add_res, DenseWorkspace& ws, cudaStream_t st) {
    if (M <= 0) return;
    const int NB = W.out / 128;
    if (M <= 8 && (W.inp & 127) == 0 && (W.out & 127) == 0) {
        const int ks = pick_tr4_m8_ks(NB, M, W.inp, ws.emb_ws.acc_floats);
        TtsMultiTr4Desc d{};
        d.x_h16[0] = ws.emb_ws.x_rot;
        d.tw[0] = W.data;
        d.svh[0] = W.svh;
        d.N[0] = W.out;
        d.nb_end[0] = NB;
        d.sB[0] = W.sB;
        d.sG[0] = W.sG;
        launch_tr4_m8_splitk_partials<1>(d, ws.emb_ws.f32_acc, NB, M, W.inp, ks, st);
        k_tts_splitk_reduce_f32_scaled<<<dim3(NB, 1), 256, 0, st>>>(
            ws.emb_ws.f32_acc, W.svh, ws.d_row_scale, Y, M, W.out, ks, add_res ? 1 : 0);
        return;
    }
    const int nst = std::max(1, W.inp / 32);
    int ks = (W.inp >= 4096) ? 6 : 4;
    if (NB * ks > 128) ks = std::max(1, 96 / std::max(1, NB));
    ks = std::min(ks, std::max(1, nst / 4));
    const size_t max_ks = std::max<size_t>(1, ws.emb_ws.acc_floats / (size_t(NB) * size_t(M) * 128));
    ks = std::max(1, std::min(ks, static_cast<int>(max_ks)));
    g6emb::k_emb_tr_h16_splitk<<<dim3(NB, ks), g6emb::EmbTrH16Cfg<4>::NTH, g6emb::EmbTrH16Cfg<4>::SMEM, st>>>(
        ws.emb_ws.x_rot, W.data, ws.emb_ws.f32_acc, M, W.inp, W.sB, W.sG, ks);
    k_tts_splitk_reduce_f32_scaled<<<dim3(NB, (M + 7) / 8), 256, 0, st>>>(
        ws.emb_ws.f32_acc, W.svh, ws.d_row_scale, Y, M, W.out, ks, add_res ? 1 : 0);
}

// Native linear projection with FP32 output (and optional residual add): Y[M, out_rows] = (add_res ? Y : 0) + X @ W^T.
// Supports slicing `out_rows <= W.out` (e.g. 1024 for residual heads or 4097 for lm_head).
inline void tts_native_linear_f32(const bf16* X, const g6emb::DevMatrix& W, float* Y,
                                  int M, int out_rows, bool add_res,
                                  DenseWorkspace& ws, cublasHandle_t blas, cudaStream_t st) {
    if (M <= 0) return;
    const int N = (out_rows > 0) ? std::min(out_rows, W.out) : W.out;
    if (W.fmt == g6emb::FMT_FP8_ROW) {
        if (M == 1 && W.inp <= 2048) {
            k_tts_fp8_row_gemv_f32<<<(N + 7) / 8, 256, 0, st>>>(X, W.data, W.scale, Y, N, W.inp, add_res ? 1 : 0);
        } else {
            const dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_tts_fp8_row_gemm_f32<<<grid, 256, 0, st>>>(X, W.data, W.scale, Y, M, N, W.inp, add_res ? 1 : 0);
        }
        return;
    }
    if (W.fmt == g6emb::FMT_BF16) {
        const float alpha = 1.0f, beta = add_res ? 1.0f : 0.0f;
        cublasSetStream(blas, st);
        cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, W.inp,
                                        &alpha, W.bf16, CUDA_R_16BF, W.inp,
                                        X, CUDA_R_16BF, W.inp,
                                        &beta, Y, CUDA_R_32F, N,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("tts_native_linear_f32: cublasGemmEx failed");
        return;
    }
    // Trellis K4 / INT4: direct true-FP32 output kernels (zero intermediate BF16 output quantization).
    if (N != W.out) {
        throw std::runtime_error("tts_native_linear_f32: partial row slice unsupported for format " + std::to_string(W.fmt));
    }
    if (W.fmt == g6emb::FMT_TRELLIS) {
        if (M <= 8 && (W.inp & 127) == 0 && (W.out & 127) == 0) {
            k_tts_scale_rot_h16_row<1><<<M, 256, 0, st>>>(
                X, W.suh, nullptr, nullptr, ws.emb_ws.x_rot, nullptr, nullptr, ws.d_row_scale, M, W.inp);
            tts_native_trellis_f32_from_rot(W, Y, M, add_res, ws, st);
            return;
        }
        const int NB = W.out / 128;
        const int nst = std::max(1, W.inp / 32);
        // Chunk M in slices of <= 64 rows so k_emb_tr_h16_splitk (BM=4 -> 64 rows) produces exact FP32 partials.
        for (int r0 = 0; r0 < M; r0 += 64) {
            const int rows = std::min(64, M - r0);
            int ks = (W.inp >= 4096) ? 6 : 4;
            if (NB * ks > 128) ks = std::max(1, 96 / std::max(1, NB));
            ks = std::min(ks, std::max(1, nst / 4));
            const size_t max_ks = std::max<size_t>(1, ws.emb_ws.acc_floats / (size_t(NB) * size_t(rows) * 128));
            ks = std::max(1, std::min(ks, static_cast<int>(max_ks)));
            k_tts_scale_rot_h16_row<1><<<rows, 256, 0, st>>>(
                X + size_t(r0) * W.inp, W.suh, nullptr, nullptr,
                ws.emb_ws.x_rot, nullptr, nullptr, ws.d_row_scale + r0, rows, W.inp);
            g6emb::k_emb_tr_h16_splitk<<<dim3(NB, ks), g6emb::EmbTrH16Cfg<4>::NTH, g6emb::EmbTrH16Cfg<4>::SMEM, st>>>(
                ws.emb_ws.x_rot, W.data, ws.emb_ws.f32_acc, rows, W.inp, W.sB, W.sG, ks);
            k_tts_splitk_reduce_f32_scaled<<<dim3(NB, (rows + 7) / 8), 256, 0, st>>>(
                ws.emb_ws.f32_acc, W.svh, ws.d_row_scale + r0, Y + size_t(r0) * W.out, rows, W.out, ks, add_res ? 1 : 0);
        }
        return;
    }
    if (W.fmt == g6emb::FMT_INT4) {
        const dim3 grid((W.out + 3) / 4, (M + 7) / 8);
        k_tts_int4_gemm_f32<<<grid, 128, 0, st>>>(X, W.data, W.s4, Y, M, W.out, W.inp, add_res ? 1 : 0);
        return;
    }
    const size_t y_n = size_t(M) * W.out;
    g6emb::linear_forward(X, W, nullptr, ws.d_y0_bf16, M, false, ws.emb_ws, st);
    k_tts_bf16_to_f32_store<<<static_cast<unsigned>((y_n + 255) / 256), 256, 0, st>>>(
        ws.d_y0_bf16, Y, y_n, add_res ? 1 : 0);
}

// Fused dual native projection (e.g. w1+w3, shared_gate+up, or in_proj_qkv+in_proj_z):
// fuses row scaling + H128 rotation into ONE kernel and launches k_emb_tr_h16_multi<BM, 2> directly.
inline void tts_native_linear_dual_bf16(const bf16* X,
                                        const g6emb::DevMatrix& W0, const g6emb::DevMatrix& W1,
                                        bf16* Y0, bf16* Y1, int M,
                                        DenseWorkspace& ws, cublasHandle_t blas, cudaStream_t st) {
    if (M <= 0) return;
    if (W0.fmt == g6emb::FMT_TRELLIS && W1.fmt == g6emb::FMT_TRELLIS && W0.inp == W1.inp) {
        const size_t rb = (size_t(M) + 15) / 16;
        const size_t k16 = (size_t(W0.inp) + 15) / 16;
        const size_t one_bytes = rb * k16 * 512;
        if (one_bytes * 2 <= ws.emb_ws.x_rot_bytes) {
            uint8_t* x0 = ws.emb_ws.x_rot;
            uint8_t* x1 = ws.emb_ws.x_rot + one_bytes;
            k_tts_scale_rot_h16_row<2><<<M, 256, 0, st>>>(
                X, W0.suh, W1.suh, nullptr, x0, x1, nullptr, ws.d_row_scale, M, W0.inp);
            if (M <= 8 && (W0.inp & 127) == 0 && (W0.out & 127) == 0 && (W1.out & 127) == 0) {
                TtsMultiTr4Desc td{};
                td.x_h16[0] = x0; td.x_h16[1] = x1;
                td.tw[0] = W0.data; td.tw[1] = W1.data;
                td.svh[0] = W0.svh; td.svh[1] = W1.svh;
                td.y[0] = Y0; td.y[1] = Y1;
                td.N[0] = W0.out; td.N[1] = W1.out;
                td.nb_end[0] = W0.out / 128;
                td.nb_end[1] = td.nb_end[0] + W1.out / 128;
                td.sB[0] = W0.sB; td.sB[1] = W1.sB;
                td.sG[0] = W0.sG; td.sG[1] = W1.sG;
                const int total_NB = td.nb_end[1];
                const int ks = pick_tr4_m8_ks(total_NB, M, W0.inp, ws.emb_ws.acc_floats);
                launch_tr4_m8_splitk_partials<2>(td, ws.emb_ws.f32_acc, total_NB, M, W0.inp, ks, st);
                k_tts_tr4_splitk_reduce_bf16_multi<2><<<total_NB, 256, 0, st>>>(
                    td, ws.emb_ws.f32_acc, ws.d_row_scale, M, ks);
                return;
            }
            g6emb::MultiTrDesc d;
            d.x_h16[0] = x0; d.x_h16[1] = x1;
            d.tw[0] = W0.data; d.tw[1] = W1.data;
            d.svh[0] = W0.svh; d.svh[1] = W1.svh;
            d.y[0] = Y0; d.y[1] = Y1;
            d.N[0] = W0.out; d.N[1] = W1.out;
            d.nb_end[0] = W0.out / 128;
            d.nb_end[1] = d.nb_end[0] + W1.out / 128;
            d.sB[0] = W0.sB; d.sB[1] = W1.sB;
            d.sG[0] = W0.sG; d.sG[1] = W1.sG;
            const int RB = static_cast<int>(rb);
            if (M >= 128) {
                g6emb::k_emb_tr_h16_multi<8, 2><<<dim3(d.nb_end[1], (RB + 7) / 8),
                    g6emb::EmbTrH16Cfg<8>::NTH, g6emb::EmbTrH16Cfg<8>::SMEM, st>>>(d, M, W0.inp);
            } else {
                g6emb::k_emb_tr_h16_multi<4, 2><<<dim3(d.nb_end[1], (RB + 3) / 4),
                    g6emb::EmbTrH16Cfg<4>::NTH, g6emb::EmbTrH16Cfg<4>::SMEM, st>>>(d, M, W0.inp);
            }
            const size_t n0 = size_t(M) * W0.out;
            const size_t n1 = size_t(M) * W1.out;
            k_tts_row_unscale_bf16<<<static_cast<unsigned>((n0 + 255) / 256), 256, 0, st>>>(Y0, ws.d_row_scale, M, W0.out);
            k_tts_row_unscale_bf16<<<static_cast<unsigned>((n1 + 255) / 256), 256, 0, st>>>(Y1, ws.d_row_scale, M, W1.out);
            return;
        }
    }
    tts_native_linear_bf16(X, W0, Y0, M, ws, blas, st);
    tts_native_linear_bf16(X, W1, Y1, M, ws, blas, st);
}

// Fused triple native projection (FullAttn Q+K+V): fuses row scaling + H128 rotation into ONE kernel.
inline void tts_native_linear_triple_bf16(const bf16* X,
                                          const g6emb::DevMatrix& W0, const g6emb::DevMatrix& W1, const g6emb::DevMatrix& W2,
                                          bf16* Y0, bf16* Y1, bf16* Y2, int M,
                                          DenseWorkspace& ws, cublasHandle_t blas, cudaStream_t st) {
    if (M <= 0) return;
    if (W0.fmt == g6emb::FMT_TRELLIS && W1.fmt == g6emb::FMT_TRELLIS && W2.fmt == g6emb::FMT_TRELLIS &&
        W0.inp == W1.inp && W0.inp == W2.inp) {
        const size_t rb = (size_t(M) + 15) / 16;
        const size_t k16 = (size_t(W0.inp) + 15) / 16;
        const size_t one_bytes = rb * k16 * 512;
        if (one_bytes * 3 <= ws.emb_ws.x_rot_bytes) {
            uint8_t* x0 = ws.emb_ws.x_rot;
            uint8_t* x1 = ws.emb_ws.x_rot + one_bytes;
            uint8_t* x2 = ws.emb_ws.x_rot + one_bytes * 2;
            k_tts_scale_rot_h16_row<3><<<M, 256, 0, st>>>(
                X, W0.suh, W1.suh, W2.suh, x0, x1, x2, ws.d_row_scale, M, W0.inp);
            if (M <= 8 && (W0.inp & 127) == 0 && (W0.out & 127) == 0 && (W1.out & 127) == 0 && (W2.out & 127) == 0) {
                TtsMultiTr4Desc td{};
                td.x_h16[0] = x0; td.x_h16[1] = x1; td.x_h16[2] = x2;
                td.tw[0] = W0.data; td.tw[1] = W1.data; td.tw[2] = W2.data;
                td.svh[0] = W0.svh; td.svh[1] = W1.svh; td.svh[2] = W2.svh;
                td.y[0] = Y0; td.y[1] = Y1; td.y[2] = Y2;
                td.N[0] = W0.out; td.N[1] = W1.out; td.N[2] = W2.out;
                td.nb_end[0] = W0.out / 128;
                td.nb_end[1] = td.nb_end[0] + W1.out / 128;
                td.nb_end[2] = td.nb_end[1] + W2.out / 128;
                td.sB[0] = W0.sB; td.sB[1] = W1.sB; td.sB[2] = W2.sB;
                td.sG[0] = W0.sG; td.sG[1] = W1.sG; td.sG[2] = W2.sG;
                const int total_NB = td.nb_end[2];
                const int ks = pick_tr4_m8_ks(total_NB, M, W0.inp, ws.emb_ws.acc_floats);
                launch_tr4_m8_splitk_partials<3>(td, ws.emb_ws.f32_acc, total_NB, M, W0.inp, ks, st);
                k_tts_tr4_splitk_reduce_bf16_multi<3><<<total_NB, 256, 0, st>>>(
                    td, ws.emb_ws.f32_acc, ws.d_row_scale, M, ks);
                return;
            }
            g6emb::MultiTrDesc d;
            d.x_h16[0] = x0; d.x_h16[1] = x1; d.x_h16[2] = x2;
            d.tw[0] = W0.data; d.tw[1] = W1.data; d.tw[2] = W2.data;
            d.svh[0] = W0.svh; d.svh[1] = W1.svh; d.svh[2] = W2.svh;
            d.y[0] = Y0; d.y[1] = Y1; d.y[2] = Y2;
            d.N[0] = W0.out; d.N[1] = W1.out; d.N[2] = W2.out;
            d.nb_end[0] = W0.out / 128;
            d.nb_end[1] = d.nb_end[0] + W1.out / 128;
            d.nb_end[2] = d.nb_end[1] + W2.out / 128;
            d.sB[0] = W0.sB; d.sB[1] = W1.sB; d.sB[2] = W2.sB;
            d.sG[0] = W0.sG; d.sG[1] = W1.sG; d.sG[2] = W2.sG;
            const int RB = static_cast<int>(rb);
            if (M >= 128) {
                g6emb::k_emb_tr_h16_multi<8, 3><<<dim3(d.nb_end[2], (RB + 7) / 8),
                    g6emb::EmbTrH16Cfg<8>::NTH, g6emb::EmbTrH16Cfg<8>::SMEM, st>>>(d, M, W0.inp);
            } else {
                g6emb::k_emb_tr_h16_multi<4, 3><<<dim3(d.nb_end[2], (RB + 3) / 4),
                    g6emb::EmbTrH16Cfg<4>::NTH, g6emb::EmbTrH16Cfg<4>::SMEM, st>>>(d, M, W0.inp);
            }
            const size_t n0 = size_t(M) * W0.out;
            const size_t n1 = size_t(M) * W1.out;
            const size_t n2 = size_t(M) * W2.out;
            k_tts_row_unscale_bf16<<<static_cast<unsigned>((n0 + 255) / 256), 256, 0, st>>>(Y0, ws.d_row_scale, M, W0.out);
            k_tts_row_unscale_bf16<<<static_cast<unsigned>((n1 + 255) / 256), 256, 0, st>>>(Y1, ws.d_row_scale, M, W1.out);
            k_tts_row_unscale_bf16<<<static_cast<unsigned>((n2 + 255) / 256), 256, 0, st>>>(Y2, ws.d_row_scale, M, W2.out);
            return;
        }
    }
    tts_native_linear_bf16(X, W0, Y0, M, ws, blas, st);
    tts_native_linear_bf16(X, W1, Y1, M, ws, blas, st);
    tts_native_linear_bf16(X, W2, Y2, M, ws, blas, st);
}

} // namespace g6tts
