// Inkling-2-Small trunk attention on one rank (sm_121a). Our own code. The twin of ink2ref::Model::attention
// (engine/ref/ink2/ink2_cpu_ref.h); the shapes, weights and state are in ink2_attn.h.
//
//   attn_forward   qi, ki, vi [M][H] BF16 (the normed inputs; ki = vi = qi on a local layer) ->
//     1. kp, vp, q_raw, r_raw, gate, sink = bf16(input W^T)                                    (ink2::gemm)
//     2. kc, vc = the K / V short convolution of kp, vp (static on a local layer, dynamic on a global one)
//     3. K = bf16(kc * min(1, 2 sqrt(hd) / (|kc| + eps))), V = bf16(vc / sqrt(mean(vc^2) + eps)) per K / V head,
//        into the batch's staging rows, and on a global layer into the slot's pages
//     4. per (row, query head): q = bf16(q_raw * q_clip * min(1, 2 sqrt(hd) / (| . | + eps))), r the same over rel_dim;
//        on a global layer both times tau(pos), rounded again; score(key) = q . K / sqrt(hd) + r . rel_proj[:, dist]
//        (dist < rel_win); softmax over the visible keys with the sink logit in the denominator only;
//        og = bf16(bf16(sum p V) * sigmoid(gate))
//     5. out = og wo^T: BF16 [M][H], or the rank's fp32 partial for a sum over ranks (ink2::sum_ranks)
//   attn_commit    after the forward, for the accepted rows: the staged K / V into the ring of a local layer, and the
//                  K / V convolution inputs into hist_k / hist_v
//
// Rows are ink2::Rows (ink2_sconv.cuh): any mix of slots, each a run of consecutive positions.
//
// The forward writes no state a later step can see: a local layer reads the keys of the row's own run from the staging
// rows and older ones from the ring, and a global layer writes only page entries at the batch's own positions, which
// the next step from the accepted position writes again before it reads them. So a speculative step is forward, then
// commit with the accepted rows; nothing is saved or restored, at any position and for any number of accepted rows
// (0 = no commit at all). The AttnWork of a layer must stay as the forward left it until its commit.
//
// The core. A CTA = (row, query head, span of 256 keys), 128 threads. A thread scores one key (the dot product and
// the relative logit in index order, as the reference), the CTA folds 128 keys at a time into a running (maximum,
// sum of exp, sum of exp * V) with thread d holding component d of V. One span: the CTA merges the sink and writes og.
// More spans (a global layer past 256 positions, a local one with a window over 256): every CTA writes its partial
// and a merge kernel folds them in span order after the sink. Scores are the reference's bits given the same K; the
// softmax sums differ from it in order only.
#pragma once
#include "ink2_attn.h"
#include "../kernels/ink2_sconv.cuh"
#include "../kernels/ink2_mxfp8_pf.cuh"
#include "../runtime/ink2_prof.cuh"

namespace ink2
{
INK2_HD float attn_tau(int p, int base)
{
    return add_rn(1.0f, mul_rn(0.1f, logf(fmaxf(1.0f, div_rn(static_cast<float>(p + 1), static_cast<float>(base))))));
}
// min(1, 2 sqrt(n) / (sqrt(ss) + eps))
INK2_HD float l2_clip(float ss, int n)
{
    return fminf(1.0f, div_rn(mul_rn(2.0f, sqrtf(static_cast<float>(n))), add_rn(sqrtf(ss), RMS_EPS)));
}
// (mx, den, acc) += a partial softmax (mx2, den2, acc2): sums of exp(z - maximum) and of exp(z - maximum) * V.
INK2_HD void attn_merge(float& mx, float& den, float& acc, float mx2, float den2, float acc2)
{
    const float mn = fmaxf(mx, mx2), s1 = expf(mx - mn), s2 = expf(mx2 - mn);
    den = add_rn(mul_rn(den, s1), mul_rn(den2, s2));
    acc = add_rn(mul_rn(acc, s1), mul_rn(acc2, s2));
    mx = mn;
}
INK2_HD uint16_t attn_out(float acc, float den, uint16_t gate) { return bf16(mul_rn(rbf(div_rn(acc, den)), sigmoid(bf(gate)))); }

#ifdef __CUDACC__
constexpr int ACT = 128;   // threads of an attention CTA

// ---------------------------------------------------------------------------------------------- K / V head norms + global KV quantization
__device__ __forceinline__ float2 attn_e4m3x2_to_f2(uint32_t b2)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    const uint16_t u16 = static_cast<uint16_t>(b2 & 0xffffu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    const __half_raw h0 = __nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(b2 & 0xffu), __NV_E4M3);
    const __half_raw h1 = __nv_cvt_fp8_to_halfraw(static_cast<uint8_t>((b2 >> 8) & 0xffu), __NV_E4M3);
    return make_float2(__half2float(__half(h0)), __half2float(__half(h1)));
#endif
}

__device__ __forceinline__ void attn_ldsm_x4(const void* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void)p; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void attn_ldsm_x4_trans(const void* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void)p; r0 = r1 = r2 = r3 = 0u;
#endif
}

// CTA = (row, K / V head). kv_new [M][2][nk]. pages != nullptr: also into the row's page in format kv_fmt.
__global__ void __launch_bounds__(ACT) k_ink2_kv_prep(const uint16_t* kc, const uint16_t* vc, uint16_t* kv_new, uint16_t* pages, const int* page_table, int max_pps, Rows rw, int nkv, int hd, int kv_fmt)
{
    __shared__ float sm[ACT * 2];
    const int t = threadIdx.x, m = blockIdx.x / nkv, h = blockIdx.x % nkv, nk = nkv * hd;
    const size_t o = static_cast<size_t>(m) * nk + h * hd + t;
    const float k = t < hd ? bf(kc[o]) : 0.0f, v = t < hd ? bf(vc[o]) : 0.0f;
    float ss[2] = {mul_rn(k, k), mul_rn(v, v)};
    blk_sum_v<2>(ss, 2, sm, ACT);
    const float kn = t < hd ? rbf(mul_rn(k, l2_clip(ss[0], hd))) : 0.0f;
    const float vn = t < hd ? rbf(mul_rn(v, rsq(add_rn(div_rn(ss[1], static_cast<float>(hd)), RMS_EPS)))) : 0.0f;
    const uint16_t kcell = bf16(kn);
    const uint16_t vcell = bf16(vn);
    if (t < hd)
    {
        uint16_t* dst = kv_new + static_cast<size_t>(m) * 2 * nk + h * hd + t;
        dst[0] = kcell;
        dst[nk] = vcell;
    }
    if (pages == nullptr) return;
    const int p = rw.pos[m];
    const int tok = p % KV_PAGE_TOKENS;
    const size_t pg = static_cast<size_t>(page_table[static_cast<size_t>(rw.slot[m]) * max_pps + p / KV_PAGE_TOKENS]);

    if (kv_fmt == KV_BF16)
    {
        if (t >= hd) return;
        uint16_t* pd = pages + (pg * 2 * KV_PAGE_TOKENS + tok) * nk + h * hd + t;
        pd[0] = kcell;
        pd[static_cast<size_t>(KV_PAGE_TOKENS) * nk] = vcell;
        return;
    }

    uint8_t* pbase = reinterpret_cast<uint8_t*>(pages) + pg * kv_page_bytes(kv_fmt, nk, hd);
    const int lane = t & 31;

    if (kv_fmt == KV_FP8)
    {
        // Per-head FP8 E4M3 + f16 scale across all hd threads
        float ak = t < hd ? fabsf(kn) : 0.0f;
        float av = t < hd ? fabsf(vn) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
        }
        const int warp = t >> 5;
        if (lane == 0) { sm[warp] = ak; sm[4 + warp] = av; }
        __syncthreads();
        if (t >= hd) return;
        ak = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        av = fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7]));
        const __half sk_h = __float2half_rn(ak * (1.0f / 448.0f));
        const __half sv_h = __float2half_rn(av * (1.0f / 448.0f));
        const float sk = __half2float(sk_h), sv = __half2float(sv_h);
        const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
        const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        const size_t k_off = static_cast<size_t>(tok) * nk + h * hd + t;
        const size_t v_off = static_cast<size_t>(KV_PAGE_TOKENS + tok) * nk + h * hd + t;
        pbase[k_off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kn * ik, __NV_SATFINITE, __NV_E4M3));
        pbase[v_off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vn * iv, __NV_SATFINITE, __NV_E4M3));
        if (t == 0)
        {
            __half* sc = reinterpret_cast<__half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk);
            sc[static_cast<size_t>(tok) * nkv + h] = sk_h;
            sc[static_cast<size_t>(KV_PAGE_TOKENS + tok) * nkv + h] = sv_h;
        }
        return;
    }

    if (t >= hd) return;
    const size_t data_bytes = static_cast<size_t>(2 * KV_PAGE_TOKENS) * (nk >> 1);
    const size_t k_boff = static_cast<size_t>(tok) * (nk >> 1) + ((h * hd + t) >> 1);
    const size_t v_boff = static_cast<size_t>(KV_PAGE_TOKENS + tok) * (nk >> 1) + ((h * hd + t) >> 1);
    const size_t k_soff = static_cast<size_t>(tok) * (nk >> 5) + ((h * hd + t) >> 5);
    const size_t v_soff = static_cast<size_t>(KV_PAGE_TOKENS + tok) * (nk >> 5) + ((h * hd + t) >> 5);

    if (kv_fmt == KV_INT4)
    {
        // Symmetric Group-32 INT4: q in [-7..7] stored as q + 8 in [1..15]
        float ak = fabsf(kn), av = fabsf(vn);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
        }
        const __half sk_h = __float2half_rn(ak * (1.0f / 7.0f));
        const __half sv_h = __float2half_rn(av * (1.0f / 7.0f));
        const float sk = __half2float(sk_h), sv = __half2float(sv_h);
        const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
        const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        const int qk = __float2int_rn(fminf(7.0f, fmaxf(-7.0f, kn * ik))) + 8;
        const int qv = __float2int_rn(fminf(7.0f, fmaxf(-7.0f, vn * iv))) + 8;
        const int qk_hi = __shfl_down_sync(0xffffffffu, qk, 1);
        const int qv_hi = __shfl_down_sync(0xffffffffu, qv, 1);
        if ((lane & 1) == 0)
        {
            pbase[k_boff] = static_cast<uint8_t>((qk & 0xf) | ((qk_hi & 0xf) << 4));
            pbase[v_boff] = static_cast<uint8_t>((qv & 0xf) | ((qv_hi & 0xf) << 4));
        }
        if (lane == 0)
        {
            __half* sc = reinterpret_cast<__half*>(pbase + data_bytes);
            sc[k_soff] = sk_h;
            sc[v_soff] = sv_h;
        }
        return;
    }

    // KV_INT4A: Asymmetric Group-32 INT4: q in [0..15] + f16x2 {sc, min}
    float mnk = kn, mxk = kn, mnv = vn, mxv = vn;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        mnk = fminf(mnk, __shfl_xor_sync(0xffffffffu, mnk, off));
        mxk = fmaxf(mxk, __shfl_xor_sync(0xffffffffu, mxk, off));
        mnv = fminf(mnv, __shfl_xor_sync(0xffffffffu, mnv, off));
        mxv = fmaxf(mxv, __shfl_xor_sync(0xffffffffu, mxv, off));
    }
    const __half mnk_h = __float2half_rn(mnk), mnv_h = __float2half_rn(mnv);
    const float mnk_v = __half2float(mnk_h), mnv_v = __half2float(mnv_h);
    const __half sck_h = __float2half_rn(fmaxf(0.0f, mxk - mnk_v) * (1.0f / 15.0f));
    const __half scv_h = __float2half_rn(fmaxf(0.0f, mxv - mnv_v) * (1.0f / 15.0f));
    const float sck = __half2float(sck_h), scv = __half2float(scv_h);
    const float ik = (sck > 0.0f) ? (1.0f / sck) : 0.0f;
    const float iv = (scv > 0.0f) ? (1.0f / scv) : 0.0f;
    const int qk = __float2int_rn(fminf(15.0f, fmaxf(0.0f, (kn - mnk_v) * ik)));
    const int qv = __float2int_rn(fminf(15.0f, fmaxf(0.0f, (vn - mnv_v) * iv)));
    const int qk_hi = __shfl_down_sync(0xffffffffu, qk, 1);
    const int qv_hi = __shfl_down_sync(0xffffffffu, qv, 1);
    if ((lane & 1) == 0)
    {
        pbase[k_boff] = static_cast<uint8_t>((qk & 0xf) | ((qk_hi & 0xf) << 4));
        pbase[v_boff] = static_cast<uint8_t>((qv & 0xf) | ((qv_hi & 0xf) << 4));
    }
    if (lane == 0)
    {
        __half2* sc = reinterpret_cast<__half2*>(pbase + data_bytes);
        sc[k_soff] = __halves2half2(sck_h, mnk_h);
        sc[v_soff] = __halves2half2(scv_h, mnv_h);
    }
}

// ---------------------------------------------------------------------------------------------- the core
struct AttnCoreArgs
{
    const uint16_t *q_raw, *r_raw, *gate, *sink;   // [M][nh_q * hd], [M][nh_q * rel_dim], [M][nh_q * hd], [M][nh_q]
    const uint16_t *q_clip, *rel_clip, *rel_proj;
    const uint16_t *kv_new, *ring, *pages;
    const int* page_table;
    Rows rw;
    uint16_t* og;      // [M][nh_q * hd]
    float* part;       // [rows of the launch][nh_q][smax][hd + 2] = maximum, sum of exp, sum of exp * V
    int m0, rows;      // first row and row count of the launch
    int nh_q, q0, gqa, kv0, nk, hd, rel_dim, rel_win, window, base, global, max_pps, smax;
    int kv_fmt = KV_BF16;        // 0=BF16, 1=FP8, 2=INT4, 3=INT4A (global pages only)
    int span = ATTN_SPAN;        // keys per split (default ATTN_SPAN=256; 2048 at 1M context)
    size_t page_bytes = 0;       // kv_page_bytes(kv_fmt, nk, hd); 0 computes from (kv_fmt, nk, hd)
};

__device__ __forceinline__ int attn_eff_span(const AttnCoreArgs& a) { return a.span > 0 ? a.span : ATTN_SPAN; }
__device__ __forceinline__ size_t attn_eff_page_bytes(const AttnCoreArgs& a)
{
    return a.page_bytes ? a.page_bytes : kv_page_bytes(a.kv_fmt, a.nk, a.hd);
}

// Dequant 8 consecutive elements (c multiple of 8) from a global page `pg` into uint4 of 8 BF16s.
__device__ __forceinline__ uint4 attn_load_kv8_global(const AttnCoreArgs& a, size_t pg, int tok, int lkv, int is_v, int c)
{
    const size_t nk = static_cast<size_t>(a.nk);
    const uint8_t* pbase = reinterpret_cast<const uint8_t*>(a.pages) + pg * attn_eff_page_bytes(a);
    const int t_idx = is_v * KV_PAGE_TOKENS + tok;
    const int col = lkv * a.hd + c;
    if (a.kv_fmt == KV_BF16)
    {
        return __ldg(reinterpret_cast<const uint4*>(pbase + (static_cast<size_t>(t_idx) * nk + col) * 2));
    }
    if (a.kv_fmt == KV_FP8)
    {
        const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pbase + static_cast<size_t>(t_idx) * nk + col));
        const int nkv = a.nk / a.hd;
        const __half* sc_ptr = reinterpret_cast<const __half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk);
        const float sc = __half2float(__ldg(sc_ptr + static_cast<size_t>(t_idx) * nkv + lkv));
        const float2 f0 = attn_e4m3x2_to_f2(q8.x);
        const float2 f1 = attn_e4m3x2_to_f2(q8.x >> 16);
        const float2 f2 = attn_e4m3x2_to_f2(q8.y);
        const float2 f3 = attn_e4m3x2_to_f2(q8.y >> 16);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                          *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
    }
    const size_t data_bytes = static_cast<size_t>(2 * KV_PAGE_TOKENS) * (nk >> 1);
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(pbase + static_cast<size_t>(t_idx) * (nk >> 1) + (col >> 1)));
    const size_t soff = static_cast<size_t>(t_idx) * (nk >> 5) + (col >> 5);
    float sc, off;
    if (a.kv_fmt == KV_INT4)
    {
        sc = __half2float(__ldg(reinterpret_cast<const __half*>(pbase + data_bytes) + soff));
        off = -8.0f * sc;
    }
    else
    {
        const float2 sm = __half22float2(__ldg(reinterpret_cast<const __half2*>(pbase + data_bytes) + soff));
        sc = sm.x;
        off = sm.y;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(static_cast<float>(w & 0xfu), sc, off), fmaf(static_cast<float>((w >> 4) & 0xfu), sc, off));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(static_cast<float>((w >> 8) & 0xfu), sc, off), fmaf(static_cast<float>((w >> 12) & 0xfu), sc, off));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(static_cast<float>((w >> 16) & 0xfu), sc, off), fmaf(static_cast<float>((w >> 20) & 0xfu), sc, off));
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(fmaf(static_cast<float>((w >> 24) & 0xfu), sc, off), fmaf(static_cast<float>((w >> 28) & 0xfu), sc, off));
    return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                      *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
}

// Dequant 4 consecutive elements (c multiple of 4) from a global page `pg` into two float2s.
__device__ __forceinline__ void attn_load_kv4_global_f32(const AttnCoreArgs& a, size_t pg, int tok, int lkv, int is_v, int c, float2& f0, float2& f1)
{
    const size_t nk = static_cast<size_t>(a.nk);
    const uint8_t* pbase = reinterpret_cast<const uint8_t*>(a.pages) + pg * attn_eff_page_bytes(a);
    const int t_idx = is_v * KV_PAGE_TOKENS + tok;
    const int col = lkv * a.hd + c;
    if (a.kv_fmt == KV_BF16)
    {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(pbase + (static_cast<size_t>(t_idx) * nk + col) * 2));
        f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        return;
    }
    if (a.kv_fmt == KV_FP8)
    {
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(pbase + static_cast<size_t>(t_idx) * nk + col));
        const int nkv = a.nk / a.hd;
        const __half* sc_ptr = reinterpret_cast<const __half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk);
        const float sc = __half2float(__ldg(sc_ptr + static_cast<size_t>(t_idx) * nkv + lkv));
        const float2 r0 = attn_e4m3x2_to_f2(q4);
        const float2 r1 = attn_e4m3x2_to_f2(q4 >> 16);
        f0 = make_float2(r0.x * sc, r0.y * sc);
        f1 = make_float2(r1.x * sc, r1.y * sc);
        return;
    }
    const size_t data_bytes = static_cast<size_t>(2 * KV_PAGE_TOKENS) * (nk >> 1);
    const uint16_t w = __ldg(reinterpret_cast<const uint16_t*>(pbase + static_cast<size_t>(t_idx) * (nk >> 1) + (col >> 1)));
    const size_t soff = static_cast<size_t>(t_idx) * (nk >> 5) + (col >> 5);
    float sc, off;
    if (a.kv_fmt == KV_INT4)
    {
        sc = __half2float(__ldg(reinterpret_cast<const __half*>(pbase + data_bytes) + soff));
        off = -8.0f * sc;
    }
    else
    {
        const float2 sm = __half22float2(__ldg(reinterpret_cast<const __half2*>(pbase + data_bytes) + soff));
        sc = sm.x;
        off = sm.y;
    }
    f0 = make_float2(fmaf(static_cast<float>(w & 0xfu), sc, off), fmaf(static_cast<float>((w >> 4) & 0xfu), sc, off));
    f1 = make_float2(fmaf(static_cast<float>((w >> 8) & 0xfu), sc, off), fmaf(static_cast<float>((w >> 12) & 0xfu), sc, off));
}

// Scalar element load from a global page `pg` (for fallback kernels).
__device__ __forceinline__ float attn_load_kv1_global(const AttnCoreArgs& a, size_t pg, int tok, int lkv, int is_v, int d)
{
    const size_t nk = static_cast<size_t>(a.nk);
    const uint8_t* pbase = reinterpret_cast<const uint8_t*>(a.pages) + pg * attn_eff_page_bytes(a);
    const int t_idx = is_v * KV_PAGE_TOKENS + tok;
    const int col = lkv * a.hd + d;
    if (a.kv_fmt == KV_BF16)
        return bf(__ldg(reinterpret_cast<const uint16_t*>(pbase + (static_cast<size_t>(t_idx) * nk + col) * 2)));
    if (a.kv_fmt == KV_FP8)
    {
        const uint8_t q = __ldg(pbase + static_cast<size_t>(t_idx) * nk + col);
        const int nkv = a.nk / a.hd;
        const __half* sc_ptr = reinterpret_cast<const __half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk);
        return attn_e4m3x2_to_f2(q).x * __half2float(__ldg(sc_ptr + static_cast<size_t>(t_idx) * nkv + lkv));
    }
    const size_t data_bytes = static_cast<size_t>(2 * KV_PAGE_TOKENS) * (nk >> 1);
    const uint8_t b = __ldg(pbase + static_cast<size_t>(t_idx) * (nk >> 1) + (col >> 1));
    const int q = (d & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
    const size_t soff = static_cast<size_t>(t_idx) * (nk >> 5) + (col >> 5);
    if (a.kv_fmt == KV_INT4)
    {
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(pbase + data_bytes) + soff));
        return static_cast<float>(q - 8) * sc;
    }
    const float2 sm = __half22float2(__ldg(reinterpret_cast<const __half2*>(pbase + data_bytes) + soff));
    return fmaf(static_cast<float>(q), sm.x, sm.y);
}

// K row of position kpos for the query row `row`, K / V head lkv; voff = cells from it to the V row.
__device__ __forceinline__ const uint16_t* attn_key(const AttnCoreArgs& a, int row, int kpos, int lkv, size_t& voff)
{
    const size_t nk = static_cast<size_t>(a.nk), slot = static_cast<size_t>(a.rw.slot[row]);
    if (a.global)
    {
        const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + kpos / KV_PAGE_TOKENS]);
        voff = KV_PAGE_TOKENS * nk;
        return a.pages + (pg * 2 * KV_PAGE_TOKENS + kpos % KV_PAGE_TOKENS) * nk + lkv * a.hd;
    }
    const int r0 = a.rw.run0[row], p0 = a.rw.pos[r0];
    if (kpos >= p0)
    {
        voff = nk;
        return a.kv_new + static_cast<size_t>(r0 + kpos - p0) * 2 * nk + lkv * a.hd;
    }
    voff = static_cast<size_t>(a.window) * nk;
    return a.ring + (slot * 2 * a.window + kpos % a.window) * nk + lkv * a.hd;
}

// grid (rows * nh_q, smax)
__global__ void __launch_bounds__(ACT) k_ink2_attn_core(AttnCoreArgs a)
{
    __shared__ float qs[ATTN_MAX_HD], rs[ATTN_MAX_REL], es[ACT], red[ACT];
    __shared__ const uint16_t* vrow[ACT];
    const int t = threadIdx.x, hd = a.hd, rd = a.rel_dim;
    const int row = a.m0 + blockIdx.x / a.nh_q, lq = blockIdx.x % a.nh_q, sp = blockIdx.y;
    const int p = a.rw.pos[row];
    const int span = attn_eff_span(a);
    const int lo = attn_lo(a.global != 0, a.window, p), ns = attn_splits(a.global != 0, a.window, p, span);
    if (sp >= ns) return;
    const float tq = a.global ? attn_tau(p, a.base) : 1.0f;
    const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;

    // q of the head (thread d = component d) and r (thread 0, in index order)
    const float tmp = t < hd ? mul_rn(bf(a.q_raw[qo + t]), bf(a.q_clip[lq * hd + t])) : 0.0f;
    const float qf = l2_clip(blk_sum(mul_rn(tmp, tmp), red, ACT), hd);
    if (t < hd)
    {
        float q = rbf(mul_rn(tmp, qf));
        if (a.global) q = rbf(mul_rn(q, tq));
        qs[t] = q;
    }
    if (t == 0)
    {
        const uint16_t* rr = a.r_raw + (static_cast<size_t>(row) * a.nh_q + lq) * rd;
        float ss = 0.0f;
        for (int d = 0; d < rd; ++d)
        {
            rs[d] = mul_rn(bf(rr[d]), bf(a.rel_clip[lq * rd + d]));
            ss = add_rn(ss, mul_rn(rs[d], rs[d]));
        }
        const float rf = l2_clip(ss, rd);
        for (int d = 0; d < rd; ++d)
        {
            float r = rbf(mul_rn(rs[d], rf));
            if (a.global) r = rbf(mul_rn(r, tq));
            rs[d] = r;
        }
    }
    __syncthreads();

    const int lkv = (a.q0 + lq) / a.gqa - a.kv0;
    const int k0 = lo + sp * span, k1 = min(k0 + span, p + 1);
    const float root_hd = sqrtf(static_cast<float>(hd));
    float mx = -INFINITY, den = 0.0f, acc = 0.0f;
    const size_t slot = static_cast<size_t>(a.rw.slot[row]);
    for (int kb = k0; kb < k1; kb += ACT)
    {
        const int n = min(ACT, k1 - kb);
        float z = -INFINITY;
        if (t < n)
        {
            const int kpos = kb + t, dist = p - kpos;
            float s = 0.0f;
            if (a.global && a.kv_fmt != KV_BF16)
            {
                const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + kpos / KV_PAGE_TOKENS]);
                const int tok = kpos % KV_PAGE_TOKENS;
                for (int d = 0; d < hd; ++d) s = add_rn(s, mul_rn(qs[d], attn_load_kv1_global(a, pg, tok, lkv, 0, d)));
                vrow[t] = nullptr;
            }
            else
            {
                size_t voff;
                const uint16_t* kr = attn_key(a, row, kpos, lkv, voff);
                for (int d = 0; d < hd; ++d) s = add_rn(s, mul_rn(qs[d], bf(kr[d])));
                vrow[t] = kr + voff;
            }
            z = div_rn(s, root_hd);
            if (dist < a.rel_win)
            {
                float b = 0.0f;
                for (int d = 0; d < rd; ++d) b = add_rn(b, mul_rn(rs[d], bf(a.rel_proj[static_cast<size_t>(d) * a.rel_win + dist])));
                z = add_rn(z, b);
            }
        }
        const float mn = fmaxf(mx, blk_max(z, red, ACT)), sc = expf(mx - mn);
        es[t] = t < n ? expf(z - mn) : 0.0f;
        __syncthreads();
        den = mul_rn(den, sc);
        acc = mul_rn(acc, sc);
        for (int j = 0; j < n; ++j)
        {
            den = add_rn(den, es[j]);
            if (t < hd)
            {
                float vv;
                if (a.global && a.kv_fmt != KV_BF16)
                {
                    const int kpos = kb + j;
                    const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + kpos / KV_PAGE_TOKENS]);
                    vv = attn_load_kv1_global(a, pg, kpos % KV_PAGE_TOKENS, lkv, 1, t);
                }
                else vv = bf(vrow[j][t]);
                acc = add_rn(acc, mul_rn(es[j], vv));
            }
        }
        mx = mn;
        __syncthreads();
    }

    if (ns > 1)
    {
        float* pt = a.part + (static_cast<size_t>(blockIdx.x) * a.smax + sp) * (hd + 2);
        if (t == 0)
        {
            pt[0] = mx;
            pt[1] = den;
        }
        if (t < hd) pt[2 + t] = acc;
        return;
    }
    if (t >= hd) return;
    float m2 = bf(a.sink[static_cast<size_t>(row) * a.nh_q + lq]), d2 = 1.0f, a2 = 0.0f;
    attn_merge(m2, d2, a2, mx, den, acc);
    a.og[qo + t] = attn_out(a2, d2, a.gate[qo + t]);
}

constexpr int GRP_Q = 32;    // (row, query head) queries sharing one K / V head in a global-attention CTA
constexpr int GRP_KT = 32;   // keys loaded per shared-memory tile (4 tiles = ACT = 128 keys)

// Grouped global-attention core: up to GRP_Q (row, query head) queries sharing K / V head lkv = blockIdx.z read each K
// and V page row once together and fold keys in the exact arithmetic order of k_ink2_attn_core.
// grid (max_ngrp, smax, nh_kv)
__global__ void __launch_bounds__(ACT) k_ink2_attn_global_grp(AttnCoreArgs a)
{
    __shared__ float qs[GRP_Q][ATTN_MAX_HD], rs[GRP_Q][ATTN_MAX_REL], zs[GRP_Q][ACT];
    __shared__ alignas(16) uint16_t ks[GRP_KT][ATTN_MAX_HD + 8];
    __shared__ int q_row[GRP_Q], q_lq[GRP_Q], q_pos[GRP_Q], q_ns[GRP_Q], q_sidx[GRP_Q];
    __shared__ int uniq_slots[GRP_Q], uniq_max_p[GRP_Q], nq_s[GRP_Q];
    __shared__ float mx_s[GRP_Q], den_s[GRP_Q], sc_s[GRP_Q];
    __shared__ int num_slots_s;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int hd = a.hd, rd = a.rel_dim, sp = static_cast<int>(blockIdx.y), lkv = static_cast<int>(blockIdx.z);
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int gq = lq1 - lq0;
    if (gq <= 0) return;
    const int qbase = static_cast<int>(blockIdx.x) * GRP_Q;
    const int total_q = a.rows * gq;
    if (qbase >= total_q) return;
    const int qcnt = min(GRP_Q, total_q - qbase);
    const int span = attn_eff_span(a);
    const int k0 = sp * span;

    if (t < GRP_Q)
    {
        nq_s[t] = 0;
        if (t < qcnt)
        {
            const int qi = qbase + t;
            const int r_loc = qi / gq, lq = lq0 + (qi % gq);
            const int row = a.m0 + r_loc, p = a.rw.pos[row];
            q_row[t] = row;
            q_lq[t] = lq;
            q_pos[t] = p;
            q_ns[t] = attn_splits(true, a.window, p, span);
            mx_s[t] = -INFINITY;
            den_s[t] = 0.0f;
        }
    }
    __syncthreads();

    if (t == 0)
    {
        int ns_u = 0;
        for (int q = 0; q < qcnt; ++q)
        {
            if (sp >= q_ns[q])
            {
                q_sidx[q] = -1;
                continue;
            }
            const int sl = a.rw.slot[q_row[q]], p = q_pos[q];
            int idx = -1;
            for (int u = 0; u < ns_u; ++u)
                if (uniq_slots[u] == sl) { idx = u; break; }
            if (idx < 0)
            {
                idx = ns_u++;
                uniq_slots[idx] = sl;
                uniq_max_p[idx] = p;
            }
            else if (p > uniq_max_p[idx]) uniq_max_p[idx] = p;
            q_sidx[q] = idx;
        }
        num_slots_s = ns_u;
    }
    __syncthreads();
    const int num_slots = num_slots_s;
    if (num_slots == 0) return;

    for (int i = t; i < GRP_Q * ATTN_MAX_HD; i += ACT) (&qs[0][0])[i] = 0.0f;
    __syncthreads();

    for (int q = warp; q < qcnt; q += 4)
    {
        if (q_sidx[q] < 0) continue;
        const int row = q_row[q], lq = q_lq[q], p = q_pos[q];
        const float tq = attn_tau(p, a.base);
        const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;
        const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        const float tmp0 = d0 < hd ? mul_rn(bf(a.q_raw[qo + d0]), bf(a.q_clip[lq * hd + d0])) : 0.0f;
        const float tmp1 = d1 < hd ? mul_rn(bf(a.q_raw[qo + d1]), bf(a.q_clip[lq * hd + d1])) : 0.0f;
        const float tmp2 = d2 < hd ? mul_rn(bf(a.q_raw[qo + d2]), bf(a.q_clip[lq * hd + d2])) : 0.0f;
        const float tmp3 = d3 < hd ? mul_rn(bf(a.q_raw[qo + d3]), bf(a.q_clip[lq * hd + d3])) : 0.0f;
        const float s02 = add_rn(mul_rn(tmp0, tmp0), mul_rn(tmp2, tmp2));
        const float s13 = add_rn(mul_rn(tmp1, tmp1), mul_rn(tmp3, tmp3));
        float ss = add_rn(s02, s13);
        for (int off = 16; off > 0; off >>= 1) ss = add_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float qf = l2_clip(ss, hd);
        if (d0 < hd) qs[q][d0] = rbf(mul_rn(rbf(mul_rn(tmp0, qf)), tq));
        if (d1 < hd) qs[q][d1] = rbf(mul_rn(rbf(mul_rn(tmp1, qf)), tq));
        if (d2 < hd) qs[q][d2] = rbf(mul_rn(rbf(mul_rn(tmp2, qf)), tq));
        if (d3 < hd) qs[q][d3] = rbf(mul_rn(rbf(mul_rn(tmp3, qf)), tq));
        if (lane == 0)
        {
            const uint16_t* rr = a.r_raw + (static_cast<size_t>(row) * a.nh_q + lq) * rd;
            float rss = 0.0f;
            for (int d = 0; d < rd; ++d)
            {
                rs[q][d] = mul_rn(bf(rr[d]), bf(a.rel_clip[lq * rd + d]));
                rss = add_rn(rss, mul_rn(rs[q][d], rs[q][d]));
            }
            const float rf = l2_clip(rss, rd);
            for (int d = 0; d < rd; ++d) rs[q][d] = rbf(mul_rn(rbf(mul_rn(rs[q][d], rf)), tq));
        }
    }
    __syncthreads();

    float acc[GRP_Q];
    #pragma unroll
    for (int q = 0; q < GRP_Q; ++q) acc[q] = 0.0f;
    const float root_hd = sqrtf(static_cast<float>(hd));
    const size_t nk = static_cast<size_t>(a.nk);
    const int grp8 = t >> 3, sub8 = t & 7, q0w = warp * 8, qnw = min(8, max(0, qcnt - q0w));

    for (int si = 0; si < num_slots; ++si)
    {
        const size_t slot = static_cast<size_t>(uniq_slots[si]);
        const int k1_slot = min(k0 + span, uniq_max_p[si] + 1);
        for (int kb = k0; kb < k1_slot; kb += ACT)
        {
            const int n_slot = min(ACT, k1_slot - kb);
            for (int kt = 0; kt < n_slot; kt += GRP_KT)
            {
                const int nt = min(GRP_KT, n_slot - kt);
                const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + (kb + kt) / KV_PAGE_TOKENS]);
                const int tok0 = (kb + kt) % KV_PAGE_TOKENS;
                if (a.kv_fmt != KV_BF16 && (hd & 7) == 0)
                {
                    for (int key = grp8; key < nt; key += 16)
                    {
                        uint4* ks128 = reinterpret_cast<uint4*>(&ks[key][0]);
                        for (int c8 = sub8; c8 < (hd >> 3); c8 += 8)
                            ks128[c8] = attn_load_kv8_global(a, pg, tok0 + key, lkv, 0, c8 << 3);
                    }
                }
                else
                {
                    const uint16_t* kbase = a.pages + (pg * 2 * KV_PAGE_TOKENS + tok0) * nk + lkv * hd;
                    for (int key = grp8; key < nt; key += 16)
                    {
                        if ((hd & 7) == 0 && (reinterpret_cast<uintptr_t>(kbase + static_cast<size_t>(key) * nk) & 15u) == 0)
                        {
                            const uint4* kr128 = reinterpret_cast<const uint4*>(kbase + static_cast<size_t>(key) * nk);
                            uint4* ks128 = reinterpret_cast<uint4*>(&ks[key][0]);
                            for (int c8 = sub8; c8 < (hd >> 3); c8 += 8) ks128[c8] = __ldg(kr128 + c8);
                        }
                        else
                        {
                            const uint32_t* kr32 = reinterpret_cast<const uint32_t*>(kbase + static_cast<size_t>(key) * nk);
                            uint32_t* ks32 = reinterpret_cast<uint32_t*>(&ks[key][0]);
                            for (int c2 = sub8; c2 < (hd >> 1); c2 += 8) ks32[c2] = kr32[c2];
                        }
                    }
                }
                __syncthreads();

                if (lane < nt && qnw > 0)
                {
                    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(&ks[lane][0]);
                    for (int d = 0; d < hd; d += 2)
                    {
                        const uint32_t pair = ks32[d >> 1];
                        const float k0f = bf(static_cast<uint16_t>(pair));
                        const float k1f = bf(static_cast<uint16_t>(pair >> 16));
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            s[i] = add_rn(s[i], mul_rn(qs[q0w + i][d], k0f));
                            s[i] = add_rn(s[i], mul_rn(qs[q0w + i][d + 1], k1f));
                        }
                    }
                    const int kpos = kb + kt + lane;
                    for (int i = 0; i < qnw; ++i)
                    {
                        const int q = q0w + i;
                        if (q_sidx[q] != si) continue;
                        const int p = q_pos[q];
                        if (kpos > p) continue;
                        float z = div_rn(s[i], root_hd);
                        const int dist = p - kpos;
                        if (dist < a.rel_win)
                        {
                            float b = 0.0f;
                            for (int d = 0; d < rd; ++d)
                                b = add_rn(b, mul_rn(rs[q][d], bf(a.rel_proj[static_cast<size_t>(d) * a.rel_win + dist])));
                            z = add_rn(z, b);
                        }
                        zs[q][kt + lane] = z;
                    }
                }
                __syncthreads();
            }

            for (int q = warp; q < qcnt; q += 4)
            {
                const int nq = (q_sidx[q] == si && kb <= q_pos[q]) ? min(ACT, q_pos[q] + 1 - kb) : 0;
                if (lane == 0) nq_s[q] = nq;
                if (nq <= 0) continue;
                const int j0 = lane, j1 = lane + 32, j2 = lane + 64, j3 = lane + 96;
                const float z0 = j0 < nq ? zs[q][j0] : -INFINITY;
                const float z1 = j1 < nq ? zs[q][j1] : -INFINITY;
                const float z2 = j2 < nq ? zs[q][j2] : -INFINITY;
                const float z3 = j3 < nq ? zs[q][j3] : -INFINITY;
                float m = fmaxf(fmaxf(z0, z2), fmaxf(z1, z3));
                for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
                m = __shfl_sync(0xffffffffu, m, 0);
                const float mx_old = mx_s[q];
                const float mn = fmaxf(mx_old, m), sc = expf(mx_old - mn);
                zs[q][j0] = j0 < nq ? expf(z0 - mn) : 0.0f;
                zs[q][j1] = j1 < nq ? expf(z1 - mn) : 0.0f;
                zs[q][j2] = j2 < nq ? expf(z2 - mn) : 0.0f;
                zs[q][j3] = j3 < nq ? expf(z3 - mn) : 0.0f;
                __syncwarp();
                if (lane == 0)
                {
                    float den = mul_rn(den_s[q], sc);
                    for (int j = 0; j < nq; ++j) den = add_rn(den, zs[q][j]);
                    den_s[q] = den;
                    mx_s[q] = mn;
                    sc_s[q] = sc;
                }
            }
            __syncthreads();

            if (t < hd)
            {
                bool all_full = (qcnt == GRP_Q);
                for (int q = 0; q < qcnt; ++q)
                {
                    if (nq_s[q] > 0) acc[q] = mul_rn(acc[q], sc_s[q]);
                    if (nq_s[q] != n_slot) all_full = false;
                }
                for (int j0 = 0; j0 < n_slot; j0 += KV_PAGE_TOKENS)
                {
                    const int j1 = min(n_slot, j0 + KV_PAGE_TOKENS);
                    const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + (kb + j0) / KV_PAGE_TOKENS]);
                    const int tok0 = (kb + j0) % KV_PAGE_TOKENS;
                    if (a.kv_fmt != KV_BF16)
                    {
                        for (int j = j0; j < j1; ++j)
                        {
                            const float vv = attn_load_kv1_global(a, pg, tok0 + (j - j0), lkv, 1, t);
                            #pragma unroll
                            for (int q = 0; q < GRP_Q; ++q)
                                if (all_full || j < nq_s[q]) acc[q] = add_rn(acc[q], mul_rn(zs[q][j], vv));
                        }
                    }
                    else
                    {
                        const uint16_t* vbase = a.pages + (pg * 2 * KV_PAGE_TOKENS + KV_PAGE_TOKENS + tok0) * nk + lkv * hd;
                        if (all_full)
                        {
                            for (int j = j0; j < j1; ++j, vbase += nk)
                            {
                                const float vv = bf(vbase[t]);
                                #pragma unroll
                                for (int q = 0; q < GRP_Q; ++q) acc[q] = add_rn(acc[q], mul_rn(zs[q][j], vv));
                            }
                        }
                        else
                        {
                            for (int j = j0; j < j1; ++j, vbase += nk)
                            {
                                const float vv = bf(vbase[t]);
                                #pragma unroll
                                for (int q = 0; q < GRP_Q; ++q)
                                    if (j < nq_s[q]) acc[q] = add_rn(acc[q], mul_rn(zs[q][j], vv));
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int q = 0; q < qcnt; ++q)
    {
        if (q_sidx[q] < 0) continue;
        const int row = q_row[q], lq = q_lq[q], ns = q_ns[q];
        const size_t b = static_cast<size_t>(row - a.m0) * a.nh_q + lq;
        if (ns > 1)
        {
            float* pt = a.part + (b * a.smax + sp) * (hd + 2);
            if (t == 0)
            {
                pt[0] = mx_s[q];
                pt[1] = den_s[q];
            }
            if (t < hd) pt[2 + t] = acc[q];
        }
        else if (t < hd)
        {
            const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;
            float m2 = bf(a.sink[static_cast<size_t>(row) * a.nh_q + lq]), d2 = 1.0f, a2 = 0.0f;
            attn_merge(m2, d2, a2, mx_s[q], den_s[q], acc[q]);
            a.og[qo + t] = attn_out(a2, d2, a.gate[qo + t]);
        }
    }
}

// Grouped local sliding-window attention core: up to GRP_Q (row, query head) queries sharing K / V head lkv = blockIdx.z
// read each K and V row ONCE with coalesced 128-bit loads and fold keys in the exact arithmetic order of k_ink2_attn_core.
// grid (max_ngrp, smax, nh_kv)
__global__ void __launch_bounds__(ACT) k_ink2_attn_local_grp(AttnCoreArgs a)
{
    __shared__ float qs[GRP_Q][ATTN_MAX_HD], rs[GRP_Q][ATTN_MAX_REL], zs[GRP_Q][ACT];
    __shared__ alignas(16) uint16_t ks[GRP_KT][ATTN_MAX_HD + 8];
    __shared__ int q_row[GRP_Q], q_lq[GRP_Q], q_pos[GRP_Q], q_k0[GRP_Q], q_k1[GRP_Q], q_ns[GRP_Q], q_sidx[GRP_Q];
    __shared__ int uniq_slots[GRP_Q], uniq_r0[GRP_Q], uniq_p0[GRP_Q], uniq_k0[GRP_Q], uniq_k1[GRP_Q], q_act[GRP_Q];
    __shared__ float mx_s[GRP_Q], den_s[GRP_Q], sc_s[GRP_Q];
    __shared__ int num_slots_s;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int hd = a.hd, rd = a.rel_dim, sp = static_cast<int>(blockIdx.y), lkv = static_cast<int>(blockIdx.z);
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int gq = lq1 - lq0;
    if (gq <= 0) return;
    const int qbase = static_cast<int>(blockIdx.x) * GRP_Q;
    const int total_q = a.rows * gq;
    if (qbase >= total_q) return;
    const int qcnt = min(GRP_Q, total_q - qbase);

    if (t < GRP_Q)
    {
        q_act[t] = 0;
        if (t < qcnt)
        {
            const int qi = qbase + t;
            const int r_loc = qi / gq, lq = lq0 + (qi % gq);
            const int row = a.m0 + r_loc, p = a.rw.pos[row];
            const int lo = attn_lo(false, a.window, p);
            const int span = attn_eff_span(a);
            const int ns = attn_splits(false, a.window, p, span);
            const int k0 = lo + sp * span;
            const int k1 = min(k0 + span, p + 1);
            q_row[t] = row;
            q_lq[t] = lq;
            q_pos[t] = p;
            q_k0[t] = k0;
            q_k1[t] = k1;
            q_ns[t] = ns;
            mx_s[t] = -INFINITY;
            den_s[t] = 0.0f;
            sc_s[t] = 1.0f;
        }
    }
    __syncthreads();

    if (t == 0)
    {
        int ns_u = 0;
        for (int q = 0; q < qcnt; ++q)
        {
            if (sp >= q_ns[q])
            {
                q_sidx[q] = -1;
                continue;
            }
            const int row = q_row[q], sl = a.rw.slot[row], r0 = a.rw.run0[row];
            const int k0 = q_k0[q], k1 = q_k1[q];
            int idx = -1;
            for (int u = 0; u < ns_u; ++u)
                if (uniq_slots[u] == sl && uniq_r0[u] == r0) { idx = u; break; }
            if (idx < 0)
            {
                idx = ns_u++;
                uniq_slots[idx] = sl;
                uniq_r0[idx] = r0;
                uniq_p0[idx] = a.rw.pos[r0];
                uniq_k0[idx] = k0;
                uniq_k1[idx] = k1;
            }
            else
            {
                if (k0 < uniq_k0[idx]) uniq_k0[idx] = k0;
                if (k1 > uniq_k1[idx]) uniq_k1[idx] = k1;
            }
            q_sidx[q] = idx;
        }
        num_slots_s = ns_u;
    }
    __syncthreads();
    const int num_slots = num_slots_s;
    if (num_slots == 0) return;

    for (int i = t; i < GRP_Q * ATTN_MAX_HD; i += ACT) (&qs[0][0])[i] = 0.0f;
    __syncthreads();

    for (int q = warp; q < qcnt; q += 4)
    {
        if (q_sidx[q] < 0) continue;
        const int row = q_row[q], lq = q_lq[q];
        const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;
        const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        const float tmp0 = d0 < hd ? mul_rn(bf(a.q_raw[qo + d0]), bf(a.q_clip[lq * hd + d0])) : 0.0f;
        const float tmp1 = d1 < hd ? mul_rn(bf(a.q_raw[qo + d1]), bf(a.q_clip[lq * hd + d1])) : 0.0f;
        const float tmp2 = d2 < hd ? mul_rn(bf(a.q_raw[qo + d2]), bf(a.q_clip[lq * hd + d2])) : 0.0f;
        const float tmp3 = d3 < hd ? mul_rn(bf(a.q_raw[qo + d3]), bf(a.q_clip[lq * hd + d3])) : 0.0f;
        const float s02 = add_rn(mul_rn(tmp0, tmp0), mul_rn(tmp2, tmp2));
        const float s13 = add_rn(mul_rn(tmp1, tmp1), mul_rn(tmp3, tmp3));
        float ss = add_rn(s02, s13);
        for (int off = 16; off > 0; off >>= 1) ss = add_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float qf = l2_clip(ss, hd);
        if (d0 < hd) qs[q][d0] = rbf(mul_rn(tmp0, qf));
        if (d1 < hd) qs[q][d1] = rbf(mul_rn(tmp1, qf));
        if (d2 < hd) qs[q][d2] = rbf(mul_rn(tmp2, qf));
        if (d3 < hd) qs[q][d3] = rbf(mul_rn(tmp3, qf));
        if (lane == 0)
        {
            const uint16_t* rr = a.r_raw + (static_cast<size_t>(row) * a.nh_q + lq) * rd;
            float rss = 0.0f;
            for (int d = 0; d < rd; ++d)
            {
                rs[q][d] = mul_rn(bf(rr[d]), bf(a.rel_clip[lq * rd + d]));
                rss = add_rn(rss, mul_rn(rs[q][d], rs[q][d]));
            }
            const float rf = l2_clip(rss, rd);
            for (int d = 0; d < rd; ++d) rs[q][d] = rbf(mul_rn(rs[q][d], rf));
        }
    }
    __syncthreads();

    float acc[GRP_Q];
    #pragma unroll
    for (int q = 0; q < GRP_Q; ++q) acc[q] = 0.0f;
    const float root_hd = sqrtf(static_cast<float>(hd));
    const size_t nk = static_cast<size_t>(a.nk);
    const int grp8 = t >> 3, sub8 = t & 7, q0w = warp * 8, qnw = min(8, max(0, qcnt - q0w));

    for (int si = 0; si < num_slots; ++si)
    {
        const size_t slot = static_cast<size_t>(uniq_slots[si]);
        const int r0 = uniq_r0[si], p0 = uniq_p0[si];
        const int k0_slot = uniq_k0[si], k1_slot = uniq_k1[si];
        for (int kb = k0_slot; kb < k1_slot; kb += ACT)
        {
            const int n_slot = min(ACT, k1_slot - kb);
            for (int kt = 0; kt < n_slot; kt += GRP_KT)
            {
                const int nt = min(GRP_KT, n_slot - kt);
                for (int key = grp8; key < nt; key += 16)
                {
                    const int kpos = kb + kt + key;
                    const uint16_t* krow = (kpos >= p0)
                        ? (a.kv_new + static_cast<size_t>(r0 + kpos - p0) * 2 * nk + lkv * hd)
                        : (a.ring + (slot * 2 * a.window + kpos % a.window) * nk + lkv * hd);
                    if ((hd & 7) == 0 && (reinterpret_cast<uintptr_t>(krow) & 15u) == 0)
                    {
                        const uint4* kr128 = reinterpret_cast<const uint4*>(krow);
                        uint4* ks128 = reinterpret_cast<uint4*>(&ks[key][0]);
                        for (int c8 = sub8; c8 < (hd >> 3); c8 += 8) ks128[c8] = __ldg(kr128 + c8);
                    }
                    else
                    {
                        const uint32_t* kr32 = reinterpret_cast<const uint32_t*>(krow);
                        uint32_t* ks32 = reinterpret_cast<uint32_t*>(&ks[key][0]);
                        for (int c2 = sub8; c2 < (hd >> 1); c2 += 8) ks32[c2] = kr32[c2];
                    }
                }
                __syncthreads();

                if (lane < nt && qnw > 0)
                {
                    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(&ks[lane][0]);
                    for (int d = 0; d < hd; d += 2)
                    {
                        const uint32_t pair = ks32[d >> 1];
                        const float k0f = bf(static_cast<uint16_t>(pair));
                        const float k1f = bf(static_cast<uint16_t>(pair >> 16));
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            s[i] = add_rn(s[i], mul_rn(qs[q0w + i][d], k0f));
                            s[i] = add_rn(s[i], mul_rn(qs[q0w + i][d + 1], k1f));
                        }
                    }
                    const int kpos = kb + kt + lane;
                    for (int i = 0; i < qnw; ++i)
                    {
                        const int q = q0w + i;
                        if (q_sidx[q] != si) continue;
                        if (kpos < q_k0[q] || kpos >= q_k1[q])
                        {
                            zs[q][kt + lane] = -INFINITY;
                            continue;
                        }
                        const int p = q_pos[q];
                        float z = div_rn(s[i], root_hd);
                        const int dist = p - kpos;
                        if (dist < a.rel_win)
                        {
                            float b = 0.0f;
                            for (int d = 0; d < rd; ++d)
                                b = add_rn(b, mul_rn(rs[q][d], bf(a.rel_proj[static_cast<size_t>(d) * a.rel_win + dist])));
                            z = add_rn(z, b);
                        }
                        zs[q][kt + lane] = z;
                    }
                }
                __syncthreads();
            }

            for (int q = warp; q < qcnt; q += 4)
            {
                const bool active = (q_sidx[q] == si && kb < q_k1[q] && kb + n_slot > q_k0[q]);
                if (lane == 0) q_act[q] = active ? 1 : 0;
                if (!active) continue;
                const int j0 = lane, j1 = lane + 32, j2 = lane + 64, j3 = lane + 96;
                const float z0 = j0 < n_slot ? zs[q][j0] : -INFINITY;
                const float z1 = j1 < n_slot ? zs[q][j1] : -INFINITY;
                const float z2 = j2 < n_slot ? zs[q][j2] : -INFINITY;
                const float z3 = j3 < n_slot ? zs[q][j3] : -INFINITY;
                float m = fmaxf(fmaxf(z0, z2), fmaxf(z1, z3));
                for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
                m = __shfl_sync(0xffffffffu, m, 0);
                const float mx_old = mx_s[q];
                const float mn = fmaxf(mx_old, m), sc = expf(mx_old - mn);
                zs[q][j0] = (j0 < n_slot && isfinite(z0)) ? expf(z0 - mn) : 0.0f;
                zs[q][j1] = (j1 < n_slot && isfinite(z1)) ? expf(z1 - mn) : 0.0f;
                zs[q][j2] = (j2 < n_slot && isfinite(z2)) ? expf(z2 - mn) : 0.0f;
                zs[q][j3] = (j3 < n_slot && isfinite(z3)) ? expf(z3 - mn) : 0.0f;
                __syncwarp();
                if (lane == 0)
                {
                    float den = mul_rn(den_s[q], sc);
                    const int jlo = max(0, q_k0[q] - kb);
                    const int jhi = min(n_slot, q_k1[q] - kb);
                    for (int j = jlo; j < jhi; ++j) den = add_rn(den, zs[q][j]);
                    den_s[q] = den;
                    mx_s[q] = mn;
                    sc_s[q] = sc;
                }
            }
            __syncthreads();

            if (t < hd)
            {
                for (int q = 0; q < qcnt; ++q)
                    if (q_act[q]) acc[q] = mul_rn(acc[q], sc_s[q]);
                for (int j = 0; j < n_slot; ++j)
                {
                    const int kpos = kb + j;
                    const uint16_t* vrow = (kpos >= p0)
                        ? (a.kv_new + static_cast<size_t>(r0 + kpos - p0) * 2 * nk + nk + lkv * hd)
                        : (a.ring + (slot * 2 * a.window + a.window + kpos % a.window) * nk + lkv * hd);
                    const float vv = bf(__ldg(vrow + t));
                    for (int q = 0; q < qcnt; ++q)
                        if (q_act[q] && kpos >= q_k0[q] && kpos < q_k1[q])
                            acc[q] = add_rn(acc[q], mul_rn(zs[q][j], vv));
                }
            }
            __syncthreads();
        }
    }

    for (int q = 0; q < qcnt; ++q)
    {
        if (q_sidx[q] < 0) continue;
        const int row = q_row[q], lq = q_lq[q], ns = q_ns[q];
        const size_t b = static_cast<size_t>(row - a.m0) * a.nh_q + lq;
        if (ns > 1)
        {
            float* pt = a.part + (b * a.smax + sp) * (hd + 2);
            if (t == 0)
            {
                pt[0] = mx_s[q];
                pt[1] = den_s[q];
            }
            if (t < hd) pt[2 + t] = acc[q];
        }
        else if (t < hd)
        {
            const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;
            float m2 = bf(a.sink[static_cast<size_t>(row) * a.nh_q + lq]), d2 = 1.0f, a2 = 0.0f;
            attn_merge(m2, d2, a2, mx_s[q], den_s[q], acc[q]);
            a.og[qo + t] = attn_out(a2, d2, a.gate[qo + t]);
        }
    }
}

// The rows with more than one span: the sink, then the partials in span order. grid rows * nh_q.
__global__ void __launch_bounds__(ACT) k_ink2_attn_merge(AttnCoreArgs a)
{
    const int t = threadIdx.x, hd = a.hd;
    const int row = a.m0 + blockIdx.x / a.nh_q, lq = blockIdx.x % a.nh_q;
    const int ns = attn_splits(a.global != 0, a.window, a.rw.pos[row], attn_eff_span(a));
    if (ns <= 1 || t >= hd) return;
    const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;
    const float* pt = a.part + static_cast<size_t>(blockIdx.x) * a.smax * (hd + 2);
    float mx = bf(a.sink[static_cast<size_t>(row) * a.nh_q + lq]), den = 1.0f, acc = 0.0f;
    for (int sp = 0; sp < ns; ++sp, pt += hd + 2) attn_merge(mx, den, acc, pt[0], pt[1], pt[2 + t]);
    a.og[qo + t] = attn_out(acc, den, a.gate[qo + t]);
}

// The staged K / V of the accepted rows into the ring. A thread per (row, cell of nk).
__global__ void __launch_bounds__(256) k_ink2_attn_commit(const uint16_t* kv_new, uint16_t* ring, Rows rw, const uint8_t* acc, int M, int nk, int win, int kv_base)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= static_cast<size_t>(M) * nk) return;
    const int m = static_cast<int>(i / nk), c = static_cast<int>(i % nk);
    if (!ring_writer(rw, acc, m, M, win)) return;
    const uint16_t* src = kv_new + static_cast<size_t>(m - kv_base) * 2 * nk + c;
    uint16_t* dst = ring + (static_cast<size_t>(rw.slot[m]) * 2 * win + rw.pos[m] % win) * nk + c;
    dst[0] = src[0];
    dst[static_cast<size_t>(win) * nk] = src[nk];
}

// ---------------------------------------------------------------------------------------------- buffers
// The work buffers of one layer on one rank for up to M rows, one cudaMalloc each.
struct AttnWork
{
    int M = 0;
    size_t part_floats = 0;
    uint16_t *kp = nullptr, *vp = nullptr, *kc = nullptr, *vc = nullptr, *kv_new = nullptr;
    uint16_t *q_raw = nullptr, *r_raw = nullptr, *gate = nullptr, *sink = nullptr, *og = nullptr;
    float *dynk = nullptr, *dynv = nullptr, *part = nullptr;
    std::vector<void*> owned;

    template <class T>
    T* get(size_t n)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, (n ? n : 1) * sizeof(T)) != cudaSuccess) throw std::runtime_error("ink2::AttnWork: cudaMalloc");
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    // part_floats: room for the split partials, rows * nh_q * spans * (hd + 2) floats; the forward takes as many rows
    // per launch as fit. 0 = a layer that never has more than one span.
    void alloc(const AttnGeom& g, int M_, size_t part_floats_)
    {
        M = M_;
        part_floats = part_floats_;
        const size_t m = static_cast<size_t>(M), nk = static_cast<size_t>(g.nh_kv) * g.hd, nq = static_cast<size_t>(g.nh_q) * g.hd;
        kp = get<uint16_t>(m * nk);
        vp = get<uint16_t>(m * nk);
        kc = get<uint16_t>(m * nk);
        vc = get<uint16_t>(m * nk);
        kv_new = get<uint16_t>(m * 2 * nk);
        q_raw = get<uint16_t>(m * nq);
        r_raw = get<uint16_t>(m * g.nh_q * g.rel_dim);
        gate = get<uint16_t>(m * nq);
        sink = get<uint16_t>(m * g.nh_q);
        og = get<uint16_t>(m * nq);
        dynk = get<float>(g.global ? m * g.nh_kv * SCONV_TAPS : 0);
        dynv = get<float>(g.global ? m * g.nh_kv * SCONV_TAPS : 0);
        part = get<float>(part_floats);
    }
    void release()
    {
        for (void* p : owned) cudaFree(p);
        owned.clear();
    }
};

// ---------------------------------------------------------------------------------------------- launches
inline void attn_check(const AttnGeom& g)
{
    if (g.H < 16 || g.H % 16 || g.hd < 16 || g.hd % 16 || g.hd > ATTN_MAX_HD || g.rel_dim < 1 || g.rel_dim > ATTN_MAX_REL || g.rel_win < 1 || g.gqa < 1 ||
        g.nh_q < 1 || g.nh_kv < 1 || g.window < 1 || g.log_scale_base < 1 || g.q0 / g.gqa < g.kv0 || (g.q0 + g.nh_q - 1) / g.gqa >= g.kv0 + g.nh_kv)
        throw std::runtime_error("ink2 attention: geometry");
}

// rw: device arrays of the M rows; max_pos = the largest position among them. out [M][H] BF16, or out == nullptr and
// out_f32 [M][H] = the rank's partial of the wo sum.
#include "ink2_attn_tc.cuh"   // in this namespace: the tensor-core kernel of a prefill chunk
#include "ink2_attn_dec_fast.cuh"

// Set once at runtime startup; standalone kernel users retain the default dispatch.
inline bool& local_grp_enabled()
{
    static bool on = false;
    return on;
}
inline bool& pf_fast_attn_enabled()
{
    static bool on = true;
    return on;
}
inline bool& pf_attn_v2_enabled()
{
    static bool on = false;
    return on;
}
inline bool& pf_attn_fp8_enabled()
{
    static bool on = mx8::mx8_supported();
    return on;
}
inline bool& dec_fast_attn_enabled()
{
    static bool on = true;
    return on;
}
inline bool attn_sm80_supported()
{
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 8;
}
inline bool& dec_grp_tc_enabled()
{
    static bool on = false;
    return on;
}

// tc: the rows are one run of one slot at consecutive positions (a prefill chunk), and the caller wants the
// tensor-core kernel for them (ink2_attn_tc.cuh). Geometries it does not cover take the stock kernels.
inline void attn_forward(const AttnGeom& g, const AttnWeights& w, const AttnState& s, AttnWork& wk, const Rows& rw, int max_pos, const uint16_t* qi,
                         const uint16_t* ki, const uint16_t* vi, int M, uint16_t* out, float* out_f32, cudaStream_t st, bool tc = false, Prof* prof = nullptr,
                         const mx8::Mx8AttnMats* mx8_w = nullptr, int span = ATTN_SPAN, int dec_grp_rows = 8)
{
    attn_check(g);
    if (M < 1 || M > wk.M) throw std::runtime_error("ink2::attn_forward: rows");
    if (g.global && max_pos / KV_PAGE_TOKENS >= s.max_pps) throw std::runtime_error("ink2::attn_forward: position past the slot's page table");
    const int H = g.H, hd = g.hd, nk = g.nh_kv * hd, nq = g.nh_q * hd;
    const bool use_mx8 = (mx8_w != nullptr && mx8_w->active(M));
    {
        ProfScope _ps(prof, PS_ATTN_QKV_PROJ, st);
        if (use_mx8)
        {
            if (qi == ki && qi == vi && !g.global)
            {
                const mx8::Mx8MultiSpec tg[6] = {
                    {&mx8_w->wk, wk.kp},
                    {&mx8_w->wv, wk.vp},
                    {&mx8_w->wq, wk.q_raw},
                    {&mx8_w->wr, wk.r_raw},
                    {&mx8_w->gate, wk.gate},
                    {&mx8_w->sink, wk.sink},
                };
                mx8::gemm_mx8_multi(qi, mx8_w->x8_buf, tg, 6, M, H, st);
            }
            else
            {
                mx8::gemm_mx8_multi_3x(ki, vi, qi, mx8_w->x8_buf, mx8_w->x8_stride,
                                       mx8_w->wk, mx8_w->wv, mx8_w->wq, mx8_w->wr, mx8_w->gate, mx8_w->sink,
                                       wk.kp, wk.vp, wk.q_raw, wk.r_raw, wk.gate, wk.sink, M, H, st);
                if (g.global)
                {
                    gemm_f32(ki, w.k_wproj, M, H, g.nh_kv * SCONV_TAPS, wk.dynk, st);
                    gemm_f32(vi, w.v_wproj, M, H, g.nh_kv * SCONV_TAPS, wk.dynv, st);
                }
            }
        }
        else if (qi == ki && qi == vi && !g.global)
        {
            const GemmTarget tg[6] = {
                {w.wk, wk.kp, nk, GEMM_BF16, 0},
                {w.wv, wk.vp, nk, GEMM_BF16, 0},
                {w.wq, wk.q_raw, nq, GEMM_BF16, 0},
                {w.wr, wk.r_raw, g.nh_q * g.rel_dim, GEMM_BF16, 0},
                {w.gate, wk.gate, nq, GEMM_BF16, 0},
                {w.sink, wk.sink, g.nh_q, GEMM_BF16, 0},
            };
            gemm_multi(qi, tg, 6, M, H, st);
        }
        else
        {
            if (g.global)
            {
                const GemmTarget tk[2] = {
                    {w.wk, wk.kp, nk, GEMM_BF16, 0},
                    {w.k_wproj, wk.dynk, g.nh_kv * SCONV_TAPS, GEMM_F32, 0},
                };
                const GemmTarget tv[2] = {
                    {w.wv, wk.vp, nk, GEMM_BF16, 0},
                    {w.v_wproj, wk.dynv, g.nh_kv * SCONV_TAPS, GEMM_F32, 0},
                };
                gemm_multi(ki, tk, 2, M, H, st);
                gemm_multi(vi, tv, 2, M, H, st);
            }
            else
            {
                gemm_bf16(ki, w.wk, M, H, nk, wk.kp, st);
                gemm_bf16(vi, w.wv, M, H, nk, wk.vp, st);
            }
            const GemmTarget tq[4] = {
                {w.wq, wk.q_raw, nq, GEMM_BF16, 0},
                {w.wr, wk.r_raw, g.nh_q * g.rel_dim, GEMM_BF16, 0},
                {w.gate, wk.gate, nq, GEMM_BF16, 0},
                {w.sink, wk.sink, g.nh_q, GEMM_BF16, 0},
            };
            gemm_multi(qi, tq, 4, M, H, st);
        }
    }
    {
        ProfScope _ps(prof, PS_ATTN_SCONV_KVPREP, st);
        if (g.global)
        {
            sconv_dynamic(wk.kp, s.hist_k, rw, w.k_static, wk.dynk, M, nk, hd, wk.kc, st);
            sconv_dynamic(wk.vp, s.hist_v, rw, w.v_static, wk.dynv, M, nk, hd, wk.vc, st);
        }
        else
        {
            sconv_static(wk.kp, s.hist_k, rw, w.k_sconv, M, nk, wk.kc, st);
            sconv_static(wk.vp, s.hist_v, rw, w.v_sconv, M, nk, wk.vc, st);
        }
        k_ink2_kv_prep<<<M * g.nh_kv, ACT, 0, st>>>(wk.kc, wk.vc, wk.kv_new, g.global ? s.pages : nullptr, s.page_table, s.max_pps, rw, g.nh_kv, hd, g.global ? s.kv_fmt : KV_BF16);
    }

    int max_gq = 1;
    for (int lkv = 0; lkv < g.nh_kv; ++lkv)
    {
        const int lq0 = std::max(0, (g.kv0 + lkv) * g.gqa - g.q0);
        const int lq1 = std::min(g.nh_q, (g.kv0 + lkv + 1) * g.gqa - g.q0);
        if (lq1 - lq0 > max_gq) max_gq = lq1 - lq0;
    }
    const bool use_tc = tc && hd == TC_HD && g.rel_dim == TC_RD && g.gqa <= TC_MAX_GQ;
    const bool fast_dec_attn = dec_fast_attn_enabled();
    const int eff_glob_span = attn_effective_glob_span(span, max_pos);
    const bool grp_tc_dec = dec_grp_tc_enabled() && attn_sm80_supported() && hd == ATTN_MAX_HD && g.rel_dim == TC_RD && max_gq <= 3 &&
                            (!g.global || (eff_glob_span % KV_PAGE_TOKENS) == 0);
    const int eff_grp_r = std::max(1, std::min(8, dec_grp_rows));
    const uint16_t* rpt = mx8_w ? mx8_w->rel_proj_t : nullptr;
    const bool local_single_split = !g.global && !use_tc && grp_tc_dec && ((M + eff_grp_r - 1) / eff_grp_r) * g.nh_kv >= 48;
    const int use_span = g.global ? eff_glob_span : attn_effective_local_span(g.window, local_single_split);
    const int smax = attn_splits(g.global, g.window, max_pos, use_span);
    const size_t per_row = static_cast<size_t>(g.nh_q) * smax * (hd + 2);
    int mb = smax == 1 ? M : static_cast<int>(wk.part_floats / per_row < static_cast<size_t>(M) ? wk.part_floats / per_row : static_cast<size_t>(M));
    if (mb < 1) throw std::runtime_error("ink2::attn_forward: AttnWork::part_floats is too small for one row at this position");
    if (g.global && mb > 16 && mb < M) mb = mb / 16 * 16;
    const bool local_grp_on = local_grp_enabled();
    const int kv_fmt_eff = g.global ? s.kv_fmt : KV_BF16;
    if (g.global && !kv_fmt_hd_ok(kv_fmt_eff, hd))
        throw std::invalid_argument("ink2::attn_forward: int4/int4a global KV requires head_dim % 32 == 0");
    AttnCoreArgs a{wk.q_raw, wk.r_raw, wk.gate, wk.sink, w.q_clip, w.rel_clip, w.rel_proj, wk.kv_new, s.ring, s.pages, s.page_table, rw, wk.og, wk.part,
                   0, 0, g.nh_q, g.q0, g.gqa, g.kv0, nk, hd, g.rel_dim, g.rel_win, g.window, g.log_scale_base, g.global ? 1 : 0, s.max_pps, smax,
                   kv_fmt_eff, use_span, kv_page_bytes(kv_fmt_eff, nk, hd)};
    {
        ProfScope _ps(prof, g.global ? PS_ATTN_CORE_GLOBAL : PS_ATTN_CORE_LOCAL, st);
        if (use_tc)
        {
            k_ink2_attn_qr_prep<<<M * g.nh_q, ACT, 0, st>>>(wk.q_raw, wk.r_raw, w.q_clip, w.rel_clip, rw, g.nh_q, hd, g.rel_dim, g.log_scale_base, g.global ? 1 : 0);
            a.m0 = 0;
            a.rows = M;
            if (pf_attn_v2_enabled() && M >= 32 && g.gqa <= 3)
            {
                if (pf_attn_fp8_enabled() && g.global && s.kv_fmt == KV_FP8)
                {
                    static const cudaError_t fp8attr = cudaFuncSetAttribute(k_ink2_attn_prefill_tc_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_tc_fp8_smem(3)));
                    if (fp8attr != cudaSuccess) throw std::runtime_error("ink2::attn_forward: shared memory of fp8 tensor-core kernel");
                    k_ink2_attn_prefill_tc_fp8<<<dim3((M + 16 * FATC_NQB - 1) / (16 * FATC_NQB), g.nh_kv), FATC_NQB * g.gqa * 32, attn_tc_fp8_smem(g.gqa), st>>>(a, g.gqa, rpt);
                }
                else
                {
                    static const cudaError_t v2attr = cudaFuncSetAttribute(k_ink2_attn_prefill_tc_fast_v2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_tc_fast_v2_smem(3)));
                    if (v2attr != cudaSuccess) throw std::runtime_error("ink2::attn_forward: shared memory of v2 fast tensor-core kernel");
                    k_ink2_attn_prefill_tc_fast_v2<<<dim3((M + 16 * FATC_NQB - 1) / (16 * FATC_NQB), g.nh_kv), FATC_NQB * g.gqa * 32, attn_tc_fast_v2_smem(g.gqa), st>>>(a, g.gqa, rpt);
                }
            }
            else if (pf_fast_attn_enabled() && M >= 32 && g.gqa <= 3 && (!g.global || s.kv_fmt == KV_BF16))
            {
                static const cudaError_t fattr = cudaFuncSetAttribute(k_ink2_attn_prefill_tc_fast, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_tc_fast_smem(3)));
                if (fattr != cudaSuccess) throw std::runtime_error("ink2::attn_forward: shared memory of fast tensor-core kernel");
                k_ink2_attn_prefill_tc_fast<<<dim3((M + 16 * FATC_NQB - 1) / (16 * FATC_NQB), g.nh_kv), FATC_NQB * g.gqa * 32, attn_tc_fast_smem(g.gqa), st>>>(a, g.gqa);
            }
            else
            {
                static const cudaError_t attr = cudaFuncSetAttribute(k_ink2_attn_prefill_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(attn_tc_smem(TC_MAX_GQ)));
                if (attr != cudaSuccess) throw std::runtime_error("ink2::attn_forward: shared memory of the tensor-core kernel");
                k_ink2_attn_prefill_tc<<<dim3((M + 15) / 16, g.nh_kv), g.gqa * 32, attn_tc_smem(g.gqa), st>>>(a, g.gqa);
            }
        }
        for (int m0 = 0; m0 < M && !use_tc; m0 += mb)
        {
            const int rows = M - m0 < mb ? M - m0 : mb;
            a.m0 = m0;
            a.rows = rows;
            if (grp_tc_dec)
            {
                static const cudaError_t dattr = cudaFuncSetAttribute(k_ink2_attn_dec_grp_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(DEC_GRP_TC_SMEM));
                if (dattr != cudaSuccess) throw std::runtime_error("ink2::attn_forward: shared memory of dec_grp_tc kernel");
                const int n_rgrp = (rows + eff_grp_r - 1) / eff_grp_r;
                k_ink2_attn_dec_grp_tc<<<dim3(n_rgrp, smax, g.nh_kv), ACT, DEC_GRP_TC_SMEM, st>>>(a, rpt, eff_grp_r);
            }
            else if (fast_dec_attn && hd == ATTN_MAX_HD)
            {
                k_ink2_attn_core_fast<<<dim3(rows * g.nh_q, smax), ACT, 0, st>>>(a, rpt);
            }
            else if (g.global)
            {
                const int max_ngrp = (rows * max_gq + GRP_Q - 1) / GRP_Q;
                k_ink2_attn_global_grp<<<dim3(max_ngrp, smax, g.nh_kv), ACT, 0, st>>>(a);
            }
            else if (local_grp_on && max_pos < g.window)
            {
                const int max_ngrp = (rows * max_gq + GRP_Q - 1) / GRP_Q;
                k_ink2_attn_local_grp<<<dim3(max_ngrp, smax, g.nh_kv), ACT, 0, st>>>(a);
            }
            else k_ink2_attn_core<<<dim3(rows * g.nh_q, smax), ACT, 0, st>>>(a);
            if (smax > 1) k_ink2_attn_merge<<<rows * g.nh_q, ACT, 0, st>>>(a);
        }
    }
    {
        ProfScope _ps(prof, PS_ATTN_WO, st);
        if (use_mx8 && out != nullptr)
        {
            if (M > 64) mx8::bf16_to_mx8_flat(wk.og, mx8_w->x8_buf, M, nq, st);
            else if (M >= mx8::mx8_tc_min_m()) mx8::bf16_to_mx8_a(wk.og, mx8_w->x8_buf, M, nq, st);
            mx8::gemm_mx8<false>(wk.og, mx8_w->x8_buf, mx8_w->wo, out, M, st);
        }
        else if (out != nullptr) gemm_bf16(wk.og, w.wo, M, nq, H, out, st);
        else gemm_f32(wk.og, w.wo, M, nq, H, out_f32, st);
    }
}

// The rows a forward of this layer ran on, and the accepted ones (acc [M] bytes on the device; nullptr = all).
inline void attn_commit(const AttnGeom& g, const AttnState& s, const AttnWork& wk, const Rows& rw, const uint8_t* acc, int M, cudaStream_t st, int sconv_base = 0, int kv_base = 0)
{
    const int nk = g.nh_kv * g.hd;
    if (!g.global) k_ink2_attn_commit<<<cells_grid(static_cast<size_t>(M) * nk), 256, 0, st>>>(wk.kv_new, s.ring, rw, acc, M, nk, g.window, kv_base);
    sconv_advance(wk.kp, s.hist_k, rw, acc, M, nk, st, sconv_base);
    sconv_advance(wk.vp, s.hist_v, rw, acc, M, nk, st, sconv_base);
}
#endif   // __CUDACC__
}   // namespace ink2
