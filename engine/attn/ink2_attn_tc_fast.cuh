// Fast Blackwell (sm_121a) 64-Q-row / 12-warp overlapped-SMEM single-BF16-p@v prefill attention kernel.
// Included inside ink2_attn_tc.cuh (namespace ink2).
//
// Compared to stock k_ink2_attn_prefill_tc (16 Q-rows, 3 warps/CTA, p=hi+lo 2x MMAs, expf):
//   - NQ_BLK = 4 (64 Q-rows/CTA, 4 * gq = 12 warps = 384 threads/CTA) -> 4x less K/V DRAM/L2 traffic!
//   - Overlapped SMEM: Phase 1 uses sK[64][136] + sG_f16[12][16][80] = 48,128 B (47.0 KB -> 2 CTAs/SM = 24 warps/SM!);
//     Phase 2 reuses the exact same SMEM for sV[128][72] (18,432 B).
//   - Single BF16 p@v MMA (2x fewer Tensor Core MMAs in p@v) + hardware __exp2f softmax!
//   - Per-warp causal skip when kb > pb (skips dead upper-triangle K-tiles while still helping cooperative K/V loads).
#pragma once

__device__ __forceinline__ float attn_fast_exp2(float x)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

constexpr int FATC_NQB = 4;
inline size_t attn_tc_fast_smem(int gq)
{
    const size_t ph1 = static_cast<size_t>(TC_KT) * TC_KLD * 2 + static_cast<size_t>(FATC_NQB * gq) * 16 * TC_GC * sizeof(__half);
    const size_t ph2 = static_cast<size_t>(TC_HD) * TC_VLD * 2;
    return ph1 > ph2 ? ph1 : ph2;
}

__global__ void __launch_bounds__(384, 1) k_ink2_attn_prefill_tc_fast(AttnCoreArgs a, int gq)
{
    extern __shared__ __align__(16) unsigned char tc_sm[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nthr = FATC_NQB * gq * 32;

    const int qb = warp / gq;          // 0..3 (which 16-row Q block)
    const int h_off = warp % gq;       // 0..gq-1 (which query head in this KV group)

    uint16_t* sK = reinterpret_cast<uint16_t*>(tc_sm);                                          // [64][136] BF16 (17,408 B)
    __half* sG = reinterpret_cast<__half*>(sK + TC_KT * TC_KLD) + warp * 16 * TC_GC;            // [12][16][80] FP16 (30,720 B)
    uint16_t* sV = reinterpret_cast<uint16_t*>(tc_sm);                                          // [128][72] BF16 (overlapped!)

    const int lkv = blockIdx.y;
    const int r0_cta = blockIdx.x * (16 * FATC_NQB);
    const int r0 = r0_cta + qb * 16;
    const int M = a.rows;
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int lq = lq0 + h_off;
    const bool on = (lq < lq1) && (r0 < M);
    const int ra = r0 + g, rb = ra + 8;
    const bool va = on && (ra < M), vb = on && (rb < M);
    const bool glob = a.global != 0;

    const int pr0_cta = a.rw.pos[r0_cta];
    const int pr0 = r0 < M ? a.rw.pos[r0] : (pr0_cta + qb * 16);
    const int pa = pr0 + g, pb = pa + 8;
    const int plast_cta = pr0_cta + min(16 * FATC_NQB, M - r0_cta) - 1;
    const int loa = attn_lo(glob, a.window, pa), lob = attn_lo(glob, a.window, pb);
    const int kstart = attn_lo(glob, a.window, pr0_cta);

    constexpr float INV_ROOT_HD = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float LOG2E = 1.4426950408889634f;

    uint32_t qf[8][4], rf[4];
    {
        const uint16_t* qpa = a.q_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + (on ? lq : 0)) * TC_HD;
        const uint16_t* qpb = a.q_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + (on ? lq : 0)) * TC_HD;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk)
        {
            const int c = kk * 16 + 2 * t;
            qf[kk][0] = va ? ld32(qpa + c) : 0u;
            qf[kk][1] = vb ? ld32(qpb + c) : 0u;
            qf[kk][2] = va ? ld32(qpa + c + 8) : 0u;
            qf[kk][3] = vb ? ld32(qpb + c + 8) : 0u;
        }
        const uint16_t* rpa = a.r_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + (on ? lq : 0)) * TC_RD;
        const uint16_t* rpb = a.r_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + (on ? lq : 0)) * TC_RD;
        rf[0] = va ? ld32(rpa + 2 * t) : 0u;
        rf[1] = vb ? ld32(rpb + 2 * t) : 0u;
        rf[2] = va ? ld32(rpa + 2 * t + 8) : 0u;
        rf[3] = vb ? ld32(rpb + 2 * t + 8) : 0u;
    }

    float oc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) oc[j][0] = oc[j][1] = oc[j][2] = oc[j][3] = 0.0f;

    float ma = va ? bf(a.sink[static_cast<size_t>(ra) * a.nh_q + lq]) : 0.0f;
    float mb = vb ? bf(a.sink[static_cast<size_t>(rb) * a.nh_q + lq]) : 0.0f;
    float la = (t == 0) ? 1.0f : 0.0f, lb = la;

    for (int kb = kstart; kb <= plast_cta; kb += TC_KT)
    {
        // Phase 1: Cooperatively load K tile [64][128] into sK + compute warp's rel bias into sG
        for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
        {
            const int r = v / (TC_HD / 8), c = (v % (TC_HD / 8)) * 8, kpos = kb + r;
            uint4 kx = make_uint4(0, 0, 0, 0);
            if (kpos <= plast_cta)
            {
                size_t voff;
                const uint16_t* kr = attn_key(a, r0_cta, kpos, lkv, voff);
                kx = *reinterpret_cast<const uint4*>(kr + c);
            }
            *reinterpret_cast<uint4*>(sK + r * TC_KLD + c) = kx;
        }
        const int pb_max = pr0 + 15;
        const bool warp_active = on && (kb <= pb_max) && (kb + TC_KT - 1 >= attn_lo(glob, a.window, pr0));
        const int d0 = pr0 - kb - (TC_KT - 1);
        const bool rel = warp_active && (d0 < a.rel_win);
        if (rel)
        {
            const size_t rwn = static_cast<size_t>(a.rel_win);
            #pragma unroll
            for (int nt = 0; nt < TC_GC / 8; ++nt)
            {
                const int dist = d0 + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (dist >= 0 && dist < a.rel_win)
                {
                    const uint16_t* pp = a.rel_proj + dist;
                    b0 = static_cast<uint32_t>(__ldg(pp + (2 * t) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 1) * rwn)) << 16);
                    b1 = static_cast<uint32_t>(__ldg(pp + (2 * t + 8) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 9) * rwn)) << 16);
                }
                float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                tc_mma(gc, rf, b0, b1);
                __half* ga = sG + g * TC_GC + nt * 8 + 2 * t;
                ga[0] = __float2half_rn(gc[0]);
                ga[1] = __float2half_rn(gc[1]);
                ga[8 * TC_GC] = __float2half_rn(gc[2]);
                ga[8 * TC_GC + 1] = __float2half_rn(gc[3]);
            }
        }
        __syncthreads();

        // Compute scores sr[8][4] = q @ k^T / sqrt(hd) + rel, and online softmax weights hi[4][4] in registers!
        uint32_t p_hi[4][4];
        if (warp_active)
        {
            float sr[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                sr[j][0] = sr[j][1] = sr[j][2] = sr[j][3] = 0.0f;
                const uint16_t* kr = sK + (j * 8 + g) * TC_KLD + 2 * t;
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) tc_mma(sr[j], qf[kk], ld32(kr + kk * 16), ld32(kr + kk * 16 + 8));
            }
            float xa = -INFINITY, xb = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const int kcol = j * 8 + 2 * t + e, kpos = kb + kcol;
                    float za = sr[j][e] * INV_ROOT_HD;
                    float zb = sr[j][2 + e] * INV_ROOT_HD;
                    if (rel)
                    {
                        const __half* gp = sG + g * TC_GC + (TC_KT - 1) + g - kcol;
                        za += __half2float(gp[0]);
                        zb += __half2float(gp[8 * TC_GC + 8]);
                    }
                    za = (va && kpos <= pa && kpos >= loa) ? za : -INFINITY;
                    zb = (vb && kpos <= pb && kpos >= lob) ? zb : -INFINITY;
                    sr[j][e] = za;
                    sr[j][2 + e] = zb;
                    xa = fmaxf(xa, za);
                    xb = fmaxf(xb, zb);
                }
            #pragma unroll
            for (int o2 = 1; o2 < 4; o2 <<= 1)
            {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, o2));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, o2));
            }
            const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
            const float aa = exp2f((ma - na) * LOG2E);
            const float ab = exp2f((mb - nb) * LOG2E);
            ma = na;
            mb = nb;
            la *= aa;
            lb *= ab;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
            {
                oc[j][0] *= aa;
                oc[j][1] *= aa;
                oc[j][2] *= ab;
                oc[j][3] *= ab;
            }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                {
                    const float* c = sr[2 * kk + half];
                    const float p0 = exp2f((c[0] - na) * LOG2E);
                    const float p1 = exp2f((c[1] - na) * LOG2E);
                    const float p2 = exp2f((c[2] - nb) * LOG2E);
                    const float p3 = exp2f((c[3] - nb) * LOG2E);
                    la += p0 + p1;
                    lb += p2 + p3;
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
                    p_hi[kk][half * 2]     = *reinterpret_cast<const uint32_t*>(&b01);
                    p_hi[kk][half * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
                }
            }
        }
        __syncthreads();

        // Phase 2: Cooperatively load V tile [64][128] transposed into overlapped sV[128][72]
        for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
        {
            const int r = v / (TC_HD / 8), c = (v % (TC_HD / 8)) * 8, kpos = kb + r;
            uint4 vx = make_uint4(0, 0, 0, 0);
            if (kpos <= plast_cta)
            {
                size_t voff;
                const uint16_t* kr = attn_key(a, r0_cta, kpos, lkv, voff);
                vx = *reinterpret_cast<const uint4*>(kr + voff + c);
            }
            const uint16_t* ve = reinterpret_cast<const uint16_t*>(&vx);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[(c + i) * TC_VLD + r] = ve[i];
        }
        __syncthreads();

        // Single BF16 p @ v MMA (2x fewer MMAs than stock p=hi+lo!)
        if (warp_active)
        {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                {
                    const uint16_t* vr = sV + (j * 8 + g) * TC_VLD + 2 * t + kk * 16;
                    tc_mma(oc[j], p_hi[kk], ld32(vr), ld32(vr + 8));
                }
            }
        }
        __syncthreads();
    }

    if (!on) return;
    #pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1)
    {
        la += __shfl_xor_sync(0xffffffffu, la, o2);
        lb += __shfl_xor_sync(0xffffffffu, lb, o2);
    }
    const size_t qa = (static_cast<size_t>(ra) * a.nh_q + lq) * TC_HD;
    const size_t qb_off = (static_cast<size_t>(rb) * a.nh_q + lq) * TC_HD;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int c = j * 8 + 2 * t;
        if (va)
        {
            a.og[qa + c] = attn_out(oc[j][0], la, a.gate[qa + c]);
            a.og[qa + c + 1] = attn_out(oc[j][1], la, a.gate[qa + c + 1]);
        }
        if (vb)
        {
            a.og[qb_off + c] = attn_out(oc[j][2], lb, a.gate[qb_off + c]);
            a.og[qb_off + c + 1] = attn_out(oc[j][3], lb, a.gate[qb_off + c + 1]);
        }
    }
}

// ------------------------------------------------------------------------------------------- Zero-Spill v2 Prefill TC Attention
// Separate XOR-swizzled sK[64][128] (16 KB) + sV[64][128] (16 KB) + sG[12][16][80] (30 KB) = 62 KB SMEM:
//   - Streams Q from L1/LDG per K-tile instead of holding qf[8][4] + scopes rf[4] inside rel -> 0 spills!
//   - Overlapped cp.async for K (wait_group 1) & V (streams during q@K^T + softmax, wait_group 0) on BF16!
//   - 1 page-table lookup per 64-key global tile (vs 1024 in v1), works for all 4 KV formats (BF16/FP8/INT4/INT4A)!
//   - Hardware ldmatrix.m8n8.x4 for K + ldmatrix.m8n8.x4.trans for V -> ZERO scalar V transpose, 0 bank conflicts!
inline size_t attn_tc_fast_v2_smem(int gq)
{
    return static_cast<size_t>(TC_KT) * TC_HD * 2 * 2 + static_cast<size_t>(FATC_NQB * gq) * 16 * TC_GC * sizeof(__half);
}

__global__ void __launch_bounds__(384, 1) k_ink2_attn_prefill_tc_fast_v2(AttnCoreArgs a, int gq, const uint16_t* __restrict__ rel_proj_t)
{
    static_assert(TC_KT == 64 && KV_PAGE_TOKENS == 64 && TC_HD == 128, "v2 prefill TC kernel assumes 64-token pages and hd=128");
    extern __shared__ __align__(16) unsigned char tc_sm[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;
    const int nthr = FATC_NQB * gq * 32;

    const int qb = warp / gq;
    const int h_off = warp % gq;

    uint16_t* sK = reinterpret_cast<uint16_t*>(tc_sm);                                      // [64][128] BF16 XOR-swizzled (16 KB)
    uint16_t* sV = sK + TC_KT * TC_HD;                                                      // [64][128] BF16 XOR-swizzled (16 KB)
    __half* sG = reinterpret_cast<__half*>(sV + TC_KT * TC_HD) + warp * 16 * TC_GC;         // [12][16][80] FP16 (30 KB)

    const int lkv = blockIdx.y;
    const int r0_cta = blockIdx.x * (16 * FATC_NQB);
    const int r0 = r0_cta + qb * 16;
    const int M = a.rows;
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int lq = lq0 + h_off;
    const bool on = (lq < lq1) && (r0 < M);
    const bool va = on && (r0 + g < M), vb = on && (r0 + g + 8 < M);
    const bool glob = a.global != 0;

    const int pr0_cta = a.rw.pos[r0_cta];
    const int pr0 = r0 < M ? a.rw.pos[r0] : (pr0_cta + qb * 16);
    const int plast_cta = pr0_cta + min(16 * FATC_NQB, M - r0_cta) - 1;
    const int kstart = attn_lo(glob, a.window, pr0_cta);
    const bool bf16_async = (!glob || a.kv_fmt == KV_BF16);

    constexpr float INV_ROOT_HD = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float INV_ROOT_HD_L2 = INV_ROOT_HD * LOG2E;

    float oc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) oc[j][0] = oc[j][1] = oc[j][2] = oc[j][3] = 0.0f;

    float ma = va ? bf(a.sink[static_cast<size_t>(r0 + g) * a.nh_q + lq]) * LOG2E : 0.0f;
    float mb = vb ? bf(a.sink[static_cast<size_t>(r0 + g + 8) * a.nh_q + lq]) * LOG2E : 0.0f;
    float la = (t == 0) ? 1.0f : 0.0f, lb = la;

    for (int kb = kstart; kb <= plast_cta; kb += TC_KT)
    {
        {
            const size_t slot = static_cast<size_t>(a.rw.slot[r0_cta]);
            const size_t nk = static_cast<size_t>(a.nk);
            if (glob)
            {
                // Global kstart == 0 so kb is always 64-aligned: 1 page-table lookup for all 64 keys!
                const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + (kb >> 6)]);
                if (a.kv_fmt == KV_BF16)
                {
                    const uint16_t* kpage = a.pages + (pg * 2 * KV_PAGE_TOKENS) * nk + lkv * TC_HD;
                    const uint16_t* vpage = kpage + static_cast<size_t>(KV_PAGE_TOKENS) * nk;
                    for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
                    {
                        const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                        uint16_t* dst = sK + r * TC_HD + (sw_ch << 3);
                        if (kb + r <= plast_cta) mx8::mx8_cp16(dst, kpage + static_cast<size_t>(r) * nk + (ch << 3));
                        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    mx8::mx8_cp_commit();
                    for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
                    {
                        const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                        uint16_t* dst = sV + r * TC_HD + (sw_ch << 3);
                        if (kb + r <= plast_cta) mx8::mx8_cp16(dst, vpage + static_cast<size_t>(r) * nk + (ch << 3));
                        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    mx8::mx8_cp_commit();
                }
                else
                {
                    for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
                    {
                        const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                        uint4 kx = make_uint4(0u, 0u, 0u, 0u), vx = make_uint4(0u, 0u, 0u, 0u);
                        if (kb + r <= plast_cta)
                        {
                            kx = attn_load_kv8_global(a, pg, r, lkv, 0, ch << 3);
                            vx = attn_load_kv8_global(a, pg, r, lkv, 1, ch << 3);
                        }
                        *reinterpret_cast<uint4*>(sK + r * TC_HD + (sw_ch << 3)) = kx;
                        *reinterpret_cast<uint4*>(sV + r * TC_HD + (sw_ch << 3)) = vx;
                    }
                }
            }
            else
            {
                const int r0_run = a.rw.run0[r0_cta];
                const int p0_run = a.rw.pos[r0_run];
                const uint16_t* ring_k_base = a.ring + slot * 2 * a.window * nk + lkv * TC_HD;
                const uint16_t* ring_v_base = ring_k_base + static_cast<size_t>(a.window) * nk;
                for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
                {
                    const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7), kpos = kb + r;
                    uint16_t* dst = sK + r * TC_HD + (sw_ch << 3);
                    if (kpos <= plast_cta)
                    {
                        const uint16_t* kr = (kpos >= p0_run)
                            ? (a.kv_new + static_cast<size_t>(r0_run + kpos - p0_run) * 2 * nk + lkv * TC_HD)
                            : (ring_k_base + static_cast<size_t>(kpos % a.window) * nk);
                        mx8::mx8_cp16(dst, kr + (ch << 3));
                    }
                    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
                mx8::mx8_cp_commit();
                for (int v = tid; v < TC_KT * (TC_HD / 8); v += nthr)
                {
                    const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7), kpos = kb + r;
                    uint16_t* dst = sV + r * TC_HD + (sw_ch << 3);
                    if (kpos <= plast_cta)
                    {
                        const uint16_t* vr = (kpos >= p0_run)
                            ? (a.kv_new + static_cast<size_t>(r0_run + kpos - p0_run) * 2 * nk + nk + lkv * TC_HD)
                            : (ring_v_base + static_cast<size_t>(kpos % a.window) * nk);
                        mx8::mx8_cp16(dst, vr + (ch << 3));
                    }
                    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
                mx8::mx8_cp_commit();
            }
        }

        const int pb_max = pr0 + 15;
        const bool warp_active = on && (kb <= pb_max) && (kb + TC_KT - 1 >= attn_lo(glob, a.window, pr0));
        const int d0 = pr0 - kb - (TC_KT - 1);
        const bool rel = warp_active && (d0 < a.rel_win);
        if (rel)
        {
            const int ra = r0 + g, rb = ra + 8;
            const uint16_t* rpa = a.r_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + lq) * TC_RD;
            const uint16_t* rpb = a.r_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + lq) * TC_RD;
            uint32_t rf[4];
            rf[0] = va ? ld32(rpa + 2 * t) : 0u;
            rf[1] = vb ? ld32(rpb + 2 * t) : 0u;
            rf[2] = va ? ld32(rpa + 2 * t + 8) : 0u;
            rf[3] = vb ? ld32(rpb + 2 * t + 8) : 0u;
            const size_t rwn = static_cast<size_t>(a.rel_win);
            #pragma unroll
            for (int nt = 0; nt < TC_GC / 8; ++nt)
            {
                const int dist = d0 + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (dist >= 0 && dist < a.rel_win)
                {
                    if (rel_proj_t != nullptr)
                    {
                        const uint16_t* pp = rel_proj_t + static_cast<size_t>(dist) * TC_RD;
                        b0 = ld32(pp + 2 * t);
                        b1 = ld32(pp + 2 * t + 8);
                    }
                    else
                    {
                        const uint16_t* pp = a.rel_proj + dist;
                        b0 = static_cast<uint32_t>(__ldg(pp + (2 * t) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 1) * rwn)) << 16);
                        b1 = static_cast<uint32_t>(__ldg(pp + (2 * t + 8) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 9) * rwn)) << 16);
                    }
                }
                float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                tc_mma(gc, rf, b0, b1);
                __half* ga = sG + g * TC_GC + nt * 8 + 2 * t;
                ga[0] = __float2half_rn(gc[0] * LOG2E);
                ga[1] = __float2half_rn(gc[1] * LOG2E);
                ga[8 * TC_GC] = __float2half_rn(gc[2] * LOG2E);
                ga[8 * TC_GC + 1] = __float2half_rn(gc[3] * LOG2E);
            }
        }

        if (bf16_async) mx8::mx8_cp_wait<1>();
        __syncthreads();

        // Compute Q@K^T + online softmax + BF16 p_hi[4][4] BEFORE waiting on sV!
        // Overlaps all 32 exp2f SFU ops with in-flight V cp.async AND frees sr[8][4] (32 -> 16 regs) before P@V!
        uint32_t p_hi[4][4];
        if (warp_active)
        {
            float sr[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sr[j][0] = sr[j][1] = sr[j][2] = sr[j][3] = 0.0f;
            {
                const int ra = r0 + g, rb = ra + 8;
                const uint16_t* qpa = a.q_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + lq) * TC_HD;
                const uint16_t* qpb = a.q_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + lq) * TC_HD;
                #pragma unroll 1
                for (int kk = 0; kk < 8; ++kk)
                {
                    const int c = kk * 16 + 2 * t;
                    uint32_t qk[4];
                    qk[0] = va ? __ldg(reinterpret_cast<const uint32_t*>(qpa + c))     : 0u;
                    qk[1] = vb ? __ldg(reinterpret_cast<const uint32_t*>(qpb + c))     : 0u;
                    qk[2] = va ? __ldg(reinterpret_cast<const uint32_t*>(qpa + c + 8)) : 0u;
                    qk[3] = vb ? __ldg(reinterpret_cast<const uint32_t*>(qpb + c + 8)) : 0u;
                    const int kch = kk * 2 + (mat & 1);
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2)
                    {
                        const int kr = j * 8 + (mat >> 1) * 8 + lr;
                        uint32_t b00, b01, b10, b11;
                        attn_ldsm_x4(sK + kr * TC_HD + ((kch ^ (kr & 7)) << 3), b00, b01, b10, b11);
                        tc_mma(sr[j],     qk, b00, b01);
                        tc_mma(sr[j + 1], qk, b10, b11);
                    }
                }
            }
            const int pa = pr0 + g, pb = pa + 8;
            const int loa = attn_lo(glob, a.window, pa), lob = attn_lo(glob, a.window, pb);
            float xa = -INFINITY, xb = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const int kcol = j * 8 + 2 * t + e, kpos = kb + kcol;
                    float za = sr[j][e] * INV_ROOT_HD_L2;
                    float zb = sr[j][2 + e] * INV_ROOT_HD_L2;
                    if (rel)
                    {
                        const __half* gp = sG + g * TC_GC + (TC_KT - 1) + g - kcol;
                        za += __half2float(gp[0]);
                        zb += __half2float(gp[8 * TC_GC + 8]);
                    }
                    za = (va && kpos <= pa && kpos >= loa) ? za : -INFINITY;
                    zb = (vb && kpos <= pb && kpos >= lob) ? zb : -INFINITY;
                    sr[j][e] = za;
                    sr[j][2 + e] = zb;
                    xa = fmaxf(xa, za);
                    xb = fmaxf(xb, zb);
                }
            #pragma unroll
            for (int o2 = 1; o2 < 4; o2 <<= 1)
            {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, o2));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, o2));
            }
            const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
            const float aa = attn_fast_exp2(ma - na);
            const float ab = attn_fast_exp2(mb - nb);
            ma = na;
            mb = nb;
            la *= aa;
            lb *= ab;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
            {
                oc[j][0] *= aa;
                oc[j][1] *= aa;
                oc[j][2] *= ab;
                oc[j][3] *= ab;
            }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                {
                    const float* c = sr[2 * kk + half];
                    const float p0 = attn_fast_exp2(c[0] - na);
                    const float p1 = attn_fast_exp2(c[1] - na);
                    const float p2 = attn_fast_exp2(c[2] - nb);
                    const float p3 = attn_fast_exp2(c[3] - nb);
                    la += p0 + p1;
                    lb += p2 + p3;
                    const __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
                    const __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
                    p_hi[kk][half * 2]     = *reinterpret_cast<const uint32_t*>(&b01);
                    p_hi[kk][half * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
                }
            }
        }

        if (bf16_async)
        {
            mx8::mx8_cp_wait<0>();
            __syncthreads();
        }

        if (warp_active)
        {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int vr = kk * 16 + (mat & 1) * 8 + lr;
                #pragma unroll
                for (int j = 0; j < 16; j += 2)
                {
                    const int vch = j + (mat >> 1);
                    uint32_t b00, b01, b10, b11;
                    attn_ldsm_x4_trans(sV + vr * TC_HD + ((vch ^ (vr & 7)) << 3), b00, b01, b10, b11);
                    tc_mma(oc[j],     p_hi[kk], b00, b01);
                    tc_mma(oc[j + 1], p_hi[kk], b10, b11);
                }
            }
        }
        __syncthreads();
    }

    if (!on) return;
    #pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1)
    {
        la += __shfl_xor_sync(0xffffffffu, la, o2);
        lb += __shfl_xor_sync(0xffffffffu, lb, o2);
    }
    const size_t qa = (static_cast<size_t>(r0 + g) * a.nh_q + lq) * TC_HD;
    const size_t qb_off = (static_cast<size_t>(r0 + g + 8) * a.nh_q + lq) * TC_HD;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int c = j * 8 + 2 * t;
        if (va)
        {
            a.og[qa + c] = attn_out(oc[j][0], la, a.gate[qa + c]);
            a.og[qa + c + 1] = attn_out(oc[j][1], la, a.gate[qa + c + 1]);
        }
        if (vb)
        {
            a.og[qb_off + c] = attn_out(oc[j][2], lb, a.gate[qb_off + c]);
            a.og[qb_off + c + 1] = attn_out(oc[j][3], lb, a.gate[qb_off + c + 1]);
        }
    }
}

// ------------------------------------------------------------------------------------------- Native FP8 E4M3 TC Prefill Attention
// Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 for BOTH Q@K^T and P@V with per-row/per-key dynamic E4M3 scaling:
//   - Q quantized ONCE per row before tile loop into bank-free per-warp sQ_w[nwarps][512] SMEM (zero Q DRAM re-reads).
//   - Double-buffered cp.async into XOR-swizzled sK[2][64][128] E4M3 + sVraw[2][64][128] E4M3 + sSk/sSv[2][64] FP32 for global KV_FP8.
//   - V transposed via 4-instruction __byte_perm 4x4 into XOR-swizzled sV_t[128][64] E4M3 (8 KB).
//   - Exact P@V scaling: w_q[k] = p_q[k] * sSv[k], quantize w_q[k] * (448/max_k w_q[k]) -> E4M3 via 4-lane warp shuffle, scale tile output by max_k/448.
__device__ __forceinline__ void tc_mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

inline size_t attn_tc_fp8_smem(int gq)
{
    // sK[2][64][128] (16 KB) + sV_raw[2][64][128] (16 KB) + sV_t[128][64] (8 KB)
    // + sSk[2][64] (512 B) + sSv[2][64] (512 B) + sQ_w[nwarps][512] (24 KB @ gq=3)
    // + sG[nwarps][16][80] FP16 (30 KB @ gq=3) = 97,280 B (95 KB <= 99 KB optin on SM120/SM121).
    return static_cast<size_t>(TC_KT) * TC_HD * 5 + 4 * TC_KT * sizeof(float)
         + static_cast<size_t>(FATC_NQB * gq) * (512 * sizeof(uint32_t) + 16 * TC_GC * sizeof(__half));
}

__global__ void __launch_bounds__(384, 1) k_ink2_attn_prefill_tc_fp8(AttnCoreArgs a, int gq, const uint16_t* __restrict__ rel_proj_t)
{
    static_assert(TC_KT == 64 && KV_PAGE_TOKENS == 64 && TC_HD == 128, "FP8 prefill TC kernel assumes 64-token pages and hd=128");
    extern __shared__ __align__(16) unsigned char tc_sm[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;
    const int nwarps = FATC_NQB * gq;
    const int nthr = nwarps * 32;

    const int qb = warp / gq;
    const int h_off = warp % gq;

    constexpr size_t FP8_SM_VRAW = 2 * TC_KT * TC_HD;
    constexpr size_t FP8_SM_VT   = 4 * TC_KT * TC_HD;
    constexpr size_t FP8_SM_SK   = 5 * TC_KT * TC_HD;
    constexpr size_t FP8_SM_SV   = FP8_SM_SK + 2 * TC_KT * sizeof(float);
    constexpr size_t FP8_SM_Q    = FP8_SM_SV + 2 * TC_KT * sizeof(float);

    const int lkv = blockIdx.y;
    const int r0_cta = blockIdx.x * (16 * FATC_NQB);
    const int r0 = r0_cta + qb * 16;
    const int M = a.rows;
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int lq = lq0 + h_off;
    const bool on = (lq < lq1) && (r0 < M);
    const bool va = on && (r0 + g < M), vb = on && (r0 + g + 8 < M);

    const int pr0_cta = a.rw.pos[r0_cta];
    const int pr0 = r0 < M ? a.rw.pos[r0] : (pr0_cta + qb * 16);
    const int plast_cta = pr0_cta + min(16 * FATC_NQB, M - r0_cta) - 1;

    constexpr float INV_ROOT_HD = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float INV_ROOT_HD_L2 = INV_ROOT_HD * LOG2E;
    constexpr float INV_448 = 1.0f / 448.0f;

    float sq_a = 0.0f, sq_b = 0.0f;
    {
        const int ra = r0 + g, rb = ra + 8;
        const uint16_t* qpa = a.q_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + (on ? lq : 0)) * TC_HD;
        const uint16_t* qpb = a.q_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + (on ? lq : 0)) * TC_HD;
        float ama = 0.0f, amb = 0.0f;
        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk)
        {
            const int c0 = kk * 32 + 4 * t;
            const int c1 = c0 + 16;
            if (va)
            {
                const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(qpa + c0));
                const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(qpa + c1));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
                ama = fmaxf(ama, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                ama = fmaxf(ama, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
            if (vb)
            {
                const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(qpb + c0));
                const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(qpb + c1));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
                amb = fmaxf(amb, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                amb = fmaxf(amb, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
        }
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 2));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 1));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 2));
        const float sa = ama * INV_448, sb = amb * INV_448;
        const float iqa = (sa > 1e-30f) ? (1.0f / sa) : 0.0f;
        const float iqb = (sb > 1e-30f) ? (1.0f / sb) : 0.0f;
        sq_a = sa * INV_ROOT_HD_L2;
        sq_b = sb * INV_ROOT_HD_L2;
        uint32_t* sQ_w = reinterpret_cast<uint32_t*>(tc_sm + FP8_SM_Q) + warp * 512;
        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk)
        {
            const int c0 = kk * 32 + 4 * t;
            const int c1 = c0 + 16;
            uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            if (va)
            {
                const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(qpa + c0));
                const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(qpa + c1));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
                q0 = mx8::mx8_f2_e4m3x2(f0.x * iqa, f0.y * iqa) | (mx8::mx8_f2_e4m3x2(f1.x * iqa, f1.y * iqa) << 16);
                q2 = mx8::mx8_f2_e4m3x2(f2.x * iqa, f2.y * iqa) | (mx8::mx8_f2_e4m3x2(f3.x * iqa, f3.y * iqa) << 16);
            }
            if (vb)
            {
                const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(qpb + c0));
                const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(qpb + c1));
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
                q1 = mx8::mx8_f2_e4m3x2(f0.x * iqb, f0.y * iqb) | (mx8::mx8_f2_e4m3x2(f1.x * iqb, f1.y * iqb) << 16);
                q3 = mx8::mx8_f2_e4m3x2(f2.x * iqb, f2.y * iqb) | (mx8::mx8_f2_e4m3x2(f3.x * iqb, f3.y * iqb) << 16);
            }
            sQ_w[(kk * 4 + 0) * 32 + lane] = q0;
            sQ_w[(kk * 4 + 1) * 32 + lane] = q1;
            sQ_w[(kk * 4 + 2) * 32 + lane] = q2;
            sQ_w[(kk * 4 + 3) * 32 + lane] = q3;
        }
    }

    float oc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) oc[j][0] = oc[j][1] = oc[j][2] = oc[j][3] = 0.0f;

    float ma = va ? bf(a.sink[static_cast<size_t>(r0 + g) * a.nh_q + lq]) * LOG2E : 0.0f;
    float mb = vb ? bf(a.sink[static_cast<size_t>(r0 + g + 8) * a.nh_q + lq]) * LOG2E : 0.0f;
    float la = (t == 0) ? 1.0f : 0.0f, lb = la;

    const int ntiles = (plast_cta >= 0) ? ((plast_cta / TC_KT) + 1) : 0;

    auto issue_kv_cp = [&](int buf, int tile_idx) {
        const size_t slot_kv = static_cast<size_t>(a.rw.slot[r0_cta]);
        const size_t nk = static_cast<size_t>(a.nk);
        const int nkv = a.nk / TC_HD;
        const int kb_i = tile_idx * TC_KT;
        const size_t pg = static_cast<size_t>(a.page_table[slot_kv * a.max_pps + tile_idx]);
        const uint8_t* pbase = reinterpret_cast<const uint8_t*>(a.pages) + pg * attn_eff_page_bytes(a);
        const uint8_t* kpage = pbase + lkv * TC_HD;
        const uint8_t* vpage = pbase + static_cast<size_t>(KV_PAGE_TOKENS) * nk + lkv * TC_HD;
        uint8_t* sK_dst = tc_sm + buf * TC_KT * TC_HD;
        uint8_t* sV_dst = tc_sm + FP8_SM_VRAW + buf * TC_KT * TC_HD;
        for (int v = tid; v < TC_KT * 8; v += nthr)
        {
            const int r = v >> 3, ch = v & 7, sw = ch ^ (r & 7);
            uint8_t* dk = sK_dst + r * TC_HD + (sw << 4);
            uint8_t* dv = sV_dst + r * TC_HD + (ch << 4);
            if (kb_i + r <= plast_cta)
            {
                mx8::mx8_cp16(dk, kpage + static_cast<size_t>(r) * nk + (ch << 4));
                mx8::mx8_cp16(dv, vpage + static_cast<size_t>(r) * nk + (ch << 4));
            }
            else
            {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < TC_KT)
        {
            const __half* sc_k = reinterpret_cast<const __half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk) + lkv;
            const __half* sc_v = sc_k + static_cast<size_t>(KV_PAGE_TOKENS) * nkv;
            const bool vld = (kb_i + tid <= plast_cta);
            reinterpret_cast<float*>(tc_sm + FP8_SM_SK)[buf * TC_KT + tid] = vld ? __half2float(__ldg(sc_k + static_cast<size_t>(tid) * nkv)) : 0.0f;
            reinterpret_cast<float*>(tc_sm + FP8_SM_SV)[buf * TC_KT + tid] = vld ? __half2float(__ldg(sc_v + static_cast<size_t>(tid) * nkv)) : 0.0f;
        }
    };

    if (ntiles > 0)
    {
        issue_kv_cp(0, 0);
        mx8::mx8_cp_commit();
    }

    // Specialized double-buffered global KV_FP8 loop: cp.async K+V overlapped across Q@K^T + softmax + P@V!
    for (int st = 0; st < ntiles; ++st)
    {
        mx8::mx8_cp_wait<0>();
        __syncthreads();

        const int cur = st & 1;
        if (st + 1 < ntiles)
        {
            issue_kv_cp(cur ^ 1, st + 1);
            mx8::mx8_cp_commit();
        }

        // Cooperative zero-bank-conflict SMEM->SMEM 4x4 transpose sVraw[64][128] -> sV_t[128][64] (XOR-swizzled)
        {
            const uint8_t* sVraw = tc_sm + FP8_SM_VRAW + cur * TC_KT * TC_HD;
            uint8_t* sV_t = tc_sm + FP8_SM_VT;
            for (int g4 = tid; g4 < 16 * 32; g4 += nthr)
            {
                const int rg = g4 >> 5, cg = g4 & 31;
                const int r0k = rg << 2, d0 = cg << 2;
                const uint32_t v0 = *reinterpret_cast<const uint32_t*>(sVraw + (r0k + 0) * TC_HD + d0);
                const uint32_t v1 = *reinterpret_cast<const uint32_t*>(sVraw + (r0k + 1) * TC_HD + d0);
                const uint32_t v2 = *reinterpret_cast<const uint32_t*>(sVraw + (r0k + 2) * TC_HD + d0);
                const uint32_t v3 = *reinterpret_cast<const uint32_t*>(sVraw + (r0k + 3) * TC_HD + d0);
                const uint32_t t0 = __byte_perm(v0, v1, 0x5140u);
                const uint32_t t1 = __byte_perm(v2, v3, 0x5140u);
                const uint32_t t2 = __byte_perm(v0, v1, 0x7362u);
                const uint32_t t3 = __byte_perm(v2, v3, 0x7362u);
                const int ch = r0k >> 4, off = r0k & 15;
                *reinterpret_cast<uint32_t*>(sV_t + (d0 + 0) * 64 + ((ch ^ (((d0 + 0) >> 1) & 3)) << 4) + off) = __byte_perm(t0, t1, 0x5410u);
                *reinterpret_cast<uint32_t*>(sV_t + (d0 + 1) * 64 + ((ch ^ (((d0 + 1) >> 1) & 3)) << 4) + off) = __byte_perm(t0, t1, 0x7632u);
                *reinterpret_cast<uint32_t*>(sV_t + (d0 + 2) * 64 + ((ch ^ (((d0 + 2) >> 1) & 3)) << 4) + off) = __byte_perm(t2, t3, 0x5410u);
                *reinterpret_cast<uint32_t*>(sV_t + (d0 + 3) * 64 + ((ch ^ (((d0 + 3) >> 1) & 3)) << 4) + off) = __byte_perm(t2, t3, 0x7632u);
            }
        }

        const int kb = st * TC_KT;
        const int pb_max = pr0 + 15;
        const bool warp_active = on && (kb <= pb_max);
        const int d0_rel = pr0 - kb - (TC_KT - 1);
        const bool rel = warp_active && (d0_rel < a.rel_win);
        if (rel)
        {
            __half* sG = reinterpret_cast<__half*>(tc_sm + FP8_SM_Q + static_cast<size_t>(nwarps) * 512 * sizeof(uint32_t)) + warp * 16 * TC_GC;
            const int ra = r0 + g, rb = ra + 8;
            const uint16_t* rpa = a.r_raw + (static_cast<size_t>(va ? ra : 0) * a.nh_q + lq) * TC_RD;
            const uint16_t* rpb = a.r_raw + (static_cast<size_t>(vb ? rb : 0) * a.nh_q + lq) * TC_RD;
            uint32_t rf[4];
            rf[0] = va ? ld32(rpa + 2 * t) : 0u;
            rf[1] = vb ? ld32(rpb + 2 * t) : 0u;
            rf[2] = va ? ld32(rpa + 2 * t + 8) : 0u;
            rf[3] = vb ? ld32(rpb + 2 * t + 8) : 0u;
            const size_t rwn = static_cast<size_t>(a.rel_win);
            #pragma unroll 1
            for (int nt = 0; nt < TC_GC / 8; ++nt)
            {
                const int dist = d0_rel + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (dist >= 0 && dist < a.rel_win)
                {
                    if (rel_proj_t != nullptr)
                    {
                        const uint16_t* pp = rel_proj_t + static_cast<size_t>(dist) * TC_RD;
                        b0 = ld32(pp + 2 * t);
                        b1 = ld32(pp + 2 * t + 8);
                    }
                    else
                    {
                        const uint16_t* pp = a.rel_proj + dist;
                        b0 = static_cast<uint32_t>(__ldg(pp + (2 * t) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 1) * rwn)) << 16);
                        b1 = static_cast<uint32_t>(__ldg(pp + (2 * t + 8) * rwn)) | (static_cast<uint32_t>(__ldg(pp + (2 * t + 9) * rwn)) << 16);
                    }
                }
                float gc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                tc_mma(gc, rf, b0, b1);
                __half* ga = sG + g * TC_GC + nt * 8 + 2 * t;
                ga[0] = __float2half_rn(gc[0] * LOG2E);
                ga[1] = __float2half_rn(gc[1] * LOG2E);
                ga[8 * TC_GC] = __float2half_rn(gc[2] * LOG2E);
                ga[8 * TC_GC + 1] = __float2half_rn(gc[3] * LOG2E);
            }
            __syncwarp();
        }

        uint32_t p0_f[4], p1_f[4];
        float sc_wa = 0.0f, sc_wb = 0.0f;
        if (warp_active)
        {
            float sr[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sr[j][0] = sr[j][1] = sr[j][2] = sr[j][3] = 0.0f;
            {
                const uint32_t* sQ_w = reinterpret_cast<const uint32_t*>(tc_sm + FP8_SM_Q) + warp * 512;
                const uint8_t* sK = tc_sm + cur * TC_KT * TC_HD;
                #pragma unroll 1
                for (int kk = 0; kk < 4; ++kk)
                {
                    uint32_t qk[4];
                    qk[0] = sQ_w[(kk * 4 + 0) * 32 + lane];
                    qk[1] = sQ_w[(kk * 4 + 1) * 32 + lane];
                    qk[2] = sQ_w[(kk * 4 + 2) * 32 + lane];
                    qk[3] = sQ_w[(kk * 4 + 3) * 32 + lane];
                    const int kch = kk * 2 + (mat & 1);
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2)
                    {
                        const int kr = j * 8 + (mat >> 1) * 8 + lr;
                        uint32_t b00, b01, b10, b11;
                        attn_ldsm_x4(sK + kr * TC_HD + ((kch ^ (kr & 7)) << 4), b00, b01, b10, b11);
                        tc_mma_fp8(sr[j],     qk, b00, b01);
                        tc_mma_fp8(sr[j + 1], qk, b10, b11);
                    }
                }
            }

            const float* sSk = reinterpret_cast<const float*>(tc_sm + FP8_SM_SK) + cur * TC_KT;
            const __half* sG = reinterpret_cast<const __half*>(tc_sm + FP8_SM_Q + static_cast<size_t>(nwarps) * 512 * sizeof(uint32_t)) + warp * 16 * TC_GC;
            const int pa = pr0 + g, pb = pa + 8;
            float xa = -INFINITY, xb = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const int kcol = j * 8 + 2 * t + e, kpos = kb + kcol;
                    const float sk = sSk[kcol];
                    float za = sr[j][e] * (sq_a * sk);
                    float zb = sr[j][2 + e] * (sq_b * sk);
                    if (rel)
                    {
                        const __half* gp = sG + g * TC_GC + (TC_KT - 1) + g - kcol;
                        za += __half2float(gp[0]);
                        zb += __half2float(gp[8 * TC_GC + 8]);
                    }
                    za = (va && kpos <= pa) ? za : -INFINITY;
                    zb = (vb && kpos <= pb) ? zb : -INFINITY;
                    sr[j][e] = za;
                    sr[j][2 + e] = zb;
                    xa = fmaxf(xa, za);
                    xb = fmaxf(xb, zb);
                }
            #pragma unroll
            for (int o2 = 1; o2 < 4; o2 <<= 1)
            {
                xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, o2));
                xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, o2));
            }
            const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
            const float aa = attn_fast_exp2(ma - na);
            const float ab = attn_fast_exp2(mb - nb);
            ma = na;
            mb = nb;
            la *= aa;
            lb *= ab;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
            {
                oc[j][0] *= aa;
                oc[j][1] *= aa;
                oc[j][2] *= ab;
                oc[j][3] *= ab;
            }

            const float* sSv = reinterpret_cast<const float*>(tc_sm + FP8_SM_SV) + cur * TC_KT;
            float mwa = 0.0f, mwb = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int k0 = j * 8 + 2 * t;
                const float sv0 = sSv[k0], sv1 = sSv[k0 + 1];
                const float p0 = attn_fast_exp2(sr[j][0] - na);
                const float p1 = attn_fast_exp2(sr[j][1] - na);
                const float p2 = attn_fast_exp2(sr[j][2] - nb);
                const float p3 = attn_fast_exp2(sr[j][3] - nb);
                la += p0 + p1;
                lb += p2 + p3;
                const float w0 = p0 * sv0, w1 = p1 * sv1;
                const float w2 = p2 * sv0, w3 = p3 * sv1;
                sr[j][0] = w0; sr[j][1] = w1; sr[j][2] = w2; sr[j][3] = w3;
                mwa = fmaxf(mwa, fmaxf(w0, w1));
                mwb = fmaxf(mwb, fmaxf(w2, w3));
            }
            mwa = fmaxf(mwa, __shfl_xor_sync(0xffffffffu, mwa, 1));
            mwa = fmaxf(mwa, __shfl_xor_sync(0xffffffffu, mwa, 2));
            mwb = fmaxf(mwb, __shfl_xor_sync(0xffffffffu, mwb, 1));
            mwb = fmaxf(mwb, __shfl_xor_sync(0xffffffffu, mwb, 2));
            const float inv_wa = (mwa > 1e-30f) ? (448.0f / mwa) : 0.0f;
            const float inv_wb = (mwb > 1e-30f) ? (448.0f / mwb) : 0.0f;
            sc_wa = mwa * INV_448;
            sc_wb = mwb * INV_448;

            uint32_t pq[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                pq[r] = mx8::mx8_f2_e4m3x2(sr[r][0] * inv_wa, sr[r][1] * inv_wa)
                      | (mx8::mx8_f2_e4m3x2(sr[r][2] * inv_wb, sr[r][3] * inv_wb) << 16);

            const int src_lo = (lane & ~3) + ((t & 1) << 1);
            const int src_hi = src_lo + 1;
            auto pack_pair = [&](uint32_t u0, uint32_t u1, uint32_t& dst0, uint32_t& dst1) {
                const uint32_t a0 = __shfl_sync(0xffffffffu, u0, src_lo), a1 = __shfl_sync(0xffffffffu, u0, src_hi);
                const uint32_t b0 = __shfl_sync(0xffffffffu, u1, src_lo), b1 = __shfl_sync(0xffffffffu, u1, src_hi);
                const uint32_t x0 = (t < 2) ? a0 : b0, x1 = (t < 2) ? a1 : b1;
                dst0 = __byte_perm(x0, x1, 0x5410u);
                dst1 = __byte_perm(x0, x1, 0x7632u);
            };
            pack_pair(pq[0], pq[1], p0_f[0], p0_f[1]);
            pack_pair(pq[2], pq[3], p0_f[2], p0_f[3]);
            pack_pair(pq[4], pq[5], p1_f[0], p1_f[1]);
            pack_pair(pq[6], pq[7], p1_f[2], p1_f[3]);
        }

        __syncthreads(); // ensure sV_t transpose is visible before P@V

        if (warp_active)
        {
            const uint8_t* sV_t = tc_sm + FP8_SM_VT;
            #pragma unroll
            for (int j = 0; j < 16; j += 2)
            {
                if (j == 4 || j == 8 || j == 12) __syncwarp();
                float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int d = j * 8 + (mat >> 1) * 8 + lr;
                const int sw_d = (d >> 1) & 3;
                uint32_t b00, b01, b10, b11;
                attn_ldsm_x4(sV_t + d * 64 + (((mat & 1) ^ sw_d) << 4), b00, b01, b10, b11);
                tc_mma_fp8(t0, p0_f, b00, b01);
                tc_mma_fp8(t1, p0_f, b10, b11);
                attn_ldsm_x4(sV_t + d * 64 + (((2 + (mat & 1)) ^ sw_d) << 4), b00, b01, b10, b11);
                tc_mma_fp8(t0, p1_f, b00, b01);
                tc_mma_fp8(t1, p1_f, b10, b11);
                oc[j][0]     = fmaf(sc_wa, t0[0], oc[j][0]);
                oc[j][1]     = fmaf(sc_wa, t0[1], oc[j][1]);
                oc[j][2]     = fmaf(sc_wb, t0[2], oc[j][2]);
                oc[j][3]     = fmaf(sc_wb, t0[3], oc[j][3]);
                oc[j + 1][0] = fmaf(sc_wa, t1[0], oc[j + 1][0]);
                oc[j + 1][1] = fmaf(sc_wa, t1[1], oc[j + 1][1]);
                oc[j + 1][2] = fmaf(sc_wb, t1[2], oc[j + 1][2]);
                oc[j + 1][3] = fmaf(sc_wb, t1[3], oc[j + 1][3]);
            }
        }
    }
    mx8::mx8_cp_wait<0>();

    if (!on) return;
    #pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1)
    {
        la += __shfl_xor_sync(0xffffffffu, la, o2);
        lb += __shfl_xor_sync(0xffffffffu, lb, o2);
    }
    const size_t qa = (static_cast<size_t>(r0 + g) * a.nh_q + lq) * TC_HD;
    const size_t qb_off = (static_cast<size_t>(r0 + g + 8) * a.nh_q + lq) * TC_HD;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int c = j * 8 + 2 * t;
        if (va)
        {
            a.og[qa + c] = attn_out(oc[j][0], la, a.gate[qa + c]);
            a.og[qa + c + 1] = attn_out(oc[j][1], la, a.gate[qa + c + 1]);
        }
        if (vb)
        {
            a.og[qb_off + c] = attn_out(oc[j][2], lb, a.gate[qb_off + c]);
            a.og[qb_off + c + 1] = attn_out(oc[j][3], lb, a.gate[qb_off + c + 1]);
        }
    }
}
