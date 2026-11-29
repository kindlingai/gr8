// Coalesced Warp-per-Head Decode/Verify Attention for Inkling-2-Mini.
// 4 warps (128 threads) per (row, query_head, span), coalesced uint2 K/V loads
// + coalesced transposed rel_proj_t[dist * rd + lane], zero __syncthreads() inside the K/V loop.
#pragma once
#ifdef __CUDACC__

__device__ __forceinline__ float dec_warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(ACT) k_ink2_attn_core_fast(AttnCoreArgs a, const uint16_t* __restrict__ rel_proj_t)
{
    __shared__ float qs[ATTN_MAX_HD];
    __shared__ float rs[ATTN_MAX_REL];
    __shared__ float s_aw[4][ATTN_MAX_HD];
    __shared__ float s_mw[4];
    __shared__ float s_dw[4];
    __shared__ float s_red[4];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int hd = a.hd;   // expected 128
    const int rd = a.rel_dim;
    const int row = a.m0 + blockIdx.x / a.nh_q;
    const int lq = blockIdx.x % a.nh_q;
    const int sp = blockIdx.y;
    const int p = a.rw.pos[row];
    const int lo = attn_lo(a.global != 0, a.window, p);
    const int span = attn_eff_span(a);
    const int ns = attn_splits(a.global != 0, a.window, p, span);
    if (sp >= ns) return;

    const float tq = a.global ? attn_tau(p, a.base) : 1.0f;
    const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * hd;

    // 1. Parallel Q norm + clip (128 threads)
    const float qtmp = (t < hd) ? mul_rn(bf(__ldg(a.q_raw + qo + t)), bf(__ldg(a.q_clip + lq * hd + t))) : 0.0f;
    float qss = dec_warp_sum(qtmp * qtmp);
    if (lane == 0) s_red[warp] = qss;
    __syncthreads();
    const float qf = l2_clip(s_red[0] + s_red[1] + s_red[2] + s_red[3], hd);
    const float inv_root_hd = rsqrtf(static_cast<float>(hd));
    if (t < hd)
    {
        float q = rbf(mul_rn(qtmp, qf));
        if (a.global) q = rbf(mul_rn(q, tq));
        qs[t] = q * inv_root_hd;
    }

    // 2. Parallel R norm + clip
    const uint16_t* rr = a.r_raw + (static_cast<size_t>(row) * a.nh_q + lq) * rd;
    const float rtmp = (t < rd) ? mul_rn(bf(__ldg(rr + t)), bf(__ldg(a.rel_clip + lq * rd + t))) : 0.0f;
    float rss = dec_warp_sum(rtmp * rtmp);
    __syncthreads();
    if (lane == 0) s_red[warp] = rss;
    __syncthreads();
    const float rf = l2_clip(s_red[0] + s_red[1] + s_red[2] + s_red[3], rd);
    if (t < rd)
    {
        float r = rbf(mul_rn(rtmp, rf));
        if (a.global) r = rbf(mul_rn(r, tq));
        rs[t] = r;
    }
    __syncthreads();

    // Load 4 Q components per lane into registers (hd == 128 -> 32 lanes * 4 = 128)
    const float q0 = qs[lane * 4 + 0];
    const float q1 = qs[lane * 4 + 1];
    const float q2 = qs[lane * 4 + 2];
    const float q3 = qs[lane * 4 + 3];
    const float r0 = (lane < rd) ? rs[lane] : 0.0f;
    const float r1 = (lane + 32 < rd) ? rs[lane + 32] : 0.0f;

    const int lkv = (a.q0 + lq) / a.gqa - a.kv0;
    const int k0 = lo + sp * span;
    const int k1 = min(k0 + span, p + 1);
    const int rel_win = a.rel_win;
    const uint16_t* rel_proj = a.rel_proj;
    const size_t slot = static_cast<size_t>(a.rw.slot[row]);

    float m_w = -INFINITY;
    float d_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // 3. Coalesced warp-stride key/value loop — zero __syncthreads()!
    for (int kpos = k0 + warp; kpos < k1; kpos += 4)
    {
        float2 kf0, kf1, vf0, vf1;
        if (a.global && a.kv_fmt != KV_BF16)
        {
            const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + kpos / KV_PAGE_TOKENS]);
            const int tok = kpos % KV_PAGE_TOKENS;
            attn_load_kv4_global_f32(a, pg, tok, lkv, 0, lane * 4, kf0, kf1);
            attn_load_kv4_global_f32(a, pg, tok, lkv, 1, lane * 4, vf0, vf1);
        }
        else
        {
            size_t voff;
            const uint16_t* kr = attn_key(a, row, kpos, lkv, voff);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(kr + lane * 4));
            kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
            kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(kr + voff + lane * 4));
            vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
            vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        }
        float z = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
        z = dec_warp_sum(z);

        const int dist = p - kpos;
        if (dist < rel_win)
        {
            float b = 0.0f;
            if (rel_proj_t != nullptr && rd <= 32)
            {
                if (lane < rd) b = r0 * bf(__ldg(rel_proj_t + static_cast<size_t>(dist) * rd + lane));
            }
            else if (rd <= 64)
            {
                if (lane < rd) b = fmaf(r0, bf(__ldg(rel_proj + static_cast<size_t>(lane) * rel_win + dist)), b);
                if (lane + 32 < rd) b = fmaf(r1, bf(__ldg(rel_proj + static_cast<size_t>(lane + 32) * rel_win + dist)), b);
            }
            else
            {
                for (int d = lane; d < rd; d += 32)
                    b = fmaf(rs[d], bf(__ldg(rel_proj + static_cast<size_t>(d) * rel_win + dist)), b);
            }
            z += dec_warp_sum(b);
        }

        const float mn = fmaxf(m_w, z);
        const float s_old = (d_w > 0.0f) ? __expf(m_w - mn) : 0.0f;
        const float p_cur = __expf(z - mn);
        d_w = fmaf(d_w, s_old, p_cur);
        a0 = fmaf(p_cur, vf0.x, a0 * s_old);
        a1 = fmaf(p_cur, vf0.y, a1 * s_old);
        a2 = fmaf(p_cur, vf1.x, a2 * s_old);
        a3 = fmaf(p_cur, vf1.y, a3 * s_old);
        m_w = mn;
    }

    // 4. Write warp partials to SMEM & merge across 4 warps
    if (lane == 0)
    {
        s_mw[warp] = m_w;
        s_dw[warp] = d_w;
    }
    s_aw[warp][lane * 4 + 0] = a0;
    s_aw[warp][lane * 4 + 1] = a1;
    s_aw[warp][lane * 4 + 2] = a2;
    s_aw[warp][lane * 4 + 3] = a3;
    __syncthreads();

    float mx = -INFINITY, den = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
    {
        const float dw = s_dw[w];
        if (dw > 0.0f)
        {
            const float mw = s_mw[w];
            const float aw = (t < hd) ? s_aw[w][t] : 0.0f;
            if (den == 0.0f)
            {
                mx = mw;
                den = dw;
                acc = aw;
            }
            else
            {
                attn_merge(mx, den, acc, mw, dw, aw);
            }
        }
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
    float m2 = bf(__ldg(a.sink + static_cast<size_t>(row) * a.nh_q + lq));
    float d2 = 1.0f, a2_out = 0.0f;
    if (den > 0.0f) attn_merge(m2, d2, a2_out, mx, den, acc);
    a.og[qo + t] = attn_out(a2_out, d2, __ldg(a.gate + qo + t));
}

// ------------------------------------------------------------------------------------------- Grouped TC FlashDecoding
// Grid: dim3(n_rgrp, smax, nh_kv), Block: 128 threads (4 warps), dynamic SMEM: 40,960 B (~43.6 KB total -> 2 CTAs/SM, 0 spills!).
// Groups up to 24 (row, q_head) queries sharing a KV head (e.g. 8 verify rows x 3 GQA heads = 24x less KV DRAM traffic!).
// Works for BOTH global (all 4 KV formats: BF16/FP8/INT4/INT4A, 1 page-table lookup/64-key tile!) and local sliding window.
constexpr size_t DEC_GRP_TC_SMEM = (32 + 64 + 64) * 128 * sizeof(uint16_t); // sQ(8KB) + sK(16KB) + sV(16KB) = 40,960 B

__device__ __forceinline__ float dec_rel_bias_16(const float* __restrict__ sr_q, const uint16_t* __restrict__ rel_proj_t,
                                                 const uint16_t* __restrict__ rel_proj, int rel_win, int dist)
{
    float b = 0.0f;
    if (rel_proj_t != nullptr)
    {
        const uint4* rp = reinterpret_cast<const uint4*>(rel_proj_t + static_cast<size_t>(dist) * 16);
        const uint4 v0 = __ldg(rp), v1 = __ldg(rp + 1);
        const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float2 f0 = __bfloat1622float2(bp0[i]);
            const float2 f1 = __bfloat1622float2(bp1[i]);
            b = fmaf(sr_q[2 * i], f0.x, fmaf(sr_q[2 * i + 1], f0.y, b));
            b = fmaf(sr_q[8 + 2 * i], f1.x, fmaf(sr_q[8 + 2 * i + 1], f1.y, b));
        }
    }
    else
    {
        #pragma unroll
        for (int d = 0; d < 16; ++d)
            b = fmaf(sr_q[d], bf(__ldg(rel_proj + static_cast<size_t>(d) * rel_win + dist)), b);
    }
    return b;
}

__global__ void __launch_bounds__(ACT, 2) k_ink2_attn_dec_grp_tc(AttnCoreArgs a, const uint16_t* __restrict__ rel_proj_t, int grp_rows)
{
    static_assert(KV_PAGE_TOKENS == 64 && ATTN_MAX_HD == 128, "dec_grp_tc kernel assumes 64-token pages and hd=128");
    extern __shared__ __align__(16) unsigned char dec_sm[];
    __shared__ float sR[24][16];
    __shared__ int q_row[24], q_lq[24], q_pos[24], q_k0[24], q_k1[24], q_ns[24], q_sidx[24];
    __shared__ int u_slot[24], u_r0[24], u_p0[24], u_k0[24], u_k1[24];
    __shared__ int num_slots_s;

    uint16_t* sQ = reinterpret_cast<uint16_t*>(dec_sm);          // [32][128] BF16 XOR-swizzled (8 KB)
    uint16_t* sK = sQ + 32 * 128;                                // [64][128] BF16 XOR-swizzled (16 KB)
    uint16_t* sV = sK + 64 * 128;                                // [64][128] BF16 XOR-swizzled (16 KB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;

    const int sp = static_cast<int>(blockIdx.y);
    const int lkv = static_cast<int>(blockIdx.z);
    const int lq0 = max(0, (a.kv0 + lkv) * a.gqa - a.q0);
    const int lq1 = min(a.nh_q, (a.kv0 + lkv + 1) * a.gqa - a.q0);
    const int gq = lq1 - lq0;
    if (gq <= 0) return;

    const int r_loc0 = static_cast<int>(blockIdx.x) * grp_rows;
    if (r_loc0 >= a.rows) return;
    const int rcnt = min(grp_rows, a.rows - r_loc0);
    const int qcnt = rcnt * gq; // <= 24
    const bool glob = a.global != 0;

    if (tid < qcnt)
    {
        const int r_loc = tid / gq;
        const int lq = lq0 + (tid % gq);
        const int row = a.m0 + r_loc0 + r_loc;
        const int p = a.rw.pos[row];
        const int lo = attn_lo(glob, a.window, p);
        const int span = attn_eff_span(a);
        const int ns = attn_splits(glob, a.window, p, span);
        const int k0 = lo + sp * span;
        const int k1 = min(k0 + span, p + 1);
        q_row[tid] = row;
        q_lq[tid] = lq;
        q_pos[tid] = p;
        q_k0[tid] = k0;
        q_k1[tid] = k1;
        q_ns[tid] = ns;
    }
    __syncthreads();

    if (tid == 0)
    {
        int ns_u = 0;
        for (int q = 0; q < qcnt; ++q)
        {
            if (sp >= q_ns[q])
            {
                q_sidx[q] = -1;
                continue;
            }
            const int row = q_row[q];
            const int sl = a.rw.slot[row];
            const int r0 = glob ? 0 : a.rw.run0[row];
            const int k0 = q_k0[q], k1 = q_k1[q];
            int idx = -1;
            for (int u = 0; u < ns_u; ++u)
                if (u_slot[u] == sl && u_r0[u] == r0) { idx = u; break; }
            if (idx < 0)
            {
                idx = ns_u++;
                u_slot[idx] = sl;
                u_r0[idx] = r0;
                u_p0[idx] = glob ? 0 : a.rw.pos[r0];
                u_k0[idx] = k0;
                u_k1[idx] = k1;
            }
            else
            {
                if (k0 < u_k0[idx]) u_k0[idx] = k0;
                if (k1 > u_k1[idx]) u_k1[idx] = k1;
            }
            q_sidx[q] = idx;
        }
        num_slots_s = ns_u;
    }
    __syncthreads();
    const int num_slots = num_slots_s;
    if (num_slots == 0) return;

    // 1. Parallel Q & R prep into XOR-swizzled sQ[32][128] and sR[24][16]
    for (int q = warp; q < 32; q += 4)
    {
        const int ch = lane >> 1;
        const int sub = (lane & 1) * 4;
        const int sw_ch = ch ^ (q & 7);
        uint2* dst2 = reinterpret_cast<uint2*>(sQ + q * 128 + (sw_ch << 3) + sub);
        if (q >= qcnt || q_sidx[q] < 0)
        {
            *dst2 = make_uint2(0u, 0u);
            continue;
        }
        const int row = q_row[q], lq = q_lq[q], p = q_pos[q];
        const float tq = glob ? attn_tau(p, a.base) : 1.0f;
        const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * 128;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(a.q_raw + qo + lane * 4));
        const uint2 cv = __ldg(reinterpret_cast<const uint2*>(a.q_clip + lq * 128 + lane * 4));
        const float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        const float2 cf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.x));
        const float2 cf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.y));
        const float t0 = mul_rn(qf0.x, cf0.x), t1 = mul_rn(qf0.y, cf0.y);
        const float t2 = mul_rn(qf1.x, cf1.x), t3 = mul_rn(qf1.y, cf1.y);
        const float qss = dec_warp_sum(fmaf(t0, t0, fmaf(t1, t1, fmaf(t2, t2, t3 * t3))));
        const float qf = l2_clip(qss, 128);
        float y0 = rbf(mul_rn(t0, qf)), y1 = rbf(mul_rn(t1, qf)), y2 = rbf(mul_rn(t2, qf)), y3 = rbf(mul_rn(t3, qf));
        if (glob)
        {
            y0 = rbf(mul_rn(y0, tq));
            y1 = rbf(mul_rn(y1, tq));
            y2 = rbf(mul_rn(y2, tq));
            y3 = rbf(mul_rn(y3, tq));
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
        *dst2 = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));

        // R prep (rd == 16)
        const uint16_t* rr = a.r_raw + (static_cast<size_t>(row) * a.nh_q + lq) * 16;
        const float rt = (lane < 16) ? mul_rn(bf(__ldg(rr + lane)), bf(__ldg(a.rel_clip + lq * 16 + lane))) : 0.0f;
        float rss = rt * rt;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) rss += __shfl_xor_sync(0xffffffffu, rss, o);
        const float rf = l2_clip(rss, 16);
        if (lane < 16)
        {
            float rv = rbf(mul_rn(rt, rf));
            if (glob) rv = rbf(mul_rn(rv, tq));
            sR[q][lane] = rv;
        }
    }
    __syncthreads();

    // 2. Partition warps: qcnt <= 16 -> 4 warps x 16 keys (q 0..15); qcnt > 16 -> 2x2 warps x 32 keys (q 0..15 & 16..23)
    const bool two_m = (qcnt > 16);
    const int w_m = two_m ? (warp >> 1) : 0;
    const int w_k = two_m ? (warp & 1) : warp;
    const int q_off = w_m * 16;
    const int k_per_w = two_m ? 32 : 16;
    const int k_sub0 = w_k * k_per_w;
    const int nj = two_m ? 4 : 2;

    const int ra_q = q_off + g;
    const int rb_q = ra_q + 8;
    float oc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) oc[j][0] = oc[j][1] = oc[j][2] = oc[j][3] = 0.0f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    constexpr float INV_ROOT_HD = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    const size_t nk = static_cast<size_t>(a.nk);

    for (int si = 0; si < num_slots; ++si)
    {
        const size_t slot = static_cast<size_t>(u_slot[si]);
        const int r0_run = u_r0[si], p0_run = u_p0[si];
        const int ks0 = u_k0[si], ks1 = u_k1[si];
        const bool va = (ra_q < qcnt) && (q_sidx[ra_q] == si);
        const bool vb = (rb_q < qcnt) && (q_sidx[rb_q] == si);
        const bool w_act = (__any_sync(0xffffffffu, va || vb) != 0);
        const int pa = va ? q_pos[ra_q] : 0;
        const int pb = vb ? q_pos[rb_q] : 0;
        const int k0a = va ? q_k0[ra_q] : 0, k1a = va ? q_k1[ra_q] : 0;
        const int k0b = vb ? q_k0[rb_q] : 0, k1b = vb ? q_k1[rb_q] : 0;

        for (int kb = ks0; kb < ks1; kb += 64)
        {
            const int nt = min(64, ks1 - kb);
            if (glob)
            {
                // Global ks0 = sp * span (always 64-aligned): 1 page-table lookup for all 64 keys!
                const size_t pg = static_cast<size_t>(a.page_table[slot * a.max_pps + (kb >> 6)]);
                if (a.kv_fmt == KV_BF16)
                {
                    const uint16_t* kpage = a.pages + (pg * 2 * KV_PAGE_TOKENS) * nk + lkv * 128;
                    const uint16_t* vpage = kpage + static_cast<size_t>(KV_PAGE_TOKENS) * nk;
                    #pragma unroll
                    for (int it = 0; it < 8; ++it)
                    {
                        const int v = it * 128 + tid;
                        const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                        uint16_t* dk = sK + r * 128 + (sw_ch << 3);
                        uint16_t* dv = sV + r * 128 + (sw_ch << 3);
                        if (r < nt)
                        {
                            mx8::mx8_cp16(dk, kpage + static_cast<size_t>(r) * nk + (ch << 3));
                            mx8::mx8_cp16(dv, vpage + static_cast<size_t>(r) * nk + (ch << 3));
                        }
                        else
                        {
                            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    mx8::mx8_cp_commit();
                    mx8::mx8_cp_wait<0>();
                }
                else if (a.kv_fmt == KV_FP8)
                {
                    const uint8_t* pbase = reinterpret_cast<const uint8_t*>(a.pages) + pg * attn_eff_page_bytes(a);
                    const uint8_t* kpage = pbase + lkv * 128;
                    const uint8_t* vpage = kpage + static_cast<size_t>(KV_PAGE_TOKENS) * nk;
                    const int nkv = a.nk / 128;
                    const __half* sc_k_ptr = reinterpret_cast<const __half*>(pbase + static_cast<size_t>(2 * KV_PAGE_TOKENS) * nk) + lkv;
                    const __half* sc_v_ptr = sc_k_ptr + static_cast<size_t>(KV_PAGE_TOKENS) * nkv;
                    const int ch = tid & 15;
                    const int r0_t = tid >> 4;
                    const int src_lane = lane & 16;
                    #pragma unroll
                    for (int it0 = 0; it0 < 8; it0 += 2)
                    {
                        uint2 kr_a[2], vr_a[2];
                        float sk_a[2], sv_a[2];
                        #pragma unroll
                        for (int u = 0; u < 2; ++u)
                        {
                            const int r = (it0 + u) * 8 + r0_t;
                            float sk = 0.0f, sv = 0.0f;
                            if (r < nt)
                            {
                                kr_a[u] = __ldg(reinterpret_cast<const uint2*>(kpage + static_cast<size_t>(r) * nk + (ch << 3)));
                                vr_a[u] = __ldg(reinterpret_cast<const uint2*>(vpage + static_cast<size_t>(r) * nk + (ch << 3)));
                                if (ch == 0)
                                {
                                    sk = __half2float(__ldg(sc_k_ptr + static_cast<size_t>(r) * nkv));
                                    sv = __half2float(__ldg(sc_v_ptr + static_cast<size_t>(r) * nkv));
                                }
                            }
                            else
                            {
                                kr_a[u] = make_uint2(0u, 0u);
                                vr_a[u] = make_uint2(0u, 0u);
                            }
                            sk_a[u] = __shfl_sync(0xffffffffu, sk, src_lane);
                            sv_a[u] = __shfl_sync(0xffffffffu, sv, src_lane);
                        }
                        #pragma unroll
                        for (int u = 0; u < 2; ++u)
                        {
                            const int r = (it0 + u) * 8 + r0_t;
                            const int sw_ch = ch ^ (r & 7);
                            uint4 kx = make_uint4(0u, 0u, 0u, 0u), vx = make_uint4(0u, 0u, 0u, 0u);
                            if (r < nt)
                            {
                                const float sk = sk_a[u], sv = sv_a[u];
                                const float2 kf0 = attn_e4m3x2_to_f2(kr_a[u].x);
                                const float2 kf1 = attn_e4m3x2_to_f2(kr_a[u].x >> 16);
                                const float2 kf2 = attn_e4m3x2_to_f2(kr_a[u].y);
                                const float2 kf3 = attn_e4m3x2_to_f2(kr_a[u].y >> 16);
                                const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * sk, kf0.y * sk);
                                const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * sk, kf1.y * sk);
                                const __nv_bfloat162 kb2 = __floats2bfloat162_rn(kf2.x * sk, kf2.y * sk);
                                const __nv_bfloat162 kb3 = __floats2bfloat162_rn(kf3.x * sk, kf3.y * sk);
                                kx = make_uint4(*reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1),
                                                *reinterpret_cast<const uint32_t*>(&kb2), *reinterpret_cast<const uint32_t*>(&kb3));
                                const float2 vf0 = attn_e4m3x2_to_f2(vr_a[u].x);
                                const float2 vf1 = attn_e4m3x2_to_f2(vr_a[u].x >> 16);
                                const float2 vf2 = attn_e4m3x2_to_f2(vr_a[u].y);
                                const float2 vf3 = attn_e4m3x2_to_f2(vr_a[u].y >> 16);
                                const __nv_bfloat162 vb0 = __floats2bfloat162_rn(vf0.x * sv, vf0.y * sv);
                                const __nv_bfloat162 vb1 = __floats2bfloat162_rn(vf1.x * sv, vf1.y * sv);
                                const __nv_bfloat162 vb2 = __floats2bfloat162_rn(vf2.x * sv, vf2.y * sv);
                                const __nv_bfloat162 vb3 = __floats2bfloat162_rn(vf3.x * sv, vf3.y * sv);
                                vx = make_uint4(*reinterpret_cast<const uint32_t*>(&vb0), *reinterpret_cast<const uint32_t*>(&vb1),
                                                *reinterpret_cast<const uint32_t*>(&vb2), *reinterpret_cast<const uint32_t*>(&vb3));
                            }
                            *reinterpret_cast<uint4*>(sK + r * 128 + (sw_ch << 3)) = kx;
                            *reinterpret_cast<uint4*>(sV + r * 128 + (sw_ch << 3)) = vx;
                        }
                    }
                }
                else
                {
                    #pragma unroll
                    for (int it = 0; it < 8; ++it)
                    {
                        const int v = it * 128 + tid;
                        const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                        uint4 kx = make_uint4(0u, 0u, 0u, 0u), vx = make_uint4(0u, 0u, 0u, 0u);
                        if (r < nt)
                        {
                            kx = attn_load_kv8_global(a, pg, r, lkv, 0, ch << 3);
                            vx = attn_load_kv8_global(a, pg, r, lkv, 1, ch << 3);
                        }
                        *reinterpret_cast<uint4*>(sK + r * 128 + (sw_ch << 3)) = kx;
                        *reinterpret_cast<uint4*>(sV + r * 128 + (sw_ch << 3)) = vx;
                    }
                }
            }
            else
            {
                const uint16_t* ring_k = a.ring + slot * 2 * a.window * nk + lkv * 128;
                const uint16_t* ring_v = ring_k + static_cast<size_t>(a.window) * nk;
                #pragma unroll
                for (int it = 0; it < 8; ++it)
                {
                    const int v = it * 128 + tid;
                    const int r = v >> 4, ch = v & 15, sw_ch = ch ^ (r & 7);
                    uint16_t* dk = sK + r * 128 + (sw_ch << 3);
                    uint16_t* dv = sV + r * 128 + (sw_ch << 3);
                    if (r < nt)
                    {
                        const int kpos = kb + r;
                        const uint16_t* kr = (kpos >= p0_run)
                            ? (a.kv_new + static_cast<size_t>(r0_run + kpos - p0_run) * 2 * nk + lkv * 128)
                            : (ring_k + static_cast<size_t>(kpos % a.window) * nk);
                        const uint16_t* vr = (kpos >= p0_run)
                            ? (kr + nk)
                            : (ring_v + static_cast<size_t>(kpos % a.window) * nk);
                        mx8::mx8_cp16(dk, kr + (ch << 3));
                        mx8::mx8_cp16(dv, vr + (ch << 3));
                    }
                    else
                    {
                        *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                mx8::mx8_cp_commit();
                mx8::mx8_cp_wait<0>();
            }
            __syncthreads();

            if (w_act && k_sub0 < nt)
            {
                float sr[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) sr[j][0] = sr[j][1] = sr[j][2] = sr[j][3] = 0.0f;

                const int qr = q_off + (mat & 1) * 8 + lr;
                #pragma unroll
                for (int kk = 0; kk < 8; ++kk)
                {
                    uint32_t qv[4];
                    const int qch = kk * 2 + (mat >> 1);
                    attn_ldsm_x4(sQ + qr * 128 + ((qch ^ (qr & 7)) << 3), qv[0], qv[1], qv[2], qv[3]);
                    #pragma unroll
                    for (int jb = 0; jb < 4; jb += 2)
                    {
                        if (jb >= nj) break;
                        const int kr = k_sub0 + jb * 8 + (mat >> 1) * 8 + lr;
                        const int kch = kk * 2 + (mat & 1);
                        uint32_t b00, b01, b10, b11;
                        attn_ldsm_x4(sK + kr * 128 + ((kch ^ (kr & 7)) << 3), b00, b01, b10, b11);
                        tc_mma(sr[jb],     qv, b00, b01);
                        tc_mma(sr[jb + 1], qv, b10, b11);
                    }
                }

                float xa = -INFINITY, xb = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (j >= nj) break;
                    #pragma unroll
                    for (int e = 0; e < 2; ++e)
                    {
                        const int kpos = kb + k_sub0 + j * 8 + 2 * t + e;
                        float za = -INFINITY, zb = -INFINITY;
                        if (va && kpos >= k0a && kpos < k1a)
                        {
                            za = sr[j][e] * INV_ROOT_HD;
                            const int dist = pa - kpos;
                            if (dist >= 0 && dist < a.rel_win)
                                za += dec_rel_bias_16(sR[ra_q], rel_proj_t, a.rel_proj, a.rel_win, dist);
                        }
                        if (vb && kpos >= k0b && kpos < k1b)
                        {
                            zb = sr[j][2 + e] * INV_ROOT_HD;
                            const int dist = pb - kpos;
                            if (dist >= 0 && dist < a.rel_win)
                                zb += dec_rel_bias_16(sR[rb_q], rel_proj_t, a.rel_proj, a.rel_win, dist);
                        }
                        sr[j][e] = za;
                        sr[j][2 + e] = zb;
                        xa = fmaxf(xa, za);
                        xb = fmaxf(xb, zb);
                    }
                }
                #pragma unroll
                for (int o2 = 1; o2 < 4; o2 <<= 1)
                {
                    xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, o2));
                    xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, o2));
                }
                const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
                const float aa = (ma > -INFINITY && na > -INFINITY) ? attn_fast_exp2((ma - na) * LOG2E) : 0.0f;
                const float ab = (mb > -INFINITY && nb > -INFINITY) ? attn_fast_exp2((mb - nb) * LOG2E) : 0.0f;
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
                for (int kk_p = 0; kk_p < 2; ++kk_p)
                {
                    if (kk_p * 2 >= nj) break;
                    uint32_t hi[4];
                    #pragma unroll
                    for (int half = 0; half < 2; ++half)
                    {
                        const float* c = sr[2 * kk_p + half];
                        const float p0 = (c[0] > -INFINITY) ? attn_fast_exp2((c[0] - ma) * LOG2E) : 0.0f;
                        const float p1 = (c[1] > -INFINITY) ? attn_fast_exp2((c[1] - ma) * LOG2E) : 0.0f;
                        const float p2 = (c[2] > -INFINITY) ? attn_fast_exp2((c[2] - mb) * LOG2E) : 0.0f;
                        const float p3 = (c[3] > -INFINITY) ? attn_fast_exp2((c[3] - mb) * LOG2E) : 0.0f;
                        la += p0 + p1;
                        lb += p2 + p3;
                        const __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
                        const __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
                        hi[half * 2]     = *reinterpret_cast<const uint32_t*>(&b01);
                        hi[half * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
                    }
                    const int vr = k_sub0 + kk_p * 16 + (mat & 1) * 8 + lr;
                    #pragma unroll
                    for (int j = 0; j < 16; j += 2)
                    {
                        const int vch = j + (mat >> 1);
                        uint32_t b00, b01, b10, b11;
                        attn_ldsm_x4_trans(sV + vr * 128 + ((vch ^ (vr & 7)) << 3), b00, b01, b10, b11);
                        tc_mma(oc[j],     hi, b00, b01);
                        tc_mma(oc[j + 1], hi, b10, b11);
                    }
                }
            }
            __syncthreads();
        }
    }

    // 3. Cross-warp merge reusing sQ (s_mw/s_dw, 512 B) + sK/sV (s_ow[4][16][128], 32,768 B)!
    #pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1)
    {
        la += __shfl_xor_sync(0xffffffffu, la, o2);
        lb += __shfl_xor_sync(0xffffffffu, lb, o2);
    }
    float* s_mw = reinterpret_cast<float*>(dec_sm);                // [4][16] (256 B)
    float* s_dw = s_mw + 64;                                       // [4][16] (256 B)
    float* s_ow = reinterpret_cast<float*>(dec_sm + 32 * 128 * 2); // [4][16][128] (32,768 B = sK + sV!)
    if (t == 0)
    {
        s_mw[warp * 16 + g]     = ma;
        s_mw[warp * 16 + g + 8] = mb;
        s_dw[warp * 16 + g]     = la;
        s_dw[warp * 16 + g + 8] = lb;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int c = j * 8 + 2 * t;
        s_ow[(warp * 16 + g) * 128 + c]         = oc[j][0];
        s_ow[(warp * 16 + g) * 128 + c + 1]     = oc[j][1];
        s_ow[(warp * 16 + g + 8) * 128 + c]     = oc[j][2];
        s_ow[(warp * 16 + g + 8) * 128 + c + 1] = oc[j][3];
    }
    __syncthreads();

    for (int q = 0; q < qcnt; ++q)
    {
        if (q_sidx[q] < 0) continue;
        const int w0 = two_m ? ((q >> 4) * 2) : 0;
        const int nw = two_m ? 2 : 4;
        const int ql = q & 15;
        float mx = -INFINITY, den = 0.0f, acc = 0.0f;
        for (int w = w0; w < w0 + nw; ++w)
        {
            const float dw = s_dw[w * 16 + ql];
            if (dw > 0.0f)
            {
                const float mw = s_mw[w * 16 + ql];
                const float aw = s_ow[(w * 16 + ql) * 128 + tid];
                if (den == 0.0f) { mx = mw; den = dw; acc = aw; }
                else attn_merge(mx, den, acc, mw, dw, aw);
            }
        }
        const int row = q_row[q], lq = q_lq[q], ns = q_ns[q];
        if (ns > 1)
        {
            const size_t b = static_cast<size_t>(row - a.m0) * a.nh_q + lq;
            float* pt = a.part + (b * a.smax + sp) * (ATTN_MAX_HD + 2);
            if (tid == 0) { pt[0] = mx; pt[1] = den; }
            pt[2 + tid] = acc;
        }
        else
        {
            const size_t qo = (static_cast<size_t>(row) * a.nh_q + lq) * ATTN_MAX_HD;
            float m2 = bf(__ldg(a.sink + static_cast<size_t>(row) * a.nh_q + lq));
            float d2 = 1.0f, a2 = 0.0f;
            if (den > 0.0f) attn_merge(m2, d2, a2, mx, den, acc);
            a.og[qo + tid] = attn_out(a2, d2, __ldg(a.gate + qo + tid));
        }
    }
}

#endif
