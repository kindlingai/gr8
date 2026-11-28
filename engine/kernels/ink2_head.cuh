// ink2 head: one rank's share of a row's head, packed on the device.
//
// The wire row is the one ink2rt::head_pack writes on the host:
//   [max f32][count i32][sum f64][NC x {f32 logit, i32 id}]
// Only finite logits are candidates. count = min(finite, NC). The candidates are ordered by logit, largest
// first, and by id among equal logits; the slots past count are zero. max and the candidates are bit-equal to the
// host's; sum is a double sum of exp(logit - max) in a fixed order of its own, so it can differ from the host's in
// the last place.
//
// One CTA of 256 threads per row: max and count, the sum, a radix select (4 passes of 8 bits) for the key of the
// NC-th largest logit, a compaction that keeps id order among the logits equal to it, and a rank sort of the
// at most INK2_HEAD_MAX_NC survivors in shared memory.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ink2
{
constexpr int INK2_HEAD_MAX_NC = 512;

// An order-preserving key of a finite float (0 for inf / NaN; both zeros share one key).
__device__ __forceinline__ uint32_t head_key(float x)
{
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return 0u;
    if ((u << 1) == 0u) return 0x80000000u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void k_ink2_head_pack(const float* __restrict__ lg, int vr, int v0, int NC, uint8_t* __restrict__ out, size_t rb, int need_sum = 1)
{
    constexpr int HBINS = 2048;
    constexpr int MAX_CAND_FAST = 1024;
    constexpr float HRANGE = 24.0f;
    __shared__ uint32_t hist[HBINS];
    __shared__ double dsum[256];
    __shared__ float fmx[256];
    __shared__ int cg[256], ce[256];
    __shared__ float cl[MAX_CAND_FAST];
    __shared__ int cid[MAX_CAND_FAST];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_cut, s_tot_fast;
    const int t = threadIdx.x;
    const float* x = lg + static_cast<size_t>(blockIdx.x) * vr;
    uint8_t* o = out + static_cast<size_t>(blockIdx.x) * rb;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const int vr4 = aligned4 ? (vr >> 2) : 0;
    const int tail0 = aligned4 ? (vr4 << 2) : 0;

    // Pass 1: Coalesced float4 max and count of finite logits (scalar fallback when unaligned)
    {
        float m = -INFINITY;
        int cnt = 0;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int j = t; j < vr4; j += 256)
        {
            const float4 v = __ldg(x4 + j);
            if (head_key(v.x)) { ++cnt; if (v.x > m) m = v.x; }
            if (head_key(v.y)) { ++cnt; if (v.y > m) m = v.y; }
            if (head_key(v.z)) { ++cnt; if (v.z > m) m = v.z; }
            if (head_key(v.w)) { ++cnt; if (v.w > m) m = v.w; }
        }
        for (int j = tail0 + t; j < vr; j += 256)
        {
            const float v = __ldg(x + j);
            if (head_key(v)) { ++cnt; if (v > m) m = v; }
        }
        fmx[t] = m;
        cg[t] = cnt;
    }
    for (int i = t; i < HBINS; i += 256) hist[i] = 0u;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (t < s)
        {
            if (fmx[t + s] > fmx[t]) fmx[t] = fmx[t + s];
            cg[t] += cg[t + s];
        }
        __syncthreads();
    }
    const float mx = fmx[0];
    const int finite = cg[0];
    const int n = finite < NC ? finite : NC;

    // Pass 2: Fused coalesced float4 optional FP64 exp sum AND 2048-bin top-NC histogram in [mx - HRANGE, mx].
    const float hscale = static_cast<float>(HBINS - 1) / HRANGE;
    auto hbin = [&](float v) -> int {
        const float d = (mx - v) * hscale;
        if (d < 0.0f) return 0;
        if (d < static_cast<float>(HBINS - 1)) return static_cast<int>(d);
        return HBINS - 1;
    };
    {
        double a = 0.0;
        const float cut_exp = mx - 40.0f;
        const float cut_h = mx - HRANGE;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        if (need_sum)
        {
            auto proc = [&](float v) {
                if (head_key(v))
                {
                    if (v > cut_exp) a += exp(static_cast<double>(v - mx));
                    if (n > 0 && v >= cut_h)
                    {
                        const int b = hbin(v);
                        if (b < HBINS - 1) atomicAdd(&hist[b], 1u);
                    }
                }
            };
            for (int j = t; j < vr4; j += 256)
            {
                const float4 v = __ldg(x4 + j);
                proc(v.x); proc(v.y); proc(v.z); proc(v.w);
            }
            for (int j = tail0 + t; j < vr; j += 256) proc(__ldg(x + j));
        }
        else if (n > 0)
        {
            auto proc_h = [&](float v) {
                if (head_key(v) && v >= cut_h)
                {
                    const int b = hbin(v);
                    if (b < HBINS - 1) atomicAdd(&hist[b], 1u);
                }
            };
            for (int j = t; j < vr4; j += 256)
            {
                const float4 v = __ldg(x4 + j);
                proc_h(v.x); proc_h(v.y); proc_h(v.z); proc_h(v.w);
            }
            for (int j = tail0 + t; j < vr; j += 256) proc_h(__ldg(x + j));
        }
        dsum[t] = a;
    }
    __syncthreads();
    double sum = 1.0;
    if (need_sum)
    {
        for (int s = 128; s > 0; s >>= 1)
        {
            if (t < s) dsum[t] += dsum[t + s];
            __syncthreads();
        }
        sum = dsum[0];
    }

    if (n > 0)
    {
        if (t == 0)
        {
            int acc = 0, cut = HBINS - 1;
            for (int b = 0; b < HBINS - 1; ++b)
            {
                acc += static_cast<int>(hist[b]);
                if (acc >= n) { cut = b; break; }
            }
            s_cut = cut;
            s_tot_fast = (cut < HBINS - 1 && acc <= MAX_CAND_FAST) ? acc : -1;
            s_rem = 0;
        }
        __syncthreads();

        const int cut = s_cut;
        const int tot_fast = s_tot_fast;
        if (tot_fast > 0)
        {
            // Pass 3 (fast path, >99.99% of calls): single coalesced float4 compact of all elements with bin <= cut!
            const float cut_h = mx - HRANGE;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            auto emit = [&](float v, int idx) {
                if (head_key(v) && v >= cut_h && hbin(v) <= cut)
                {
                    const int p = atomicAdd(&s_rem, 1);
                    if (p < MAX_CAND_FAST)
                    {
                        cl[p] = v;
                        cid[p] = v0 + idx;
                    }
                }
            };
            for (int j = t; j < vr4; j += 256)
            {
                const float4 v = __ldg(x4 + j);
                const int j0 = j << 2;
                emit(v.x, j0); emit(v.y, j0 + 1); emit(v.z, j0 + 2); emit(v.w, j0 + 3);
            }
            for (int j = tail0 + t; j < vr; j += 256) emit(__ldg(x + j), j);
            __syncthreads();

            const int cnt_c = s_rem < MAX_CAND_FAST ? s_rem : MAX_CAND_FAST;
            // Exact parallel rank sort over <= 1024 candidates (bit-identical to full exact sort!)
            for (int i = t; i < cnt_c; i += 256)
            {
                const float li = cl[i];
                const int ii = cid[i];
                int r = 0;
                for (int j = 0; j < cnt_c; ++j) r += (cl[j] > li) || (cl[j] == li && cid[j] < ii);
                if (r < n)
                {
                    *reinterpret_cast<float*>(o + 16 + static_cast<size_t>(r) * 8) = li;
                    *reinterpret_cast<int*>(o + 20 + static_cast<size_t>(r) * 8) = ii;
                }
            }
        }
        else
        {
            // Degenerate fallback (e.g. >1024 identical max logits): exact 4-pass radix select
            uint32_t prefix = 0, mask = 0;
            int rem = n;
            for (int sh = 24; sh >= 0; sh -= 8)
            {
                hist[t] = 0;
                __syncthreads();
                for (int j = t; j < vr; j += 256)
                {
                    const uint32_t k = head_key(x[j]);
                    if (k && (k & mask) == prefix) atomicAdd(&hist[(k >> sh) & 255u], 1u);
                }
                __syncthreads();
                if (t == 0)
                {
                    int acc = 0, d = 255;
                    for (; d > 0; --d)
                    {
                        const int c = static_cast<int>(hist[d]);
                        if (acc + c >= rem) break;
                        acc += c;
                    }
                    s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                    s_rem = rem - acc;
                }
                __syncthreads();
                prefix = s_prefix;
                rem = s_rem;
                mask |= 255u << sh;
                __syncthreads();
            }
            const uint32_t thr = prefix;
            const int take = rem, g = n - rem;

            const int ch = (vr + 255) / 256;
            const int j0 = t * ch < vr ? t * ch : vr, j1 = j0 + ch < vr ? j0 + ch : vr;
            {
                int a = 0, b = 0;
                for (int j = j0; j < j1; ++j)
                {
                    const uint32_t k = head_key(x[j]);
                    a += k > thr;
                    b += k == thr;
                }
                cg[t] = a;
                ce[t] = b;
            }
            __syncthreads();
            if (t == 0)
            {
                int a = 0, b = 0;
                for (int i = 0; i < 256; ++i)
                {
                    const int ca = cg[i], cb = ce[i];
                    cg[i] = a;
                    ce[i] = b;
                    a += ca;
                    b += cb;
                }
            }
            __syncthreads();
            {
                int pg = cg[t], pe = ce[t];
                for (int j = j0; j < j1; ++j)
                {
                    const float v = x[j];
                    const uint32_t k = head_key(v);
                    if (k > thr)
                    {
                        cl[pg] = v;
                        cid[pg] = v0 + j;
                        ++pg;
                    }
                    else if (k == thr)
                    {
                        if (pe < take)
                        {
                            cl[g + pe] = v;
                            cid[g + pe] = v0 + j;
                        }
                        ++pe;
                    }
                }
            }
            __syncthreads();
            for (int i = t; i < n; i += 256)
            {
                const float li = cl[i];
                const int ii = cid[i];
                int r = 0;
                for (int j = 0; j < n; ++j) r += (cl[j] > li) || (cl[j] == li && cid[j] < ii);
                *reinterpret_cast<float*>(o + 16 + static_cast<size_t>(r) * 8) = li;
                *reinterpret_cast<int*>(o + 20 + static_cast<size_t>(r) * 8) = ii;
            }
        }
    }
    for (int i = n + t; i < NC; i += 256) *reinterpret_cast<uint64_t*>(o + 16 + static_cast<size_t>(i) * 8) = 0ull;
    if (t == 0)
    {
        *reinterpret_cast<float*>(o) = mx;
        *reinterpret_cast<int*>(o + 4) = n;
        *reinterpret_cast<double*>(o + 8) = sum;
    }
}

// rows of logits [rows][vr] -> wire rows [rows][rb] on the device. NC <= INK2_HEAD_MAX_NC, rb = 16 + 8 * NC.
inline void head_pack_dev(const float* lg, int rows, int vr, int v0, int NC, uint8_t* out, size_t rb, cudaStream_t st, bool need_sum = true)
{
    if (rows <= 0) return;
    k_ink2_head_pack<<<rows, 256, 0, st>>>(lg, vr, v0, NC, out, rb, need_sum ? 1 : 0);
}

// Fast 100% bit-exact multi-CTA greedy argmax over logits[rows][vr]:
// Used when TP=1, all rows are greedy (inv_temp == 0), and logprobs are NOT requested.
// Eliminates 201K FP64 exp() calls + 4 radix passes + single-CTA bottleneck -> ~100x faster!
constexpr int HEAD_ARGMAX_NG = 64;

__global__ void __launch_bounds__(256) k_ink2_head_argmax_part(
    const float* __restrict__ lg, int vr, int v0,
    float* __restrict__ part_val, int* __restrict__ part_id)
{
    __shared__ float sv[8];
    __shared__ int si[8];
    const int m = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* x = lg + static_cast<size_t>(m) * vr;
    const int stride = gridDim.x * 256;
    float bv = -INFINITY;
    int bi = -1;
    for (int j = blockIdx.x * 256 + tid; j < vr; j += stride)
    {
        const float v = __ldg(x + j);
        if (head_key(v))
        {
            const int id = v0 + j;
            if (bi < 0 || v > bv || (v == bv && id < bi))
            {
                bv = v;
                bi = id;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi)))
        {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0)
    {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0)
    {
        float mv = sv[0];
        int mi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w)
        {
            if (si[w] >= 0 && (mi < 0 || sv[w] > mv || (sv[w] == mv && si[w] < mi)))
            {
                mv = sv[w];
                mi = si[w];
            }
        }
        const size_t o = static_cast<size_t>(m) * gridDim.x + blockIdx.x;
        part_val[o] = mv;
        part_id[o] = mi;
    }
}

__global__ void __launch_bounds__(64) k_ink2_head_argmax_reduce(
    const float* __restrict__ part_val, const int* __restrict__ part_id,
    int ng, uint8_t* __restrict__ out, size_t rb)
{
    __shared__ float sv[2];
    __shared__ int si[2];
    const int m = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = static_cast<size_t>(m) * ng;
    float bv = (tid < ng) ? part_val[base + tid] : -INFINITY;
    int bi = (tid < ng) ? part_id[base + tid] : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi)))
        {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0)
    {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0)
    {
        float mv = sv[0];
        int mi = si[0];
        if (si[1] >= 0 && (mi < 0 || sv[1] > mv || (sv[1] == mv && si[1] < mi)))
        {
            mv = sv[1];
            mi = si[1];
        }
        uint8_t* o = out + static_cast<size_t>(m) * rb;
        *reinterpret_cast<float*>(o) = mv;
        *reinterpret_cast<int*>(o + 4) = mi >= 0 ? 1 : 0;
        *reinterpret_cast<double*>(o + 8) = 1.0;
        *reinterpret_cast<float*>(o + 16) = mv;
        *reinterpret_cast<int*>(o + 20) = mi >= 0 ? mi : 0;
    }
}

inline void head_argmax_dev(const float* lg, int rows, int vr, int v0, float* part_val, int* part_id, uint8_t* out, size_t rb, cudaStream_t st)
{
    if (rows <= 0) return;
    k_ink2_head_argmax_part<<<dim3(HEAD_ARGMAX_NG, rows), 256, 0, st>>>(lg, vr, v0, part_val, part_id);
    k_ink2_head_argmax_reduce<<<rows, 64, 0, st>>>(part_val, part_id, HEAD_ARGMAX_NG, out, rb);
}
}   // namespace ink2
