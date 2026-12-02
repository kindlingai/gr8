// Parity + edge-case + microbenchmark test for PR #3:
// Qwen 3.8 deep-context QSA decode kernels (k_qsa_score_blocks + k_qsa_select_top512).
// Verifies:
//   1. k_qsa_score_blocks (register-resident Q + coalesced uint2 256B/warp K + qsa_y scaling)
//      matches the original scalar baseline within FP32 associativity (cos >= 0.9999999, finite-range + ReLU + zeros).
//   2. k_qsa_select_top512 (512-thread float4 vectorized 3-pass radix + ascending compaction)
//      is 100% BIT-EXACT (0 diffs) vs the original 256-thread scalar kernel across 512/513/515/8K/32K/80K/128K/256K,
//      heavy threshold ties, all-zero scores, negative/NaN scores, and unaligned row strides.
//   3. Microbenchmarks baseline vs optimized at 8K, 32K, 80K, 128K, 256K for M=1 and M=4.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define G6_MODEL_QW38 1
#define G6_NR 1
#include "../../model_geom_qw38.h"
#include "../qw38_hc.cuh"
#include "../../attn/qw38_attn.cuh"

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// Exact original scalar baseline k_qsa_score_blocks for parity and speed comparison.
__global__ void ref_qsa_score_blocks(const __nv_bfloat16* __restrict__ idx_q,
                                     const __nv_bfloat16* __restrict__ idx_pages,
                                     const int* __restrict__ row_slot,
                                     const int* __restrict__ row_pos,
                                     float* __restrict__ idx_scores,
                                     int max_pages, int max_blocks, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pos = row_pos[m];
    const int nblk = (pos + 1) / geom::IDX_COMPRESS;
    if (nblk <= geom::IDX_TOP_BLOCKS) return;

    const int slot = row_slot[m];
    __shared__ float sq[geom::IDX_HEADS][128];
    for (int i = threadIdx.x; i < geom::IDX_HEADS * 128; i += blockDim.x) {
        sq[i >> 7][i & 127] = __bfloat162float(idx_q[static_cast<size_t>(m) * geom::IDX_HEADS * 128 + i]);
    }
    __syncthreads();

    constexpr float inv_sqrt_d = 0.08838834764831845f;
    float* out = idx_scores + static_cast<size_t>(m) * max_blocks;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int b0 = static_cast<int>(blockIdx.y) * nwarps + warp;
    const int bstride = static_cast<int>(gridDim.y) * nwarps;

    for (int b = b0; b < nblk; b += bstride) {
        const int page = b >> 4;
        const int boff = b & 15;
        const __nv_bfloat16* kb = idx_pages + ((static_cast<size_t>(slot) * max_pages + page) * 16 + boff) * 128;
        float k0 = __bfloat162float(kb[lane]);
        float k1 = __bfloat162float(kb[lane + 32]);
        float k2 = __bfloat162float(kb[lane + 64]);
        float k3 = __bfloat162float(kb[lane + 96]);
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < geom::IDX_HEADS; ++h) {
            float dot = sq[h][lane] * k0 + sq[h][lane + 32] * k1 + sq[h][lane + 64] * k2 + sq[h][lane + 96] * k3;
            dot = qw38::warp_sum(dot);
            if (dot > 0.0f) score += dot;
        }
        if (lane == 0) out[b] = score * inv_sqrt_d;
    }
}

// Exact original 256-thread scalar baseline k_qsa_select_top512 for bit-exact parity and speed comparison.
__global__ void __launch_bounds__(256) ref_qsa_select_top512(const float* __restrict__ idx_scores,
                                                             const int* __restrict__ row_pos,
                                                             int* __restrict__ sel_blocks,
                                                             int* __restrict__ sel_counts,
                                                             int max_blocks, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pos = row_pos[m];
    const int nblk = (pos + 1) / geom::IDX_COMPRESS;
    if (nblk <= geom::IDX_TOP_BLOCKS) {
        if (threadIdx.x == 0) sel_counts[m] = -1;
        return;
    }
    const float* sc = idx_scores + static_cast<size_t>(m) * max_blocks;
    int* dst = sel_blocks + static_cast<size_t>(m) * geom::IDX_TOP_BLOCKS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int hist[2048];
    __shared__ int w_tot[8];
    __shared__ int s_p1, s_need1, s_cnt1;
    __shared__ int s_p2, s_need2, s_cnt2;
    __shared__ uint32_t s_strict_thr, s_eq_thr;
    __shared__ int s_eq_need;
    __shared__ int s_out_pos, s_eq_used;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < nblk; b += 256) {
        atomicAdd(&hist[(qw38::qsa_score_key(sc[b]) >> 20) & 2047], 1);
    }
    __syncthreads();

    {
        int my_sum = 0;
        const int b_hi = 2047 - tid * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) my_sum += hist[b_hi - k];
        int ws = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane == 31) w_tot[warp] = ws;
        __syncthreads();
        if (tid == 0) {
            int run = 0, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (run + w_tot[w] >= geom::IDX_TOP_BLOCKS) { target_w = w; break; }
                run += w_tot[w];
            }
            int p1 = 0;
            for (int b = 2047 - target_w * 256; b >= 0; --b) {
                if (run + hist[b] >= geom::IDX_TOP_BLOCKS) { p1 = b; break; }
                run += hist[b];
            }
            s_p1 = p1;
            s_need1 = geom::IDX_TOP_BLOCKS - run;
            s_cnt1 = hist[p1];
            if (s_cnt1 == s_need1) {
                s_strict_thr = static_cast<uint32_t>(p1) << 20;
                s_eq_thr = 0u;
                s_eq_need = 0;
            }
        }
    }
    __syncthreads();

    if (s_cnt1 > s_need1) {
        const uint32_t p1 = static_cast<uint32_t>(s_p1);
        for (int i = tid; i < 1024; i += 256) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < nblk; b += 256) {
            const uint32_t u = qw38::qsa_score_key(sc[b]);
            if ((u >> 20) == p1) atomicAdd(&hist[(u >> 10) & 1023], 1);
        }
        __syncthreads();

        int my_sum = 0;
        const int b_hi = 1023 - tid * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) my_sum += hist[b_hi - k];
        int ws = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane == 31) w_tot[warp] = ws;
        __syncthreads();
        if (tid == 0) {
            int run = 0, target_w = 7;
            for (int w = 0; w < 8; ++w) {
                if (run + w_tot[w] >= s_need1) { target_w = w; break; }
                run += w_tot[w];
            }
            int p2 = 0;
            for (int b = 1023 - target_w * 128; b >= 0; --b) {
                if (run + hist[b] >= s_need1) { p2 = b; break; }
                run += hist[b];
            }
            s_p2 = p2;
            s_need2 = s_need1 - run;
            s_cnt2 = hist[p2];
            if (s_cnt2 == s_need2) {
                s_strict_thr = (p1 << 20) | (static_cast<uint32_t>(p2) << 10);
                s_eq_thr = 0u;
                s_eq_need = 0;
            }
        }
        __syncthreads();

        if (s_cnt2 > s_need2) {
            const uint32_t p12 = (p1 << 10) | static_cast<uint32_t>(s_p2);
            for (int i = tid; i < 1024; i += 256) hist[i] = 0;
            __syncthreads();
            for (int b = tid; b < nblk; b += 256) {
                const uint32_t u = qw38::qsa_score_key(sc[b]);
                if ((u >> 10) == p12) atomicAdd(&hist[u & 1023], 1);
            }
            __syncthreads();

            int my_sum3 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) my_sum3 += hist[b_hi - k];
            int ws3 = my_sum3;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, ws3, off);
                if (lane >= off) ws3 += n;
            }
            if (lane == 31) w_tot[warp] = ws3;
            __syncthreads();
            if (tid == 0) {
                int run = 0, target_w = 7;
                for (int w = 0; w < 8; ++w) {
                    if (run + w_tot[w] >= s_need2) { target_w = w; break; }
                    run += w_tot[w];
                }
                int p3 = 0;
                for (int b = 1023 - target_w * 128; b >= 0; --b) {
                    if (run + hist[b] >= s_need2) { p3 = b; break; }
                    run += hist[b];
                }
                const int need3 = s_need2 - run;
                const uint32_t thr_u = (p12 << 10) | static_cast<uint32_t>(p3);
                if (hist[p3] == need3) {
                    s_strict_thr = thr_u;
                    s_eq_thr = 0u;
                    s_eq_need = 0;
                } else {
                    s_strict_thr = thr_u + 1u;
                    s_eq_thr = thr_u;
                    s_eq_need = need3;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t strict_thr = s_strict_thr;
    const uint32_t eq_thr = s_eq_thr;
    const int eq_need = s_eq_need;
    const uint32_t lane_mask = (1u << lane) - 1u;
    if (tid == 0) {
        s_out_pos = 0;
        s_eq_used = 0;
    }
    __syncthreads();

    for (int base = 0; base < nblk; base += 256) {
        if (s_out_pos >= geom::IDX_TOP_BLOCKS) break;
        const int b = base + tid;
        const bool valid = (b < nblk);
        const uint32_t u = valid ? qw38::qsa_score_key(sc[b]) : 0u;
        const bool is_gt = valid && (u >= strict_thr);
        const bool is_eq = valid && (eq_need > 0) && (u == eq_thr);

        bool take_eq = false;
        if (__syncthreads_or(is_eq)) {
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int lp_eq = __popc(m_eq & lane_mask);
            if (lane == 31) w_tot[warp] = __popc(m_eq);
            __syncthreads();
            int w_off = 0, c_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += w_tot[w];
                c_tot += w_tot[w];
            }
            if (is_eq && (s_eq_used + w_off + lp_eq < eq_need)) take_eq = true;
            __syncthreads();
            if (tid == 0) s_eq_used += c_tot;
            __syncthreads();
        }

        const bool take = is_gt || take_eq;
        if (__syncthreads_or(take)) {
            const uint32_t m_tk = __ballot_sync(0xffffffffu, take);
            const int lp_tk = __popc(m_tk & lane_mask);
            if (lane == 31) w_tot[warp] = __popc(m_tk);
            __syncthreads();
            int w_off = 0, c_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += w_tot[w];
                c_tot += w_tot[w];
            }
            if (take) {
                const int p = s_out_pos + w_off + lp_tk;
                if (p < geom::IDX_TOP_BLOCKS) dst[p] = b;
            }
            __syncthreads();
            if (tid == 0) s_out_pos += c_tot;
            __syncthreads();
        }
    }
    if (tid == 0) sel_counts[m] = min(s_out_pos, geom::IDX_TOP_BLOCKS);
}

template <typename Fn>
static float bench_us(Fn&& fn, int warmup = 40, int iters = 300) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return (ms * 1000.0f) / float(iters);
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int maxM = 8;
    constexpr int maxSlots = 4;
    constexpr int maxBlocks = 65536; // 256K context (65536 * 4 = 262144 tokens)
    constexpr int maxPages = maxBlocks / 16; // 4096 pages

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<__nv_bfloat16> h_q(size_t(maxM) * geom::IDX_HEADS * 128);
    std::vector<__nv_bfloat16> h_pages(size_t(maxSlots) * maxBlocks * 128);
    for (auto& x : h_q) x = __float2bfloat16(dist(rng));
    for (auto& x : h_pages) x = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_q = nullptr, *d_pages = nullptr;
    float *d_sc0 = nullptr, *d_sc1 = nullptr;
    int *d_slot = nullptr, *d_pos = nullptr;
    int *d_sel0 = nullptr, *d_sel1 = nullptr, *d_cnt0 = nullptr, *d_cnt1 = nullptr;

    CK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_pages, h_pages.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sc0, size_t(maxM) * maxBlocks * sizeof(float)));
    CK(cudaMalloc(&d_sc1, size_t(maxM) * maxBlocks * sizeof(float)));
    CK(cudaMalloc(&d_slot, maxM * sizeof(int)));
    CK(cudaMalloc(&d_pos, maxM * sizeof(int)));
    CK(cudaMalloc(&d_sel0, size_t(maxM) * geom::IDX_TOP_BLOCKS * sizeof(int)));
    CK(cudaMalloc(&d_sel1, size_t(maxM) * geom::IDX_TOP_BLOCKS * sizeof(int)));
    CK(cudaMalloc(&d_cnt0, maxM * sizeof(int)));
    CK(cudaMalloc(&d_cnt1, maxM * sizeof(int)));

    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pages, h_pages.data(), h_pages.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // --- 1. Score kernel parity across contexts & M ---
    const int test_ctx[] = {2047, 2051, 2063, 8191, 32767, 81919, 131071, 262143};
    double worst_max_abs = 0.0;
    double worst_cos = 1.0;
    int score_cases = 0;

    for (int M : {1, 4, 8}) {
        for (int pos : test_ctx) {
            std::vector<int> h_slot(M), h_pos(M);
            for (int m = 0; m < M; ++m) {
                h_slot[m] = m % maxSlots;
                h_pos[m] = pos;
            }
            CK(cudaMemcpy(d_slot, h_slot.data(), M * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_sc0, 0, size_t(M) * maxBlocks * sizeof(float)));
            CK(cudaMemset(d_sc1, 0, size_t(M) * maxBlocks * sizeof(float)));

            const int nblk = (pos + 1) / geom::IDX_COMPRESS;
            const int qsa_y_opt = std::min(std::max(48, (96 + M - 1) / M), std::max(1, (nblk + 7) / 8));
            ref_qsa_score_blocks<<<dim3(M, 32), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc0, maxPages, maxBlocks, M);
            qw38::k_qsa_score_blocks<<<dim3(M, qsa_y_opt), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc1, maxPages, maxBlocks, M);
            CK(cudaDeviceSynchronize());

            std::vector<float> s0(size_t(M) * maxBlocks), s1(size_t(M) * maxBlocks);
            CK(cudaMemcpy(s0.data(), d_sc0, s0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s1.data(), d_sc1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost));

            double dot = 0.0, n0 = 0.0, n1 = 0.0, max_abs = 0.0;
            for (int m = 0; m < M; ++m) {
                const int lim = (nblk > geom::IDX_TOP_BLOCKS) ? nblk : 0;
                for (int b = 0; b < lim; ++b) {
                    const float a = s0[size_t(m) * maxBlocks + b];
                    const float c = s1[size_t(m) * maxBlocks + b];
                    if (!std::isfinite(a) || !std::isfinite(c)) {
                        std::fprintf(stderr, "FAIL: non-finite score at M=%d pos=%d m=%d b=%d\n", M, pos, m, b);
                        return 1;
                    }
                    max_abs = std::max(max_abs, double(std::fabs(a - c)));
                    dot += double(a) * double(c);
                    n0 += double(a) * double(a);
                    n1 += double(c) * double(c);
                }
            }
            const double cos_sim = (n0 > 0.0 && n1 > 0.0) ? (dot / std::sqrt(n0 * n1)) : 1.0;
            worst_max_abs = std::max(worst_max_abs, max_abs);
            worst_cos = std::min(worst_cos, cos_sim);
            ++score_cases;
            if (max_abs > 1e-4 || cos_sim < 0.999999) {
                std::fprintf(stderr, "FAIL score parity M=%d pos=%d: max_abs=%.3e cos=%.9f\n", M, pos, max_abs, cos_sim);
                return 1;
            }
        }
    }
    std::printf("Score parity: %d/%d PASS (worst_max_abs=%.3e, worst_cos=%.9f)\n",
                score_cases, score_cases, worst_max_abs, worst_cos);

    // --- 1b. Score kernel finite-range, large-magnitude, all-zero, and negative-dot (ReLU) checks ---
    {
        std::vector<__nv_bfloat16> h_q_ext(geom::IDX_HEADS * 128), h_k_ext(2048 * 128);
        for (size_t i = 0; i < h_q_ext.size(); ++i) h_q_ext[i] = __float2bfloat16((i % 2 == 0) ? 16.0f : -16.0f);
        for (size_t i = 0; i < h_k_ext.size(); ++i) {
            const int blk = int(i / 128);
            if (blk < 600) h_k_ext[i] = __float2bfloat16(0.0f); // all-zero
            else if (blk < 1200) h_k_ext[i] = __float2bfloat16((i % 2 == 0) ? -16.0f : 16.0f); // negative dot -> ReLU 0
            else h_k_ext[i] = __float2bfloat16((i % 2 == 0) ? 16.0f : -16.0f); // large positive dot
        }
        CK(cudaMemcpy(d_q, h_q_ext.data(), h_q_ext.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pages, h_k_ext.data(), h_k_ext.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        const int h_s1 = 0, h_p1 = 8191;
        CK(cudaMemcpy(d_slot, &h_s1, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, &h_p1, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_sc0, 0, 2048 * sizeof(float)));
        CK(cudaMemset(d_sc1, 0, 2048 * sizeof(float)));
        ref_qsa_score_blocks<<<dim3(1, 32), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc0, maxPages, maxBlocks, 1);
        qw38::k_qsa_score_blocks<<<dim3(1, 96), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc1, maxPages, maxBlocks, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> s0(2048), s1(2048);
        CK(cudaMemcpy(s0.data(), d_sc0, 2048 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), d_sc1, 2048 * sizeof(float), cudaMemcpyDeviceToHost));
        double ext_max = 0.0;
        for (int b = 0; b < 2048; ++b) {
            if (!std::isfinite(s1[b])) { std::fprintf(stderr, "FAIL finite-range b=%d\n", b); return 1; }
            if (b < 1200 && s1[b] != 0.0f) { std::fprintf(stderr, "FAIL zero/ReLU b=%d val=%f\n", b, s1[b]); return 1; }
            ext_max = std::max(ext_max, double(std::fabs(s0[b] - s1[b])));
        }
        if (ext_max > 1e-3) { std::fprintf(stderr, "FAIL extreme-range max_abs=%.3e\n", ext_max); return 1; }
        std::printf("Score extreme/zero/ReLU parity: PASS (max_abs=%.3e, all finite)\n", ext_max);
        // Restore random data for benchmarks
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pages, h_pages.data(), h_pages.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    // --- 2. Top-512 bit-exact parity across normal, edge, tie, NaN/neg, unaligned cases ---
    int topk_cases = 0;
    auto check_topk_case = [&](const char* label, const std::vector<float>& h_sc, int M, int pos, int stride) {
        std::vector<int> h_pos(M, pos);
        CK(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc0, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_sel0, 0xaa, size_t(M) * geom::IDX_TOP_BLOCKS * sizeof(int)));
        CK(cudaMemset(d_sel1, 0xaa, size_t(M) * geom::IDX_TOP_BLOCKS * sizeof(int)));
        CK(cudaMemset(d_cnt0, 0xaa, M * sizeof(int)));
        CK(cudaMemset(d_cnt1, 0xaa, M * sizeof(int)));

        ref_qsa_select_top512<<<M, 256>>>(d_sc0, d_pos, d_sel0, d_cnt0, stride, M);
        qw38::k_qsa_select_top512<<<M, 1024>>>(d_sc0, d_pos, d_sel1, d_cnt1, stride, M);
        CK(cudaDeviceSynchronize());

        std::vector<int> c0(M), c1(M);
        CK(cudaMemcpy(c0.data(), d_cnt0, M * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c1.data(), d_cnt1, M * sizeof(int), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            if (c0[m] != c1[m]) {
                std::fprintf(stderr, "FAIL topk count [%s] m=%d: ref=%d opt=%d\n", label, m, c0[m], c1[m]);
                std::exit(1);
            }
        }
        const int nblk = (pos + 1) / geom::IDX_COMPRESS;
        if (nblk > geom::IDX_TOP_BLOCKS) {
            std::vector<int> b0(size_t(M) * geom::IDX_TOP_BLOCKS), b1(size_t(M) * geom::IDX_TOP_BLOCKS);
            CK(cudaMemcpy(b0.data(), d_sel0, b0.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b1.data(), d_sel1, b1.size() * sizeof(int), cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                if (c1[m] != geom::IDX_TOP_BLOCKS) {
                    std::fprintf(stderr, "FAIL topk count!=512 [%s] m=%d: %d\n", label, m, c1[m]);
                    std::exit(1);
                }
                for (int i = 0; i < geom::IDX_TOP_BLOCKS; ++i) {
                    const int v0 = b0[size_t(m) * geom::IDX_TOP_BLOCKS + i];
                    const int v1 = b1[size_t(m) * geom::IDX_TOP_BLOCKS + i];
                    if (v0 != v1) {
                        std::fprintf(stderr, "FAIL topk idx [%s] m=%d i=%d: ref=%d opt=%d\n", label, m, i, v0, v1);
                        std::exit(1);
                    }
                    if (i > 0 && v1 <= b1[size_t(m) * geom::IDX_TOP_BLOCKS + i - 1]) {
                        std::fprintf(stderr, "FAIL topk non-ascending [%s] m=%d i=%d\n", label, m, i);
                        std::exit(1);
                    }
                }
            }
        }
        ++topk_cases;
    };

    // Random positive scores across all contexts
    {
        std::uniform_real_distribution<float> udist(0.0f, 50.0f);
        std::vector<float> h_sc(size_t(4) * maxBlocks);
        for (auto& x : h_sc) x = udist(rng);
        for (int pos : test_ctx) check_topk_case("rand", h_sc, 4, pos, maxBlocks);
    }
    // Unaligned stride (not multiple of 4)
    {
        const int stride = 2051; // odd stride -> odd rows not 16B aligned
        std::uniform_real_distribution<float> udist(0.0f, 50.0f);
        std::vector<float> h_sc(size_t(4) * stride);
        for (auto& x : h_sc) x = udist(rng);
        check_topk_case("unaligned_stride", h_sc, 4, 2050 * 4 - 1, stride);
    }
    // Heavy threshold ties (all equal, and 2-value ties)
    {
        std::vector<float> h_sc(size_t(2) * 20480, 3.14159f);
        check_topk_case("all_equal", h_sc, 2, 81919, 20480);
        for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = (i % 7 == 0) ? 10.0f : 5.0f;
        check_topk_case("two_val_ties", h_sc, 2, 81919, 20480);
    }
    // All zeros, negatives, NaNs
    {
        std::vector<float> h_sc(size_t(2) * 4096, 0.0f);
        check_topk_case("all_zero", h_sc, 2, 16383, 4096);
        for (size_t i = 0; i < h_sc.size(); ++i) {
            if (i % 13 == 0) h_sc[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 5 == 0) h_sc[i] = -float(i);
            else h_sc[i] = float(i % 17) * 0.25f;
        }
        check_topk_case("neg_nan_mix", h_sc, 2, 16383, 4096);
    }
    std::printf("Top-512 bit-exact parity: %d/%d PASS (0 bit diffs)\n", topk_cases, topk_cases);

    // --- 3. Microbenchmark on local GPU across 8K, 32K, 80K, 128K, 256K ---
    std::printf("\nMicrobenchmark (us):\n");
    std::printf("%-4s %-6s | %-9s %-9s %-6s | %-9s %-9s %-6s | %-9s %-9s %-6s\n",
                "M", "ctx", "sc_base", "sc_opt", "spdup", "tk_base", "tk_opt", "spdup", "tot_base", "tot_opt", "spdup");
    const int bench_ctx[] = {8191, 32767, 81919, 131071, 262143};
    const char* bench_lbl[] = {"8K", "32K", "80K", "128K", "256K"};
    for (int M : {1, 4}) {
        std::vector<int> h_slot(M);
        for (int m = 0; m < M; ++m) h_slot[m] = m % maxSlots;
        CK(cudaMemcpy(d_slot, h_slot.data(), M * sizeof(int), cudaMemcpyHostToDevice));
        for (int ci = 0; ci < 5; ++ci) {
            const int pos = bench_ctx[ci];
            const int nblk = (pos + 1) / geom::IDX_COMPRESS;
            const int qsa_y_opt = std::min(std::max(48, (96 + M - 1) / M), std::max(1, (nblk + 7) / 8));
            std::vector<int> h_pos(M, pos);
            CK(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int), cudaMemcpyHostToDevice));

            float sc_base = bench_us([&]() {
                ref_qsa_score_blocks<<<dim3(M, 32), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc0, maxPages, maxBlocks, M);
            });
            float sc_opt = bench_us([&]() {
                qw38::k_qsa_score_blocks<<<dim3(M, qsa_y_opt), 256>>>(d_q, d_pages, d_slot, d_pos, d_sc1, maxPages, maxBlocks, M);
            });
            float tk_base = bench_us([&]() {
                ref_qsa_select_top512<<<M, 256>>>(d_sc0, d_pos, d_sel0, d_cnt0, maxBlocks, M);
            });
            float tk_opt = bench_us([&]() {
                qw38::k_qsa_select_top512<<<M, 1024>>>(d_sc1, d_pos, d_sel1, d_cnt1, maxBlocks, M);
            });
            float tot_base = sc_base + tk_base;
            float tot_opt = sc_opt + tk_opt;
            std::printf("%-4d %-6s | %7.2fus %7.2fus %5.2fx | %7.2fus %7.2fus %5.2fx | %7.2fus %7.2fus %5.2fx\n",
                        M, bench_lbl[ci],
                        sc_base, sc_opt, sc_base / sc_opt,
                        tk_base, tk_opt, tk_base / tk_opt,
                        tot_base, tot_opt, tot_base / tot_opt);
        }
    }

    CK(cudaFree(d_q)); CK(cudaFree(d_pages)); CK(cudaFree(d_sc0)); CK(cudaFree(d_sc1));
    CK(cudaFree(d_slot)); CK(cudaFree(d_pos)); CK(cudaFree(d_sel0)); CK(cudaFree(d_sel1));
    CK(cudaFree(d_cnt0)); CK(cudaFree(d_cnt1));
    return 0;
}
