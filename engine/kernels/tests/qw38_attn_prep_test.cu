// Bit-exact parity + microbenchmark test for k_qw38_attn_prep_dec (PR #2: #1595 attn_prep fusion)
// Verifies 0 bit diffs across q_out, gate_out, kv_pages, idx_raw, idx_pages, idx_q_out, idx_raw_thw
// vs the 4 separate baseline kernels across M=1,4,8, TP=1/2/4, pos%4 = 0,1,2,3, need_qsa = false/true.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
}

static int count_byte_diffs(const void* d0, const void* d1, size_t nbytes) {
    std::vector<uint8_t> h0(nbytes), h1(nbytes);
    CK(cudaMemcpy(h0.data(), d0, nbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h1.data(), d1, nbytes, cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (size_t i = 0; i < nbytes; ++i) if (h0[i] != h1[i]) ++diffs;
    return diffs;
}

template <typename Fn>
static float bench_us(Fn&& fn, int warmup = 50, int iters = 400) {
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

    const int maxM = 8, maxSlots = 8, maxPages = 40;
    const int maxNHQ = 24, maxNHKV = 2;

    std::vector<__nv_bfloat16> h_qgate(maxM * maxNHQ * 512);
    std::vector<__nv_bfloat16> h_k(maxM * maxNHKV * 256), h_v(maxM * maxNHKV * 256);
    std::vector<__nv_bfloat16> h_idx_qk(maxM * geom::IDX_PROJ_OUT);
    std::vector<__nv_bfloat16> h_qn(256), h_kn(256), h_iqn(128), h_ikn(128);
    std::vector<__nv_bfloat16> h_idx_raw_init(maxSlots * 4 * 128);
    fill_rand_bf16(h_qgate, 1); fill_rand_bf16(h_k, 2); fill_rand_bf16(h_v, 3);
    fill_rand_bf16(h_idx_qk, 4); fill_rand_bf16(h_qn, 5); fill_rand_bf16(h_kn, 6);
    fill_rand_bf16(h_iqn, 7); fill_rand_bf16(h_ikn, 8); fill_rand_bf16(h_idx_raw_init, 9);

    __nv_bfloat16 *d_qgate, *d_k, *d_v, *d_idx_qk, *d_qn, *d_kn, *d_iqn, *d_ikn;
    __nv_bfloat16 *d_q0, *d_q1, *d_g0, *d_g1, *d_kv0, *d_kv1, *d_ir0, *d_ir1, *d_ip0, *d_ip1, *d_iq0, *d_iq1;
    int *d_slot, *d_pos;
    int3 *d_thw0, *d_thw1, *d_rope;

    const size_t kv_bytes = size_t(maxSlots) * maxPages * 2 * geom::KV_PAGE * maxNHKV * 256 * 2;
    const size_t ip_bytes = size_t(maxSlots) * maxPages * 16 * 128 * 2;
    const size_t ir_bytes = h_idx_raw_init.size() * 2;
    const size_t q_bytes  = size_t(maxM) * maxNHQ * 256 * 2;
    const size_t iq_bytes = size_t(maxM) * geom::IDX_HEADS * 128 * 2;

    CK(cudaMalloc(&d_qgate, h_qgate.size() * 2)); CK(cudaMemcpy(d_qgate, h_qgate.data(), h_qgate.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_k, h_k.size() * 2));         CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_v, h_v.size() * 2));         CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_idx_qk, h_idx_qk.size() * 2)); CK(cudaMemcpy(d_idx_qk, h_idx_qk.data(), h_idx_qk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qn, 512)); CK(cudaMemcpy(d_qn, h_qn.data(), 512, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kn, 512)); CK(cudaMemcpy(d_kn, h_kn.data(), 512, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_iqn, 256)); CK(cudaMemcpy(d_iqn, h_iqn.data(), 256, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ikn, 256)); CK(cudaMemcpy(d_ikn, h_ikn.data(), 256, cudaMemcpyHostToDevice));

    CK(cudaMalloc(&d_q0, q_bytes)); CK(cudaMalloc(&d_q1, q_bytes));
    CK(cudaMalloc(&d_g0, q_bytes)); CK(cudaMalloc(&d_g1, q_bytes));
    CK(cudaMalloc(&d_kv0, kv_bytes)); CK(cudaMalloc(&d_kv1, kv_bytes));
    CK(cudaMalloc(&d_ir0, ir_bytes)); CK(cudaMalloc(&d_ir1, ir_bytes));
    CK(cudaMalloc(&d_ip0, ip_bytes)); CK(cudaMalloc(&d_ip1, ip_bytes));
    CK(cudaMalloc(&d_iq0, iq_bytes)); CK(cudaMalloc(&d_iq1, iq_bytes));
    CK(cudaMalloc(&d_slot, maxM * sizeof(int)));
    CK(cudaMalloc(&d_pos, maxM * sizeof(int)));
    CK(cudaMalloc(&d_thw0, maxSlots * sizeof(int3)));
    CK(cudaMalloc(&d_thw1, maxSlots * sizeof(int3)));
    CK(cudaMalloc(&d_rope, maxM * sizeof(int3)));

    struct TpCfg { int nh_q, nh_kv; const char* tag; };
    const TpCfg cfgs[] = {{24, 2, "TP=1"}, {12, 1, "TP=2"}, {6, 1, "TP=4"}};

    int total_diffs = 0;
    for (const auto& c : cfgs) {
        for (int M : {1, 4, 8}) {
            for (int sub : {0, 1, 2, 3}) {
                for (bool need_qsa : {false, true}) {
                    std::vector<int> h_slot(M), h_pos(M);
                    std::vector<int3> h_rope(M);
                    for (int m = 0; m < M; ++m) {
                        h_slot[m] = m;
                        int pos = (need_qsa ? 2100 : 100) + m * 16 + sub;
                        h_pos[m] = pos;
                        h_rope[m] = make_int3(pos, pos + 1, pos + 2);
                    }
                    CK(cudaMemcpy(d_slot, h_slot.data(), M * sizeof(int), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_rope, h_rope.data(), M * sizeof(int3), cudaMemcpyHostToDevice));

                    CK(cudaMemset(d_q0, 0, q_bytes)); CK(cudaMemset(d_q1, 0, q_bytes));
                    CK(cudaMemset(d_g0, 0, q_bytes)); CK(cudaMemset(d_g1, 0, q_bytes));
                    CK(cudaMemset(d_kv0, 0, kv_bytes)); CK(cudaMemset(d_kv1, 0, kv_bytes));
                    CK(cudaMemcpy(d_ir0, h_idx_raw_init.data(), ir_bytes, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_ir1, h_idx_raw_init.data(), ir_bytes, cudaMemcpyHostToDevice));
                    CK(cudaMemset(d_ip0, 0, ip_bytes)); CK(cudaMemset(d_ip1, 0, ip_bytes));
                    CK(cudaMemset(d_iq0, 0, iq_bytes)); CK(cudaMemset(d_iq1, 0, iq_bytes));
                    CK(cudaMemset(d_thw0, 0, maxSlots * sizeof(int3)));
                    CK(cudaMemset(d_thw1, 0, maxSlots * sizeof(int3)));

                    // Baseline: 3 or 4 separate launches
                    qw38::k_qw38_q_norm_rope<<<M * c.nh_q, 256>>>(d_qgate, d_qn, d_pos, d_q0, d_g0, M, c.nh_q, geom::RMS_EPS, d_rope);
                    qw38::k_qw38_kv_write<<<M * c.nh_kv, 256>>>(d_k, d_v, d_kn, d_slot, d_pos, d_kv0, M, c.nh_kv, maxPages, geom::RMS_EPS, d_rope);
                    qw38::k_qsa_k_update_dec_batch<<<M, 128>>>(d_idx_qk, d_ikn, d_ir0, d_ip0, d_slot, d_pos, maxPages, M, geom::RMS_EPS, d_thw0, d_rope);
                    if (need_qsa) qw38::k_qsa_q_norm_rope<<<M * geom::IDX_HEADS, 128>>>(d_idx_qk, d_iqn, d_pos, d_iq0, M, geom::RMS_EPS, d_rope);

                    // Fused: 1 launch
                    const int stride = c.nh_q + c.nh_kv + 1 + (need_qsa ? geom::IDX_HEADS : 0);
                    qw38::k_qw38_attn_prep_dec<<<M * stride, 256>>>(
                        d_qgate, d_k, d_v, d_idx_qk, d_qn, d_kn, d_iqn, d_ikn,
                        d_slot, d_pos, d_q1, d_g1, d_kv1, d_ir1, d_ip1, d_iq1,
                        M, c.nh_q, c.nh_kv, maxPages, geom::RMS_EPS, need_qsa, d_thw1, d_rope);
                    CK(cudaDeviceSynchronize());

                    int d = 0;
                    d += count_byte_diffs(d_q0, d_q1, size_t(M) * c.nh_q * 256 * 2);
                    d += count_byte_diffs(d_g0, d_g1, size_t(M) * c.nh_q * 256 * 2);
                    d += count_byte_diffs(d_kv0, d_kv1, kv_bytes);
                    d += count_byte_diffs(d_ir0, d_ir1, ir_bytes);
                    d += count_byte_diffs(d_ip0, d_ip1, ip_bytes);
                    d += count_byte_diffs(d_iq0, d_iq1, size_t(M) * geom::IDX_HEADS * 128 * 2);
                    d += count_byte_diffs(d_thw0, d_thw1, maxSlots * sizeof(int3));
                    total_diffs += d;
                    if (d != 0) {
                        std::fprintf(stderr, "FAIL %s M=%d sub=%d qsa=%d: %d byte diffs\n", c.tag, M, sub, int(need_qsa), d);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("PASS k_qw38_attn_prep_dec (72 configs): total_byte_diffs=%d (100%% bit-exact!)\n", total_diffs);

    std::printf("\n--- Microbenchmark: 3-4 launches vs 1 fused k_qw38_attn_prep_dec ---\n");
    for (const auto& c : cfgs) {
        for (int M : {1, 4}) {
            for (bool need_qsa : {false, true}) {
                const int stride = c.nh_q + c.nh_kv + 1 + (need_qsa ? geom::IDX_HEADS : 0);
                float t_sep = bench_us([&]{
                    qw38::k_qw38_q_norm_rope<<<M * c.nh_q, 256>>>(d_qgate, d_qn, d_pos, d_q0, d_g0, M, c.nh_q, geom::RMS_EPS, d_rope);
                    qw38::k_qw38_kv_write<<<M * c.nh_kv, 256>>>(d_k, d_v, d_kn, d_slot, d_pos, d_kv0, M, c.nh_kv, maxPages, geom::RMS_EPS, d_rope);
                    qw38::k_qsa_k_update_dec_batch<<<M, 128>>>(d_idx_qk, d_ikn, d_ir0, d_ip0, d_slot, d_pos, maxPages, M, geom::RMS_EPS, d_thw0, d_rope);
                    if (need_qsa) qw38::k_qsa_q_norm_rope<<<M * geom::IDX_HEADS, 128>>>(d_idx_qk, d_iqn, d_pos, d_iq0, M, geom::RMS_EPS, d_rope);
                });
                float t_fus = bench_us([&]{
                    qw38::k_qw38_attn_prep_dec<<<M * stride, 256>>>(
                        d_qgate, d_k, d_v, d_idx_qk, d_qn, d_kn, d_iqn, d_ikn,
                        d_slot, d_pos, d_q1, d_g1, d_kv1, d_ir1, d_ip1, d_iq1,
                        M, c.nh_q, c.nh_kv, maxPages, geom::RMS_EPS, need_qsa, d_thw1, d_rope);
                });
                std::printf("  %s M=%d qsa=%d: sep=%5.2f us | fused=%5.2f us (%.2fx)\n",
                            c.tag, M, int(need_qsa), t_sep, t_fus, t_sep / t_fus);
            }
        }
    }
    return 0;
}
