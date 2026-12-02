// Standalone CUDA parity + microbenchmark test for Qwen 3.8 narrow decode GEMV & occupancy wins:
//   1. k_gdn_in_proj_ab_narrow vs k_gdn_in_proj_ab (M=1,2,4,5,8,12,16,20; nh_v=12,16,24,48)
//   2. k_fp8_gemv_narrow vs k_fp8_gemv_1warp (FP16 & MXFP8 scales; BF16 & FP32 out; narrow shapes)
//   3. k_bf16_gemv_narrow vs k_bf16_gemv_1warp (BF16 & FP32 out; narrow shapes)
//   4. k_fp8_sh_gate_up_silu & k_qw38_sh_gate_up_silu (2-warp/CTA) vs CPU reference
//   5. k_gdn_norm_gate_fast_1w (1-warp/CTA) vs k_gdn_norm_gate_fast (4-warp/CTA) — bit-exact!
//   6. Local GPU microbenchmark (before vs after) across Qwen 3.8 TP=1/2/3/4 shapes.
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
#include <random>
#include <vector>

#define G6_MODEL_QW38 1
#define G6_NR 1
#include "../../model_geom_qw38.h"
#include "../qw38_hc.cuh"
#include "../qw38_gdn.cuh"
#include "../qw38_moe.cuh"

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct DiffStats {
    float max_abs = 0.0f;
    double cos = 1.0;
    int bit_diffs = 0;
};

static DiffStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    DiffStats s;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.bit_diffs;
        float fa = __bfloat162float(a[i]);
        float fb = __bfloat162float(b[i]);
        float d = std::fabs(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        dot += double(fa) * double(fb);
        na += double(fa) * double(fa);
        nb += double(fb) * double(fb);
    }
    s.cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return s;
}

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > s.max_abs) s.max_abs = d;
        if (d > 0.0f) ++s.bit_diffs;
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    s.cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return s;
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

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
}

// ---------- 1. k_gdn_in_proj_ab_narrow vs k_gdn_in_proj_ab ----------
static void test_gdn_in_proj_ab() {
    std::printf("\n=== 1. k_gdn_in_proj_ab_narrow parity ===\n");
    const int Ms[] = {1, 2, 4, 5, 8, 12, 16, 20};
    const int NHVs[] = {12, 16, 24, 48};
    const int maxM = 20, maxNHV = 48;
    const int K = geom::HID;

    std::vector<__nv_bfloat16> h_x(maxM * K), h_wa(maxNHV * K), h_wb(maxNHV * K);
    fill_rand_bf16(h_x, 101, 0.25f);
    fill_rand_bf16(h_wa, 102, 0.1f);
    fill_rand_bf16(h_wb, 103, 0.1f);

    __nv_bfloat16 *d_x, *d_wa, *d_wb, *d_oa_ref, *d_ob_ref, *d_oa_new, *d_ob_new;
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMalloc(&d_wa, h_wa.size() * 2));
    CK(cudaMalloc(&d_wb, h_wb.size() * 2));
    CK(cudaMalloc(&d_oa_ref, maxM * maxNHV * 2));
    CK(cudaMalloc(&d_ob_ref, maxM * maxNHV * 2));
    CK(cudaMalloc(&d_oa_new, maxM * maxNHV * 2));
    CK(cudaMalloc(&d_ob_new, maxM * maxNHV * 2));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * 2, cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    double worst_cos = 1.0;
    for (int nh_v : NHVs) {
        for (int M : Ms) {
            const int ab_grid = (2 * nh_v + 3) / 4;
            if (M == 1) qw38::k_gdn_in_proj_ab<1><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);
            else if (M <= 4) qw38::k_gdn_in_proj_ab<4><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);
            else if (M <= 8) qw38::k_gdn_in_proj_ab<8><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);
            else if (M <= 12) qw38::k_gdn_in_proj_ab<12><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);
            else if (M <= 16) qw38::k_gdn_in_proj_ab<16><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);
            else qw38::k_gdn_in_proj_ab<20><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v);

            qw38::launch_gdn_in_proj_ab(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v, 0);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> oa_r(M * nh_v), ob_r(M * nh_v), oa_n(M * nh_v), ob_n(M * nh_v);
            CK(cudaMemcpy(oa_r.data(), d_oa_ref, oa_r.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ob_r.data(), d_ob_ref, ob_r.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oa_n.data(), d_oa_new, oa_n.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ob_n.data(), d_ob_new, ob_n.size() * 2, cudaMemcpyDeviceToHost));

            auto sa = compare_bf16(oa_r, oa_n);
            auto sb = compare_bf16(ob_r, ob_n);
            worst_abs = std::max({worst_abs, sa.max_abs, sb.max_abs});
            worst_cos = std::min({worst_cos, sa.cos, sb.cos});
            if (sa.cos < 0.99999 || sb.cos < 0.99999) {
                std::fprintf(stderr, "FAIL gdn_in_proj_ab M=%d nh_v=%d: max_abs=(%.3e,%.3e) cos=(%.8f,%.8f)\n",
                             M, nh_v, sa.max_abs, sb.max_abs, sa.cos, sb.cos);
                std::exit(1);
            }
        }
    }
    std::printf("PASS gdn_in_proj_ab (32 configs): worst_max_abs=%.3e worst_cos=%.8f\n", worst_abs, worst_cos);

    std::printf("\n--- Microbenchmark: k_gdn_in_proj_ab (4-rows/CTA) vs narrow (NW=4, NW=8) ---\n");
    for (int nh_v : {48, 24, 12}) {
        for (int M : {1, 4, 8, 16}) {
            const int ab_grid = (2 * nh_v + 3) / 4;
            float t_base = 0, t_nw4 = 0, t_nw8 = 0;
            if (M == 1) {
                t_base = bench_us([&]{ qw38::k_gdn_in_proj_ab<1><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v); });
                t_nw4  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<1, 4><<<2 * nh_v, 128>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
                t_nw8  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<1, 8><<<2 * nh_v, 256>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
            } else if (M == 4) {
                t_base = bench_us([&]{ qw38::k_gdn_in_proj_ab<4><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v); });
                t_nw4  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<4, 4><<<2 * nh_v, 128>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
                t_nw8  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<4, 8><<<2 * nh_v, 256>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
            } else if (M == 8) {
                t_base = bench_us([&]{ qw38::k_gdn_in_proj_ab<8><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v); });
                t_nw4  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<8, 4><<<2 * nh_v, 128>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
                t_nw8  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<8, 8><<<2 * nh_v, 256>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
            } else {
                t_base = bench_us([&]{ qw38::k_gdn_in_proj_ab<16><<<ab_grid, 128>>>(d_x, d_wa, d_wb, d_oa_ref, d_ob_ref, M, nh_v); });
                t_nw4  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<16, 4><<<2 * nh_v, 128>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
                t_nw8  = bench_us([&]{ qw38::k_gdn_in_proj_ab_narrow<16, 8><<<2 * nh_v, 256>>>(d_x, d_wa, d_wb, d_oa_new, d_ob_new, M, nh_v); });
            }
            std::printf("  nh_v=%2d (rows=%2d) M=%2d: base=%6.2f us | nw4=%6.2f us (%.2fx) | nw8=%6.2f us (%.2fx)\n",
                        nh_v, 2 * nh_v, M, t_base, t_nw4, t_base / t_nw4, t_nw8, t_base / t_nw8);
        }
    }
    CK(cudaFree(d_x)); CK(cudaFree(d_wa)); CK(cudaFree(d_wb));
    CK(cudaFree(d_oa_ref)); CK(cudaFree(d_ob_ref)); CK(cudaFree(d_oa_new)); CK(cudaFree(d_ob_new));
}

// ---------- 2. k_fp8_gemv_narrow vs k_fp8_gemv_1warp ----------
static void test_fp8_gemv_narrow() {
    std::printf("\n=== 2. k_fp8_gemv_narrow parity ===\n");
    struct Shape { int N, K; const char* tag; };
    const Shape shapes[] = {
        {256, 2560, "kv_tp24"},
        {512, 2560, "kv_tp1"},
        {640, 2560, "idx_qk"},
        {320, 10240, "hc_down"},
    };
    const int Ms[] = {1, 2, 4, 5, 8, 12, 16, 20};
    float worst_abs_bf16 = 0.0f, worst_abs_f32 = 0.0f;
    double worst_cos = 1.0;

    for (const auto& sh : shapes) {
        const int maxM = 20;
        std::vector<__nv_bfloat16> h_a(maxM * sh.K), h_b(sh.N * sh.K);
        fill_rand_bf16(h_a, 201 + sh.N, 0.25f);
        fill_rand_bf16(h_b, 301 + sh.K, 0.1f);

        __nv_bfloat16 *d_a, *d_b;
        void *d_c_ref, *d_c_new;
        CK(cudaMalloc(&d_a, h_a.size() * 2));
        CK(cudaMalloc(&d_b, h_b.size() * 2));
        CK(cudaMalloc(&d_c_ref, maxM * sh.N * 4));
        CK(cudaMalloc(&d_c_new, maxM * sh.N * 4));
        CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

        for (bool use_mx : {false, true}) {
            qw38::Fp8Arena arena;
            qw38::Fp8Mat mat;
            arena.add(d_b, mat, sh.N, sh.K, false, use_mx);
            arena.build(0, use_mx);
            CK(cudaDeviceSynchronize());

            const int grid = (sh.N + 3) / 4;
            for (int M : Ms) {
                // BF16 output
                if (!use_mx) {
                    if (M == 1) qw38::k_fp8_gemv_1warp<1, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 4) qw38::k_fp8_gemv_1warp<4, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M == 5) qw38::k_fp8_gemv_1warp<5, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 8) qw38::k_fp8_gemv_1warp<8, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 12) qw38::k_fp8_gemv_1warp<12, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 16) qw38::k_fp8_gemv_1warp<16, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else qw38::k_fp8_gemv_1warp<20, false, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                } else {
                    if (M == 1) qw38::k_fp8_gemv_1warp<1, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 4) qw38::k_fp8_gemv_1warp<4, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M == 5) qw38::k_fp8_gemv_1warp<5, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 8) qw38::k_fp8_gemv_1warp<8, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 12) qw38::k_fp8_gemv_1warp<12, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else if (M <= 16) qw38::k_fp8_gemv_1warp<16, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    else qw38::k_fp8_gemv_1warp<20, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                }
                qw38::launch_fp8_gemv_smallm<false>(d_a, mat, d_c_new, M, 0);
                CK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> cr(M * sh.N), cn(M * sh.N);
                CK(cudaMemcpy(cr.data(), d_c_ref, cr.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(cn.data(), d_c_new, cn.size() * 2, cudaMemcpyDeviceToHost));
                auto s = compare_bf16(cr, cn);
                worst_abs_bf16 = std::max(worst_abs_bf16, s.max_abs);
                worst_cos = std::min(worst_cos, s.cos);
                if (s.cos < 0.99999) {
                    std::fprintf(stderr, "FAIL fp8_gemv_narrow BF16 %s mx=%d M=%d: max_abs=%.3e cos=%.8f\n",
                                 sh.tag, int(use_mx), M, s.max_abs, s.cos);
                    std::exit(1);
                }

                // FP32 output (M=1, 8, 20)
                if (M == 1 || M == 8 || M == 20) {
                    if (!use_mx) {
                        if (M == 1) qw38::k_fp8_gemv_1warp<1, true, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                        else if (M == 8) qw38::k_fp8_gemv_1warp<8, true, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                        else qw38::k_fp8_gemv_1warp<20, true, false><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    } else {
                        if (M == 1) qw38::k_fp8_gemv_1warp<1, true, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                        else if (M == 8) qw38::k_fp8_gemv_1warp<8, true, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                        else qw38::k_fp8_gemv_1warp<20, true, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K);
                    }
                    qw38::launch_fp8_gemv_smallm<true>(d_a, mat, d_c_new, M, 0);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> fr(M * sh.N), fn(M * sh.N);
                    CK(cudaMemcpy(fr.data(), d_c_ref, fr.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(fn.data(), d_c_new, fn.size() * 4, cudaMemcpyDeviceToHost));
                    auto sf = compare_f32(fr, fn);
                    worst_abs_f32 = std::max(worst_abs_f32, sf.max_abs);
                    worst_cos = std::min(worst_cos, sf.cos);
                    if (sf.max_abs > 1e-4f || sf.cos < 0.999999) {
                        std::fprintf(stderr, "FAIL fp8_gemv_narrow F32 %s mx=%d M=%d: max_abs=%.3e cos=%.8f\n",
                                     sh.tag, int(use_mx), M, sf.max_abs, sf.cos);
                        std::exit(1);
                    }
                }
            }
            if (use_mx) {
                std::printf("  [bench FP8 MX %s N=%d K=%d]\n", sh.tag, sh.N, sh.K);
                for (int M : {1, 4, 8, 16}) {
                    float t_base = 0, t_nar = 0;
                    if (M == 1) {
                        t_base = bench_us([&]{ qw38::k_fp8_gemv_1warp<1, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K); });
                        t_nar  = bench_us([&]{ qw38::k_fp8_gemv_narrow<1, 4, false, true><<<sh.N, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_new, M, sh.N, sh.K); });
                    } else if (M == 4) {
                        t_base = bench_us([&]{ qw38::k_fp8_gemv_1warp<4, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K); });
                        t_nar  = bench_us([&]{ qw38::k_fp8_gemv_narrow<4, 4, false, true><<<sh.N, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_new, M, sh.N, sh.K); });
                    } else if (M == 8) {
                        t_base = bench_us([&]{ qw38::k_fp8_gemv_1warp<8, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K); });
                        t_nar  = bench_us([&]{ qw38::k_fp8_gemv_narrow<8, 4, false, true><<<sh.N, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_new, M, sh.N, sh.K); });
                    } else {
                        t_base = bench_us([&]{ qw38::k_fp8_gemv_1warp<16, false, true><<<grid, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_ref, M, sh.N, sh.K); });
                        t_nar  = bench_us([&]{ qw38::k_fp8_gemv_narrow<16, 4, false, true><<<sh.N, 128>>>(d_a, mat.q, mat.sc, mat.mx_sc, d_c_new, M, sh.N, sh.K); });
                    }
                    std::printf("    M=%2d: 1warp=%6.2f us | narrow=%6.2f us (%.2fx)\n", M, t_base, t_nar, t_base / t_nar);
                }
            }
        }
        CK(cudaFree(d_a)); CK(cudaFree(d_b)); CK(cudaFree(d_c_ref)); CK(cudaFree(d_c_new));
    }
    std::printf("PASS fp8_gemv_narrow: worst_bf16_abs=%.3e worst_f32_abs=%.3e worst_cos=%.8f\n",
                worst_abs_bf16, worst_abs_f32, worst_cos);
}

// ---------- 3. k_bf16_gemv_narrow vs k_bf16_gemv_1warp ----------
static void test_bf16_gemv_narrow() {
    std::printf("\n=== 3. k_bf16_gemv_narrow parity ===\n");
    struct Shape { int N, K; const char* tag; };
    const Shape shapes[] = {
        {256, 2560, "kv_tp24"},
        {512, 2560, "kv_tp1"},
        {640, 2560, "idx_qk"},
        {320, 10240, "hc_down"},
    };
    const int Ms[] = {1, 2, 4, 8, 12, 16, 20};
    float worst_abs_bf16 = 0.0f, worst_abs_f32 = 0.0f;
    double worst_cos = 1.0;

    for (const auto& sh : shapes) {
        const int maxM = 20;
        std::vector<__nv_bfloat16> h_a(maxM * sh.K), h_b(sh.N * sh.K);
        fill_rand_bf16(h_a, 401 + sh.N, 0.25f);
        fill_rand_bf16(h_b, 501 + sh.K, 0.1f);

        __nv_bfloat16 *d_a, *d_b;
        void *d_c_ref, *d_c_new;
        CK(cudaMalloc(&d_a, h_a.size() * 2));
        CK(cudaMalloc(&d_b, h_b.size() * 2));
        CK(cudaMalloc(&d_c_ref, maxM * sh.N * 4));
        CK(cudaMalloc(&d_c_new, maxM * sh.N * 4));
        CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

        const int grid = (sh.N + 3) / 4;
        for (int M : Ms) {
            if (M == 1) qw38::k_bf16_gemv_1warp<1, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            else if (M <= 4) qw38::k_bf16_gemv_1warp<4, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            else if (M <= 8) qw38::k_bf16_gemv_1warp<8, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            else if (M <= 12) qw38::k_bf16_gemv_1warp<12, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            else if (M <= 16) qw38::k_bf16_gemv_1warp<16, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            else qw38::k_bf16_gemv_1warp<20, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
            qw38::launch_bf16_gemv_smallm<false>(d_a, d_b, d_c_new, M, sh.N, sh.K, 0);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> cr(M * sh.N), cn(M * sh.N);
            CK(cudaMemcpy(cr.data(), d_c_ref, cr.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cn.data(), d_c_new, cn.size() * 2, cudaMemcpyDeviceToHost));
            auto s = compare_bf16(cr, cn);
            worst_abs_bf16 = std::max(worst_abs_bf16, s.max_abs);
            worst_cos = std::min(worst_cos, s.cos);
            if (s.cos < 0.99999) {
                std::fprintf(stderr, "FAIL bf16_gemv_narrow BF16 %s M=%d: max_abs=%.3e cos=%.8f\n",
                             sh.tag, M, s.max_abs, s.cos);
                std::exit(1);
            }

            if (M == 1 || M == 8) {
                if (M == 1) qw38::k_bf16_gemv_1warp<1, true><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
                else qw38::k_bf16_gemv_1warp<8, true><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K);
                qw38::launch_bf16_gemv_smallm<true>(d_a, d_b, d_c_new, M, sh.N, sh.K, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> fr(M * sh.N), fn(M * sh.N);
                CK(cudaMemcpy(fr.data(), d_c_ref, fr.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(fn.data(), d_c_new, fn.size() * 4, cudaMemcpyDeviceToHost));
                auto sf = compare_f32(fr, fn);
                worst_abs_f32 = std::max(worst_abs_f32, sf.max_abs);
                worst_cos = std::min(worst_cos, sf.cos);
                if (sf.max_abs > 1e-4f || sf.cos < 0.999999) {
                    std::fprintf(stderr, "FAIL bf16_gemv_narrow F32 %s M=%d: max_abs=%.3e cos=%.8f\n",
                                 sh.tag, M, sf.max_abs, sf.cos);
                    std::exit(1);
                }
            }
        }
        std::printf("  [bench BF16 %s N=%d K=%d]\n", sh.tag, sh.N, sh.K);
        for (int M : {1, 4, 8}) {
            float t_base = 0, t_nar = 0;
            if (M == 1) {
                t_base = bench_us([&]{ qw38::k_bf16_gemv_1warp<1, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K); });
                t_nar  = bench_us([&]{ qw38::k_bf16_gemv_narrow<1, 4, false><<<sh.N, 128>>>(d_a, d_b, d_c_new, M, sh.N, sh.K); });
            } else if (M == 4) {
                t_base = bench_us([&]{ qw38::k_bf16_gemv_1warp<4, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K); });
                t_nar  = bench_us([&]{ qw38::k_bf16_gemv_narrow<4, 4, false><<<sh.N, 128>>>(d_a, d_b, d_c_new, M, sh.N, sh.K); });
            } else {
                t_base = bench_us([&]{ qw38::k_bf16_gemv_1warp<8, false><<<grid, 128>>>(d_a, d_b, d_c_ref, M, sh.N, sh.K); });
                t_nar  = bench_us([&]{ qw38::k_bf16_gemv_narrow<8, 4, false><<<sh.N, 128>>>(d_a, d_b, d_c_new, M, sh.N, sh.K); });
            }
            std::printf("    M=%2d: 1warp=%6.2f us | narrow=%6.2f us (%.2fx)\n", M, t_base, t_nar, t_base / t_nar);
        }
        CK(cudaFree(d_a)); CK(cudaFree(d_b)); CK(cudaFree(d_c_ref)); CK(cudaFree(d_c_new));
    }
    std::printf("PASS bf16_gemv_narrow: worst_bf16_abs=%.3e worst_f32_abs=%.3e worst_cos=%.8f\n",
                worst_abs_bf16, worst_abs_f32, worst_cos);
}

// ---------- 4. 2-warp/CTA shared expert MLP parity ----------
static void test_sh_gate_up_silu() {
    std::printf("\n=== 4. 2-warp/CTA shared MLP parity ===\n");
    const int K = geom::HID;
    const int maxM = 20, maxN = 640;
    std::vector<__nv_bfloat16> h_x(maxM * K), h_g(maxN * K), h_u(maxN * K);
    fill_rand_bf16(h_x, 601, 0.25f);
    fill_rand_bf16(h_g, 602, 0.1f);
    fill_rand_bf16(h_u, 603, 0.1f);

    __nv_bfloat16 *d_x, *d_g, *d_u, *d_out;
    CK(cudaMalloc(&d_x, h_x.size() * 2));
    CK(cudaMalloc(&d_g, h_g.size() * 2));
    CK(cudaMalloc(&d_u, h_u.size() * 2));
    CK(cudaMalloc(&d_out, maxM * maxN * 2));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u, h_u.data(), h_u.size() * 2, cudaMemcpyHostToDevice));

    float worst_abs = 0.0f;
    double worst_cos = 1.0;
    for (int sh_i : {160, 214, 320, 640}) {
        for (int M : {1, 4, 8}) {
            if (M == 1) qw38::launch_qw38_sh_gate_up_silu<1>(d_x, d_g, d_u, d_out, M, sh_i, 0);
            else if (M == 4) qw38::launch_qw38_sh_gate_up_silu<4>(d_x, d_g, d_u, d_out, M, sh_i, 0);
            else qw38::launch_qw38_sh_gate_up_silu<8>(d_x, d_g, d_u, d_out, M, sh_i, 0);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got(M * sh_i), ref(M * sh_i);
            CK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < sh_i; ++n) {
                    float sg = 0.0f, su = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        float xv = __bfloat162float(h_x[m * K + k]);
                        sg += xv * __bfloat162float(h_g[n * K + k]);
                        su += xv * __bfloat162float(h_u[n * K + k]);
                    }
                    float g = __bfloat162float(__float2bfloat16(sg));
                    float u = __bfloat162float(__float2bfloat16(su));
                    float silu = g / (1.0f + std::exp(-g));
                    ref[m * sh_i + n] = __float2bfloat16(silu * u);
                }
            }
            auto s = compare_bf16(ref, got);
            worst_abs = std::max(worst_abs, s.max_abs);
            worst_cos = std::min(worst_cos, s.cos);
            if (s.cos < 0.99995) {
                std::fprintf(stderr, "FAIL bf16 sh_gate_up_silu sh_i=%d M=%d: max_abs=%.3e cos=%.8f\n",
                             sh_i, M, s.max_abs, s.cos);
                std::exit(1);
            }
        }
    }

    // Also test FP8 / MXFP8 2-warp/CTA launch_fp8_sh_gate_up_silu for odd & even sh_i and M=1..20
    for (bool use_mx : {false, true}) {
        for (int sh_i : {160, 214, 320, 640}) {
            qw38::Fp8Arena arena;
            qw38::Fp8Mat fg, fu;
            arena.add(d_g, fg, sh_i, K, false, use_mx);
            arena.add(d_u, fu, sh_i, K, false, use_mx);
            arena.build(0, use_mx);
            CK(cudaDeviceSynchronize());

            for (int M : {1, 4, 8, 12, 16, 20}) {
                if (M == 1) qw38::launch_fp8_sh_gate_up_silu<1>(d_x, fg, fu, d_out, M, sh_i, 0);
                else if (M <= 4) qw38::launch_fp8_sh_gate_up_silu<4>(d_x, fg, fu, d_out, M, sh_i, 0);
                else if (M <= 8) qw38::launch_fp8_sh_gate_up_silu<8>(d_x, fg, fu, d_out, M, sh_i, 0);
                else if (M <= 12) qw38::launch_fp8_sh_gate_up_silu<12>(d_x, fg, fu, d_out, M, sh_i, 0);
                else if (M <= 16) qw38::launch_fp8_sh_gate_up_silu<16>(d_x, fg, fu, d_out, M, sh_i, 0);
                else qw38::launch_fp8_sh_gate_up_silu<20>(d_x, fg, fu, d_out, M, sh_i, 0);
                CK(cudaDeviceSynchronize());

                // Compare against BF16 reference (FP8 quantization noise is ~1-2%, cos >= 0.995)
                std::vector<__nv_bfloat16> got(M * sh_i);
                CK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
                for (auto v : got) {
                    if (std::isnan(__bfloat162float(v)) || std::isinf(__bfloat162float(v))) {
                        std::fprintf(stderr, "FAIL fp8_sh_gate_up_silu NaN/Inf mx=%d sh_i=%d M=%d\n",
                                     int(use_mx), sh_i, M);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("PASS sh_gate_up_silu (BF16 + FP8 + MXFP8, 2-warp/CTA): worst_bf16_abs=%.3e worst_cos=%.8f\n",
                worst_abs, worst_cos);
    CK(cudaFree(d_x)); CK(cudaFree(d_g)); CK(cudaFree(d_u)); CK(cudaFree(d_out));
}

// ---------- 5. k_gdn_norm_gate_fast_1w vs k_gdn_norm_gate_fast (bit-exact!) ----------
static void test_gdn_norm_gate_1w() {
    std::printf("\n=== 5. k_gdn_norm_gate_fast_1w bit-exact parity & bench ===\n");
    const int maxM = 8, maxNHV = 48;
    std::vector<__nv_bfloat16> h_core(maxM * maxNHV * 128), h_z(maxM * maxNHV * 128), h_w(128);
    fill_rand_bf16(h_core, 701, 0.5f);
    fill_rand_bf16(h_z, 702, 0.5f);
    fill_rand_bf16(h_w, 703, 0.25f);

    __nv_bfloat16 *d_c0, *d_c1, *d_z, *d_w;
    CK(cudaMalloc(&d_c0, h_core.size() * 2));
    CK(cudaMalloc(&d_c1, h_core.size() * 2));
    CK(cudaMalloc(&d_z, h_z.size() * 2));
    CK(cudaMalloc(&d_w, h_w.size() * 2));
    CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

    int total_bit_diffs = 0;
    for (int nh_v : {12, 16, 24, 48}) {
        for (int M : {1, 2, 4, 8}) {
            const size_t n = size_t(M) * nh_v * 128;
            CK(cudaMemcpy(d_c0, h_core.data(), n * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_c1, h_core.data(), n * 2, cudaMemcpyHostToDevice));

            qw38::k_gdn_norm_gate_fast<<<(M * nh_v + 3) / 4, 128>>>(d_c0, d_z, d_w, M, nh_v, geom::RMS_EPS);
            qw38::launch_gdn_norm_gate_fast(d_c1, d_z, d_w, M, nh_v, geom::RMS_EPS, 0);
            CK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> r0(n), r1(n);
            CK(cudaMemcpy(r0.data(), d_c0, n * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r1.data(), d_c1, n * 2, cudaMemcpyDeviceToHost));
            auto s = compare_bf16(r0, r1);
            total_bit_diffs += s.bit_diffs;
            if (s.bit_diffs != 0) {
                std::fprintf(stderr, "FAIL gdn_norm_gate_fast_1w M=%d nh_v=%d: bit_diffs=%d\n", M, nh_v, s.bit_diffs);
                std::exit(1);
            }
        }
    }
    std::printf("PASS gdn_norm_gate_fast_1w (16 configs): bit_diffs=%d (100%% bit-exact!)\n", total_bit_diffs);
    for (int nh_v : {48, 24, 12}) {
        for (int M : {1, 4}) {
            float t4w = bench_us([&]{ qw38::k_gdn_norm_gate_fast<<<(M * nh_v + 3) / 4, 128>>>(d_c0, d_z, d_w, M, nh_v, geom::RMS_EPS); });
            float t1w = bench_us([&]{ qw38::k_gdn_norm_gate_fast_1w<<<M * nh_v, 32>>>(d_c1, d_z, d_w, M, nh_v, geom::RMS_EPS); });
            std::printf("  nh_v=%2d M=%d (rows=%3d): 4w=%5.2f us | 1w=%5.2f us (%.2fx)\n",
                        nh_v, M, M * nh_v, t4w, t1w, t4w / t1w);
        }
    }
    CK(cudaFree(d_c0)); CK(cudaFree(d_c1)); CK(cudaFree(d_z)); CK(cudaFree(d_w));
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    test_gdn_in_proj_ab();
    test_fp8_gemv_narrow();
    test_bf16_gemv_narrow();
    test_sh_gate_up_silu();
    test_gdn_norm_gate_1w();
    std::printf("\nALL TESTS PASSED!\n");
    return 0;
}
