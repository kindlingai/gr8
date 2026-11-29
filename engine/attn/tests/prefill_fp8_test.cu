// Focused accuracy, edge-case, and bit-4 diagnostic regression test for FP8 prefill attention (gqfp8::core_fp8).
// Tests both QO (HEAD_MAJOR=false) and non-QO sparse (HEAD_MAJOR=true) layouts against the stock FP16 paths,
// covering both FP8 KV (G6_KV4=0) and INT4 KV (G6_KV4=1) builds.
// Run via: TEST=prefill_fp8_test scripts/c1_tests.sh <bin_dir>
#include "../attn.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(expr) do { \
    const auto code = (expr); \
    if (int(code) != 0) { \
        std::fprintf(stderr, "CUDA %s: %s at line %d\n", #expr, cudaGetErrorString(cudaError_t(code)), __LINE__); \
        std::exit(2); \
    } \
} while (0)

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static uint32_t g_rng = 0x13572468u;
static float rand_sym() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return float(int((g_rng >> 8) & 0xff) - 128) / 128.f;
}

static uint8_t host_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

#if G6_KV4
static void fill_kv_record(uint8_t* row, float latent_val, float rope0, float rope_other, bool random_fill) {
    // Store uniform values or random nibbles in INT4 record; with FOLD=1, decoded value = (nib - 8) * scale.
    std::memset(row, 0, g6kv::ROW);
    if (random_fill) {
        for (int b = 0; b < 256; ++b) {
            g_rng = g_rng * 1664525u + 1013904223u;
            uint8_t lo = uint8_t(1 + (g_rng & 13));
            uint8_t hi = uint8_t(1 + ((g_rng >> 8) & 13));
            row[b] = lo | (hi << 4);
        }
        for (int g = 0; g < 16; ++g) {
            __half sc = __float2half(0.0625f + float(g % 4) * 0.03125f);
            std::memcpy(row + g6kv::SCALE_OFF + g * 2, &sc, 2);
        }
        for (int d = 0; d < 64; ++d) {
            __nv_bfloat16 b = __float2bfloat16(rand_sym() * 0.5f);
            std::memcpy(row + g6kv::ROPE_OFF + d * 2, &b, 2);
        }
    } else {
        // Set every nibble = 9 => (9 - 8) = +1, scale = latent_val (exact under FOLD=1).
        std::memset(row, 0x99, 256);
        __half sc = __float2half(latent_val);
        for (int g = 0; g < 16; ++g) std::memcpy(row + g6kv::SCALE_OFF + g * 2, &sc, 2);
        for (int d = 0; d < 64; ++d) {
            __nv_bfloat16 b = __float2bfloat16(d == 0 ? rope0 : rope_other);
            std::memcpy(row + g6kv::ROPE_OFF + d * 2, &b, 2);
        }
    }
}
static constexpr size_t KV_ROW_BYTES = g6kv::ROW;
#else
static void fill_kv_record(uint8_t* row, float latent_val, float rope0, float rope_other, bool random_fill, float explicit_scale = -1.f, float explicit_code = 1.f) {
    std::memset(row, 0, 656);
    float sc4[4];
    if (random_fill) {
        for (int b = 0; b < 4; ++b) sc4[b] = 0.05f + 0.02f * b;
        for (int d = 0; d < 512; ++d) row[d] = host_e4m3(rand_sym() * 6.f);
        std::memcpy(row + 512, sc4, 16);
        for (int d = 0; d < 64; ++d) {
            __nv_bfloat16 b = __float2bfloat16(rand_sym() * 0.5f);
            std::memcpy(row + 528 + d * 2, &b, 2);
        }
    } else {
        const float sc = explicit_scale >= 0.f ? explicit_scale : fabsf(latent_val);
        const uint8_t code = explicit_scale >= 0.f ? host_e4m3(explicit_code) : host_e4m3(latent_val >= 0.f ? 1.f : -1.f);
        std::memset(row, code, 512);
        for (int b = 0; b < 4; ++b) sc4[b] = sc;
        std::memcpy(row + 512, sc4, 16);
        for (int d = 0; d < 64; ++d) {
            __nv_bfloat16 b = __float2bfloat16(d == 0 ? rope0 : rope_other);
            std::memcpy(row + 528 + d * 2, &b, 2);
        }
    }
}
static constexpr size_t KV_ROW_BYTES = 656;
#endif

// Transpose row-major [R, H, D] -> head-major [H, stride_r, D]
static std::vector<__half> to_head_major(const std::vector<__half>& rm, int R, int H, int stride_r, int D) {
    std::vector<__half> hm((size_t)H * stride_r * D, __float2half(0.f));
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h)
            std::memcpy(hm.data() + ((size_t)h * stride_r + r) * D,
                        rm.data() + ((size_t)r * H + h) * D, D * sizeof(__half));
    return hm;
}

static std::vector<__half> from_head_major(const std::vector<__half>& hm, int R, int H, int stride_r, int D) {
    std::vector<__half> rm((size_t)R * H * D);
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h)
            std::memcpy(rm.data() + ((size_t)r * H + h) * D,
                        hm.data() + ((size_t)h * stride_r + r) * D, D * sizeof(__half));
    return rm;
}

struct CaseResult {
    std::vector<__half> qo_ref, qo_fp8, hm_fp8;
    unsigned err_ref = 0, err_qo = 0, err_hm = 0;
};

static CaseResult run_both_layouts(
    int R, int H, int T,
    const std::vector<uint8_t>& kv_host,
    const std::vector<__half>& q_rm,
    const std::vector<int>& ids_host,
    const std::vector<int>& pos_host)
{
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    const int cap = (T + 31) & ~31;
    const int stride_r = (R + 31) & ~31;

    uint8_t* d_kv = nullptr; CK(cudaMalloc(&d_kv, kv_host.size()));
    CK(cudaMemcpy(d_kv, kv_host.data(), kv_host.size(), cudaMemcpyHostToDevice));
    __half *d_q_rm = nullptr, *d_q_hm = nullptr;
    auto q_hm = to_head_major(q_rm, R, H, stride_r, 576);
    CK(cudaMalloc(&d_q_rm, q_rm.size() * 2)); CK(cudaMemcpy(d_q_rm, q_rm.data(), q_rm.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_q_hm, q_hm.size() * 2)); CK(cudaMemcpy(d_q_hm, q_hm.data(), q_hm.size() * 2, cudaMemcpyHostToDevice));

    int *d_ids = nullptr, *d_pos = nullptr;
    CK(cudaMalloc(&d_ids, ids_host.size() * 4)); CK(cudaMemcpy(d_ids, ids_host.data(), ids_host.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_pos, pos_host.size() * 4)); CK(cudaMemcpy(d_pos, pos_host.data(), pos_host.size() * 4, cudaMemcpyHostToDevice));

    void* d_table = nullptr; CK(cudaMalloc(&d_table, (size_t)cap * 576 * 2));
    uint8_t* d_bad = nullptr; CK(cudaMalloc(&d_bad, cap));
    __half *d_out_ref = nullptr, *d_out_qo = nullptr, *d_out_hm = nullptr;
    float* d_ctx_ref = nullptr;
    CK(cudaMalloc(&d_out_ref, (size_t)R * H * 512 * 2));
    CK(cudaMalloc(&d_ctx_ref, (size_t)R * H * 512 * 4));
    CK(cudaMalloc(&d_out_qo,  (size_t)R * H * 512 * 2));
    CK(cudaMalloc(&d_out_hm,  (size_t)H * stride_r * 512 * 2));
    unsigned *d_err_ref = nullptr, *d_err_qo = nullptr, *d_err_hm = nullptr;
    CK(cudaMalloc(&d_err_ref, 4)); CK(cudaMemset(d_err_ref, 0, 4));
    CK(cudaMalloc(&d_err_qo,  4)); CK(cudaMemset(d_err_qo,  0, 4));
    CK(cudaMalloc(&d_err_hm,  4)); CK(cudaMemset(d_err_hm,  0, 4));

    // 1. Stock QO reference
    gqob::configure<true>();
#if G6_KV4
    gqkv4::prepass<true><<<(T + 7) / 8, 256, 0, st>>>(d_kv, (__half*)d_table, d_bad, T);
#else
    CK(gqob::prepass(d_kv, (__half*)d_table, d_bad, T, st));
#endif
    CK(cudaGetLastError());
    gqob::Args ra{d_q_rm, (__half*)d_table, d_bad, d_ids, d_pos, d_ctx_ref, d_err_ref, R, H, T};
    CK(gqob::run<true>(ra, st));
    gp::cast_half<<<(R * H * 512 + 255) / 256, 256, 0, st>>>(d_ctx_ref, d_out_ref, R * H * 512);
    CK(cudaGetLastError());

    // 2. FP8 QO (HEAD_MAJOR=false)
    const gqfp8::TableView tv = gqfp8::table_view(d_table, cap);
#if G6_KV4
    gqfp8::prepass_kv4<true><<<(T + 7) / 8, 256, 0, st>>>(d_kv, tv.table8, tv.kscale, d_bad, T);
#else
    gqfp8::prepass_fp8<<<(T + 7) / 8, 256, 0, st>>>(d_kv, tv.table8, tv.kscale, d_bad, T);
#endif
    CK(cudaGetLastError());
    gqfp8::Args fa_qo{d_q_rm, tv.table8, tv.kscale, d_bad, d_ids, d_pos, d_out_qo, d_err_qo, R, H, T, 0};
    CK(gqfp8::run<false>(fa_qo, st));

    // 3. FP8 Head-Major (HEAD_MAJOR=true, non-QO sparse layout)
    gqfp8::Args fa_hm{d_q_hm, tv.table8, tv.kscale, d_bad, d_ids, d_pos, d_out_hm, d_err_hm, R, H, T, stride_r};
    CK(gqfp8::run<true>(fa_hm, st));

    CK(cudaStreamSynchronize(st));
    CaseResult res;
    res.qo_ref.resize((size_t)R * H * 512);
    res.qo_fp8.resize((size_t)R * H * 512);
    std::vector<__half> hm_raw((size_t)H * stride_r * 512);
    CK(cudaMemcpy(res.qo_ref.data(), d_out_ref, res.qo_ref.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(res.qo_fp8.data(), d_out_qo,  res.qo_fp8.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hm_raw.data(),     d_out_hm,  hm_raw.size() * 2,     cudaMemcpyDeviceToHost));
    res.hm_fp8 = from_head_major(hm_raw, R, H, stride_r, 512);
    CK(cudaMemcpy(&res.err_ref, d_err_ref, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&res.err_qo,  d_err_qo,  4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&res.err_hm,  d_err_hm,  4, cudaMemcpyDeviceToHost));

    cudaFree(d_kv); cudaFree(d_q_rm); cudaFree(d_q_hm); cudaFree(d_ids); cudaFree(d_pos);
    cudaFree(d_table); cudaFree(d_bad); cudaFree(d_out_ref); cudaFree(d_ctx_ref);
    cudaFree(d_out_qo); cudaFree(d_out_hm); cudaFree(d_err_ref); cudaFree(d_err_qo); cudaFree(d_err_hm);
    cudaStreamDestroy(st);
    return res;
}

static void test_random_parity() {
    const int R = 4, H = 32, T = 96;
    std::vector<uint8_t> kv((size_t)T * KV_ROW_BYTES);
    for (int t = 0; t < T; ++t) fill_kv_record(kv.data() + (size_t)t * KV_ROW_BYTES, 0.f, 0.f, 0.f, true);
    std::vector<__half> q((size_t)R * H * 576);
    for (auto& v : q) v = __float2half(rand_sym() * 0.5f);
    std::vector<int> ids((size_t)R * ga::TOP, -1), pos(R);
    for (int r = 0; r < R; ++r) {
        pos[r] = T - 1 - r;
        for (int j = 0; j < pos[r] + 1; ++j) ids[(size_t)r * ga::TOP + j] = j;
    }
    auto res = run_both_layouts(R, H, T, kv, q, ids, pos);
    require(res.err_ref == 0 && res.err_qo == 0 && res.err_hm == 0, "random parity: zero error word");
    double num_qo = 0, num_hm = 0, den = 0;
    for (size_t i = 0; i < res.qo_ref.size(); ++i) {
        float rf = __half2float(res.qo_ref[i]);
        float qo = __half2float(res.qo_fp8[i]);
        float hm = __half2float(res.hm_fp8[i]);
        require(std::isfinite(qo) && std::isfinite(hm), "random parity: finite output");
        require(qo == hm, "random parity: QO and head-major bit-identical");
        num_qo += double(qo - rf) * (qo - rf);
        num_hm += double(hm - rf) * (hm - rf);
        den += double(rf) * rf;
    }
    const double rel = std::sqrt(num_qo / (den + 1e-12));
    std::printf("random_parity: rel_l2=%.5f (QO==HM exact)\n", rel);
    std::fflush(stdout);
    // Uniform zero-mean 4-block FP8 KV requantized to 1-scale E4M3 + E4M3 Q/P gives ~0.042 rel_l2;
    // INT4 KV gives ~0.024. Bound tightly around the expected E4M3 quantization floor.
    require(rel < 0.055, "random parity: rel_l2 within E4M3 tolerance");
    std::printf("PASS random_parity\n");
}

// Multi-group coverage: H = 64 (TP=6 QO / full 64-head path -> groups = 2) on both QO and head-major layouts.
static void test_64_heads_two_groups() {
    const int R = 2, H = 64, T = 64;
    std::vector<uint8_t> kv((size_t)T * KV_ROW_BYTES);
    for (int t = 0; t < T; ++t) fill_kv_record(kv.data() + (size_t)t * KV_ROW_BYTES, 0.f, 0.f, 0.f, true);
    std::vector<__half> q((size_t)R * H * 576);
    for (auto& v : q) v = __float2half(rand_sym() * 0.5f);
    std::vector<int> ids((size_t)R * ga::TOP, -1), pos(R);
    for (int r = 0; r < R; ++r) {
        pos[r] = T - 1 - r;
        for (int j = 0; j < pos[r] + 1; ++j) ids[(size_t)r * ga::TOP + j] = j;
    }
    auto res = run_both_layouts(R, H, T, kv, q, ids, pos);
    require(res.err_ref == 0 && res.err_qo == 0 && res.err_hm == 0, "64_heads: zero error word");
    double num_g0 = 0, den_g0 = 0, num_g1 = 0, den_g1 = 0;
    for (int r = 0; r < R; ++r) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < 512; ++d) {
                const size_t i = ((size_t)r * H + h) * 512 + d;
                float rf = __half2float(res.qo_ref[i]);
                float qo = __half2float(res.qo_fp8[i]);
                float hm = __half2float(res.hm_fp8[i]);
                require(std::isfinite(qo) && std::isfinite(hm), "64_heads: finite output");
                require(qo == hm, "64_heads: QO and head-major bit-identical");
                if (h < 32) { num_g0 += double(qo - rf) * (qo - rf); den_g0 += double(rf) * rf; }
                else        { num_g1 += double(qo - rf) * (qo - rf); den_g1 += double(rf) * rf; }
            }
        }
    }
    const double rel0 = std::sqrt(num_g0 / (den_g0 + 1e-12));
    const double rel1 = std::sqrt(num_g1 / (den_g1 + 1e-12));
    std::printf("64_heads_two_groups: g0_rel_l2=%.5f g1_rel_l2=%.5f (QO==HM exact)\n", rel0, rel1);
    std::fflush(stdout);
    require(rel0 < 0.055 && rel1 < 0.055, "64_heads: both 32-head groups within E4M3 tolerance");
    std::printf("PASS 64_heads_two_groups\n");
}

// Regression 1: partial second tile with pmax = exp(-80)/448 (normal float, 448/pmax = +Inf) + masked -1 IDs.
static void test_tiny_pmax_partial_tile() {
    const int R = 1, H = 32, T = 33;
    std::vector<uint8_t> kv((size_t)T * KV_ROW_BYTES);
    for (int t = 0; t < 32; ++t) fill_kv_record(kv.data() + (size_t)t * KV_ROW_BYTES, 1.f, 0.f, 0.f, false);
    // Key 32: RoPE[0] = -1280 with Q_rope[0] = 1 -> dot = -1280, score = -1280 / 16 = -80 -> exp(-80)/448 = 4.03e-38.
    fill_kv_record(kv.data() + 32 * KV_ROW_BYTES, 1.f, -1280.f, 0.f, false);

    std::vector<__half> q((size_t)R * H * 576, __float2half(0.f));
    for (int h = 0; h < H; ++h) q[(size_t)h * 576 + 512] = __float2half(1.f);

    std::vector<int> ids((size_t)R * ga::TOP, -1), pos{32};
    for (int j = 0; j < 33; ++j) ids[j] = j;

    auto res = run_both_layouts(R, H, T, kv, q, ids, pos);
    require(res.err_ref == 0 && res.err_qo == 0 && res.err_hm == 0, "tiny_pmax: zero error word");
    float max_diff = 0.f;
    for (size_t i = 0; i < res.qo_ref.size(); ++i) {
        float rf = __half2float(res.qo_ref[i]);
        float qo = __half2float(res.qo_fp8[i]);
        float hm = __half2float(res.hm_fp8[i]);
        require(std::isfinite(qo) && std::isfinite(hm), "tiny_pmax: no NaN/Inf on partial second tile");
        require(qo == hm, "tiny_pmax: QO == HM exact");
        max_diff = std::fmax(max_diff, std::fabs(qo - rf));
        require(std::fabs(qo - 1.f) < 0.02f, "tiny_pmax: context near 1.0");
    }
    std::printf("PASS tiny_pmax_partial_tile: max_diff=%.6f (no NaN, both layouts)\n", max_diff);
}

#if !G6_KV4
// Regression 1b + 2: tiny-scale / zero-scale FP8 cache rows, FP16-overflowing key (256*256=65536), and expand_paged_fp8 bit-4 error.
static void test_fp8_scales_and_errors() {
    // 1b: tiny scale (4e-38) and zero scale
    {
        const int R = 1, H = 16, T = 2;
        std::vector<uint8_t> kv((size_t)T * KV_ROW_BYTES);
        fill_kv_record(kv.data() + 0 * KV_ROW_BYTES, 0.f, 0.f, 0.f, false, 4e-38f, 1.f);
        fill_kv_record(kv.data() + 1 * KV_ROW_BYTES, 0.f, 0.f, 0.f, false, 0.f, 1.f);
        std::vector<__half> q((size_t)R * H * 576, __float2half(0.f));
        std::vector<int> ids((size_t)R * ga::TOP, -1), pos{1};
        ids[0] = 0; ids[1] = 1;
        auto res = run_both_layouts(R, H, T, kv, q, ids, pos);
        require(res.err_qo == 0 && res.err_hm == 0, "tiny_scale_fp8: zero error word");
        for (size_t i = 0; i < res.qo_fp8.size(); ++i) {
            require(std::isfinite(__half2float(res.qo_fp8[i])), "tiny_scale_fp8: finite QO output");
            require(std::isfinite(__half2float(res.hm_fp8[i])), "tiny_scale_fp8: finite HM output");
        }
        std::printf("PASS tiny_and_zero_scale_fp8\n");
    }

    // 2a: FP8 cache row 256 * 256 = 65536 (finite FP32, overflows FP16 -> must set bit 4 like stock!)
    {
        const int R = 1, H = 16, T = 1;
        std::vector<uint8_t> kv((size_t)T * KV_ROW_BYTES);
        fill_kv_record(kv.data(), 0.f, 0.f, 0.f, false, 256.f, 256.f);
        std::vector<__half> q((size_t)R * H * 576, __float2half(0.f));
        std::vector<int> ids((size_t)R * ga::TOP, -1), pos{0};
        ids[0] = 0;
        auto res = run_both_layouts(R, H, T, kv, q, ids, pos);
        require((res.err_ref & 4u) != 0, "fp16_overflow_key: stock sets bit 4");
        require((res.err_qo  & 4u) != 0, "fp16_overflow_key: QO FP8 sets bit 4");
        require((res.err_hm  & 4u) != 0, "fp16_overflow_key: HM FP8 sets bit 4");
        std::printf("PASS fp16_overflow_key_error: ref=0x%x qo=0x%x hm=0x%x\n", res.err_ref, res.err_qo, res.err_hm);
    }

    // 2b: expand_paged_fp8 must set bit 4 on an unselected bad cache row (matches gp::expand)
    {
        cudaStream_t st = nullptr; CK(cudaStreamCreate(&st));
        G6Attn a{};
        a.context = 2; a.page_size = 64; a.page_count = 1; a.table_size = 1; a.reuse_indices = (const int*)1;
        std::vector<uint8_t> page(64 * 656, 0);
        fill_kv_record(page.data() + 0 * 656, 1.f, 0.f, 0.f, false);
        fill_kv_record(page.data() + 1 * 656, 0.f, 0.f, 0.f, false, 256.f, 256.f); // row 1 overflows FP16
        void *d_page = nullptr, *d_table = nullptr; int* d_bt = nullptr; unsigned* d_err = nullptr;
        CK(cudaMalloc(&d_page, page.size())); CK(cudaMemcpy(d_page, page.data(), page.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_table, 32 * 576 * 2));
        CK(cudaMalloc(&d_bt, 4)); int z = 0; CK(cudaMemcpy(d_bt, &z, 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_err, 4)); CK(cudaMemset(d_err, 0, 4));
        a.mla_cache = d_page; a.block_table = d_bt; a.error = d_err;
        auto tv = gqfp8::table_view(d_table, 32);
        gqfp8::expand_paged_fp8<false><<<4, 256, 0, st>>>(a, tv.table8, tv.kscale, tv.bad, nullptr, nullptr, 0, 32);
        CK(cudaStreamSynchronize(st));
        unsigned err = 0; CK(cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost));
        require((err & 4u) != 0, "expand_paged_fp8: sets bit 4 on bad row during expand");
        cudaFree(d_page); cudaFree(d_table); cudaFree(d_bt); cudaFree(d_err); cudaStreamDestroy(st);
        std::printf("PASS expand_paged_fp8_error: err=0x%x\n", err);
    }
}
#endif

// Regression 2c: direct non-finite output overflow in core_fp8 (bad=0, kscale=400, e4m3=448 -> 179200 > 65504) sets bit 4.
static void test_nonfinite_output_error() {
    cudaStream_t st = nullptr; CK(cudaStreamCreate(&st));
    const int R = 1, H = 16, T = 1, cap = 32;
    void* d_table = nullptr; CK(cudaMalloc(&d_table, (size_t)cap * 576 * 2));
    CK(cudaMemset(d_table, 0, (size_t)cap * 576 * 2));
    auto tv = gqfp8::table_view(d_table, cap);
    std::vector<uint8_t> row(gqfp8::KROW_BYTES, 0);
    std::memset(row.data(), host_e4m3(448.f), 512);
    float ksc = 400.f; // 448 * 400 = 179200 -> FP16 +Inf!
    uint8_t bad0 = 0;
    CK(cudaMemcpy(tv.table8, row.data(), row.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tv.kscale, &ksc, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tv.bad, &bad0, 1, cudaMemcpyHostToDevice));

    __half *d_q = nullptr, *d_out = nullptr; int *d_ids = nullptr, *d_pos = nullptr; unsigned* d_err = nullptr;
    CK(cudaMalloc(&d_q, (size_t)H * 576 * 2)); CK(cudaMemset(d_q, 0, (size_t)H * 576 * 2));
    CK(cudaMalloc(&d_out, (size_t)H * 512 * 2));
    std::vector<int> ids(ga::TOP, -1); ids[0] = 0; int pos = 0;
    CK(cudaMalloc(&d_ids, ids.size() * 4)); CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_pos, 4)); CK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_err, 4)); CK(cudaMemset(d_err, 0, 4));

    gqfp8::Args fa{d_q, tv.table8, tv.kscale, tv.bad, d_ids, d_pos, d_out, d_err, R, H, T, 0};
    CK(gqfp8::run<false>(fa, st));
    CK(cudaStreamSynchronize(st));
    unsigned err = 0; CK(cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost));
    require((err & 4u) != 0, "nonfinite_output: core_fp8 sets bit 4 on FP16 output overflow");
    cudaFree(d_table); cudaFree(d_q); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_err);
    cudaStreamDestroy(st);
    std::printf("PASS nonfinite_output_error: err=0x%x\n", err);
}

// Regression 2d: valid finite Q and finite bad=0 key whose QK score overflows FP32 to +Inf sets bit 4.
static void test_nonfinite_score_error() {
    cudaStream_t st = nullptr; CK(cudaStreamCreate(&st));
    const int R = 1, H = 16, T = 1, cap = 32;
    void* d_table = nullptr; CK(cudaMalloc(&d_table, (size_t)cap * 576 * 2));
    CK(cudaMemset(d_table, 0, (size_t)cap * 576 * 2));
    auto tv = gqfp8::table_view(d_table, cap);
    std::vector<uint8_t> row(gqfp8::KROW_BYTES, 0);
    std::memset(row.data(), host_e4m3(448.f), 512);
    float ksc = 1e36f; // finite kscale, but QK dot * q_scale * k_scale overflows FP32 to +Inf
    uint8_t bad0 = 0;
    CK(cudaMemcpy(tv.table8, row.data(), row.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tv.kscale, &ksc, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tv.bad, &bad0, 1, cudaMemcpyHostToDevice));

    std::vector<__half> q_host((size_t)H * 576, __float2half(0.f));
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < 512; ++d) q_host[(size_t)h * 576 + d] = __float2half(1.f);
    __half *d_q = nullptr, *d_out = nullptr; int *d_ids = nullptr, *d_pos = nullptr; unsigned* d_err = nullptr;
    CK(cudaMalloc(&d_q, q_host.size() * 2)); CK(cudaMemcpy(d_q, q_host.data(), q_host.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, (size_t)H * 512 * 2));
    std::vector<int> ids(ga::TOP, -1); ids[0] = 0; int pos = 0;
    CK(cudaMalloc(&d_ids, ids.size() * 4)); CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_pos, 4)); CK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_err, 4)); CK(cudaMemset(d_err, 0, 4));

    gqfp8::Args fa{d_q, tv.table8, tv.kscale, tv.bad, d_ids, d_pos, d_out, d_err, R, H, T, 0};
    CK(gqfp8::run<false>(fa, st));
    CK(cudaStreamSynchronize(st));
    unsigned err = 0; CK(cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost));
    require((err & 4u) != 0, "nonfinite_score: core_fp8 sets bit 4 on non-finite score");
    cudaFree(d_table); cudaFree(d_q); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_err);
    cudaStreamDestroy(st);
    std::printf("PASS nonfinite_score_error: err=0x%x\n", err);
}

int main() {
    test_random_parity();
    test_64_heads_two_groups();
    test_tiny_pmax_partial_tile();
#if !G6_KV4
    test_fp8_scales_and_errors();
#endif
    test_nonfinite_output_error();
    test_nonfinite_score_error();
    std::printf("prefill_fp8_test: ALL PASS (G6_KV4=%d)\n",
#if G6_KV4
        1
#else
        0
#endif
    );
    return 0;
}
