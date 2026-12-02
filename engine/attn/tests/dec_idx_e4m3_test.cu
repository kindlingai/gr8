// Unit parity, CP-masking, S2 multi-session, and NaN/Inf negative-control test for
// native E4M3 mma.m16n8k32 decode DSA indexer (GR8_DEC_IDX_E4M3).
#include "../attn.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(expr) do { \
    const auto _c = (expr); \
    if (int(_c) != 0) { \
        std::fprintf(stderr, "CUDA %s: %s at line %d\n", #expr, cudaGetErrorString(cudaError_t(_c)), __LINE__); \
        std::exit(2); \
    } \
} while (0)

static void require(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL (%d): %s\n", line, what);
        std::exit(1);
    }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

struct TestFixture {
    int context = 0, page_size = 64, num_pages = 0, n = 1, cp_nr = 0, cp_rank = 0;
    uint8_t* d_icache = nullptr;
    int *d_bt = nullptr, *d_pos = nullptr;
    unsigned* d_err = nullptr;
    void* d_work = nullptr;
    ga::Work w{};
    G6Attn a{};

    void init(int ctx, int ps, int rows, int cpnr, int cprank, uint32_t seed) {
        context = ctx; page_size = ps; n = rows; cp_nr = cpnr; cp_rank = cprank;
        num_pages = (ctx + ps - 1) / ps;
        const size_t page_bytes = (size_t)ps * 128 + (size_t)ps * 4;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 1.f);

        std::vector<uint8_t> h_pages((size_t)num_pages * page_bytes);
        for (int p = 0; p < num_pages; ++p) {
            uint8_t* ptr = h_pages.data() + (size_t)p * page_bytes;
            for (int i = 0; i < ps * 128; ++i) {
                __nv_fp8_e4m3 v(nd(rng));
                ptr[i] = v.__x;
            }
            float* sc = reinterpret_cast<float*>(ptr + (size_t)ps * 128);
            for (int i = 0; i < ps; ++i) sc[i] = 0.04f + 0.01f * (i % 7);
        }
        std::vector<int> h_bt(num_pages);
        for (int p = 0; p < num_pages; ++p) {
            if (cp_nr > 0 && (p % cp_nr) != cp_rank) h_bt[p] = G6_CP_REMOTE;
            else h_bt[p] = (p * 17 + 3) % num_pages;
        }
        std::vector<int> h_pos(rows);
        for (int r = 0; r < rows; ++r) h_pos[r] = std::max(0, ctx - 1 - (rows - 1 - r) * 3);

        CK(cudaMalloc(&d_icache, h_pages.size()));
        CK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int)));
        CK(cudaMalloc(&d_pos, (size_t)rows * sizeof(int)));
        CK(cudaMalloc(&d_err, sizeof(unsigned)));
        CK(cudaMemcpy(d_icache, h_pages.data(), h_pages.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pos, h_pos.data(), (size_t)rows * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_err, 0, sizeof(unsigned)));

        std::memset(&a, 0, sizeof(a));
        a.rows = rows;
        a.heads = g6nr::HMIN;
        a.context = ctx;
        a.page_size = ps;
        a.page_count = num_pages;
        a.table_size = num_pages;
        a.query_tile = rows;
        a.index_cache = d_icache;
        a.block_table = d_bt;
        a.positions = d_pos;
        a.error = d_err;
#if defined(G6_CP) && G6_CP
        a.cp_nr = cp_nr;
        a.cp_rank = cp_rank;
#endif
        ga::Work probe = ga::workspace(a, nullptr);
        REQ(probe.total > 0, "workspace size > 0");
        CK(cudaMalloc(&d_work, probe.total));
        CK(cudaMemset(d_work, 0, probe.total));
        w = ga::workspace(a, d_work);

        std::vector<half> h_iq((size_t)rows * 32 * 128);
        for (auto& x : h_iq) x = __float2half_rn(nd(rng));
        std::vector<float> h_wt((size_t)rows * 32);
        for (auto& x : h_wt) x = 0.4f + 0.15f * std::fabs(nd(rng));
        CK(cudaMemcpy(w.iq, h_iq.data(), h_iq.size() * sizeof(half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w.weights, h_wt.data(), h_wt.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    ~TestFixture() {
        cudaFree(d_icache); cudaFree(d_bt); cudaFree(d_pos); cudaFree(d_err); cudaFree(d_work);
    }
};

static void verify_scores(
    const char* tag, int ctx, int n, const std::vector<int>& h_pos, int cp_nr, int cp_rank, int ps,
    const std::vector<float>& ref, const std::vector<float>& got, bool expect_exact, bool write_tail)
{
    for (int r = 0; r < n; ++r) {
        float max_rel = 0.f;
        int valid_cnt = 0;
        for (int p = 0; p < ctx; ++p) {
            const bool mine = (cp_nr == 0) || ((p / ps) % cp_nr == cp_rank);
            const bool valid = (p <= h_pos[r]) && mine;
            const float rv = ref[(size_t)r * ctx + p];
            const float gv = got[(size_t)r * ctx + p];
            if (valid) {
                REQ(std::isfinite(rv), "ref score must be finite");
                REQ(std::isfinite(gv), "e4m3 score must be finite");
                if (expect_exact) {
                    REQ(rv == gv, "fallback must be bit-exact");
                } else {
                    const float rel = std::fabs(rv - gv) / std::fmax(std::fabs(rv), 1e-2f);
                    if (rel > max_rel) max_rel = rel;
                }
                ++valid_cnt;
            } else if (write_tail || (p / 64) * 64 <= h_pos[r]) {
                if (write_tail) REQ(gv == -INFINITY, "masked/tail score must be -INF");
            }
        }
        if (!expect_exact && valid_cnt >= 2048) {
            const int K = 2048;
            std::vector<int> ir(ctx), ig(ctx);
            for (int i = 0; i < ctx; ++i) ir[i] = ig[i] = i;
            std::nth_element(ir.begin(), ir.begin() + K, ir.end(),
                [&](int x, int y) { return ref[(size_t)r * ctx + x] > ref[(size_t)r * ctx + y]; });
            std::nth_element(ig.begin(), ig.begin() + K, ig.end(),
                [&](int x, int y) { return got[(size_t)r * ctx + x] > got[(size_t)r * ctx + y]; });
            std::vector<uint8_t> inr(ctx, 0);
            for (int i = 0; i < K; ++i) inr[ir[i]] = 1;
            int hit = 0;
            for (int i = 0; i < K; ++i) hit += inr[ig[i]];
            const float rec = hit / float(K);
            if (rec < 0.95f || max_rel > 0.12f) {
                std::fprintf(stderr, "FAIL %s row=%d max_rel=%.4f recall=%.4f\n", tag, r, max_rel, rec);
                std::exit(1);
            }
        } else if (!expect_exact) {
            if (max_rel > 0.12f) {
                std::fprintf(stderr, "FAIL %s row=%d max_rel=%.4f\n", tag, r, max_rel);
                std::exit(1);
            }
        }
    }
}

static void test_m(const char* tag, int ctx, int ps, int n, int cp_nr, int cp_rank, bool write_tail, uint32_t seed) {
    TestFixture fx;
    fx.init(ctx, ps, n, cp_nr, cp_rank, seed);
    std::vector<int> h_pos(n);
    CK(cudaMemcpy(h_pos.data(), fx.d_pos, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Reference FP16
    ga::dec_idx_e4m3() = 0;
    CK(cudaMemset(fx.d_err, 0, sizeof(unsigned)));
    CK(cudaMemset(fx.w.si, 0, (size_t)n * ctx * sizeof(float)));
    ga::launch_index_scores_m(fx.a, fx.a, fx.w, 0, n, 0, write_tail);
    CK(cudaDeviceSynchronize());
    unsigned err0 = 0;
    CK(cudaMemcpy(&err0, fx.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
    REQ(err0 == 0, "ref m error == 0");
    std::vector<float> ref((size_t)n * ctx);
    CK(cudaMemcpy(ref.data(), fx.w.si, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // E4M3 MMA (or fallback when ps < 64)
    ga::dec_idx_e4m3() = 1;
    CK(cudaMemset(fx.d_err, 0, sizeof(unsigned)));
    CK(cudaMemset(fx.w.si, 0, (size_t)n * ctx * sizeof(float)));
    ga::launch_index_scores_m(fx.a, fx.a, fx.w, 0, n, 0, write_tail);
    CK(cudaDeviceSynchronize());
    unsigned err1 = 0;
    CK(cudaMemcpy(&err1, fx.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
    REQ(err1 == 0, "e4m3 m error == 0");
    std::vector<float> got((size_t)n * ctx);
    CK(cudaMemcpy(got.data(), fx.w.si, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    verify_scores(tag, ctx, n, h_pos, cp_nr, cp_rank, ps, ref, got, ps < 64, write_tail);
    std::printf("PASS %s\n", tag);
}

static void test_g(const char* tag, int ctx, int ps, int n, int G, bool write_ids, bool write_tail, uint32_t seed) {
    TestFixture fx;
    fx.init(ctx, ps, n, 0, 0, seed);
    std::vector<int> h_pos(n);
    CK(cudaMemcpy(h_pos.data(), fx.d_pos, n * sizeof(int), cudaMemcpyDeviceToHost));

    ga::dec_idx_e4m3() = 0;
    CK(cudaMemset(fx.d_err, 0, sizeof(unsigned)));
    CK(cudaMemset(fx.w.si, 0, (size_t)n * ctx * sizeof(float)));
    ga::launch_index_scores_g(fx.a, fx.a, fx.w, 0, n, G, 0, write_ids, write_tail);
    CK(cudaDeviceSynchronize());
    unsigned err0 = 0;
    CK(cudaMemcpy(&err0, fx.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
    REQ(err0 == 0, "ref g error == 0");
    std::vector<float> ref((size_t)n * ctx);
    CK(cudaMemcpy(ref.data(), fx.w.si, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    ga::dec_idx_e4m3() = 1;
    CK(cudaMemset(fx.d_err, 0, sizeof(unsigned)));
    CK(cudaMemset(fx.w.si, 0, (size_t)n * ctx * sizeof(float)));
    CK(cudaMemset(fx.w.ii, 0xff, (size_t)n * ctx * sizeof(int)));
    ga::launch_index_scores_g(fx.a, fx.a, fx.w, 0, n, G, 0, write_ids, write_tail);
    CK(cudaDeviceSynchronize());
    unsigned err1 = 0;
    CK(cudaMemcpy(&err1, fx.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
    REQ(err1 == 0, "e4m3 g error == 0");
    std::vector<float> got((size_t)n * ctx);
    CK(cudaMemcpy(got.data(), fx.w.si, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    verify_scores(tag, ctx, n, h_pos, 0, 0, ps, ref, got, ps < 64, write_tail);
    if (write_ids) {
        std::vector<int> ids((size_t)n * ctx);
        CK(cudaMemcpy(ids.data(), fx.w.ii, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int r = 0; r < n; ++r) {
            const int lim = write_tail ? ctx : std::min(ctx, ((h_pos[r] / 64) + 1) * 64);
            for (int p = 0; p < lim; ++p) REQ(ids[(size_t)r * ctx + p] == p, "g write_ids mismatch");
        }
    }
    std::printf("PASS %s\n", tag);
}

static void test_nan_controls() {
    const int ctx = 256, ps = 64, n = 2;
    auto run_neg = [&](const char* name, int mode, bool use_g) {
        TestFixture fx;
        fx.init(ctx, ps, n, 0, 0, 777 + mode);
        if (mode == 0) {
            // NaN in Q
            uint16_t qnan = 0x7e00u;
            CK(cudaMemcpy(fx.w.iq + 5, &qnan, sizeof(qnan), cudaMemcpyHostToDevice));
        } else if (mode == 1) {
            // +Inf in Q
            uint16_t qinf = 0x7c00u;
            CK(cudaMemcpy(fx.w.iq + 13, &qinf, sizeof(qinf), cudaMemcpyHostToDevice));
        } else if (mode == 2) {
            // NaN in weight
            float wnan = NAN;
            CK(cudaMemcpy(fx.w.weights + 3, &wnan, sizeof(wnan), cudaMemcpyHostToDevice));
        } else {
            // NaN in key scale for key 0 (page = block_table[0])
            int pg0 = 0;
            CK(cudaMemcpy(&pg0, fx.d_bt, sizeof(int), cudaMemcpyDeviceToHost));
            const size_t page_bytes = (size_t)ps * 128 + (size_t)ps * 4;
            float snan = NAN;
            CK(cudaMemcpy(fx.d_icache + (size_t)pg0 * page_bytes + (size_t)ps * 128, &snan, sizeof(snan), cudaMemcpyHostToDevice));
        }
        ga::dec_idx_e4m3() = 1;
        CK(cudaMemset(fx.d_err, 0, sizeof(unsigned)));
        if (use_g) ga::launch_index_scores_g(fx.a, fx.a, fx.w, 0, n, 16, 0, false, true);
        else ga::launch_index_scores_m(fx.a, fx.a, fx.w, 0, n, 0, true);
        CK(cudaDeviceSynchronize());
        unsigned err = 0;
        CK(cudaMemcpy(&err, fx.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        REQ((err & 4u) != 0u, "NaN/Inf negative control must raise error bit 4");
        std::vector<float> out((size_t)n * ctx);
        CK(cudaMemcpy(out.data(), fx.w.si, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        REQ(out[0] == -INFINITY, "NaN/Inf negative control must clamp score to -INFINITY");
        std::printf("PASS neg_%s_%s\n", use_g ? "g" : "m", name);
    };
    for (int g = 0; g < 2; ++g) {
        run_neg("q_nan", 0, g != 0);
        run_neg("q_inf", 1, g != 0);
        run_neg("w_nan", 2, g != 0);
        run_neg("scale_nan", 3, g != 0);
    }
}

int main() {
    test_m("m_tail_100_n1", 100, 64, 1, 0, 0, true, 101);
    test_m("m_tail_100_n4", 100, 64, 4, 0, 0, true, 102);
    test_m("m_4096_ps64_n1", 4096, 64, 1, 0, 0, true, 103);
    test_m("m_4096_ps64_n4_notail", 4096, 64, 4, 0, 0, false, 104);
    test_m("m_4096_ps64_n8", 4096, 64, 8, 0, 0, true, 105);
    test_m("m_4096_ps128_n4", 4096, 128, 4, 0, 0, true, 106);
    test_m("m_4096_ps32_fallback", 4096, 32, 4, 0, 0, true, 107);
#if defined(G6_CP) && G6_CP
    test_m("m_4096_cp2_r0", 4096, 64, 4, 2, 0, true, 108);
    test_m("m_4096_cp2_r1", 4096, 64, 4, 2, 1, true, 109);
#endif
    test_g("g_4096_n1_ids", 4096, 64, 1, 16, true, true, 201);
    test_g("g_4096_n8_noids_notail", 4096, 64, 8, 16, false, false, 202);
    test_g("g_4096_n16_ids", 4096, 64, 16, 16, true, true, 203);
    test_g("g_4096_ps32_fallback", 4096, 32, 8, 16, true, true, 204);
    test_nan_controls();
    std::printf("ALL dec_idx_e4m3_test PASSED\n");
    return 0;
}
