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

#if defined(G6_CP) && G6_CP
static void test_cp_front_index_group_order(const char* tag, int ctx, int n, uint32_t seed) {
    const int ps = 64, cp_nr = 2, cp_rank = 0, H = g6nr::HMIN;
    const int num_pages = (ctx + ps - 1) / ps;
    const size_t idx_page_bytes = (size_t)ps * 128 + (size_t)ps * 4;
    const size_t kv_page_bytes = (size_t)ps * ga::KV_BYTES;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.5f);

    std::vector<uint8_t> h_icache((size_t)num_pages * idx_page_bytes, 0);
    for (int p = 0; p < num_pages; ++p) {
        uint8_t* ptr = h_icache.data() + (size_t)p * idx_page_bytes;
        for (int i = 0; i < ps * 128; ++i) ptr[i] = __nv_fp8_e4m3(nd(rng)).__x;
        float* sc = reinterpret_cast<float*>(ptr + (size_t)ps * 128);
        for (int i = 0; i < ps; ++i) sc[i] = 0.05f + 0.01f * (i % 5);
    }
    std::vector<uint8_t> h_kvcache((size_t)num_pages * kv_page_bytes, 0);
    std::vector<int> h_bt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = ((p % cp_nr) == cp_rank) ? p : G6_CP_REMOTE;
    // Place row positions on the last local page (even page index)
    int last_local_pg = num_pages - 1;
    if ((last_local_pg % cp_nr) != cp_rank) --last_local_pg;
    std::vector<int> h_pos(n);
    for (int r = 0; r < n; ++r) h_pos[r] = last_local_pg * ps + r;

    auto mk_bf16 = [&](size_t cnt, float base) {
        std::vector<ga::bf16> v(cnt);
        for (auto& x : v) x = __float2bfloat16_rn(base + 0.1f * nd(rng));
        return v;
    };
    auto mk_f16 = [&](size_t cnt, float base) {
        std::vector<half> v(cnt);
        for (auto& x : v) x = __float2half_rn(base + 0.5f * nd(rng));
        return v;
    };

    auto h_qb = mk_f16((size_t)n * H * 256, 0.0f);
    auto h_uk = mk_bf16((size_t)H * 512 * 192, 0.0f);
    auto h_kva = mk_f16((size_t)n * 576, 0.0f);
    auto h_kvnorm = mk_bf16(512, 1.0f);
    auto h_idxq = mk_f16((size_t)n * 32 * 128, 0.0f);
    auto h_idxw = mk_f16((size_t)n * 32, 0.5f);
    auto h_idxk = mk_f16((size_t)n * 128, 0.0f);
    auto h_idxnorm = mk_bf16(128, 1.0f);
    auto h_idxbias = mk_bf16(128, 0.0f);

    uint8_t *d_icache = nullptr, *d_kvcache = nullptr;
    int *d_bt = nullptr, *d_pos = nullptr, *d_indices = nullptr;
    unsigned* d_err = nullptr;
    half *d_qb = nullptr, *d_kva = nullptr, *d_idxq = nullptr, *d_idxw = nullptr, *d_idxk = nullptr;
    ga::bf16 *d_uk = nullptr, *d_kvnorm = nullptr, *d_idxnorm = nullptr, *d_idxbias = nullptr;
    float* d_part = nullptr;
    uint64_t* d_cand = nullptr;
    void* d_scratch = nullptr;

    CK(cudaMalloc(&d_icache, h_icache.size()));
    CK(cudaMalloc(&d_kvcache, h_kvcache.size()));
    CK(cudaMalloc(&d_bt, (size_t)num_pages * sizeof(int)));
    CK(cudaMalloc(&d_pos, (size_t)n * sizeof(int)));
    CK(cudaMalloc(&d_indices, (size_t)n * ga::TOP * sizeof(int)));
    CK(cudaMalloc(&d_err, sizeof(unsigned)));
    CK(cudaMalloc(&d_qb, h_qb.size() * sizeof(half)));
    CK(cudaMalloc(&d_uk, h_uk.size() * sizeof(ga::bf16)));
    CK(cudaMalloc(&d_kva, h_kva.size() * sizeof(half)));
    CK(cudaMalloc(&d_kvnorm, h_kvnorm.size() * sizeof(ga::bf16)));
    CK(cudaMalloc(&d_idxq, h_idxq.size() * sizeof(half)));
    CK(cudaMalloc(&d_idxw, h_idxw.size() * sizeof(half)));
    CK(cudaMalloc(&d_idxk, h_idxk.size() * sizeof(half)));
    CK(cudaMalloc(&d_idxnorm, h_idxnorm.size() * sizeof(ga::bf16)));
    CK(cudaMalloc(&d_idxbias, h_idxbias.size() * sizeof(ga::bf16)));
    CK(cudaMalloc(&d_cand, (size_t)cp_nr * n * ga::TOP * sizeof(uint64_t)));
    const size_t part_elems = (size_t)n * H * 514;
    CK(cudaMalloc(&d_part, part_elems * sizeof(float)));

    CK(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uk, h_uk.data(), h_uk.size() * sizeof(ga::bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kva, h_kva.data(), h_kva.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kvnorm, h_kvnorm.data(), h_kvnorm.size() * sizeof(ga::bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idxq, h_idxq.data(), h_idxq.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idxw, h_idxw.data(), h_idxw.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idxk, h_idxk.data(), h_idxk.size() * sizeof(half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idxnorm, h_idxnorm.data(), h_idxnorm.size() * sizeof(ga::bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idxbias, h_idxbias.data(), h_idxbias.size() * sizeof(ga::bf16), cudaMemcpyHostToDevice));

    G6Attn a{};
    a.rows = n; a.heads = H; a.context = ctx; a.page_size = ps;
    a.page_count = num_pages; a.table_size = num_pages; a.query_tile = n;
    a.cp_nr = cp_nr; a.cp_rank = cp_rank;
    a.q_b = d_qb; a.uk = d_uk; a.kv_a = d_kva; a.kv_norm = d_kvnorm; a.mla_cache = d_kvcache;
    a.index_q = d_idxq; a.index_weight = d_idxw; a.index_k = d_idxk;
    a.index_norm = d_idxnorm; a.index_bias = d_idxbias; a.index_cache = d_icache;
    a.positions = d_pos; a.block_table = d_bt; a.indices = d_indices; a.error = d_err;

    const size_t scratch_bytes = ga::workspace(a, nullptr).total;
    REQ(scratch_bytes > 0, "cp scratch bytes > 0");
    CK(cudaMalloc(&d_scratch, scratch_bytes));

    auto run_order = [&](int e4_on, std::vector<float>& part_out) {
        ga::dec_idx_e4m3() = e4_on;
        CK(cudaMemcpy(d_icache, h_icache.data(), h_icache.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kvcache, h_kvcache.data(), h_kvcache.size(), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_scratch, 0, scratch_bytes));
        CK(cudaMemset(d_err, 0, sizeof(unsigned)));
        CK(cudaMemset(d_cand, 0, (size_t)cp_nr * n * ga::TOP * sizeof(uint64_t)));
        CK(cudaMemset(d_part, 0, part_elems * sizeof(float)));

        // 1. cp_front populates live Work::q and Work::rope
        REQ(g6a_cp_front(&a, nullptr, d_scratch, scratch_bytes, nullptr) == 0, "g6a_cp_front");
        const float *q_live = nullptr, *rope_live = nullptr;
        REQ(g6a_cp_qabs(&a, d_scratch, &q_live, &rope_live) == 0, "g6a_cp_qabs");
        CK(cudaDeviceSynchronize());

        const size_t q_bytes = (size_t)n * H * 512 * sizeof(float);
        const size_t rope_bytes = (size_t)n * H * 64 * sizeof(float);
        std::vector<uint8_t> q_before(q_bytes), rope_before(rope_bytes);
        CK(cudaMemcpy(q_before.data(), q_live, q_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rope_before.data(), rope_live, rope_bytes, cudaMemcpyDeviceToHost));

        // 2. cp_index runs BEFORE cp_group consumes q_live / rope_live
        REQ(g6a_cp_index(&a, nullptr, d_scratch, scratch_bytes, d_cand, nullptr) == 0, "g6a_cp_index");
        CK(cudaDeviceSynchronize());

        std::vector<uint8_t> q_after(q_bytes), rope_after(rope_bytes);
        CK(cudaMemcpy(q_after.data(), q_live, q_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rope_after.data(), rope_live, rope_bytes, cudaMemcpyDeviceToHost));
        REQ(std::memcmp(q_before.data(), q_after.data(), q_bytes) == 0, "cp_index must not clobber Work::q");
        REQ(std::memcmp(rope_before.data(), rope_after.data(), rope_bytes) == 0, "cp_index must not clobber Work::rope");

        // 3. local cp_group consumes exact live q_live / rope_live pointers without defensive copy
        REQ(g6a_cp_group(&a, nullptr, d_scratch, scratch_bytes, q_live, rope_live, d_part, nullptr) == 0, "g6a_cp_group");
        CK(cudaDeviceSynchronize());

        unsigned err = 0;
        CK(cudaMemcpy(&err, d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        REQ(err == 0, "cp order error == 0");
        part_out.resize(part_elems);
        CK(cudaMemcpy(part_out.data(), d_part, part_elems * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : part_out) REQ(std::isfinite(v), "cp_group partial must be finite");
    };

    std::vector<float> part_ref, part_e4;
    run_order(0, part_ref);
    run_order(1, part_e4);
    if (ctx <= ga::TOP) {
        // Every local key is selected, so local cp_group partial must be bit-identical
        REQ(std::memcmp(part_ref.data(), part_e4.data(), part_elems * sizeof(float)) == 0,
            "cp_group local partial must match baseline bit-for-bit when ctx <= TOP");
    }

    cudaFree(d_icache); cudaFree(d_kvcache); cudaFree(d_bt); cudaFree(d_pos); cudaFree(d_indices);
    cudaFree(d_err); cudaFree(d_qb); cudaFree(d_uk); cudaFree(d_kva); cudaFree(d_kvnorm);
    cudaFree(d_idxq); cudaFree(d_idxw); cudaFree(d_idxk); cudaFree(d_idxnorm); cudaFree(d_idxbias);
    cudaFree(d_cand); cudaFree(d_part); cudaFree(d_scratch);
    std::printf("PASS %s\n", tag);
}
#endif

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
    test_cp_front_index_group_order("cp_front_index_group_256_n2", 256, 2, 301);
    test_cp_front_index_group_order("cp_front_index_group_4096_n2", 4096, 2, 302);
#endif
    test_g("g_4096_n1_ids", 4096, 64, 1, 16, true, true, 201);
    test_g("g_4096_n8_noids_notail", 4096, 64, 8, 16, false, false, 202);
    test_g("g_4096_n16_ids", 4096, 64, 16, 16, true, true, 203);
    test_g("g_4096_ps32_fallback", 4096, 32, 8, 16, true, true, 204);
    test_nan_controls();
    std::printf("ALL dec_idx_e4m3_test PASSED\n");
    return 0;
}
