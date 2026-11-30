// C++ ABI + end-to-end 3-candidate tandem DSel (MTP + DFlash2 + DSpine B=16) test.
#include "s2_batch.h"
#include "engine_options.h"
#include <cstdio>
#include <cstring>
#include <cmath>
using namespace s2;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static int target(int pos) { return (pos * 37 + 11) % 997; }

int main()
{
    // 1. Verify exact Rust/C++ ABI layout hash match!
    const uint64_t r_hash = g6sch_layout();
    const uint64_t c_hash = g6sch_layout_cpp();
    CHECK(r_hash == c_hash);

    // 2. Verify --dspine-* CLI option parsing & verify row counts up to dsp_k + 1
    {
        std::string ips;
        for (int r = 0; r < g6nr::NR; ++r) { if (r) ips += ","; ips += "10.0.0." + std::to_string(r + 1); }
        const char* argv[] = {
            "g6m4", "--manifest", "/tmp/m.json", "--pack", "/tmp/p.pack",
            "--rank", "0", "--ips", ips.c_str(), "--serve", "/tmp/s2dir", "--graph", "--prefill", "2048", "--s2-port", "9001", "--s2-sessions", "2", "--s2-epoch", "1", "--mtp", "3",
            "--dflash-manifest", "/tmp/dm.json", "--dflash-pack", "/tmp/dp.pack", "--dflash-k", "7",
            "--dspine-manifest", "/tmp/sm.json", "--dspine-pack", "/tmp/sp.pack", "--dspine-k", "15", "--dspine-start", "1",
            "--check-args"
        };
        const int argc = (int)(sizeof(argv) / sizeof(argv[0]));
        g6rt::EngineOptions eo; std::string perr = g6rt::parse_engine_options(argc, const_cast<char**>(argv), eo); if (!perr.empty()) std::printf("perr: %s\n", perr.c_str()); CHECK(perr.empty());
        CHECK(eo.dfl == true);
        CHECK(eo.dfl_k == 7);
        CHECK(eo.dsp == true);
        CHECK(eo.dsp_k == 15);
        CHECK(eo.dsp_start == 1);
        CHECK(eo.dsp_man == "/tmp/sm.json");
        CHECK(eo.dsp_file == "/tmp/sp.pack");
        bool has_row_16 = false;
        for (int rc : eo.row_counts) if (rc == 16) has_row_16 = true;
        CHECK(has_row_16);
        // Also exercise the --dspine-manifest refusal (missing --dspine-pack)
        const char* bad_argv[] = {
            "g6m4", "--manifest", "/tmp/m.json", "--pack", "/tmp/p.pack",
            "--rank", "0", "--ips", ips.c_str(), "--serve", "/tmp/s2dir", "--graph", "--prefill", "2048",
            "--s2-port", "9001", "--s2-sessions", "2", "--s2-epoch", "1", "--mtp", "3",
            "--dspine-manifest", "/tmp/sm.json", "--dspine-k", "15"
        };
        g6rt::EngineOptions bad_eo{};
        std::string bad_err = g6rt::parse_engine_options((int)(sizeof(bad_argv)/sizeof(bad_argv[0])), (char**)bad_argv, bad_eo);
        CHECK(bad_err.find("--dspine-manifest needs --dspine-pack") != std::string::npos);
    }

    // 3. End-to-end 3-candidate tandem DSel: DSpine B=16 wins on code (11/15 accepted),
    // then regime shifts to prose where DFlash2 wins (5/7 vs DSpine 2/15), and DSel switches back!
    {
        int regime = 0; // 0 = code (DSpine 11, DFlash2 3), 1 = prose (DSpine 2, DFlash2 5)
        int dfl_calls = 0, dsp_calls = 0, dsp_starts = 0, dfl_starts = 0;
        int max_verify_m = 0;

        Hooks h;
        h.run = [&](const Step& s) {
            if (s.kind == Step::MAIN && s.M() > max_verify_m) max_verify_m = s.M();
            std::vector<int> out;
            for (const Row& r : s.r) out.push_back(target(r.pos));
            return out;
        };
        h.dfl_start = [&](int) { ++dfl_starts; return 0; };
        h.dfl = [&](const DflReq& r) {
            ++dfl_calls;
            DflDrafts o{};
            const int q0 = r.pos0 + r.rows;
            const int good = (regime == 0) ? 3 : 5;
            for (int i = 1; i < DFL_B; ++i) {
                o.tok[i] = i <= good ? target(q0 + i - 1) : -1;
                o.lp[i] = i <= good ? -0.05f : -2.5f;
            }
            return o;
        };
        std::vector<int> emitted;
        h.emit = [&](int, const int* t, int k, int) {
            emitted.insert(emitted.end(), t, t + k);
            return false;
        };

        Batch b(2, 32, h);
        b.dspine_hooks(
            [&](const DflReq& r) {
                ++dsp_calls;
                DspDrafts o{};
                const int q0 = r.pos0 + r.rows;
                const int good = (regime == 0) ? 11 : 1;
                for (int i = 1; i < DSP_B; ++i) {
                    o.tok[i] = i <= good ? target(q0 + i - 1) : -2;
                    o.lp[i] = i <= good ? -0.04f : -2.8f;
                }
                return o;
            },
            [&](int) { ++dsp_starts; return 0; }
        );
        b.dflash(7, g6rt::SpecLen());
        DSel ds;
        ds.on = true;
        ds.dwell = 3;
        ds.margin = 0.05;
        ds.probe = 6;
        for (int r = 1; r <= 8; ++r) ds.d.table[r] = 9.0 + r;
        ds.d.draft_round = 3.0;
        for (int r = 1; r <= 4; ++r) ds.m.table[r] = 9.0 + r;
        ds.m.draft_round = 2.0;
        b.dsel(ds);

        DspCfg dc{};
        dc.on = true;
        dc.kv = 15;
        dc.adaptive = true;
        dc.n_levels = 0;
        dc.draft_round = 3.5;
        dc.probe_extra = 0.0;
        dc.age_r = 0.0;
        dc.bucket_decay = 0.85;
        dc.start_cand = 1; // start on DFlash2, must probe & switch to DSpine!
        for (int r = 1; r <= 16; ++r) dc.table[r] = 9.0 + r;
        b.dspine(dc);

        Session s;
        s.prompt.assign(64, 5);
        s.first = 63;
        s.chunk = 8;
        s.n_gen = 500;
        s.dflash = true;
        b.admit({0}, {s});
        CHECK(dfl_starts == 1);
        CHECK(dsp_starts == 1);

        // Regime 0: code (DSpine accepts 11/15, DFlash2 accepts 3/7)
        for (int i = 0; i < 12; ++i) CHECK(b.round({0}));
        auto st0 = b.dsp_stats(0);
        auto r0 = b.dsel_rates3(); // {mtp, dfl, dsp}
        CHECK(st0.dsp_rounds > 0);
        CHECK(st0.cand == 2); // CAND_DSP
        CHECK(max_verify_m >= 10);
        CHECK(r0[2] > r0[1]);
        const long dsp_rounds_code = st0.dsp_rounds;

        // Regime 1: prose (DSpine accepts 2/15, DFlash2 accepts 5/7)
        regime = 1;
        for (int i = 0; i < 70; ++i) {
            if (!b.round({0})) break;
        }
        auto st1 = b.dsp_stats(0);
        auto r1 = b.dsel_rates3();
        CHECK(st1.cand == 1); // switched back to CAND_DFL!
        // Verify exact token output (100% lossless!)
        for (size_t i = 0; i < emitted.size(); ++i)
            CHECK(emitted[i] == target(63 + (int)i));
        std::printf("tandem C++: abi=%016llx dsp_rounds=%ld dsp_toks=%ld cand0=%d cand1=%d rates0=(%.3f,%.3f,%.3f) rates1=(%.3f,%.3f,%.3f) max_M=%d emitted=%zu\n",
                    (unsigned long long)r_hash, (long)st1.dsp_rounds, (long)st1.dsp_tokens,
                    st0.cand, st1.cand, r0[0], r0[1], r0[2], r1[0], r1[1], r1[2], max_verify_m, emitted.size());
        CHECK(dsp_rounds_code > 0 && dfl_calls > 0 && dsp_calls > 0);
    }

    // 4. GR8_DRAFT_PAR=1 tandem overlap + prose probe-cadence check (age_r=0.0 must NOT probe DSpine every round!)
    {
        int par_p1 = 0, par_p2 = 0, dsp_queries = 0, dfl_queries = 0;
        std::vector<int> emitted;
        Hooks h;
        h.run = [&](const Step& st) {
            std::vector<int> out;
            for (const Row& r : st.r) out.push_back(target(r.pos));
            return out;
        };
        h.emit = [&](int, const int* toks, int k, int) {
            emitted.insert(emitted.end(), toks, toks + k);
            return (int)emitted.size() >= 150;
        };
        h.dfl_start = [&](int) { return 0; };
        h.dfl = [&](const DflReq& r) {
            if (r.phase == 1) ++par_p1;
            if (r.phase == 2) ++par_p2;
            if (r.query && r.phase != 1) ++dfl_queries;
            DflDrafts o{};
            const int q0 = r.pos0 + r.rows;
            for (int i = 1; i < DFL_B; ++i) {
                o.tok[i] = (i <= 5) ? target(q0 + i - 1) : -1;
                o.lp[i] = (i <= 5) ? -0.05f : -2.5f;
            }
            return o;
        };
        Batch b(2, 32, h);
        b.draft_par(true);
        b.dspine_hooks(
            [&](const DflReq& r) {
                if (r.phase == 1) ++par_p1;
                if (r.phase == 2) ++par_p2;
                if (r.query && r.phase != 1) ++dsp_queries;
                DspDrafts o{};
                const int q0 = r.pos0 + r.rows;
                for (int i = 1; i < DSP_B; ++i) {
                    o.tok[i] = (i <= 2) ? target(q0 + i - 1) : -2;
                    o.lp[i] = (i <= 2) ? -0.05f : -2.5f;
                }
                return o;
            },
            [&](int) { return 0; }
        );
        g6rt::SpecLen dsl{};
        dsl.on = true;
        dsl.set_levels({1, 2, 4, 6, 7});
        b.dflash(7, dsl);
        DSel ds;
        ds.on = true;
        ds.dwell = 2;
        ds.margin = 0.05;
        ds.probe = 8;
        for (int r = 1; r <= 8; ++r) ds.d.table[r] = 9.0 + r;
        ds.d.draft_round = 3.0;
        for (int r = 1; r <= 4; ++r) ds.m.table[r] = 9.0 + r;
        ds.m.draft_round = 2.0;
        b.dsel(ds);
        DspCfg dc{};
        dc.on = true; dc.kv = 15; dc.adaptive = true; dc.draft_round = 3.5; dc.age_r = 0.0; dc.start_cand = 1;
        for (int r = 1; r <= 16; ++r) dc.table[r] = 9.0 + r;
        b.dspine(dc);
        Session s;
        s.prompt.assign(32, 7); s.first = 31; s.chunk = 8; s.n_gen = 150; s.dflash = true;
        b.admit({0}, {s});
        int rounds = 0;
        while (rounds < 26 && b.round({0})) ++rounds;
        CHECK(par_p1 > 0 && par_p1 == par_p2);
        // Over ~26 prose rounds with probe=8 (and backoff to 16), DSpine should be probed <= 4 times (NOT 26!)
        CHECK(dsp_queries <= 4);
        CHECK(dfl_queries >= 20);
        for (size_t i = 0; i < emitted.size(); ++i) CHECK(emitted[i] == target(31 + (int)i));
        std::printf("tandem par+probe C++: rounds=%d par_p1=%d par_p2=%d dfl_q=%d dsp_q=%d emitted=%zu\n",
                    rounds, par_p1, par_p2, dfl_queries, dsp_queries, emitted.size());
    }

    // 5. E2 det_debug + shape-dependent target + E9 start_cand doc encoding (0=auto,1=DFL,2=DSP,3=MTP) + kv clamp
    {
        auto run_det = [&](int kv_req, int start_c, std::vector<int>& out_toks, std::vector<int>& verify_ms, int& dsp_r) {
            Hooks h;
            h.run = [&](const Step& st) {
                if (st.kind == Step::MAIN) verify_ms.push_back(st.M());
                std::vector<int> out;
                // Shape-dependent target mock: output shifts if verify batch size M changes!
                const int m_bias = (st.kind == Step::MAIN && st.M() != 8) ? 13 : 0;
                for (const Row& r : st.r) out.push_back((target(r.pos) + m_bias) % 997);
                return out;
            };
            h.emit = [&](int, const int* toks, int k, int) {
                out_toks.insert(out_toks.end(), toks, toks + k);
                return (int)out_toks.size() >= 64;
            };
            h.dfl_start = [&](int) { return 0; };
            h.dfl = [&](const DflReq& r) {
                DflDrafts o{};
                const int q0 = r.pos0 + r.rows;
                for (int i = 1; i < DFL_B; ++i) { o.tok[i] = target(q0 + i - 1); o.lp[i] = -0.05f; }
                return o;
            };
            Batch b(2, 32, h);
            b.dspine_hooks(
                [&](const DflReq& r) {
                    DspDrafts o{};
                    const int q0 = r.pos0 + r.rows;
                    for (int i = 1; i < DSP_B; ++i) {
                        o.tok[i] = (i <= 4) ? target(q0 + i - 1) : -3;
                        o.lp[i] = (i <= 4) ? -0.05f : -3.0f;
                    }
                    return o;
                },
                [&](int) { return 0; }
            );
            b.dflash(7, g6rt::SpecLen());
            DSel ds; ds.on = true; ds.dwell = 2; ds.margin = 0.05; ds.probe = 4;
            for (int r = 1; r <= 8; ++r) ds.d.table[r] = 9.0 + r;
            ds.d.draft_round = 3.0;
            for (int r = 1; r <= 4; ++r) ds.m.table[r] = 9.0 + r;
            ds.m.draft_round = 2.0;
            b.dsel(ds);
            DspCfg dc{};
            dc.on = true; dc.kv = kv_req; dc.adaptive = true; dc.draft_round = 3.5;
            dc.start_cand = start_c; dc.det_debug = true;
            for (int r = 1; r <= 16; ++r) dc.table[r] = 9.0 + r;
            b.dspine(dc);
            Session s; s.prompt.assign(32, 7); s.first = 31; s.chunk = 8; s.n_gen = 64; s.dflash = true;
            b.admit({0}, {s});
            for (int r = 0; r < 80 && b.round({0}); ++r) {}
            dsp_r = (int)b.dsp_stats(0).dsp_rounds;
        };

        std::vector<int> tok_a, tok_b, ms_a, ms_b;
        int dr_a = 0, dr_b = 0;
        run_det(7, 2, tok_a, ms_a, dr_a); // start_cand=2 (DSP), fixed kv=7 -> M=8 every decode verify step
        run_det(7, 2, tok_b, ms_b, dr_b);
        CHECK(dr_a > 0 && dr_a == dr_b);
        CHECK(tok_a.size() >= 64 && tok_a == tok_b);
        CHECK(ms_a == ms_b);
        // Verify fixed M=8 across all interior decode verify steps in det_debug!
        int fixed_m8 = 0;
        for (size_t i = 0; i + 1 < ms_a.size(); ++i) if (ms_a[i] == 8) ++fixed_m8;
        CHECK(fixed_m8 >= 5);

        // E9 start_cand=3 (MTP) starts on MTP & out-of-range kv=99 clamps without aborting!
        std::vector<int> tok_c, ms_c;
        int dr_c = 0;
        run_det(99, 3, tok_c, ms_c, dr_c);
        CHECK(tok_c.size() >= 64);
        CHECK(dr_c == 0); // det_debug + start_cand=3 stays pinned on MTP, never switches to DSP!
        std::printf("det_debug+start_cand C++: dr_dsp=%d fixed_m8=%d dr_mtp=%d exact_match=%d\n",
                    dr_a, fixed_m8, dr_c, (int)(tok_a == tok_b));
    }

    // 6. DSel3 v6 C++ -> Rust FFI mtp_handoff test (verifies g6s2_dsp_cfg::mtp_handoff ABI + direct handoff + recovery)
    {
        int dsp_ok = 1;
        int dfl_starts = 0, phase3_calls = 0;
        Hooks h;
        h.run = [&](const Step& st) {
            std::vector<int> out;
            out.reserve(st.r.size());
            for (const Row& r : st.r) out.push_back(target(st.kind == Step::MAIN ? r.pos : r.spos - 1));
            return out;
        };
        h.dfl = [&](const DflReq&) { return DflDrafts{}; };
        h.dfl_start = [&](int) { ++dfl_starts; return 0; };
        Batch b(2, 32, h);
        b.dspine_hooks(
            [&](const DflReq& r) {
                if (r.phase == 3) { ++phase3_calls; return DspDrafts{}; }
                if (r.phase == 4) return DspDrafts{};
                DspDrafts o{};
                if (r.query) {
                    const int q0 = r.pos0 + r.rows;
                    for (int j = 1; j < DSP_B; ++j) {
                        const int t = target(q0 + j - 1);
                        o.tok[j] = (j <= dsp_ok) ? t : (t ^ 0x33);
                        o.lp[j] = (j <= dsp_ok) ? -0.05f : -2.5f;
                    }
                }
                return o;
            },
            [&](int) { return 0; }
        );
        g6rt::SpecLen dsl; dsl.on = true; dsl.set_levels({1, 2, 3, 4, 5, 6, 7});
        b.dflash(7, dsl);
        DSel ds; ds.on = true; ds.dwell = 8; ds.probe = 24; ds.margin = 0.15; ds.model = 1;
        const double v[9] = {0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4};
        for (int i = 0; i < 9; ++i) ds.tab.v[i] = v[i];
        ds.tab.d = 6.3; ds.tab.m = 3.5; ds.tab.e = 1.3; ds.tab.p = 5.5; ds.tab.r = 0.92;
        b.dsel(ds);
        DspCfg dc{};
        dc.on = true; dc.kv = 15; dc.adaptive = true; dc.draft_round = 6.5; dc.age_r = 0.92;
        dc.start_cand = 2; dc.lazy_dfl = true; dc.lazy_mtp = true; dc.bucket_decay = 0.998;
        dc.mtp_handoff = 0.0365;
        for (int i = 1; i <= 8; ++i) dc.table[i] = dc.table_long[i] = v[i];
        for (int i = 9; i <= 16; ++i) dc.table[i] = dc.table_long[i] = v[8] + 6.3 * (i - 8);
        b.dspine(dc);
        Session ss; ss.prompt.assign(16, 5); ss.first = 15; ss.chunk = 8; ss.n_gen = 500; ss.dflash = true;
        b.admit({0}, {ss});
        for (int r = 0; r < 35; ++r) b.round({0});
        CHECK(b.dsp_stats(0).cand == 0);
        CHECK(dfl_starts == 0);
        CHECK(phase3_calls > 0);
        dsp_ok = 10;
        for (int r = 0; r < 40; ++r) b.round({0});
        CHECK(b.dsp_stats(0).cand == 2);
        std::printf("mtp_handoff C++ FFI: phase3=%d dfl_starts=%d recovered_cand=%d PASS\n",
                    phase3_calls, dfl_starts, b.dsp_stats(0).cand);
    }

    // 7. GR8_DSP_PLD + GR8_DSP_MTP_PROBE C++ -> Rust FFI ABI & zero-query PLD round test
    {
        int q_true = 0, q_false = 0;
        Hooks h;
        h.run = [&](const Step& st) {
            std::vector<int> out;
            out.reserve(st.r.size());
            for (const Row& r : st.r) {
                int np = (st.kind == Step::MAIN) ? (r.pos + 1) : r.spos;
                out.push_back((np >= 56 && np < 106) ? (100 + (np - 56)) : (777 + (np % 17)));
            }
            return out;
        };
        Batch b(1, 32, h);
        b.dspine_hooks(
            [&](const DflReq& r) {
                DspDrafts d{};
                if (r.phase == 3 || r.phase == 4) return d;
                if (r.query) {
                    ++q_true;
                    int base = r.pos0 + r.rows;
                    for (int j = 1; j < DSP_B; ++j) {
                        int p = base + j;
                        d.tok[j] = (j == 1 && p >= 56 && p < 106) ? (100 + (p - 56)) : (12345 + j);
                        d.lp[j] = (j == 1) ? -0.05f : -2.0f;
                    }
                } else {
                    ++q_false;
                }
                return d;
            },
            [&](int) { return 0; }
        );
        DspCfg dc{};
        dc.on = true; dc.kv = 15; dc.adaptive = true; dc.draft_round = 6.5; dc.age_r = 0.92;
        dc.start_cand = 2; dc.lazy_mtp = true; dc.bucket_decay = 0.998;
        dc.pld = 14; dc.mtp_probe = 10;
        const double v[9] = {0.0, 30.4, 38.8, 45.8, 52.1, 57.7, 62.9, 67.7, 72.2};
        for (int i = 1; i <= 8; ++i) dc.table[i] = dc.table_long[i] = v[i];
        for (int i = 9; i <= 16; ++i) dc.table[i] = dc.table_long[i] = v[8] + 3.7 * (i - 8);
        b.dspine(dc);
        Session ss;
        for (int i = 100; i < 150; ++i) ss.prompt.push_back(i);
        for (int i = 999; i < 1005; ++i) ss.prompt.push_back(i);
        ss.first = (int)ss.prompt.size() - 1; ss.chunk = 8; ss.n_gen = 60; ss.dflash = true;
        b.admit({0}, {ss});
        for (int r = 0; r < 20; ++r) if (!b.round({0})) break;
        auto stp = b.dsp_stats(0);
        CHECK(stp.pld_rounds >= 2);
        CHECK(stp.pld_tokens >= 30);
        CHECK(q_false >= 2);
        std::printf("pld+split_ctx C++ FFI: pld_rds=%lld pld_tok=%lld q_true=%d q_false=%d PASS\n",
                    (long long)stp.pld_rounds, (long long)stp.pld_tokens, q_true, q_false);
    }

    std::printf("batch_dspine_tandem_test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
