// Batch with a DFlash2 session (s2_batch.h): the prompt and round steps of rank.cuh / dflash.cuh dflash_sequence, the MTP
// first-form pass beside them, and demote() handing the session to the MTP rounds. Host only, a fake engine.
#include "s2_batch.h"
#include <cstdio>
using namespace s2;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// the target's sample at position pos + 1 and the drafter's guesses: drafts 1..3 right, the rest wrong
static int target(int pos) { return (pos * 37 + 11) % 997; }

int main()
{
    std::vector<std::string> log;
    Hooks h;
    h.run = [&](const Step& s) {
        std::vector<int> out;
        for (const Row& r : s.r) out.push_back(target(r.pos));
        log.push_back(std::string(s.kind == Step::MAIN ? "m" : s.kind == Step::DRAFT ? "d" : "c") + std::to_string(s.M()) + "@" + std::to_string(s.r[0].pos));
        return out;
    };
    int starts = 0;
    h.dfl_start = [&](int) { ++starts; return 100; };
    h.dfl = [&](const DflReq& r) {
        log.push_back(std::string(r.query ? "Q" : "C") + std::to_string(r.rows) + "@" + std::to_string(r.pos0));
        DflDrafts o{};
        const int q0 = r.pos0 + r.rows;
        for (int i = 1; i < DFL_B; ++i) { o.tok[i] = i <= 3 ? target(q0 + i - 1) : -1; o.lp[i] = -0.1f * i; }
        return o;
    };
    std::vector<int> emitted;
    h.emit = [&](int, const int* t, int k, int) { emitted.insert(emitted.end(), t, t + k); return false; };

    Batch b(2, 24, h);
    b.dflash(7, g6rt::SpecLen());           // no adaptive policy: every round verifies 7
    Session s; s.prompt.assign(300, 5); s.first = 299; s.chunk = 8; s.n_gen = 20; s.dflash = true;
    b.admit({0}, {s});
    CHECK(starts == 1);
    // prompt tail: main 1 row at 299, MTP first form, drafter context + query; no MTP chain for a DFlash2 session
    CHECK((log == std::vector<std::string>{"m1@299", "d1@299", "Q1@299"}));
    log.clear();
    CHECK(b.round({0}));
    // a round: verify 8 rows at 300 (bonus + 7 drafts), accept 3, MTP first form over 4 rows, drafter over the same 4
    CHECK((log == std::vector<std::string>{"m8@300", "d4@300", "Q4@300"}));
    CHECK(emitted.size() == 1 + 4);
    log.clear();
    b.demote();                              // a second session is resident: K - 1 = 1 chain step
    CHECK((log == std::vector<std::string>{"c1@304"}));
    log.clear();
    CHECK(b.round({0}));
    CHECK(!log.empty() && log[0] == "m3@304");   // MTP from here: 3 verify rows
    CHECK(b.stats(0).acc.size() == 8 && b.stats(0).rounds == 2 && b.stats(0).drafted == 7 + 2);

    // MTP=0 + DFlash/DFly2 (Hy4-flash configuration): round_dfl still emits a Step::DRAFT pass with +1 shifted tokens,
    // so an MTP=0 native adapter must ignore Step::DRAFT rather than forwarding it into target KV/state.
    {
        std::vector<int> kv_ref(400, -1), kv_dfl(400, -1);
        auto next_tok = [](const std::vector<int>& kv, int pos) {
            int h = 17 + pos * 13;
            for (int i = 0; i <= pos; ++i) h = (h * 31 + kv[size_t(i)] + 7) % 997;
            return h;
        };
        auto run_ref = [&](int n_prompt, int n_gen) {
            std::vector<int> prompt(static_cast<size_t>(n_prompt));
            for (int i = 0; i < n_prompt; ++i) { prompt[size_t(i)] = (i * 5 + 3) % 997; kv_ref[size_t(i)] = prompt[size_t(i)]; }
            std::vector<int> out;
            int tok = next_tok(kv_ref, n_prompt - 1);
            out.push_back(tok);
            for (int g = 1; g < n_gen; ++g) {
                const int p = n_prompt + g - 1;
                kv_ref[size_t(p)] = tok;
                tok = next_tok(kv_ref, p);
                out.push_back(tok);
            }
            return out;
        };
        const int n_prompt = 120, n_gen = 25;
        const std::vector<int> ref_out = run_ref(n_prompt, n_gen);

        int draft_steps_seen = 0;
        std::vector<int> dfl_out;
        for (int i = 0; i < n_prompt - 1; ++i) kv_dfl[size_t(i)] = (i * 5 + 3) % 997;
        Hooks h0;
        h0.run = [&](const Step& st) {
            if (st.kind != Step::MAIN) {
                ++draft_steps_seen;
                return std::vector<int>(size_t(st.M()), 0);
            }
            std::vector<int> out(size_t(st.M()), 0);
            for (int i = 0; i < st.M(); ++i) {
                kv_dfl[size_t(st.r[size_t(i)].pos)] = st.r[size_t(i)].tok;
                out[size_t(i)] = next_tok(kv_dfl, st.r[size_t(i)].pos);
            }
            return out;
        };
        h0.dfl_start = [&](int) { return 0; };
        h0.dfl = [&](const DflReq& r) {
            DflDrafts o{};
            const int anchor = r.pos0 + r.rows;
            // Alternate partial accepts (2 correct, then wrong) to exercise rollback + Step::DRAFT every round
            for (int i = 1; i <= 5; ++i) {
                const int idx = anchor + i - 1 - n_prompt;
                o.tok[i] = (i <= 2 && idx >= 0 && idx + 1 < int(ref_out.size())) ? ref_out[size_t(idx + 1)] : 996;
            }
            return o;
        };
        h0.emit = [&](int, const int* t, int k, int) {
            dfl_out.insert(dfl_out.end(), t, t + k);
            return int(dfl_out.size()) >= n_gen;
        };

        Batch b0(0, 24, h0);
        b0.dflash(5, g6rt::SpecLen());
        Session s0;
        s0.prompt.resize(size_t(n_prompt));
        for (int i = 0; i < n_prompt; ++i) s0.prompt[size_t(i)] = (i * 5 + 3) % 997;
        s0.first = n_prompt - 1; s0.chunk = 8; s0.n_gen = n_gen; s0.dflash = true;
        b0.admit({0}, {s0});
        while (int(dfl_out.size()) < n_gen && b0.round({0})) {}
        CHECK(draft_steps_seen > 0);
        CHECK(dfl_out == ref_out);
        for (int i = 0; i < n_prompt + n_gen - 1; ++i) CHECK(kv_dfl[size_t(i)] == kv_ref[size_t(i)]);
    }

    std::printf("batch_dflash_test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
