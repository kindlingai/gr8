// M4 reference driver: the mini model (a list of real layers + the real head) on ONE GPU with six simulated
// ranks, through the same rank step as the six-process runtime (rank.cuh). A loopback fabric stands in for the NIC:
// the ranks run a stage one after another, then deliver() copies every send slot of that collective into the shared
// recv slots and writes the tails, so the wait / consume / head-merge kernels run unchanged. deliver() is a kernel,
// so a whole six-rank step is one stream of launches: run as they are, or (--graph) captured once per row count and
// replayed, with the attention through its replay entry. Both forms must print the same lines.
//
// Test sequence (rank.cuh Plan): step 0 = the prompt rows at positions 0..n-1, then --gen single-row steps, each fed
// the token sampled from the previous step's last row. After every step all six ranks must hold the same sampled
// ids, logprobs and residual; the driver prints rank 0's line ("step ..."), which g6m4 must reproduce on six nodes.
//
// Shared-index layers reuse the index list of the nearest full-index layer BEFORE them in --layers (in the full model
// that is the layer's own group leader; at these short contexts every list is "all causal keys", so it is the same).
//
// Every buffer a kernel touches is device memory; the host uses cudaMemcpy only (WSL: no managed memory).
//
// m4sim --packs DIR | --v2 DIR --v2-slices DIR --v2-widths FILE --v2-dense DIR   [--layers 0,3,40,77] [--prompt 154822,154824,154826,25062] [--gen 16] [--temp 0] [--seed 1234]
//       [--cap 64] [--chunk 4] [--graph] [--prefill MP]
// --prefill MP: every prompt token but the last goes through the prefill path in sub-batches of up to MP rows
// (prefill.cuh; its own loopback fabric with two collectives and the layer as step); the last prompt token and the
// generated ones go through decode steps as before.
// --prompt may be repeated: each is its own sequence (attention caches reset in between); "@file" reads ids
// --v2-dense (Rust loader build): each simulated rank's image is planned from the exlr8 release as g6m4 --v2-dense plans
//        it, and each tensor is read from the release when a rank first binds it (only the --layers' tensors are read).
//        --v2-dense-form trellis|rounded and --layout FILE as in g6m4
// [--serve DIR]  requests from DIR/req.<n> until DIR/quit, rank 0 streams DIR/resp.<n> (serve.h); --prompt is ignored
// [--top-p F] [--top-p-cands N]  nucleus sampling at T (per request with --serve); N candidates per rank per row
//                (0 = top_p off; 256 is the served setting; misses printed at the end)
// [--s2] (DEC_S2 build, needs --mtp, no --prefill / --serve): every --prompt is a session (<= 8) and their rows share
//        steps (s2_batch.h mtp_batch, s2.cuh). Lines per session: "q<j> " + the solo line (step / draft / chain /
//        round / generated), so session j's lines compare with the solo run of its prompt after the prefix is stripped.
//        GR8_TEST_S2_INSERT=q:after:unless:id,id,..[;..]: session q's insert rule (s2_batch.h), as an S2 request's `ins`
//        GR8_TEST_S2_GROW_POOL=P: the runs come from a pool of P pages (s2/pool.h) and grow on demand: each session starts with its
//        prompt + 1 + guard rows, grows to its length + guard before each round, sits a round out when the pages would
//        leave the pool unsafe, and gives its pages back when it finishes (cleared when another session takes them)
// [--spec-accept coupled|rejection]  as g6m4 (needs --mtp, no --s2): rejection = greedy drafts, accepted by rejection sampling
// [--spec-adaptive [--spec-levels 1,2,4]]  as g6m4 (needs --mtp, no --s2): the drafts each round verifies (spec_len.h)
// [--spec-fixed]  as g6m4 (Flash: the adaptive default off)
// With --reuse-prefix, before each hit's prefill (s2/kv_tier.cuh):
//   GR8_TEST_KV_TIER_CHECK=STORE (mem:, ssd:PATH, remote:HOST:PORT): every rank's reused pages go to a block store, are
//        poisoned, and come back. The lines printed must be the run's without it. Past GR8_CP_R the reused rows go as the
//        pool stores a run's tail: each rank's shard of the attention caches, and every logical page's replicated parts
//   GR8_TEST_KV_RANKS_CMP=1: prints whether every rank's page blocks of those pages are byte for byte rank 0's
// GR8_RT_STORE=mem:|remote:HOST:PORT (GR8_CP on; no --s2, --reuse-prefix, --serve, --minv): every rank's rows
//        past GR8_RT_L (default GR8_CP_R) go to a rows store once their page is whole (before each target step), and
//        attention reads them back through GR8_RT_POOL (default 4096) resident slots per indexer group (rt_rows.cuh).
//        The MTP layer keeps its own pages. With GR8_TEST_S2_XLIST the run's pages are a shuffled pool list.
//        The lines printed must be the run's without it. GR8_TEST_RT_POISON=1 overwrites the local copies of those rows.
//        GR8_RT_FMT=int4: the records hold INT4 rows (416 B for 656; the lines then differ a little); GR8_RT_CHECK=1
//        with it prints the latent SQNR of the FP8 -> INT4 -> FP8 round trip, of random rows and of every spilled row.
//        GR8_RT_LOCAL=N: release (rt_rows.cuh): each rank's pages past L come from N local pages, a page goes back once
//        it is in the store, and its rows read only from the slots (decode) or the staged prefill pool (rt_pf_stage),
//        so a sequence longer than the local pages hold runs. Needs GR8_RT_POOL >= MX x 2048; no GR8_TEST_KV_HASH.
//        GR8_TEST_RT_POISON=1 then overwrites every freed page; GR8_RT_CHECK=1 checks every record has one holder. With
//        --reuse-prefix a sequence that continues the last keeps its records past the rows it shares (rt_trim).
// GR8_QA_SPLIT=1|2, GR8_IDXQ_SPLIT=1, GR8_MTP_SPLIT=1 (needs --mtp): the split replicated GEMVs as g6m4 runs them (rank.cuh
//        QSplit), each model's gathers on a loopback of their own: every rank's attention block (and the draft's eh_proj)
//        runs in gather phases (rank.cuh QsPh) with the delivery between them. The lines must equal the run without them.
// GR8_TEST_ROW_LINES=1: after each target step, one line per row (rank 0; the ranks' residual rows are compared):
//        "row q<seq> pos <p> M <M> s <step> | in <token fed> tok <sampled> lp <bits> lpt <bits> resid <fnv of the row's
//        residual> logits <fnv of the row's logits, the ranks' slices in rank order>". The part after "|" must not depend
//        on the step's row count or on the other rows of the step.
// GR8_MTP_LASTROW=1 (needs --mtp): as g6m4, a draft step routes only each session's last row (rank.cuh launch_mlp_block).
// GR8_DRAFT_HEAD2=1|2 (needs --mtp): as g6m4, the MTP draft's two-stage head (2: with the MXFP8 check lines).
// GR8_TEST_MTP_LASTROW_CHECK=1: after each draft step one "check" line per session: its last row's token, log-probability,
//        head-input and residual rows, and a hash of every rank's whole layer-78 caches. With and without GR8_MTP_LASTROW
//        every line but the first-form "draft" lines (their other rows) must be the same.
// [--minv B] [--minv-rows 1,2,..]: per --prompt, rows 0..B-1 in --chunk steps, then for every row count M of the list
//        (default 1..MX then MX-1..1, each <= prompt - B) one step over prompt rows B..B+M-1 (teacher-forced) from that same
//        state, with its row lines. Row B + j must print the same line at every M > j. No --mtp / --s2 / --serve / --prefill.
#include <algorithm>
#include <chrono>
#include "engine_opts.h"
#include "../knobs-rs/gr8_knobs.h"
#include "packfind.h"
#include "prefill.cuh"
#include "serve.h"
#include "s2/kv_tier.cuh"
#include "rt_rows.cuh"
#ifdef DEC_S2
#include <map>
#include <set>
#include "s2_batch.h"
#include "s2/pool.h"
#include "s2/cp_rows.h"
#if G6_MODEL_DS41
#include "ds41_dspark_prefill.h"
#include "ds41_pf_split.h"
#include "ds41_knobs.h"
#endif
#endif

using namespace g6rt;

constexpr int NR = g6nr::NR;           // simulated ranks: six, or four in a -DG6_NR=4 build
#if G6_NR == 4
#define M4_RIT "four ranks in turn"     // the step-time log text names the configured rank count
#else
#define M4_RIT "six ranks in turn"
#endif

// GR8_TEST_KV_TIER_CHECK / GR8_TEST_KV_RANKS_CMP (the header): logical pages 0..n-1 of every rank, main model then draft
static void kv_tier_check(std::vector<Model>& R, std::vector<Draft>& DR, int n, int cap, cudaStream_t st)
{
    static std::vector<std::unique_ptr<g6s2::KvTiers>> tiers;
    const char* spec = knob::test_kv_tier_check() ? knob::test_kv_tier_check()->c_str() : nullptr;
    std::vector<std::vector<uint8_t>> blocks(R.size());
    for (size_t r = 0; r < R.size(); ++r)
    {
        std::vector<const G6AttnBinding*> bs;
        for (const Layer& y : R[r].layers) bs.push_back(&y.ab);
        if (!DR.empty()) for (const Layer& y : DR[r].d.layers) bs.push_back(&y.ab);
        // logical page -> physical page through the first binding's table (identity, or the CP map's replicated prefix)
        std::vector<int> table(n);
        G6RT_CK(cudaMemcpy(table.data(), bs[0]->args.block_table, n * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> pages;
        for (int t : table) if (t >= 0) pages.push_back(t);
        if (tiers.size() <= r)
        {
            tiers.emplace_back(new g6s2::KvTiers(bs));
            tiers.back()->add(spec ? spec : "mem:", "m4sim-r" + std::to_string(r), uint64_t(cap / 64 + 2) << 22);   // 4 MiB a page block
        }
        g6s2::KvTiers& t = *tiers[r];
        // past R: the copies the pool queues for a run's tail (kvman-rs stash.rs Part), through the store and back
        const int bp = R[r].cp.on ? R[r].cp.R / 64 : n, nr = g6nr::NR;
        const uint32_t per = t.blocks().per_slot();
        if (spec && n > bp && per)
        {
            std::vector<g6kv_io> out, in;
            uint64_t slot = 0;
            for (int p = 0; p < bp; ++p) out.push_back(g6kv_io{0, (uint32_t)p, 0, 0, slot++, 0, 0, 0});
            const int tail = n - bp, own = (tail + nr - 1) / nr;
            for (int j = 0; j < own; ++j) out.push_back(g6kv_io{0, (uint32_t)(bp + j), 0, 0, slot++, 0, 1, 0});
            for (int i = 0; i < tail; ++i) out.push_back(g6kv_io{0, (uint32_t)(bp + i), 0, 0, slot + i / per, 0, 2, i % per});
            // GR8_TEST_KV_TIER_CHECK_DROP=PART (0, 1 or 2): those copies do not come back (the check must then see the poison)
            const int drop = (int)knob::test_kv_tier_check_drop().value_or(-1);
            for (g6kv_io x : out) if ((int)x.part != drop) { x.kind = 2; in.push_back(x); }
            t.run(out, st);
            for (const G6AttnBinding* b : bs)   // poison what the copies hold: every page they name, as each part reads it
            {
                const int phys = b->args.page_count;   // the indexer keys sit on the latent's pages
                for (const g6kv_io& x : out)
                {
                    if (!(x.part == 0 || (x.part == 1 && b->args.cp_nr && (int)x.page < phys) || (x.part == 2 && !b->args.cp_nr))) continue;
                    G6RT_CK(cudaMemsetAsync((uint8_t*)b->args.mla_cache + (size_t)x.page * 64 * g6kv::ROW, 0x7f, 64 * g6kv::ROW, st));
                    if (b->args.index_cache)
                        G6RT_CK(cudaMemsetAsync((uint8_t*)b->args.index_cache + (size_t)x.page * 64 * g6kv::IDX_ROW, 0x7f, 64 * g6kv::IDX_ROW, st));
                }
            }
            G6RT_CK(cudaStreamSynchronize(st));
            t.run(in, st);
            if (r == 0)
                fprintf(stderr, "# kv tier check: past R, %d pages: %d below, %d of this rank's shard, %d replicated (%u a block)\n", n, bp,
                        own, tail, per);
            continue;
        }
        if (knob::test_kv_ranks_cmp())
            for (size_t i = 0; i < pages.size(); i += t.blocks().batch())
            {
                const std::vector<int> part(pages.begin() + long(i), pages.begin() + long(std::min(pages.size(), i + t.blocks().batch())));
                t.blocks().copy(part, true, st);
                for (size_t j = 0; j < part.size(); ++j)
                    blocks[r].insert(blocks[r].end(), t.blocks().host(int(j)), t.blocks().host(int(j)) + t.blocks().block_bytes());
            }
        if (spec)
            for (size_t i = 0; i < pages.size(); i += t.blocks().batch())
            {
                const std::vector<int> part(pages.begin() + long(i), pages.begin() + long(std::min(pages.size(), i + t.blocks().batch())));
                t.round_trip(part, st, [&] {
                    for (const G6AttnBinding* b : bs)
                        for (int p : part)
                        {
                            G6RT_CK(cudaMemsetAsync((uint8_t*)b->args.mla_cache + (size_t)p * 64 * g6kv::ROW, 0x7f, 64 * g6kv::ROW, st));
                            if (b->args.index_cache)
                                G6RT_CK(cudaMemsetAsync((uint8_t*)b->args.index_cache + (size_t)p * 64 * g6kv::IDX_ROW, 0x7f, 64 * g6kv::IDX_ROW, st));
                        }
                    G6RT_CK(cudaStreamSynchronize(st));
                });
            }
    }
    if (spec) fprintf(stderr, "# kv tier check: %d pages of %zu ranks through %s and back\n", n, R.size(), tiers[0]->describe(0).c_str());
    if (knob::test_kv_ranks_cmp())
        for (size_t r = 1; r < R.size(); ++r)
        {
            size_t diff = 0, first = SIZE_MAX;
            for (size_t i = 0; i < blocks[r].size() && i < blocks[0].size(); ++i)
                if (blocks[r][i] != blocks[0][i]) { ++diff; if (first == SIZE_MAX) first = i; }
            fprintf(stderr, "# kv ranks: rank %zu vs rank 0, %d pages, %zu bytes: %zu differ%s\n", r, n, blocks[r].size(), diff,
                    diff ? (" (first at byte " + std::to_string(first) + ")").c_str() : "");
        }
}

// the NIC: every rank's send slot of collective c -> the shared recv slot [c][rank], then the tail. grid NR, block 128.
struct Loop
{
    const char* send[NR];
    char* recv;
    const u64* stepp;
    int c, ncoll, n16;                // n16 = payload / 16
    size_t stride;
    int mode = 0, M = 0, row_bytes = 0;   // prefill RS form: 1 = reduce-scatter (slices of M rows at p * ss, kept at their
                                          // offsets), 2 = all-gather (pf_rows(M, sender) x row_bytes)
};
__global__ void __launch_bounds__(128) k_deliver(Loop a)
{
    const u64 step = *a.stepp;
    const size_t slot = (step & 1) * a.ncoll + a.c;
    const char* src = a.send[blockIdx.x] + slot * a.stride;
    char* dst = a.recv + (slot * NR + blockIdx.x) * a.stride;
    const u64 seq = g6::coll_seq(step, a.c, a.ncoll);
    auto copy = [&](size_t off, size_t n16) {
        const uint4* s16 = reinterpret_cast<const uint4*>(src + off);
        uint4* d16 = reinterpret_cast<uint4*>(dst + off);
        for (size_t i = threadIdx.x; i < n16; i += 128) d16[i] = s16[i];
        __syncthreads();
        if (threadIdx.x == 0)
        {
            __threadfence();
            *reinterpret_cast<u64*>(d16 + n16) = seq;
        }
        __syncthreads();
    };
    if (a.mode == 1)
    {
        const size_t ss = ((a.stride / NR) & ~size_t(255));
        for (int p = 0; p < NR; ++p) copy(p * ss, (size_t)pf_rows(a.M, p, NR) * HID * 2 / 16);
    }
    else if (a.mode == 2) copy(0, (size_t)pf_rows(a.M, blockIdx.x, NR) * a.row_bytes / 16);
    else copy(0, a.n16);
}

// noise floor (GR8_TEST_PERTURB): resid[row][j] *= 1 + eps * u(pos, j), u uniform in [-1, 1) from an integer hash
__global__ void k_perturb(float* resid, const int* pos, float eps)
{
    const int row = blockIdx.x;
    const unsigned p = (unsigned)pos[row];
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
    {
        unsigned h = p * 0x9E3779B1u ^ (unsigned)j * 0x85EBCA77u;
        h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
        resid[(size_t)row * HID + j] *= 1.f + eps * ((float)(h >> 8) * (2.f / 16777216.f) - 1.f);
    }
}

#if defined(G6_CP) && G6_CP
// the NIC for the CP fabric (comms/cplayout.h): collective c of every sender -> the receivers' slots (all peers or one),
// payload then tail. grid NR (one CTA per sender), block 128. Pointers for both parities, picked by the device step.
struct VLoop
{
    const char* src[NR][2];
    char* dst[NR][NR - 1][2];
    int ndst[NR];
    const u64* stepp;
    int c, ncoll;
    size_t bytes;
};
__global__ void __launch_bounds__(128) k_vdeliver(VLoop a)
{
    const u64 step = *a.stepp, seq = g6::coll_seq(step, a.c, a.ncoll);
    const int s = blockIdx.x, par = step & 1;
    const uint4* src = reinterpret_cast<const uint4*>(a.src[s][par]);
    for (int j = 0; j < a.ndst[s]; ++j)
    {
        uint4* dst = reinterpret_cast<uint4*>(a.dst[s][j][par]);
        for (size_t i = threadIdx.x; i < a.bytes / 16; i += 128) dst[i] = src[i];
        __syncthreads();
        if (threadIdx.x == 0) { __threadfence(); *reinterpret_cast<u64*>(a.dst[s][j][par] + a.bytes) = seq; }
        __syncthreads();
    }
}
#endif

#if G6_MODEL_DS41
// GR8_RESID_DUMP + a DS41 stop (ds41_step.cuh g_ds41_stop_hook): write the residual slots the step reached, as one record
// {s, M, reached, hid} + reached x M x hid float32 (the layout of logit_dump's records, with only the slots reached).
struct RdStop { FILE* f = nullptr; const float* dump = nullptr; int hid = 0, mx = 0, slots = 0, reached = 0, step = 0, from = 0; };
static RdStop g_rd_stop;
static void rd_stop_hook(int M, cudaStream_t st)
{
    const RdStop& r = g_rd_stop;
    if (!r.f || r.step < r.from) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone)
    { fprintf(stderr, "g6: stop hook: the stream is capturing, no partial residual dump\n"); return; }
    if (r.reached <= 0) { fprintf(stderr, "g6: stop hook: no residual slot was reached, GR8_RESID_DUMP stays empty\n"); return; }
    if (cudaStreamSynchronize(st) != cudaSuccess)
    { fprintf(stderr, "g6: stop hook: the stream failed, no partial residual dump\n"); return; }
    std::vector<float> h((size_t)r.reached * M * r.hid);
    for (int k = 0; k < r.reached; ++k)
        if (cudaMemcpy(h.data() + (size_t)k * M * r.hid, r.dump + (size_t)k * r.mx * r.hid, (size_t)M * r.hid * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        { fprintf(stderr, "g6: stop hook: slot %d copy failed, no partial residual dump\n", k); return; }
    const int hdr[4] = {r.step, M, r.reached, r.hid};
    fwrite(hdr, 4, 4, r.f); fwrite(h.data(), 4, h.size(), r.f); fflush(r.f);
    fprintf(stderr, "g6: stop hook: wrote %d of %d residual slots (step %d, M=%d) to GR8_RESID_DUMP\n", r.reached, r.slots, r.step, M);
}
#endif

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (knob::init()) return 2;        // every bad GR8_ value and unknown name at once (docs/ENV.md)
    pf_env_check();                    // strict GR8_PF_* choices (pf_env_check, prefill.cuh): a bad value exits before any work
#if G6_MODEL_FLASH
    {   // GR8_MOE_TOPK (model change, screen arm): unset = the model's top-k
        const int tk = (int)knob::moe_topk();
        if (tk < geom::TOPK)
            fprintf(stderr, "# GR8_MOE_TOPK=%d: routed experts per token cut %d -> %d, weights renormalized (screen arm)\n",
                    tk, geom::TOPK, tk);
    }
#elif G6_MODEL_DS41
    if (knob::moe_topk() != 8) die("GR8_MOE_TOPK is a Flash-model option: DeepSeek-V4.1 reads GR8_DS_MOE_TOPK");
#else
    if ((int)knob::moe_topk() != geom::TOPK) die("GR8_MOE_TOPK is a Flash-model option (this build is the GLM model)");
#endif
    if (knob::pf_router_split())
        die("GR8_PF_ROUTER_SPLIT needs g6m4's dedicated route-table fabric; m4sim does not simulate it");
    const DraftHeadI4 dhead = draft_head_i4_env();   // GR8_DRAFT_HEAD_I4 (rank.cuh), as g6m4: the MTP draft's INT4 head
    const bool mtp_last = mtp_lastrow_env();         // GR8_MTP_LASTROW (rank.cuh), as g6m4: draft steps route only last rows
    const int dhead2 = draft_head2_env();            // GR8_DRAFT_HEAD2 (rank.cuh), as g6m4: the two-stage draft head
    std::string packs;
    V2Src v2src;                        // --v2-dense: every rank's image from the exlr8 release (no packs)
    g6rt::CommonOpts co;                // every flag g6m4 takes too, parsed in engine_opts.h
    Plan plan;
    bool reuse = false;                 // --reuse-prefix: keep the caches of the rows a prompt shares with the previous one
    std::string serve;
    std::string mtp_dump;               // --mtp-dump PREFIX: rank 0 draft buffers of seq 0 (tools/m6/check_draft.py)
    bool s2mode = false;                // --s2: the prompts as sessions of one batched decode (DEC_S2)
    int minv = -1;                      // --minv B: the row-count sweep from prompt row B (header)
    std::string minv_s;                 // --minv-rows
#if G6_MODEL_FLASH
    bool spec_fixed = false;            // --spec-fixed: as g6m4
#endif
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) die("missing value for " + a); return std::string(argv[++i]); };
        std::string oerr;
        if (g6rt::common_arg(a, next, co, oerr)) { if (!oerr.empty()) die(oerr); continue; }
        if (a == "--packs") packs = next();
        else if (a == "--reuse-prefix")
        {
#if G6_MODEL_DS41
            die("--reuse-prefix: not supported for DS41 (the attention and index state is only valid for a request that starts at position 0)");
#endif
            reuse = true;
        }
        else if (a == "--mtp-dump") mtp_dump = next();
        else if (a == "--serve") serve = next();
        else if (a == "--s2") s2mode = true;
        else if (a == "--minv") minv = atoi(next().c_str());
        else if (a == "--minv-rows") minv_s = next();
#if G6_MODEL_FLASH
        else if (a == "--spec-fixed") spec_fixed = true;
#endif
        else die("unknown argument " + a);
    }
    // the shared flags, under the names the rest of this file uses
    const int cap = co.cap, top = co.top, pfrows = co.pfrows, lanes = co.lanes, nc = co.nc, mtp = co.mtp, MP = co.MP;
    const float temp = co.temp;
    const bool graph = co.graph, wide = co.wide, pfv2 = co.pfv2;
#if G6_MODEL_DS41
    const int pfw = (int)knob::test_ds41_m4_pfw();   // W-row chunk mode of the prompt loop below; W = GR8_DS_PREFILL_W
    if (pfw && (pfw <= MX || pfw != ds41_prefill_rowcap(DS41_TEXT(knob::ds_prefill_w()), MX))) die("GR8_TEST_DS41_M4_PFW=W needs MX < W = GR8_DS_PREFILL_W");
    const int pf_tail = ds41::br::parse_tail(DS41_TEXT(knob::ds_pf_tail()));
    if (pfw && pf_tail < 0) die(ds41::br::tail_error(DS41_TEXT(knob::ds_pf_tail())));
    ds41::br::l20_tail() = knob::ds_pf_l20_tail();   // GR8_DS_PF_L20_TAIL (L1)
    if (pfw && ds41::br::l20_tail()) fprintf(stderr, "# GR8_TEST_DS41_M4_PFW: GR8_DS_PF_L20_TAIL=1: layer 20 in the bounded replay\n");
    if (pfw && (graph || mtp || MP)) die("GR8_TEST_DS41_M4_PFW: eager only (no --graph, --mtp, --prefill)");
    if (pfw) fprintf(stderr, "# GR8_TEST_DS41_M4_PFW: W-row non-final prefill chunks of %d rows, bounded replay tail %d\n", pfw, pf_tail);
#endif
    bool adapt = co.adapt;              // Flash: --mtp turns it on unless --spec-fixed (below)
    const std::string &layers_s = co.layers_s, &levels_s = co.levels_s, &qo_man = co.qo_man, &qo_file = co.qo_file;
    std::vector<std::string>& prompts = co.prompts;
    v2src.dir = co.v2_dir; v2src.slices = co.v2_slices; v2src.widths = co.v2_widths; v2src.dense = co.v2_dense;
    v2src.trellis = co.v2_trellis; v2src.layout = co.v2_layout;
    if (co.n_gen) plan.n_gen = *co.n_gen;          // Plan owns these defaults; apply only what the command line set
    if (co.seed) plan.seed = *co.seed;
    if (co.chunk) plan.chunk = *co.chunk;
    if (co.top_p) plan.top_p = *co.top_p;
    if (co.rs) plan.rs = *co.rs;
    const bool release = !v2src.dense.empty();
    if (knob::kvb() == "fp8" && !release) die("GR8_KVB=fp8 needs --v2-dense: packs hold kv_b in BF16");   // #50: read by the release planner only
#if G6_MODEL_DS41
    if (packs.empty() == !release)      // DS41: --v2-dense RELEASE_DIR alone
#else
    if (packs.empty() == !release || (release && (v2src.dir.empty() || v2src.slices.empty() || v2src.widths.empty())))
#endif
        die("usage: m4sim --packs DIR | --v2 DIR --v2-slices DIR --v2-widths FILE --v2-dense DIR [--layers 0,3,40,77] [--prompt ids] [--gen 16] [--temp 0] [--seed 1234] [--cap 64]");
    if (!release && !v2src.layout.empty()) die("--layout needs --v2-dense (it places the release's pieces)");
#ifndef G6_RS_LOADER
    if (release) die("--v2-dense needs the Rust loader (scripts/build.sh links it when cargo is installed)");
#endif
    if (knob::dec_shared_scratch() && !pfv2) die("GR8_DEC_SHARED_SCRATCH=1 needs --pfv2");
    const std::vector<int> layers = parse_ints(layers_s);
    // the layers share one set of selected ids: after a step it holds the last full-index layer's, not the first layer's
    if (knob::dec_shared_scratch() && knob::test_idx_dump() && layers.size() > 1)
        die("GR8_TEST_IDX_DUMP with GR8_DEC_SHARED_SCRATCH=1 needs a single --layers layer");
    if (prompts.empty()) prompts.push_back(g6rt::DEFAULT_PROMPT);
    plan.inv_temp = g6rt::inv_temp(temp);
    if (const std::string e = g6rt::common_check(co, MX, plan.chunk); !e.empty()) die(e);   // the scheduler caps k at 7 whatever MX is
    // GR8_QA_SPLIT / GR8_IDXQ_SPLIT / GR8_MTP_SPLIT as g6m4 (rank.cuh QSplit); the gathers go over loopbacks here
    const int qs_mode = (int)knob::qa_split().value_or(0);
    const bool iq_split = knob::idxq_split().value_or(false), mtp_split = knob::mtp_split().value_or(false);
    if (mtp_split && !mtp) die("GR8_MTP_SPLIT=1 needs --mtp");
    const bool row_lines_on = knob::test_row_lines();
    std::vector<int> minv_rows;         // --minv: the row counts, in order
    if (minv >= 0)
    {
        if (mtp || s2mode || !serve.empty() || MP) die("--minv: no --mtp, --s2, --serve or --prefill");
        if (!minv_s.empty()) minv_rows = parse_ints(minv_s);
        else
        {
            for (int M = 1; M <= MX; ++M) minv_rows.push_back(M);
            for (int M = MX - 1; M >= 1; --M) minv_rows.push_back(M);
        }
        for (int M : minv_rows) if (M < 1 || M > MX) die("--minv-rows: each 1.." + std::to_string(MX));
    }
    else if (!minv_s.empty()) die("--minv-rows needs --minv");
    if (dhead.on && !mtp) die("GR8_DRAFT_HEAD_I4=1 needs --mtp");
    if (mtp_last && !mtp) die("GR8_MTP_LASTROW=1 needs --mtp");
    if (dhead2 && !mtp) die("GR8_DRAFT_HEAD2 needs --mtp");
    if (plan.rs && (s2mode || !mtp)) die("--spec-accept rejection needs --mtp, and not --s2");
#if G6_MODEL_FLASH
    // Flash: --mtp K is adaptive speculation (up to K drafts) unless --spec-fixed (as g6m4)
    if (spec_fixed && (adapt || !levels_s.empty() || !mtp)) die("--spec-fixed needs --mtp, and not --spec-adaptive / --spec-levels");
    if (mtp && !spec_fixed && !s2mode) adapt = true;
#endif
    if ((adapt || !levels_s.empty()) && (s2mode || !mtp || (!levels_s.empty() && !adapt))) die("--spec-adaptive needs --mtp, and not --s2; --spec-levels needs it");
    SpecLen spec;                       // --spec-adaptive (graphs are captured per row count on first use here)
    if (adapt)
    {
        std::vector<int> lv;
        if (levels_s.empty()) for (int k = 1; k <= mtp; ++k) lv.push_back(k);
        else lv = parse_ints(levels_s);
        for (int k : lv) if (k < 1 || k > mtp) die("--spec-levels: each level must be 1.." + std::to_string(mtp));
        spec.on = true;
        if (!spec.set_levels(lv)) die("--spec-levels: no level");
        spec.draft_round = 2.5;
        spec.draft_each = 2.1;
#if G6_MODEL_FLASH
        spec.flash_cost(NR);
#endif
    }
    if (nc < 0 || nc * NR > glue::TP_SORT) die("--top-p-cands must be 0.." + std::to_string(glue::TP_SORT / NR));
#ifdef DEC_S2
    if (s2mode && (!mtp || MP || !serve.empty() || prompts.size() > (size_t)S2N)) die("--s2 needs --mtp, no --prefill / --serve, at most 32 (S2N) --prompt");
#if G6_MODEL_FLASH
    // Flash sessions share steps only in g6m4 --serve (s2/flash_native.cuh: each its own KDA slots and ring)
    if (s2mode) die("--s2: the Flash model batches sessions in g6m4 --serve only");
#endif
#else
    if (s2mode) die("--s2 needs a DEC_S2 build");
#endif
    std::vector<Plan> plans;            // one sequence per --prompt
    std::vector<int> row_counts;
    for (const std::string& ps : prompts)
    {
        Plan p = plan;
        p.prompt = parse_ints(ps);
        if (p.prompt.empty()) die("empty prompt");
        if ((int)p.prompt.size() + p.n_gen + 2 * mtp > cap) die("prompt + gen (+ 2 x drafts) exceeds --cap");
        if (MP) { const int pr = pfrows < 0 ? (int)p.prompt.size() + pfrows : pfrows;   // --pf-rows -N: all rows but the last N
                  p.first = pr > 0 && pr < (int)p.prompt.size() - 1 ? pr : (int)p.prompt.size() - 1; }   // --pf-rows: the rest is teacher-forced through decode steps
        for (int M : plan_rows(p))
            if (std::find(row_counts.begin(), row_counts.end(), M) == row_counts.end()) row_counts.push_back(M);
        if (minv >= (int)p.prompt.size()) die("--minv B: B must be below every prompt's length");
        for (int M : minv_rows)
            if (std::find(row_counts.begin(), row_counts.end(), M) == row_counts.end()) row_counts.push_back(M);
        plans.push_back(p);
    }
    const int NL = (int)layers.size(), NC = 2 * NL + 1;
    int cp_step = 0;                    // --s2: GR8_CP_STEP_ROWS (s2/cp_rows.h), as g6m4; 0 = off
    bool cp_seg = false;                //       GR8_CP_STEP_SEG
    (void)cp_step; (void)cp_seg;
#if defined(G6_CP) && G6_CP
    // CP: GR8_CP=0|1 (default 1 in a CP build, 0 in the Flash build), GR8_CP_R (replicated prefix tokens, multiple of 64, default 0),
    // GR8_CP_S3=0|1 (default 1), GR8_CP_MMAX (CP fabric rows, default = the most rows of any step)
    const bool cp_on = knob::cp().value_or(!G6_MODEL_FLASH);   // Flash: off unless asked for
    const int cp_R = (int)knob::cp_r();
    const int cp_s3 = knob::cp_s3();
#if G6_MODEL_FLASH
    if (cp_on && s2mode) die("Flash GR8_CP: not with --s2");
    if (cp_on && MP)
        for (const auto& p : plans)
            if ((int)p.prompt.size() > cp_R) die("Flash --prefill with GR8_CP: a prompt longer than GR8_CP_R (the prefill runs below R only)");
#endif
    int cp_mmax = mtp + 1;
    for (int M : row_counts) cp_mmax = std::max(cp_mmax, M);
#if G6_MODEL_FLASH
    cp_mmax = MX;   // as g6m4: a CP step may carry any decode step's rows
#endif
#ifdef DEC_S2
    // --s2 + GR8_CP_STEP_ROWS=n: as g6m4, the rounds whose step runs past R take at most n rows (s2/cp_rows.h) and the CP
    // loopback is sized for n. (An --s2 run's sessions stay below GR8_S2_BELOW <= R, so here the cap never engages.)
    if (s2mode)
    {
        // n is at least the rows of a solo or prompt step past R, and the widest S2 step caps it
        const int full = std::min(MX, std::max((int)plans.size() * (mtp + 1), plan.chunk));
        std::string ce;
        cp_step = g6s2::cp_step_rows(knob::cp_step_rows(), cp_mmax, full, &ce);
        if (cp_step < 0) die(ce);
        cp_seg = knob::cp_step_seg();
        if (cp_seg && !cp_step) die("GR8_CP_STEP_SEG=1 needs GR8_CP_STEP_ROWS");
        cp_mmax = std::max(cp_mmax, cp_step);
    }
#endif
    if (const auto v = knob::cp_mmax()) cp_mmax = std::max(cp_mmax, (int)*v);
    if (cp_R < 0 || cp_R % 64) die("GR8_CP_R must be a multiple of 64");
    // GR8_CP_R2 (as g6m4: every step past it runs the CP block): GR8_TEST_S2_XLIST runs its sequences at it
    const int cp_R2 = (int)knob::cp_r2().value_or(0);
    if (cp_R2 && (cp_R2 < 64 || cp_R2 % 64 || cp_R2 >= cp_R || !cp_on || !knob::test_s2_xlist()))
        die("GR8_CP_R2 must be a multiple of 64 below GR8_CP_R, with GR8_CP on and GR8_TEST_S2_XLIST (the runs it lays out)");
    g6::CpColls cp_colls;
    {
        std::vector<bool> full, attn;   // attn: the layers with an attention block (Flash: not the KDA layers)
        for (int l : layers) { full.push_back(cp_full_index(l)); attn.push_back(cp_attn_layer(l)); }
        cp_colls.make(full, NR, cp_mmax, attn);
    }
    g6::VLayout cp_L;
    cp_L.make(NR, cp_colls.cap, cp_colls.dst_k);
    std::vector<char*> cp_send(NR), cp_recv(NR);
    std::vector<unsigned long long*> cp_bell(NR);
    if (cp_on)
        for (int r = 0; r < NR; ++r)
        {
            cp_send[r] = dmalloc<char>(cp_L.send_bytes());
            cp_recv[r] = dmalloc<char>(cp_L.recv_bytes());
            cp_bell[r] = dmalloc<unsigned long long>(cp_colls.ncoll());
        }
    if (cp_on) fprintf(stderr, "# GR8_CP loopback: %d collectives, mmax %d, %.3f GB per rank\n", cp_colls.ncoll(), cp_mmax,
                       (cp_L.send_bytes() + cp_L.recv_bytes()) / 1e9);
#endif
    // --s2 on a CP build (GR8_CP on): S2 below R. Every session's run <= GR8_S2_BELOW rows (default GR8_CP_R,
    // multiple of 64, <= GR8_CP_R), on the CP binding as built. GR8_TEST_S2_RUNS, GR8_TEST_S2_PAGES or the default layout grant the runs
    int s2_below = 0;
#if defined(G6_CP) && G6_CP
    if (s2mode && cp_on)
    {
        s2_below = (int)knob::s2_below().value_or(cp_R);
        if (s2_below < 64 || s2_below % 64 || s2_below > cp_R) die("--s2 with GR8_CP: GR8_S2_BELOW (default GR8_CP_R) must be 64..GR8_CP_R, a multiple of 64");
        fprintf(stderr, "# s2 below R: runs of at most %d rows, GR8_CP_R %d\n", s2_below, cp_R);
    }
#endif
    G6RT_CK(bind::init());
    pf_prof().on = knob::pf_prof() == 1;   // the event form (2) is g6m4's

    // ---- loopback fabric
#if G6_MODEL_DS41
    const size_t stride = ((size_t)std::max(MX, pfw) * HID * 2 + 8 + 255) / 256 * 256;   // GR8_TEST_DS41_M4_PFW: a W-row chunk's layer exchange
#else
    const size_t stride = ((size_t)MX * HID * 2 + 8 + 255) / 256 * 256;
#endif
    char* recv = dmalloc<char>(2 * (size_t)NC * NR * stride);
    u64* stepp = dmalloc<u64>(1);
    unsigned* err = dmalloc<unsigned>(1);
    unsigned long long* doorbell = dmalloc<unsigned long long>(NC);

    // ---- packs -> device tensors (shared across ranks by sha256) -> models
    cudaStream_t st;
    G6RT_CK(cudaStreamCreate(&st));
    StepIn* in = dmalloc<StepIn>(1);
    StepOut* out = dmalloc<StepOut>(NR);
    std::vector<g6::Pack> pack(NR);
    std::vector<Model> R(NR);           // sized once: the attention bindings must not move
    DevStore store;
#ifdef G6_RS_LOADER
    PlanStore pstore;
    pstore.plans.resize(NR);
#endif
    // rank r's pack (or, with --v2-dense, its planned image)
    auto rload = [&](int r) {
#ifdef G6_RS_LOADER
        if (release) { pstore.plans[r] = rs_plan_release(pack[r], r, v2src); return; }
#endif
        load_pack(pack[r], packs + "/rank" + std::to_string(r) + ".manifest.json", packs + "/rank" + std::to_string(r) + ".pack", r);
    };
    // rank r's tensors, with the FP8 copies of its dense trellis matrices for prefill (dtr_find.h), made once
    std::vector<Find> rfinds(NR);
    auto rfind = [&](int r) -> const Find& {
        if (rfinds[r]) return rfinds[r];
        Find base = pack_find(pack[r], store);
#ifdef G6_RS_LOADER
        if (release) base = plan_find(pack[r], pstore, r);
#endif
        rfinds[r] = dtr_overlay(base, MP > 0, st, r);
        return rfinds[r];
    };
    Loop loop{}, loop_pf{};
    unsigned long long* xt_dev[NR] = {};   // GR8_XTRACE GPU records per simulated rank (null = off)
    std::vector<Prefill> PF(NR), PF2(NR);                // PF2: the second lane (--pf-lanes 2), its own loopback region
    const bool pf_rs = knob::pf_rs();                // reduce-scatter form (prefill.cuh)
    const int pf_own = (int)knob::pf_own();          // 1: row-owner projections, 2: + index (prefill.cuh)
    const bool pf_qo = MP && pf_own == 3;                                        // 3: row-owner QO attention (QO-INTEGRATION.md)
    const bool pf_qp = MP && pf_own == 4;                                        // 4: pair-owner QO attention (TP4, qp.cuh)
    if (pf_qp && NR != 4) die("GR8_PF_OWN=4 is TP4 only (G6_NR=4)");
#if G6_NR == 4
    std::vector<std::vector<QpW>> qpw(NR, std::vector<QpW>(layers.size()));   // pf_qp: per rank, assembled from the packs
    const std::vector<char> qpl = pf_qp ? pf_qp_mask(layers) : std::vector<char>(layers.size(), 0);
    const int qp_roll_s = (int)knob::pf_qp_roll();   // rolling pack: 0 or 2..4
    const bool qp_roll_ser = knob::pf_qp_roll_ser();
    if (qp_roll_s && !pf_qp) die("GR8_PF_QP_ROLL needs GR8_PF_OWN=4 and --prefill");
    std::vector<QpRoll*> qp_roll(NR, nullptr);
#endif
    std::vector<QoW> qow;                                                       // pf_qo: full-head weights per model layer
    g6::Pack qo_pack;                                                           // --qo-pack (else assembled from the six packs)
    if ((qo_man.empty()) != (qo_file.empty())) die("--qo-manifest and --qo-pack go together");
    const int NCP = pf_rs ? 5 : 2;
    const size_t stride_pf = (pf_slot_bytes(MP, pf_rs, NR) + 8 + 255) / 256 * 256;
    char* recv_pf = MP ? dmalloc<char>(2 * (size_t)NCP * NR * stride_pf) : nullptr;
    u64* stepp_pf = dmalloc<u64>(1);
    unsigned long long* doorbell_pf = dmalloc<unsigned long long>(NCP);
    if (lanes != 1 && lanes != 2) die("--pf-lanes must be 1 or 2");
    const bool two = MP && lanes == 2;
    char* recv_pf2 = two ? dmalloc<char>(2 * (size_t)NCP * NR * stride_pf) : nullptr;
    u64* stepp_pf2 = dmalloc<u64>(1);
    unsigned long long* doorbell_pf2 = dmalloc<unsigned long long>(NCP);
    Loop loop_pf2{};
    // MTP draft pass: a third loopback region (3 collectives, decode-sized slots), its own step cell and step blocks
    const int NCD = 3;
    char* recv_d = mtp ? dmalloc<char>(2 * (size_t)NCD * NR * stride) : nullptr;
    u64* stepp_d = dmalloc<u64>(1);
    unsigned long long* doorbell_d = dmalloc<unsigned long long>(NCD);
    StepIn* in_d = dmalloc<StepIn>(1);
    StepOut* out_d = dmalloc<StepOut>(NR);
    std::vector<Draft> DR(mtp ? NR : 0);
    std::vector<DraftPrefill> DQ(mtp && MP ? NR : 0);
    Loop loop_d{};
    if (pf_qo)                          // the full-head weights need every rank's slices: load the six packs first
    {
        for (int r = 0; r < NR; ++r) rload(r);
        std::vector<Find> finds;
        for (int r = 0; r < NR; ++r) finds.push_back(rfind(r));
        if (!qo_man.empty()) load_pack(qo_pack, qo_man, qo_file, 0);
        const Find qfind = pack_find(qo_pack, store);
        for (int l : layers)
        {
            QoW w;
            if (!qo_man.empty()) { if (!qo_from_pack(qfind, l, w)) die("--qo-pack has no full-head tensors for layer " + std::to_string(l)); }
            else w = qo_from_ranks(finds, l);
            qow.push_back(w);
        }
        fprintf(stderr, "# GR8_PF_OWN=3: full-head q_b / o_proj / UK / UV for %zu layers\n", qow.size());
    }
#if G6_NR == 4
    if (pf_qp)                          // the pair weights need both pair members' slices: load the four packs first
    {
        for (int r = 0; r < NR; ++r) rload(r);
        std::vector<Find> finds;
        for (int r = 0; r < NR; ++r) finds.push_back(rfind(r));
        int n = 0;
        for (size_t k = 0; k < layers.size(); ++k)
        {
            if (!qpl[k]) continue;
            if (!qp_roll_s) for (int r = 0; r < NR; ++r) qpw[r][k] = qp_from_ranks(finds, r, layers[k]);
            ++n;
        }
        if (qp_roll_s)                  // S slots per rank, built from the pair members' slices during the prefill
            for (int r = 0; r < NR; ++r) qp_roll[r] = qp_roll_new(qp_roll_s, qp_roll_ser, finds, r, layers, qpl, qpw[r]);
        fprintf(stderr, "# GR8_PF_OWN=4: pair q_b / o_proj / UK / UV for %d of %zu layers (GR8_PF_QP_LAYERS), assembled from the packs%s\n",
                n, layers.size(), qp_roll_s ? " (rolling)" : "");
    }
#endif
    // GR8_QA_SPLIT / GR8_IDXQ_SPLIT (main) and GR8_MTP_SPLIT (draft): each model's gather fabric as a loopback (k_deliver),
    // made once its model is built (the plan sizes it): every rank's own send region, one shared recv region
    struct QsLoop
    {
        Loop l{};
        unsigned long long* bell = nullptr;
    };
    const long long spin_cyc = g6::spin_timeout_cyc(knob::spin_timeout_s().value_or(0), G6_SPIN_TIMEOUT_CYC);
    QsLoop qsl, qsl_d;
    auto qs_loop_attach = [&](Model& mm, QsLoop& L, const u64* sp) {
        if (!mm.qs.on()) return;
        const int n = mm.qs.ncoll();
        if (!L.bell)
        {
            L.l.stride = (qs_slot_bytes(mm) + 8 + 255) / 256 * 256;
            L.l.recv = dmalloc<char>(2 * (size_t)n * NR * L.l.stride);
            L.l.stepp = sp; L.l.ncoll = n;
            L.bell = dmalloc<unsigned long long>(n);
        }
        g6::FabricDev g{};
        g.send = dmalloc<char>(2 * (size_t)n * L.l.stride);
        g.recv = L.l.recv; g.doorbell = L.bell; g.error = err;
        g.rank = mm.rank; g.nr = NR; g.ncoll = n; g.stride = L.l.stride;
        g.spin_cyc = spin_cyc;
        qs_attach(mm, g, err);
        L.l.send[mm.rank] = g.send;
    };
    for (int r = 0; r < NR; ++r)
    {
        if (!pf_qo && !pf_qp) rload(r);
        g6::FabricDev f{};
        f.send = dmalloc<char>(2 * (size_t)NC * stride);
        f.recv = recv; f.doorbell = doorbell; f.error = err;
        f.rank = r; f.nr = NR; f.ncoll = NC; f.stride = stride;
        f.spin_cyc = spin_cyc;
        f.xt = g6::xt_alloc(NC);        // GR8_XTRACE=1: stage-0 GPU stamps on the decode fabric (xtrace.h); null = off
        xt_dev[r] = f.xt;
        R[r].wide = wide;
#if defined(G6_CP) && G6_CP
        R[r].cp.on = cp_on; R[r].cp.R = cp_R; R[r].cp.R2 = cp_R2; R[r].cp.s3 = cp_s3; R[r].cp.colls = cp_colls;
        // only GR8_TEST_S2_XLIST's sequences take GR8_CP_R2, and they are every prefill (GR8_TEST_S2_SHRINK_AT: after it)
        R[r].cp.pf_R = knob::test_s2_shrink_at() ? 0 : cp_R2;
#endif
#ifdef DEC_S2
        if (s2mode && s2_below) R[r].s2_below = s2_below;       // CP: S2 below R on the CP binding as built
        else if (s2mode) R[r].s2_pool_slots = (int)prompts.size();       // the layers' own bindings hold the S2 pool
        if (s2mode && !s2_below && knob::test_s2_pool()) R[r].s2_pool_pages = (int)*knob::test_s2_pool();   // pool pages (variable runs)
#endif
        R[r].qs.mode = qs_mode; R[r].qs.iq = iq_split;
#if G6_MODEL_FLASH
        if (mtp) R[r].kda_ring = mtp + 1;   // KDA state slots for the verify ring
#endif
        build(R[r], r, layers, rfind(r), cap, f, stepp, st, pf_attn_rows(MP));
        qs_loop_attach(R[r], qsl, stepp);
#if defined(G6_CP) && G6_CP
        if (cp_on)
            for (int c = 0; c < cp_colls.ncoll(); ++c)
            {
                g6::VSlotDev v = cp_L.vslot(c, r, cp_send[r], cp_recv[r], cp_bell[r], err);
                v.spin_cyc = spin_cyc;   // GR8_SPIN_TIMEOUT_S honored in the simulator too
                R[r].cp.vs.push_back(v);
            }
        if (cp_on && MP && !G6_MODEL_FLASH) cp_pf_alloc(R[r], st);     // step 4: prefill staging pools (Flash: none, it prefills below R)
#endif
        R[r].graph = graph; R[r].in = in; R[r].out = out + r;
        loop.send[r] = f.send;
        if (MP)
        {
            g6::FabricDev fp = f;
            fp.xt = nullptr;
            fp.send = dmalloc<char>(2 * (size_t)NCP * stride_pf);
            fp.recv = recv_pf; fp.doorbell = doorbell_pf; fp.ncoll = NCP; fp.stride = stride_pf;
            PF[r].v2 = pfv2;
            PF[r].loop = PF2[r].loop = true;
            PF[r].own = PF2[r].own = pf_own >= 1;
            PF[r].ownix = PF2[r].ownix = pf_own == 2 || pf_qp;
            PF[r].qo = PF2[r].qo = pf_qo;
            PF[r].qow = PF2[r].qow = &qow;
#if G6_NR == 4
            PF[r].qp = PF2[r].qp = pf_qp;
            PF[r].qpw = PF2[r].qpw = &qpw[r];
            PF[r].qpl = PF2[r].qpl = qpl;
            PF[r].roll = PF2[r].roll = qp_roll[r];
#endif
            PF[r].attn_rows = pf_attn_rows(MP);
            build_prefill(PF[r], R[r], rfind(r), MP, fp, stepp_pf, st);
            loop_pf.send[r] = fp.send;
            if (two)
            {
                g6::FabricDev f2 = fp;
                f2.send = dmalloc<char>(2 * (size_t)NCP * stride_pf);
                f2.recv = recv_pf2; f2.doorbell = doorbell_pf2;
                PF2[r].attn_rows = pf_attn_rows(MP);
                build_prefill(PF2[r], R[r], rfind(r), MP, f2, stepp_pf2, st, &PF[r]);
                loop_pf2.send[r] = f2.send;
            }
        }
        if (mtp)
        {
            g6::FabricDev fd = f;
            fd.xt = nullptr;
            fd.send = dmalloc<char>(2 * (size_t)NCD * stride);
            fd.recv = recv_d; fd.doorbell = doorbell_d; fd.ncoll = NCD;
#ifdef DEC_S2
            if (s2mode && s2_below) DR[r].d.s2_below = s2_below;
            else if (s2mode) DR[r].d.s2_pool_slots = (int)prompts.size();
            if (s2mode && !s2_below && knob::test_s2_pool()) DR[r].d.s2_pool_pages = (int)*knob::test_s2_pool();
#endif
            if (mtp_split) { DR[r].d.qs.mode = mtp_last ? 2 : 1; DR[r].d.qs.iq = true; DR[r].d.qs.eh = true; }   // as g6m4
            build_draft(DR[r], R[r], rfind(r), cap, fd, stepp_d, st, MP ? pf_attn_rows(MP) : MX);
            qs_loop_attach(DR[r].d, qsl_d, stepp_d);
            build_draft_head_i4(DR[r], dhead, st);
            build_draft_head2(DR[r], dhead2, st);
            DR[r].d.route_last = mtp_last;
            DR[r].d.graph = graph; DR[r].d.in = in_d; DR[r].d.out = out_d + r;
            loop_d.send[r] = fd.send;
            if (MP) DQ[r].P.attn_rows = pf_attn_rows(MP);   // DQ is empty without --prefill (was an out-of-bounds write)
            if (MP) build_draft_prefill(DQ[r], DR[r], rfind(r), MP, PF[r].f, pfv2, st, &PF[r]);
        }
        G6RT_CK(cudaStreamSynchronize(st));
    }
    for (Model& m : R) { m.nc = nc; m.rs = plan.rs; }   // before any capture: the head kernels take them by value
#if G6_MODEL_DS41
    // GR8_DS_RELAXED_ACCEPT (GPU check of the relaxed head kernels; unset = the exact head): m4sim runs no DSpark round, so a greedy
    // row m of a multi-row step takes row m + 1's input token as its draft (k_head_local_rx / k_head_relax, rank.cuh)
    if (const char* v = DS41_TEXT(knob::ds_relaxed_accept()); v && *v)
    {
        const ds41::dsp::Knobs k = ds41::dsp::parse_knobs([](const char* n) { return strcmp(n, "GR8_DS_RELAXED_ACCEPT") ? nullptr : DS41_TEXT(knob::ds_relaxed_accept()); });
        if (!k.err.empty()) die(k.err);
        if (k.relax_topp > 0 && nc == 0) die("GR8_DS_RELAXED_ACCEPT topp:P needs --top-p-cands > 0");
        if (k.relaxed)
            for (Model& m : R)
            {
                m.rx.on = 1;
                m.rx.log_ratio = k.relax_ratio > 0 ? (float)std::log(k.relax_ratio) : -INFINITY;
                m.rx.topp = (float)k.relax_topp;
            }
        if (k.relaxed) fprintf(stderr, "# GR8_DS_RELAXED_ACCEPT on ratio %g topp %g (not exact)\n", k.relax_ratio, k.relax_topp);
    }
#endif
    for (Draft& D : DR) D.d.nc = nc;
    // GR8_RT_STORE (header): before any prepare, which copies the bindings' arguments into the replay entries
    std::vector<std::unique_ptr<RtTier>> rt(NR);
    int rt_q = 0;                       // release: the slot the sequence's records are in (GR8_TEST_RT_ADOPT_SLOT moves them)
    // one sequence on the layers' own tables (the CP map as built, or GR8_TEST_S2_XLIST's): read them before each spill.
    // Rows below `committed` are written; the next step or chunk writes rows below `end` (release: their local pages)
    std::function<void(int committed)> rt_shrink_at;   // GR8_TEST_S2_SHRINK_AT (set with the xlist gate below)
    auto rt_spill_all = [&](int committed, int end) {
        if (!rt[0]) return;
        if (rt_shrink_at) rt_shrink_at(committed);
        for (Model& m : R)
        {
            std::vector<int> map(m.layers[0].ab.args.table_size);
            G6RT_CK(cudaStreamSynchronize(st));
            if (!rt[m.rank]->local)
                G6RT_CK(cudaMemcpy(map.data(), m.layers[0].ab.args.block_table, map.size() * sizeof(int), cudaMemcpyDeviceToHost));
            rt_spill(m, *rt[m.rank], map, committed, rt_q, st);
            rt_ensure(m, *rt[m.rank], rt_q, end, st);
        }
    };
    if (const std::optional<std::string>& rs = knob::rt_store())
    {
#if defined(G6_CP) && G6_CP
        const int local = (int)knob::rt_local();
        // --reuse-prefix with release: a sequence that continues the last keeps its records (rt_trim), as g6m4 adopts a
        // retained run's
        if (!cp_on || s2mode || (reuse && local <= 0) || !serve.empty() || minv >= 0)
            die("GR8_RT_STORE needs GR8_CP on, and no --s2, --serve or --minv; --reuse-prefix only with GR8_RT_LOCAL");
        const int L = (int)knob::rt_l().value_or(cp_R);
        const int S = (int)knob::rt_pool().value_or(local > 0 ? MX * 2048 : 4096);   // release: one sequence's step
        const bool poison = knob::test_rt_poison();
        const bool int4 = rt_fmt_int4();
        const bool check = knob::rt_check();
        if (local < 0 || (local && knob::test_kv_hash())) die("GR8_RT_LOCAL: a page count >= 0, and no GR8_TEST_KV_HASH (it reads the local pages)");
        // the model set: where the weights come from and which layers run
        const std::string src = packs + "|" + v2src.dense + "|" + v2src.dir + "|" + v2src.widths + "|" + layers_s;
        char model[17];
        snprintf(model, sizeof model, "%016llx", (unsigned long long)fnv(0xcbf29ce484222325ull, src.data(), src.size()));
        const std::string tag = "R" + std::to_string(cp_R) + "-L" + std::to_string(L) + "-nr" + std::to_string(NR) + "-" + g6kv::NAME +
                                rt_fmt_name(int4) + "-" + model;
        const std::string layout = "R=" + std::to_string(cp_R) + " L=" + std::to_string(L) + " nr=" + std::to_string(NR) + " row=" + g6kv::NAME +
                                   rt_fmt_layout(int4) + " model=" + model;
        for (Model& m : R)
            rt[m.rank] = rt_build(m, *rs, "m4sim-rt-" + tag + (local ? "-rel" : ""), layout + (local ? " released" : ""), L, S, local, 0, MX, poison,
                                  int4, check, st);
        // GR8_TEST_CP_PF_NET: the fill stages each rank's released pages, as g6m4's cp_pf_begin
        if (local)
            for (Model& m : R)
            {
                RtTier* t = rt[m.rank].get();
                m.cp.rt_stage = [t, &rt_q](int i, int start, char* pool, size_t ixoff, cudaStream_t s) { rt_pf_stage(*t, rt_q, i, start, {{pool, ixoff}}, s); };
            }
#else
        (void)rs;
        die("GR8_RT_STORE needs a G6_CP build");
#endif
    }
#ifdef DEC_S2
    S2In* in_s2 = dmalloc<S2In>(1);     // --s2: the step's session layout, target and draft steps
    S2In* in_s2d = dmalloc<S2In>(1);
    if (s2mode)
    {
        for (Model& m : R) { s2_init(m, (int)plans.size(), st); m.s2->in = in_s2; }
        for (Draft& D : DR) { s2_init(D.d, (int)plans.size(), st); D.d.s2->in = in_s2d; }
        // GR8_TEST_S2_RUNS=b:p,b:p,..: slot q's run (base page, pages) on every model (variable runs; default: q x run, full run)
        if (const std::optional<std::string>& e = knob::test_s2_runs())
        {
            std::string r = *e;
            for (char& c : r) if (c == ':') c = ',';
            const std::vector<int> v = parse_ints(r);
            if (v.size() % 2 || (int)v.size() / 2 > (int)plans.size()) die("GR8_TEST_S2_RUNS: base:pages per slot");
            for (size_t k = 0; k + 1 < v.size(); k += 2)
            {
                for (Model& m : R) s2_set_pages(m, (int)k / 2, s2_run_list(v[k], v[k + 1]));
                for (Draft& D : DR) s2_set_pages(D.d, (int)k / 2, s2_run_list(v[k], v[k + 1]));
            }
        }
        // GR8_TEST_S2_PAGES=seed[,pages]: slot q's run = `pages` (default run_pages) pages of a seeded shuffle of the pool, from
        // position q x pages, on every model: scattered, non-contiguous lists. Output must equal the default layout's.
        if (const auto& e = knob::test_s2_pages())
        {
            const std::vector<int> v(e->begin(), e->end());
            int pool = R[0].s2->pool_pages, run = R[0].s2->run_pages;
            for (const Draft& D : DR) { pool = std::min(pool, D.d.s2->pool_pages); run = std::min(run, D.d.s2->run_pages); }
            const int n = v.size() > 1 ? v[1] : run;
            if (v.empty() || v.size() > 2 || n < 1 || n > run || (int64_t)n * (int64_t)plans.size() > pool)
                die("GR8_TEST_S2_PAGES=seed[,pages]: slots x pages must fit the pool, pages <= the run size");
            std::vector<int> perm = s2_run_list(0, pool);
            uint64_t x = (uint64_t)v[0] * 0x9E3779B97F4A7C15ull + 1;
            for (int i = pool - 1; i > 0; --i)        // Fisher-Yates on splitmix64, so every platform draws the same lists
            {
                uint64_t z = (x += 0x9E3779B97F4A7C15ull);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
                std::swap(perm[i], perm[z % (uint64_t)(i + 1)]);
            }
            for (int q = 0; q < (int)plans.size(); ++q)
            {
                const std::vector<int> list(perm.begin() + (size_t)q * n, perm.begin() + (size_t)(q + 1) * n);
                for (Model& m : R) s2_set_pages(m, q, list);
                for (Draft& D : DR) s2_set_pages(D.d, q, list);
            }
            fprintf(stderr, "# s2: GR8_TEST_S2_PAGES seed %d: %d shuffled pages per slot of a pool of %d\n", v[0], n, pool);
        }
        if (knob::test_s2_grow_pool() && (knob::test_s2_runs() || knob::test_s2_pages())) die("GR8_TEST_S2_GROW_POOL takes the runs from its own pool: no GR8_TEST_S2_RUNS / GR8_TEST_S2_PAGES");
    }
#endif
    // Gate: DEC_S2 CP build, --prefill, no --s2: GR8_TEST_S2_PFBASE=B[,pages] runs every sequence as one session
    // at base page B below R: tables B + i (s2_solo_pages, main and draft), staged prefill index keys through them
    // (Model::s2_pf_table), StepIn::page_bound = the pool's pages, and s2_reset_pages clears the run. Stdout must equal
    // the run at B = 0.
    // GR8_TEST_S2_PFPOISON=1: fill every cache with 0x3c bytes first, so a read outside the run changes the output.
    int pf_base = 0;
    int pf_xlist = 0;            // GR8_TEST_S2_XLIST: the shuffled two-class list every sequence runs on (past R)
    std::vector<int> pf_xlist_pages;
    // GR8_TEST_S2_SHRINK_AT: the run's list and R now, whether it shrank this sequence, and the drafter's pages it takes
    const int shrink_at = (int)knob::test_s2_shrink_at().value_or(0);
    std::vector<int> xl_now, xl_spare;
    int xl_rp = 0;
    bool xl_shrunk = false;
#if defined(DEC_S2) && defined(G6_CP) && G6_CP
    int pf_pages = 0;
    if (const auto& e = knob::test_s2_pfbase())
    {
        const std::vector<int> v(e->begin(), e->end());
        if (s2mode || !cp_on || !MP || v.empty() || v.size() > 2 || v[0] < 0) die("GR8_TEST_S2_PFBASE=B[,pages]: needs GR8_CP on, --prefill, no --s2");
        pf_base = v[0];
        const int below = (int)knob::s2_below().value_or(cp_R);
        if (below < 64 || below % 64 || below > cp_R) die("GR8_TEST_S2_PFBASE: GR8_S2_BELOW (default GR8_CP_R) must be 64..GR8_CP_R, a multiple of 64");
        for (Model& m : R) { m.s2_below = below; s2_init(m, 1, st); }
        for (Draft& D : DR) { D.d.s2_below = below; s2_init(D.d, 1, st); }
        pf_pages = v.size() > 1 ? v[1] : std::min(R[0].s2->run_pages, R[0].s2->pool_pages - pf_base);
        for (const Draft& D : DR) if (v.size() < 2) pf_pages = std::min(pf_pages, D.d.s2->pool_pages - pf_base);
        if (knob::test_s2_pfpoison())
        {
            auto poison = [&](Model& m) {
                for (const Layer& y : m.layers)
                {
                    const G6Attn& a = y.ab.args;
                    G6RT_CK(cudaMemsetAsync(a.mla_cache, 0x3c, (size_t)a.page_count * 64 * g6kv::ROW, st));
                    if (a.index_cache) G6RT_CK(cudaMemsetAsync(a.index_cache, 0x3c, (size_t)a.page_count * 64 * g6kv::IDX_ROW, st));
                }
            };
            for (Model& m : R) poison(m);
            for (Draft& D : DR) poison(D.d);
        }
        // GR8_TEST_S2_PFNOFIX=1 (negative control): tables at B but staged index keys at logical pages, from page 0; must differ
        const bool ixt = !knob::test_s2_pfnofix();
        for (Model& m : R) { s2_solo_pages(m, s2_run_list(pf_base, pf_pages)); m.s2on = false; m.s2_pf_table = ixt; }
        for (Draft& D : DR) { s2_solo_pages(D.d, s2_run_list(pf_base, pf_pages)); D.d.s2on = false; D.d.s2_pf_table = ixt; }
        G6RT_CK(cudaStreamSynchronize(st));
        fprintf(stderr, "# s2 base-page gate: every sequence at base page %d, run of %d pages (main pool %d pages)%s%s\n", pf_base, pf_pages,
                R[0].s2->pool_pages, knob::test_s2_pfpoison() ? ", caches poisoned 0x3c" : "", ixt ? "" : ", NOFIX");
    }
    // Gate: DEC_S2 CP build, --prefill, no --s2: GR8_TEST_S2_XLIST=seed[,pages] runs every sequence as one session past R on
    // a shuffled page list of the pool's two classes (the prefix and the run's shard below place, the drafter's tail
    // copy above it): the tables become the run's CP map (s2_solo_cp_pages, main and draft), StepIn::page_bound = the
    // pool's pages, and s2_reset_pages clears the run between sequences. Stdout must equal the run on the tables as
    // built (the same build without GR8_TEST_S2_XLIST). GR8_TEST_S2_PFPOISON works as for the base-page gate. With GR8_CP_R2
    // the run takes that R (its prefix, prefill staging and rows-tier start) on the bindings GR8_CP_R lays out: stdout must
    // equal the same gate with GR8_CP_R set to that value and no GR8_CP_R2.
    if (const auto& e = knob::test_s2_xlist())
    {
        const std::vector<int> v(e->begin(), e->end());
        if (s2mode || !cp_on || !MP || v.empty() || v.size() > 2) die("GR8_TEST_S2_XLIST=seed[,pages]: needs GR8_CP on, --prefill, no --s2");
        pf_xlist = v[0];
        for (Model& m : R) { m.s2_below = cp_R; s2_init(m, 1, st); m.s2on = false; }
        for (Draft& D : DR) { D.d.s2_below = cp_R; s2_init(D.d, 1, st); D.d.s2on = false; }
        // the classes: place = the main pool's pages (every rank model has the same), most = the drafter's
        int place = R[0].s2->pool_pages, most = DR[0].d.s2->pool_pages;
        for (const Model& m : R) place = std::min(place, m.s2->pool_pages);
        for (const Draft& D : DR) most = std::max(most, D.d.s2->pool_pages);
        const int rp = (cp_R2 && !shrink_at ? cp_R2 : cp_R) / 64;   // the run's R (with GR8_TEST_S2_SHRINK_AT, until the shrink)
        const int n = v.size() > 1 ? v[1] : std::min(most, rp + (place - rp) * g6nr::NR);
        // GR8_RT_LOCAL: the release layout (s2.cuh S2Model::rt_window): the prefix, the window, then the drafter's whole tail
        const int win = rt[0] ? rt[0]->local : 0;
        if (win && rt[0]->L != cp_R) die("GR8_TEST_S2_XLIST with GR8_RT_LOCAL needs GR8_RT_L = GR8_CP_R");
        const int shard = win ? win : (n - rp + g6nr::NR - 1) / g6nr::NR;
        const int high = win ? n - rp : n - rp - shard;
        if (n <= rp || rp + shard > place || high > most - place)
            die("GR8_TEST_S2_XLIST: pages must leave the run's prefix and shard below place");
        for (const Plan& p : plans)
            if ((int)p.prompt.size() + p.n_gen > n * 64)
                die("GR8_TEST_S2_XLIST: a sequence needs more than its run's pages; pass a larger pages or a longer GR8_CP_R build");
        // a seeded shuffle of each class (splitmix64, as GR8_TEST_S2_PAGES): the run's pages may sit anywhere in them
        auto shuffle = [](std::vector<int> v, uint64_t x) {
            for (int i = (int)v.size() - 1; i > 0; --i)
            {
                uint64_t z = (x += 0x9E3779B97F4A7C15ull);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
                std::swap(v[i], v[z % (uint64_t)(i + 1)]);
            }
            return v;
        };
        std::vector<int> low = shuffle(s2_run_list(0, place), (uint64_t)pf_xlist * 0x9E3779B97F4A7C15ull + 1),
                          hi = shuffle(s2_run_list(place, most - place), (uint64_t)pf_xlist * 0x9E3779B97F4A7C15ull + 0x517CC1B727220A95ull);
        pf_xlist_pages.insert(pf_xlist_pages.end(), low.begin(), low.begin() + (rp + shard));
        pf_xlist_pages.insert(pf_xlist_pages.end(), hi.begin(), hi.begin() + high);
        xl_spare.assign(hi.begin() + high, hi.end());   // the drafter's pages a shrink takes
        if (knob::test_s2_pfpoison())
        {
            auto poison = [&](Model& m) {
                for (const Layer& y : m.layers)
                {
                    const G6Attn& a = y.ab.args;
                    G6RT_CK(cudaMemsetAsync(a.mla_cache, 0x3c, (size_t)a.page_count * 64 * g6kv::ROW, st));
                    if (a.index_cache) G6RT_CK(cudaMemsetAsync(a.index_cache, 0x3c, (size_t)a.page_count * 64 * g6kv::IDX_ROW, st));
                }
            };
            for (Model& m : R) poison(m);
            for (Draft& D : DR) poison(D.d);
        }
        if (win)
        {
            for (Model& m : R)
            {
                m.s2->rt_window = win;
                RtTier* t = rt[m.rank].get();
                m.s2->rt_tail = [t](const std::vector<int>& list) { return rt_tail_of(*t, list); };
            }
            for (Draft& D : DR) D.d.s2->rt_window = win;
        }
        for (Model& m : R) s2_solo_cp_pages(m, pf_xlist_pages, most, rp);
        for (Draft& D : DR) s2_solo_cp_pages(D.d, pf_xlist_pages, most, rp);
        xl_now = pf_xlist_pages; xl_rp = rp;
        // GR8_TEST_S2_SHRINK_AT: the run takes GR8_CP_R2 as g6m4's shrink hook does it (the drafter's rows of the pages
        // between the Rs into spare pages above place, each rank's main pages of them into the rows store, the tables)
        if (shrink_at)
        {
            const int rp2 = cp_R2 / 64;
            if (!cp_R2 || !win || shrink_at <= cp_R2) die("GR8_TEST_S2_SHRINK_AT: needs GR8_CP_R2, GR8_RT_LOCAL and a position past GR8_CP_R2");
            if ((int)xl_spare.size() < rp - rp2) die("GR8_TEST_S2_SHRINK_AT: no room above place for the drafter's pages");
            rt_shrink_at = [&, rp2, win, most](int committed) {
                if (xl_shrunk || committed < shrink_at) return;
                const std::vector<int> was = xl_now;
                std::vector<int> list(was.begin(), was.begin() + rp2);
                list.insert(list.end(), was.begin() + xl_rp, was.begin() + xl_rp + win);
                list.insert(list.end(), xl_spare.begin(), xl_spare.begin() + (xl_rp - rp2));
                list.insert(list.end(), was.begin() + xl_rp + win, was.end());
                std::vector<std::pair<int, int>> moves;
                for (int lp = rp2; lp < xl_rp; ++lp) moves.push_back({was[lp], list[rp2 + win + (lp - rp2)]});
                G6RT_CK(cudaStreamSynchronize(st));
                for (Draft& D : DR) s2_copy_pages(D.d, moves, most, st);
                xl_now = list; xl_rp = rp2; xl_shrunk = true;
                for (Model& m : R) rt_shrink(m, *rt[m.rank], rt_q, was, list, cp_R2, committed, st);
                for (Model& m : R) s2_solo_cp_pages(m, list, most, rp2);
                for (Draft& D : DR) s2_solo_cp_pages(D.d, list, most, rp2);
                G6RT_CK(cudaStreamSynchronize(st));
                fprintf(stderr, "# s2 xlist gate: the run takes R %d at row %d\n", cp_R2, committed);
            };
        }
        G6RT_CK(cudaStreamSynchronize(st));
        fprintf(stderr, "# s2 xlist gate: every sequence past R on %zu shuffled pages (prefix %d + %s %d below place %d, %d above)%s\n",
                pf_xlist_pages.size(), rp, win ? "window" : "shard", shard, place, high, knob::test_s2_pfpoison() ? ", caches poisoned 0x3c" : "");
    }
#endif
    // StepIn to the device; GR8_TEST_S2_PFBASE / GR8_TEST_S2_XLIST: the pool's page bound
    auto put_in = [&](StepIn* dst, const StepIn& si) {
        StepIn x = si;
#ifdef DEC_S2
        if (pf_base || pf_xlist) x.page_bound = (dst == in ? R[0] : DR[0].d).s2->pool_pages;
#endif
        G6RT_CK(g6h2d::copy(dst, &x, sizeof x));
    };
    // GR8_RT_STORE at a new sequence: release starts slot 0's run (on GR8_TEST_S2_XLIST's list, or the tables as built,
    // whose first GR8_RT_LOCAL tail pages past L are its window); otherwise the flags drop
    std::vector<std::vector<int>> rt_built(NR);
    auto rt_start = [&]() {
        for (Model& m : R)
        {
            RtTier& t = *rt[m.rank];
            if (!t.local) { rt_drop_slot(t, 0, st); continue; }
            rt_end(t, 1, st);   // a GR8_TEST_RT_ADOPT_SLOT sequence's
#ifdef DEC_S2
            if (pf_xlist)
            {
                const int rp = (cp_R2 && !shrink_at ? cp_R2 : cp_R) / 64, most = std::max(R[0].s2->pool_pages, DR.empty() ? 0 : DR[0].d.s2->pool_pages);
                rt_begin(t, 0, std::vector<int>(pf_xlist_pages.begin() + rp, pf_xlist_pages.begin() + rp + t.local), pf_xlist_pages, rp * 64, st);
                xl_now = pf_xlist_pages; xl_rp = rp; xl_shrunk = false;
                Model* mm = &m;
                t.write = [&xl_now, &xl_rp, mm, most](int) { s2_solo_cp_pages(*mm, xl_now, most, xl_rp); };
                if (m.rank == 0) for (Draft& D : DR) s2_solo_cp_pages(D.d, pf_xlist_pages, most, rp);   // a shrink's drafter map goes
                t.write(0);
                continue;
            }
#endif
            std::vector<int>& b = rt_built[m.rank];
            if (b.empty())
            {
                b.resize(m.layers[0].ab.args.table_size);
                G6RT_CK(cudaMemcpy(b.data(), m.layers[0].ab.args.block_table, b.size() * sizeof(int), cudaMemcpyDeviceToHost));
            }
            std::vector<int> win;
            for (int lp = 0; lp < (int)b.size() && (int)win.size() < t.local; ++lp)
                if (rt_mine(t, lp)) win.push_back(b[lp]);
            rt_begin(t, 0, win, {}, t.L, st);
            Model* mm = &m;
            t.write = [&b, mm, &t](int qq) {
                std::vector<int> tab = b;
                for (int lp = 0; lp < (int)tab.size(); ++lp) if (rt_mine(t, lp)) tab[lp] = t.seq[qq].tail[lp];
                for (Layer& y : mm->layers)
                    G6RT_CK(cudaMemcpy(const_cast<int*>(y.ab.args.block_table), tab.data(), tab.size() * sizeof(int), cudaMemcpyHostToDevice));
            };
            t.write(0);
        }
        rt_q = 0;
    };
    loop_d.recv = recv_d; loop_d.stepp = stepp_d; loop_d.ncoll = NCD; loop_d.stride = stride;
    loop.recv = recv; loop.stepp = stepp; loop.ncoll = NC; loop.stride = stride;
    loop_pf.recv = recv_pf; loop_pf.stepp = stepp_pf; loop_pf.ncoll = NCP; loop_pf.stride = stride_pf;
    loop_pf2.recv = recv_pf2; loop_pf2.stepp = stepp_pf2; loop_pf2.ncoll = NCP; loop_pf2.stride = stride_pf;
    if (MP && pf_rs) fprintf(stderr, "# prefill reduce-scatter form (5 collectives, slice %zu B)%s\n", pf_ss(PF[0].f),
                             pf_own >= 4 ? ", pair-owner QO attention (GR8_PF_OWN=4)" : pf_own >= 3 ? ", row-owner QO attention (GR8_PF_OWN=3)" : pf_own >= 2 ? ", row-owner projections + index (GR8_PF_OWN=2)" : pf_own ? ", row-owner projections (GR8_PF_OWN)" : "");
#ifdef G6_RS_LOADER
    if (release) { store.bytes = pstore.bytes; store.shared_bytes = pstore.shared_bytes; }
#endif
    fprintf(stderr, "# device tensors: %.2f GB held, %.2f GB shared between ranks\n", store.bytes / 1e9, store.shared_bytes / 1e9);
    printf("# m4 layers %s, %zu sequences, chunks of %d, gen %d temp %g seed %u\n", layers_s.c_str(), plans.size(), plan.chunk, plan.n_gen, temp, plan.seed);

    auto deliver = [&](int c, size_t payload) {
        Loop a = loop;
        a.c = c; a.n16 = (int)(payload / 16);
        k_deliver<<<NR, 128, 0, st>>>(a);
    };
    // gather c of model mm's loopback L, M rows (the wire size every sender writes, as k_qs_get waits for it)
    auto qs_deliver = [&](const QsLoop& L, const Model& mm, int c, int M) {
        Loop a = L.l;
        a.c = c; a.n16 = M * mm.qs.geo[c].wmax * 2 / 16;
        k_deliver<<<NR, 128, 0, st>>>(a);
    };
    // layer i's attention block of models ms in gather phases (rank.cuh QsPh), the loopback L between them
    auto attn_qs = [&](const std::vector<Model*>& ms, const QsLoop& L, int i, int M, int context) {
        const std::vector<int> gs = ms[0]->qs.layer_gathers(i);
        for (size_t p = 0; p <= gs.size(); ++p)
        {
            for (Model* m : ms) launch_attn_block(*m, i, M, context, st, gs.empty() ? -1 : (int)p);
            if (p < gs.size()) qs_deliver(L, *ms[0], gs[p], M);
        }
    };
    std::vector<Model*> rptr, dptr;
    for (Model& m : R) rptr.push_back(&m);
    for (Draft& D : DR) dptr.push_back(&D.d);
#if defined(G6_CP) && G6_CP
    auto vdeliver = [&](int c, int M) {
        VLoop a{};
        a.stepp = stepp; a.c = c; a.ncoll = cp_colls.ncoll(); a.bytes = cp_colls.sizes(M)[c];
        for (int s = 0; s < NR; ++s)
        {
            for (int par = 0; par < 2; ++par) a.src[s][par] = cp_send[s] + cp_L.send_at(c, par);
            for (int p = 0; p < NR; ++p)
            {
                const int j = cp_L.slot_of(c, p, s);
                if (j < 0) continue;
                for (int par = 0; par < 2; ++par) a.dst[s][a.ndst[s]][par] = cp_recv[p] + cp_L.recv_at(c, par, j);
                a.ndst[s]++;
            }
        }
        k_vdeliver<<<NR, 128, 0, st>>>(a);
    };
    // layer i's attention block on every rank: the CP block in its three phases with the loopback between them
    auto attn_all = [&](int i, int M, int context) {
        if (!cp_block(R[0], context)) { attn_qs(rptr, qsl, i, M, context); return; }
#if G6_MODEL_FLASH
        // Flash: a KDA layer has no CP block; a DSA layer runs launch_dsa_cp's phases (flash_dsa.cuh)
        if (R[0].layers[i].kda) { attn_qs(rptr, qsl, i, M, context); return; }
        for (Model& m : R) launch_dsa_block(m, i, M, context, st, 0);
        vdeliver(cp_colls.q[i], M);
        vdeliver(cp_colls.cand[i], M);
        for (Model& m : R) launch_dsa_block(m, i, M, context, st, 1);
        for (int k = 1; k < NR; ++k) vdeliver(cp_colls.part[(size_t)i * (NR - 1) + k - 1], M);
        for (Model& m : R) launch_dsa_block(m, i, M, context, st, 2);
        return;
#endif
        {
            const std::vector<int> gs = R[0].qs.layer_gathers(i);     // phase 0 in gather phases
            for (size_t p = 0; p <= gs.size(); ++p)
            {
                for (Model& m : R) launch_attn_cp(m, i, M, context, 0, st, gs.empty() ? -1 : (int)p);
                if (p < gs.size()) qs_deliver(qsl, R[0], gs[p], M);
            }
        }
        vdeliver(cp_colls.q[i], M);
        if (cp_colls.cand[i] >= 0) vdeliver(cp_colls.cand[i], M);
        for (Model& m : R) launch_attn_cp(m, i, M, context, 1, st);
        for (int k = 1; k < NR; ++k) vdeliver(cp_colls.part[(size_t)i * (NR - 1) + k - 1], M);
        for (Model& m : R) launch_attn_cp(m, i, M, context, 2, st);
    };
#else
    auto attn_all = [&](int i, int M, int context) { attn_qs(rptr, qsl, i, M, context); };
#endif
    // triage: GR8_RESID_DUMP=FILE — rank 0's residual stream after the embedding and after every consume c
    // (slot c + 1: 2i = after layer i's attention, 2i + 1 = after its MLP), per main step: int32 s, M, slots, HID, then
    // slots x M x HID float32 (Flash: width = HC*HID, four stream-major rows).
    // tools/cp/gateB_layers.py compares two dumps per sublayer.
    const bool rd_on = knob::resid_dump().has_value();
    const int rd_slots = 2 * NL + 1;
#if G6_MODEL_FLASH || G6_MODEL_DS41
    const int rd_hid = R[0].resid4 ? geom::HC * HID : HID; // main-model streams; MTP stays single-stream
#else
    const int rd_hid = HID;
#endif
    float* rdump = rd_on ? dmalloc<float>((size_t)rd_slots * MX * rd_hid) : nullptr;
    auto rd_copy = [&](int slot, int M) {
#if G6_MODEL_FLASH
        const float* source = R[0].resid4 ? R[0].resid4 : R[0].resid;
#else
        const float* source = R[0].resid;
#endif
#if G6_MODEL_DS41
        if (rdump && R[0].resid4) ds_mhc::trunk_to_f32(R[0].resid4, rdump + (size_t)slot * MX * rd_hid, (size_t)M * rd_hid, st);   // trunk_t -> FP32 (a plain copy unless -DDS_MHC_TRUNK_BF16)
        else
#endif
        if (rdump) G6RT_CK(cudaMemcpyAsync(rdump + (size_t)slot * MX * rd_hid, source, (size_t)M * rd_hid * 4, cudaMemcpyDeviceToDevice, st));
#if G6_MODEL_DS41
        if (rdump && slot + 1 > g_rd_stop.reached) g_rd_stop.reached = slot + 1;
#endif
    };
    // noise floor: GR8_TEST_PERTURB=eps (replicated runs): after layer 0's attention consume, every rank's residual
    // x *= 1 + eps * u, u in [-1, 1) from a hash of (position row, element) — the same on every rank, deterministic.
    const float perturb = (float)knob::test_perturb();
#if G6_MODEL_FLASH || G6_MODEL_DS41
    if(R[0].resid4 && perturb!=0.f) die("GR8_TEST_PERTURB does not support the four-stream residual");
#endif
    // one step of the six ranks, M rows, in stream order
    // DEC_GSPLIT (GR8_DEC_SPLIT=ls): pc 0 = step_in, embed, layers [0, ls); pc 1 = layers [ls, NL), head, step_out (-1 = all)
    auto enqueue = [&](int M, int context, int pc = -1, int ls = 0) {
        const size_t part = (size_t)M * HID * 2;
        if (pc != 1) { for (Model& m : R) { launch_step_in(m, st); launch_embed(m, M, st); } rd_copy(0, M); }
        for (int i = pc == 1 ? ls : 0; i < (pc == 0 ? ls : NL); ++i)
        {
            attn_all(i, M, context);
            deliver(2 * i, part);
            for (Model& m : R) launch_consume(m, 2 * i, M, m.layers[i].mlp_norm, m.x2, st);
            if (perturb != 0.f && i == 0) for (Model& m : R) k_perturb<<<M, 256, 0, st>>>(m.resid, m.pos, perturb);
            rd_copy(2 * i + 1, M);
            for (Model& m : R) launch_mlp_block(m, i, M, st);
            deliver(2 * i + 1, part);
            for (Model& m : R) launch_consume(m, 2 * i + 1, M, norm_after(m, i), m.x, st);
            rd_copy(2 * i + 2, M);
        }
        if (pc == 0) return;
        for (Model& m : R) launch_head_local(m, M, st);
        deliver(2 * NL, glue::head_bytes(M, nc));
        for (Model& m : R) { launch_head_merge(m, M, st); launch_step_out(m, M, st); }
    };

    // one prefill sub-batch of the six ranks, M rows, layer i as layer-step ls0 + i
    // loopback delivery of prefill partial c (0 attention, 1 MLP) and the consume of every rank; RS form: RS, owner
    // rows, AG delivery, gather
    auto deliver_l = [&](const Loop& l, int c, int M, int mode, int row_bytes) {
        Loop a = l;
        a.c = c; a.n16 = M * (HID * 2 / 16); a.mode = mode; a.M = M; a.row_bytes = row_bytes;
        k_deliver<<<NR, 128, 0, st>>>(a);
    };
    auto pf_deliver_consume = [&](std::vector<Prefill>& L, const Loop& l, int c, int M, const std::function<const __nv_bfloat16*(Model&)>& w,
                                  __half* Prefill::*out) {
        if (!pf_rs)
        {
            for (Model& m : R) pf_consume(L[m.rank], c, M, w(m), L[m.rank].*out, st);
            return;
        }
        if (pf_qo && c == 0)            // the owners normed and published c1 in their attention block
        {
            deliver_l(l, 1, M, 2, pf_comm_ag_row_bytes());
            for (Model& m : R) pf_consume_ag(L[m.rank], 0, M, L[m.rank].*out, st);
            return;
        }
        for (Model& m : R) pf_consume_rs(L[m.rank], c, M, w(m), L[m.rank].*out, st);
        deliver_l(l, 2 * c + 1, M, 2, pf_comm_ag_row_bytes());
        for (Model& m : R) pf_consume_ag(L[m.rank], c, M, L[m.rank].*out, st);
    };
    // the consume of layer i's MLP partial (c2 / c3 in the RS form; GR8_PF_OWN: c3 carries the owner records)
    auto pf_deliver_consume_x = [&](std::vector<Prefill>& L, const Loop& l, int i, int M) {
        if (!pf_rs)
        {
            for (Model& m : R) pf_consume(L[m.rank], 1, M, norm_after(m, i), L[m.rank].x, st);
            return;
        }
        for (Model& m : R) pf_consume_x_rs(m, L[m.rank], i, M, st);
        deliver_l(l, 3, M, 2, pf_x_row_bytes(R[0], L[0], i));
        for (Model& m : R) pf_consume_x_ag(m, L[m.rank], i, M, st);
    };
    // GR8_PF_OWN=2 / 4: owner IDs of full-index layer i + 1 on c4 (must run AFTER cp_gather(i + 1) staged
    // layer i + 1's index pool and BEFORE pf_set_step advances L[0].stepp to ls + i + 1)
    auto pf_deliver_ix = [&](std::vector<Prefill>& L, const Loop& l, int i, int M, int ctx) {
        if (!pf_rs || !pf_ix_next(R[0], L[0], i)) return;
        for (Model& m : R) pf_ix_score(m, L[m.rank], i, M, ctx, st);
        deliver_l(l, 4, M, 2, IX_ROW);
        for (Model& m : R) pf_ix_gather(m, L[m.rank], i, M, st);
    };
    auto pf_deliver_part = [&](const Loop& l, int c, int M) { if (!(pf_qo && c == 0)) deliver_l(l, pf_rs ? 2 * c : c, M, pf_rs ? 1 : 0, 0); };
    auto pf_fin_rs = [&](std::vector<Prefill>& L, const Loop& l, int M) {
        if (!pf_rs) return;
        for (Model& m : R) pf_finish_put(L[m.rank], M, st);
        deliver_l(l, 4, M, 2, HID * 4);
        for (Model& m : R) pf_finish_gather(L[m.rank], M, st);
    };
#if defined(G6_CP) && G6_CP
    // step 4 (prefill.cuh cp_pf_*): staged view around a prefill sub-batch; gather layer i before its first attention
    // block, copy the rows back after its last
    const bool cp_pf = cp_on && MP && !G6_MODEL_FLASH;
    // negative control (gate4.sh): GR8_TEST_CP_PF_BREAK=gather|back skips that half of the staging (the gate must then FAIL)
    const std::string cp_break = knob::test_cp_pf_break().value_or("");
    auto cp_enter = [&]() { if (cp_pf) for (Model& m : R) cp_pf_enter(m); };
    auto cp_exit = [&]() { if (cp_pf) for (Model& m : R) cp_pf_exit(m); };
    // GR8_TEST_CP_PF_NET=1: the gather as g6m4's real fabric does it: each rank fills its own pool (cp_pf_fill_local, which
    // stages the pages the rows tier released through CpState::rt_stage), then every rank's tail pages, the rows below
    // start, go to every other pool as the proxy's RDMA writes would. The lines must equal the loopback gather's
    const bool pf_net = knob::test_cp_pf_net();
    auto cp_gather_net = [&](int i, int start) {
        for (Model& m : R) cp_pf_fill_local(m, i, start, err, st);
        const G6Attn& a = R[0].cp.pf_saved[i];
        const int ps = a.page_size, Rp = cp_pf_R(R[0]) / ps, np = (start + ps - 1) / ps;
        for (int lp = Rp; lp < np; ++lp)
        {
            const Model& o = R[lp % NR];
            const int rows = std::min(ps, start - lp * ps);
            const char* src = o.cp.pf_pool[cp_pf_k(o, i)];
            const size_t ixo = cp_pf_ixoff(o, i), ib = ixo + (size_t)lp * ps * CP_IXB;
            for (Model& m : R)
            {
                if (&m == &o) continue;
                char* dst = m.cp.pf_pool[cp_pf_k(m, i)];
                G6RT_CK(cudaMemcpyAsync(dst + (size_t)lp * ps * CP_KVB, src + (size_t)lp * ps * CP_KVB, (size_t)rows * CP_KVB, cudaMemcpyDeviceToDevice, st));
                if (!ixo) continue;
                G6RT_CK(cudaMemcpyAsync(dst + ib, src + ib, (size_t)rows * 128, cudaMemcpyDeviceToDevice, st));
                G6RT_CK(cudaMemcpyAsync(dst + ib + (size_t)ps * 128, src + ib + (size_t)ps * 128, (size_t)rows * 4, cudaMemcpyDeviceToDevice, st));
            }
        }
    };
    // GR8_RT_SELSTAT=1 (rank 0's tier, GR8_PF_OWN=2 lists): what a prefill reading only the selected released rows would read
    const bool selstat = knob::rt_selstat();
    int sel_ma = 0, sel_mb = 0;
    auto cp_selstat = [&](int i, int start) {
        if (selstat && rt[0] && rt[0]->local && R[0].layers[i].indexer && PF[0].idx_all)
            rt_selstat(*rt[0], {{PF[0].idx_all, sel_ma}, {two ? PF2[0].idx_all : nullptr, sel_mb}}, start / 64 * 64, st);
    };
    auto cp_gather = [&](int i, int start) {
        if (!cp_pf || cp_break == "gather") return;
        cp_selstat(i, start);
        if (pf_net) { cp_gather_net(i, start); return; }
        const CpPfSrc s = cp_pf_src(R, i);
        for (Model& m : R) cp_pf_gather(m, s, i, start, st);
        if (!rt[0] || !rt[0]->local) return;
        std::vector<std::pair<char*, size_t>> pools;     // GR8_RT_LOCAL: the released pages, from their owners' stores
        for (Model& m : R) pools.push_back({m.cp.pf_pool[cp_pf_k(m, i)], cp_pf_ixoff(m, i)});
        for (Model& m : R) rt_pf_stage(*rt[m.rank], rt_q, i, start, pools, st);
    };
    auto cp_back = [&](int i, int a0, int n) { if (cp_pf && cp_break != "back") for (Model& m : R) cp_pf_back(m, i, a0, n, st); };
#else
    auto cp_enter = [&]() {};
    auto cp_exit = [&]() {};
    auto cp_gather = [&](int, int) {};
    auto cp_back = [&](int, int, int) {};
#endif
    auto enqueue_pf = [&](int M, int context, u64 ls0) {
        sel_ma = M; sel_mb = 0;
        cp_enter();
        for (Model& m : R) pf_embed(m, PF[m.rank], M, st);
        for (int i = 0; i < NL; ++i)
        {
            cp_gather(i, context - M);
            if (i > 0) pf_deliver_ix(PF, loop_pf, i - 1, M, context);
            pf_set_step(PF[0], ls0 + i, st);
            for (Model& m : R) pf_attn_block(m, PF[m.rank], i, M, context, st);
            cp_back(i, context - M, M);
            pf_deliver_part(loop_pf, 0, M);
            pf_deliver_consume(PF, loop_pf, 0, M, [&](Model& m) { return m.layers[i].mlp_norm; }, &Prefill::x2);
            for (Model& m : R) pf_mlp_block(m, PF[m.rank], i, M, st);
            pf_deliver_part(loop_pf, 1, M);
            pf_deliver_consume_x(PF, loop_pf, i, M);
        }
        pf_fin_rs(PF, loop_pf, M);
        cp_exit();
    };
    // two sub-batches as two lanes, in pf_step2's order (prefill.cuh), the six ranks stage by stage
    auto enqueue_pf2 = [&](int MA, int MB, int ctxA, int ctxB, u64 lsA, u64 lsB) {
        auto attn = [&](std::vector<Prefill>& L, const Loop& l, int i, int M, int ctx, u64 ls) {
            pf_set_step(L[0], ls, st);
            for (Model& m : R) pf_attn_block(m, L[m.rank], i, M, ctx, st);
            pf_deliver_part(l, 0, M);
        };
        auto mlp = [&](std::vector<Prefill>& L, const Loop& l, int i, int M) {
            pf_deliver_consume(L, l, 0, M, [&](Model& m) { return m.layers[i].mlp_norm; }, &Prefill::x2);
            for (Model& m : R) pf_mlp_block(m, L[m.rank], i, M, st);
            pf_deliver_part(l, 1, M);
        };
        sel_ma = MA; sel_mb = MB;
        cp_enter();
        for (Model& m : R) pf_embed(m, PF[m.rank], MA, st);
        pf_stagger(st);                  // GR8_PF_STAGGER: one stream here, so only proves the delay changes no output
        for (Model& m : R) pf_embed(m, PF2[m.rank], MB, st);
        for (int i = 0; i < NL; ++i)
        {
            cp_gather(i, std::min(ctxA - MA, ctxB - MB));
            if (i > 0) pf_deliver_ix(PF, loop_pf, i - 1, MA, ctxA);
            attn(PF, loop_pf, i, MA, ctxA, lsA + i);
            if (i > 0) { pf_deliver_consume_x(PF2, loop_pf2, i - 1, MB); pf_deliver_ix(PF2, loop_pf2, i - 1, MB, ctxB); }
            attn(PF2, loop_pf2, i, MB, ctxB, lsB + i);
            cp_back(i, ctxA - MA, MA);
            cp_back(i, ctxB - MB, MB);
            mlp(PF, loop_pf, i, MA);
            mlp(PF2, loop_pf2, i, MB);
            pf_deliver_consume_x(PF, loop_pf, i, MA);
        }
        pf_deliver_consume_x(PF2, loop_pf2, NL - 1, MB);
        pf_fin_rs(PF, loop_pf, MA);
        pf_fin_rs(PF2, loop_pf2, MB);
        cp_exit();
    };
    u64 ls0 = 1, ls0b = 1;

    cudaGraphExec_t exec[NBK][MX + 1] = {};  // [context bucket][M] (rank.cuh Model::bk)
    bool ready[NBK][MX + 1] = {};
    // DEC_GSPLIT: GR8_DEC_SPLIT=ls (1..NL-1): exec = step_in, embed, layers [0, ls), exec2 = the rest, launched back to back
    const int gsplit = (int)knob::dec_split();
    if (gsplit >= NL || (gsplit && !graph)) die("GR8_DEC_SPLIT must be 0..layers-1 and needs --graph");
    cudaGraphExec_t exec2[NBK][MX + 1] = {};
#if G6_MODEL_DS41
    std::map<const cudaGraphExec_t*, Ds41SpanSet> span_sets;   // GR8_DS_SPAN: the spans of each captured step graph (the ranks in turn)
#endif
    auto launch_main = [&](int k, int M) {
        G6RT_CK(cudaGraphLaunch(exec[k][M], st));
        if (gsplit) G6RT_CK(cudaGraphLaunch(exec2[k][M], st));
#if G6_MODEL_DS41
        if (ds41_span_on()) ds41_span_replayed(span_sets[&exec[k][M]], "", M, st);
#endif
    };
    // the context bucket of a step; set as the capturing bucket of every rank (and draft) model
    auto bucket = [&](int context, bool draft) {
        const int k = draft ? bucket_of(DR[0].d, context) : bucket_of(R[0], context);
        for (Model& m : R) m.cur = k;
        for (Draft& D : DR) D.d.cur = k;
        return k;
    };
    int bad = 0, steps = 0;
    u64 step0 = 0;
    std::vector<double> t1;             // single-row step times

    // ---- MTP (--mtp K): one draft step of the six ranks (rank.cuh "MTP draft pass"), and the step runners
    auto enqueue_draft = [&](int M, int context, bool chain) {
        auto deliver_d = [&](int c, size_t payload) {
            Loop a = loop_d;
            a.c = c; a.n16 = (int)(payload / 16);
            k_deliver<<<NR, 128, 0, st>>>(a);
        };
        const size_t part = (size_t)M * HID * 2;
        const bool eh = DR[0].d.qs.eh;     // GR8_MTP_SPLIT: the eh_proj gather between the embed's two phases
        for (Draft& D : DR) { launch_step_in(D.d, st); launch_draft_embed(D, M, chain, st, eh ? 0 : -1); }
        if (eh)
        {
            qs_deliver(qsl_d, DR[0].d, DR[0].d.qs.ceh, M);
            for (Draft& D : DR) launch_draft_embed(D, M, chain, st, 1);
        }
        attn_qs(dptr, qsl_d, 0, M, context);
        deliver_d(0, part);
        for (Draft& D : DR) launch_consume(D.d, 0, M, D.d.layers[0].mlp_norm, D.d.x2, st);
        for (Draft& D : DR) launch_mlp_block(D.d, 0, M, st);
        deliver_d(1, part);
        for (Draft& D : DR) launch_consume(D.d, 1, M, D.d.final_norm, D.d.x, st);
        for (Draft& D : DR) launch_head_local(D.d, M, st);
        deliver_d(2, glue::head_bytes(M, nc));
        for (Draft& D : DR) { launch_head_merge(D.d, M, st); launch_step_out(D.d, M, st); launch_draft_keep(D, M, st); }
    };
    cudaGraphExec_t exec_d[NBK][2][MX + 1] = {};
    bool ready_d[NBK][2][MX + 1] = {};
    auto capture = [&](const std::function<void()>& body, cudaGraphExec_t* ex, const char* what, int M) {
        cudaGraph_t g;
        G6RT_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        G6RT_CK(cudaStreamEndCapture(st, &g));
        size_t nodes = 0;
        G6RT_CK(cudaGraphGetNodes(g, nullptr, &nodes));
        G6RT_CK(cudaGraphInstantiate(ex, g, 0));
        G6RT_CK(cudaGraphDestroy(g));
        fprintf(stderr, "# %s graph for M=%d: %zu nodes (six ranks + loopback)\n", what, M, nodes);
    };
    auto check_fabric = [&](const char* what) {
        unsigned e;
        G6RT_CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
        if (e) { fprintf(stderr, "m4sim: fabric error word %08x in a %s step\n", e, what); exit(3); }
    };
    // runs one target step; so = the six StepOut blocks. Returns the wall time in ms.
    FILE* rlf = route_log_open(R[0]);     // GR8_ROUTE_LOG=<file> (measurement, MTP main steps, rank 0)
    auto run_main = [&](const StepIn& si, StepOut* so) {
        const int M = si.M, k = bucket(si.context, false);
        if (!ready[k][M])
        {
            for (Model& m : R) prepare(m, M, st);
            G6RT_CK(cudaStreamSynchronize(st));
            if (graph && gsplit)
            {
                capture([&] { enqueue(M, si.context, 0, gsplit); }, &exec[k][M], "target split part A", M);
                capture([&] { enqueue(M, si.context, 1, gsplit); }, &exec2[k][M], "target split part B", M);
            }
            else if (graph) capture([&] { enqueue(M, si.context); }, &exec[k][M], "target", M);
            ready[k][M] = true;
        }
        put_in(in, si);
        const auto t0 = std::chrono::steady_clock::now();
        if (graph) launch_main(k, M);
        else enqueue(M, si.context);
        G6RT_CK(cudaStreamSynchronize(st));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check_fabric("target");
        G6RT_CK(cudaMemcpy(so, out, NR * sizeof(StepOut), cudaMemcpyDeviceToHost));
        return ms;
    };
#if G6_MODEL_FLASH
    // First passes only. Hidden is the exact FP32 final-norm output read by MTP.
    auto open_draft_dump=[&](const std::optional<std::string>& path, const char* name) -> FILE* {
        if(!path) return nullptr;
        FILE* f=fopen(path->c_str(),"wb"); if(!f) die(std::string(name)+": cannot open file"); return f;
    };
    FILE* draft_in_dump=open_draft_dump(knob::draft_in_dump(), "GR8_DRAFT_IN_DUMP");
    FILE* draft_logit_dump=open_draft_dump(knob::draft_logit_dump(), "GR8_DRAFT_LOGIT_DUMP");
    int draft_dump_step=0;
    auto write_draft=[&](FILE* f,const void* p,size_t n) {
        if(fwrite(p,1,n,f)!=n) die("draft dump write failed");
    };
#endif
    auto run_draft = [&](const StepIn& si, bool chain, StepOut* so) {
        const int M = si.M, k = bucket(si.context, true);
        if (!ready_d[k][chain][M])
        {
            for (Draft& D : DR) prepare(D.d, M, st);
            G6RT_CK(cudaStreamSynchronize(st));
            if (graph) capture([&] { enqueue_draft(M, si.context, chain); }, &exec_d[k][chain][M], chain ? "chain draft" : "first draft", M);
            ready_d[k][chain][M] = true;
        }
        put_in(in_d, si);
        const auto t0 = std::chrono::steady_clock::now();
        if (graph) G6RT_CK(cudaGraphLaunch(exec_d[k][chain][M], st));
        else enqueue_draft(M, si.context, chain);
        G6RT_CK(cudaStreamSynchronize(st));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check_fabric("draft");
        G6RT_CK(cudaMemcpy(so, out_d, NR * sizeof(StepOut), cudaMemcpyDeviceToHost));
#if G6_MODEL_FLASH
        if(!chain) {
            const int hdr[2]={draft_dump_step++,M};
            if(draft_in_dump) {
                write_draft(draft_in_dump,hdr,sizeof hdr);
                write_draft(draft_in_dump,si.pos,M*sizeof(int));
                write_draft(draft_in_dump,si.tok,M*sizeof(int));
                std::vector<float> h((size_t)M*HID);
                G6RT_CK(cudaMemcpy(h.data(),DR[0].main_xn,h.size()*sizeof(float),cudaMemcpyDeviceToHost));
                write_draft(draft_in_dump,h.data(),h.size()*sizeof(float));
            }
            if(draft_logit_dump) {
                write_draft(draft_logit_dump,hdr,sizeof hdr);
                for(Draft& D:DR) {
                    Model& m=D.d; std::vector<float> lg((size_t)M*m.vn);
                    G6RT_CK(cudaMemcpy(lg.data(),m.hlog,lg.size()*sizeof(float),cudaMemcpyDeviceToHost));
                    write_draft(draft_logit_dump,&m.vn,sizeof(int));
                    write_draft(draft_logit_dump,lg.data(),lg.size()*sizeof(float));
                }
            }
        }
#endif
        return ms;
    };
    // prints rank 0's line of a step (prefix replaces "step"), counts ranks that differ; returns the last row's token
    // GR8_LOGIT_DUMP=FILE appends, per main step s >= GR8_LOGIT_DUMP_FROM (default 0): int32 s, int32 M,
    // then per rank int32 vn + M x vn float32 head logits (its vocab slice). tools/cp/gateB.py compares two dumps.
    FILE* ldump = knob::logit_dump() ? fopen(knob::logit_dump()->c_str(), "wb") : nullptr;
    if (knob::logit_dump() && !ldump) die("GR8_LOGIT_DUMP: cannot open the file");
    const int ldump_from = (int)knob::logit_dump_from();
    FILE* rdf = rd_on ? fopen(knob::resid_dump()->c_str(), "wb") : nullptr;
    if (rd_on && !rdf) die("GR8_RESID_DUMP: cannot open the file");
#if G6_MODEL_DS41
    if (rdf) { g_rd_stop = RdStop{rdf, rdump, rd_hid, MX, rd_slots, 0, 0, ldump_from}; g_ds41_stop_hook = rd_stop_hook; }
#endif
    FILE* idf = knob::test_idx_dump() ? fopen(knob::test_idx_dump()->c_str(), "wb") : nullptr;
    auto logit_dump = [&](int s, int M) {
        if (rdf && s >= ldump_from)
        {
            std::vector<float> h((size_t)rd_slots * M * rd_hid);
            for (int k = 0; k < rd_slots; ++k)
                G6RT_CK(cudaMemcpy(h.data() + (size_t)k * M * rd_hid, rdump + (size_t)k * MX * rd_hid, (size_t)M * rd_hid * 4, cudaMemcpyDeviceToHost));
            const int hdr[4] = {s, M, rd_slots, rd_hid};
            fwrite(hdr, 4, 4, rdf); fwrite(h.data(), 4, h.size(), rdf);
        }
#if G6_MODEL_DS41
        g_rd_stop.step = s + 1; g_rd_stop.reached = 0;   // the next step's stop record starts at its own slot 0
#endif
        if (idf && s >= ldump_from)   // GR8_TEST_IDX_DUMP: rank 0's selected ids of the first --layers layer, int32 s, M, M x 2048
        {
            std::vector<int> h((size_t)M * 2048);
            G6RT_CK(cudaMemcpy(h.data(), R[0].layers[0].ab.args.indices, h.size() * 4, cudaMemcpyDeviceToHost));
            fwrite(&s, 4, 1, idf); fwrite(&M, 4, 1, idf); fwrite(h.data(), 4, h.size(), idf);
        }
        if (!ldump || s < ldump_from) return;
        fwrite(&s, 4, 1, ldump); fwrite(&M, 4, 1, ldump);
        for (Model& m : R)
        {
            std::vector<float> lg((size_t)M * m.vn);
            G6RT_CK(cudaMemcpy(lg.data(), m.hlog, lg.size() * 4, cudaMemcpyDeviceToHost));
            fwrite(&m.vn, 4, 1, ldump); fwrite(lg.data(), 4, lg.size(), ldump);
        }
    };
    auto lines = [&](const char* prefix, bool draft, const StepOut* so, int s, int M) {
        std::string line0;
        int last = 0;
        for (int r = 0; r < NR; ++r)
        {
            Model& m = draft ? DR[r].d : R[r];
            if (so[r].attn_err) { fprintf(stderr, "m4sim: attention error word %08x, rank %d, %s %d\n", so[r].attn_err, r, prefix, s); exit(3); }
            std::string line;
            const int t = step_line(m, so[r], s, M, line);
            line = prefix + line.substr(4);
            if (r == 0) { line0 = line; last = t; }
            else if (line != line0) { ++bad; printf("RANK %d DIFFERS: %s\n", r, line.c_str()); }
        }
        printf("%s\n", line0.c_str());
        return last;
    };
    // GR8_TEST_MTP_LASTROW_CHECK=1 (header): after every draft step, per session, one line with what readers of a draft step take
    // and the layer-78 caches: "<prefix> check <s> | rows <n> last <row> tok <t> lp <bits> x <fnv> resid <fnv> kv <fnv>":
    // the last row's token and log-probability (rank 0), its head-input row (x, the shared_head_norm output) and residual
    // over every rank, and every rank's whole draft-layer KV latent and indexer key caches. GR8_MTP_LASTROW on and off must
    // print the same lines
    const bool dcheck_on = knob::test_mtp_lastrow_check();
    auto dcheck = [&](const std::string& prefix, int s, int r0, int n, const StepOut* so) {
        if (!dcheck_on) return;
        const int last = r0 + n - 1;
        uint64_t hx = 0xcbf29ce484222325ull, hr = hx, hk = hx;
        std::vector<uint8_t> h;
        for (int r = 0; r < NR; ++r)
        {
            const G6Attn& a = DR[r].d.layers[0].ab.args;
            const size_t kb = (size_t)a.page_count * 64 * g6kv::ROW, ib = (size_t)a.page_count * 64 * g6kv::IDX_ROW;
            h.resize(kb);
            G6RT_CK(cudaMemcpy(h.data(), a.mla_cache, kb, cudaMemcpyDeviceToHost));
            hk = fnv(hk, h.data(), kb);
            if (a.index_cache)
            {
                h.resize(ib);
                G6RT_CK(cudaMemcpy(h.data(), a.index_cache, ib, cudaMemcpyDeviceToHost));
                hk = fnv(hk, h.data(), ib);
            }
            h.resize(HID * 4);
            G6RT_CK(cudaMemcpy(h.data(), DR[r].d.x + (size_t)last * HID, HID * 2, cudaMemcpyDeviceToHost));
            hx = fnv(hx, h.data(), HID * 2);
            G6RT_CK(cudaMemcpy(h.data(), DR[r].d.resid + (size_t)last * HID, HID * 4, cudaMemcpyDeviceToHost));
            hr = fnv(hr, h.data(), HID * 4);
        }
        uint32_t ul;
        memcpy(&ul, &so[0].lp[last], 4);
        printf("%s check %d | rows %d last %d tok %d lp %08x x %016llx resid %016llx kv %016llx\n", prefix.c_str(), s, n, last, so[0].tok[last], ul,
               (unsigned long long)hx, (unsigned long long)hr, (unsigned long long)hk);
    };
    // GR8_TEST_ROW_LINES (header): the target step's rows, one line each (rank 0); each rank's residual row must be rank 0's
    auto row_lines = [&](size_t q, int s, const StepIn& si, const StepOut* so) {
        const int M = si.M;
        std::vector<std::vector<float>> res(NR), lg(NR);
        for (int r = 0; r < NR; ++r)
        {
            res[r].resize((size_t)M * HID);
            G6RT_CK(cudaMemcpy(res[r].data(), R[r].resid, res[r].size() * 4, cudaMemcpyDeviceToHost));
            lg[r].resize((size_t)M * R[r].vn);
            G6RT_CK(cudaMemcpy(lg[r].data(), R[r].hlog, lg[r].size() * 4, cudaMemcpyDeviceToHost));
        }
        for (int j = 0; j < M; ++j)
        {
            const uint64_t hr = fnv(0xcbf29ce484222325ull, res[0].data() + (size_t)j * HID, HID * 4);
            uint64_t hl = 0xcbf29ce484222325ull;
            for (int r = 0; r < NR; ++r)
            {
                hl = fnv(hl, lg[r].data() + (size_t)j * R[r].vn, (size_t)R[r].vn * 4);
                if (r && fnv(0xcbf29ce484222325ull, res[r].data() + (size_t)j * HID, HID * 4) != hr)
                {
                    ++bad;
                    printf("RANK %d DIFFERS: row q%zu pos %d residual\n", r, q, si.pos[j]);
                }
            }
            uint32_t ul, ut;
            memcpy(&ul, &so[0].lp[j], 4);
            memcpy(&ut, &so[0].lpt[j], 4);
            printf("row q%zu pos %d M %d s %d | in %d tok %d lp %08x lpt %08x resid %016llx logits %016llx\n", q, si.pos[j], M, s,
                   si.tok[j], so[0].tok[j], ul, ut, (unsigned long long)hr, (unsigned long long)hl);
        }
    };
    u64 dstep = 0;
    auto dumpf = [&](const char* name, const void* dev, size_t bytes) {
        std::vector<char> h(bytes);
        G6RT_CK(cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost));
        FILE* fo = fopen((mtp_dump + "." + name).c_str(), "wb");
        if (!fo || fwrite(h.data(), 1, bytes, fo) != bytes) die("cannot write the --mtp-dump file " + std::string(name));
        fclose(fo);
    };
    MtpStats mtp_stats;
    std::vector<int> hist;              // --reuse-prefix: the tokens of the previous sequence, prompt + generated
    Emitter em;
    PfTimes pt;                         // GR8_TEST_PF_TIMES=1 (serve.h)
    pt.on = knob::test_pf_times();
#ifdef DEC_S2
    if (s2mode)                         // --s2: all prompts as sessions of one batched decode
    {
        for (Model& m : R) { reset(m, st); s2_reset(m, st); }
        for (Draft& D : DR) { reset(D.d, st); s2_reset(D.d, st); }
        G6RT_CK(cudaStreamSynchronize(st));
        const int NSS = (int)plans.size();
        std::vector<s2::Session> SS;
        for (const Plan& p : plans)
        {
            s2::Session x;
            x.prompt = p.prompt; x.chunk = p.chunk; x.n_gen = p.n_gen;
            SS.push_back(x);
            printf("q%zu seq 0 prompt %zu tokens\n", SS.size() - 1, p.prompt.size());
        }
        int solo = -1, solo_base = 0;    // S=1 on today's path: the session's slot (-1 = S2 path), its run's base page
        std::map<std::string, cudaGraphExec_t> gx;   // graph form: per step layout (s2_batch.h Step::key + buckets + sources)
        std::set<std::string> prepped;
        std::vector<int> ms(NSS, 0), cj(NSS, 0), mrow0(NSS, 0);
        u64 mstep = 0, dstep2 = 0;
        size_t free0 = 0, total = 0;
        G6RT_CK(cudaMemGetInfo(&free0, &total));
        std::map<std::pair<int, int>, std::vector<double>> tk;   // (kind, M) -> step wall ms
        // B4 probe only (measurement): GR8_TEST_S2_CLS=c runs every step at k1 row class c; GR8_TEST_S2_ROWHASH=1 adds one line
        // per target row: "q<j> row <pos> resid <fnv of the row> lpt <bits>" (rank 0)
        const int force_cls = (int)knob::test_s2_cls();
        const bool rowhash = knob::test_s2_rowhash();
        if (force_cls) fprintf(stderr, "# GR8_TEST_S2_CLS=%d: every step at k1 row class %d (probe)\n", force_cls, force_cls);
        s2::Hooks hk;
        hk.run = [&](const s2::Step& sp) {
            const bool draft = sp.kind != s2::Step::MAIN, chain = sp.kind == s2::Step::CHAIN;
            const int M = sp.M();
            StepIn si;
            memset(&si, 0, sizeof si);
            si.step = draft ? ++dstep2 : ++mstep;
            si.M = M;
            for (int r = 0; r < M; ++r)
            {
                si.tok[r] = sp.r[r].tok; si.pos[r] = sp.r[r].pos; si.tgt[r] = sp.r[r].tgt;
                si.srow[r] = glue::SampleRow{plan.inv_temp, plan.seed, 0u, sp.r[r].spos, 0, plan.top_p};
            }
            S2In h;
            memset(&h, 0, sizeof h);
            h.ns = (int)sp.sess.size(); h.cls = force_cls ? force_cls : sp.cls;
            for (int j = 0; j < h.ns; ++j)
            {
                h.sess[j] = sp.sess[j]; h.row0[j] = sp.row0[j]; h.rows[j] = sp.rows[j]; h.ctx[j] = sp.ctx[j];
                si.context = std::max(si.context, sp.ctx[j]);
            }
            for (int j = 0; j < h.ns; ++j)
            {
                const S2Model& s2m = *(draft ? DR[0].d : R[0]).s2;
                h.src0[j] = mrow0[h.sess[j]];
                if (h.ctx[j] > s2m.pages[h.sess[j]] * 64) die("s2: session context past its run (GR8_TEST_S2_RUNS / GR8_TEST_S2_PAGES grant)");   // caller's grant check
            }
            std::string key = sp.key();   // kind + M; until attention is layout-free the per-session layout stays in this driver's key
            for (int j = 0; j < h.ns; ++j) key += ":" + std::to_string(h.sess[j]) + "x" + std::to_string(h.rows[j]);
            auto set = [&](Model& m, bool first) {
                m.s2->h = h;
                for (int j = 0; j < h.ns; ++j)
                {
                    m.s2->bk[h.sess[j]] = bucket_of(m, h.ctx[j]);
                    if (first) key += ":b" + std::to_string(m.s2->bk[h.sess[j]]) + (draft && !chain ? "s" + std::to_string(h.src0[j]) : "");
                }
            };
            if (draft) for (Draft& D : DR) set(D.d, D.d.rank == 0);
            else for (Model& m : R) set(m, m.rank == 0);
            StepOut so[NR];
            if (solo >= 0)                  // S=1: today's path and graphs (run_main / run_draft), the run at solo_base
            {
                si.page_bound = (draft ? DR[0].d : R[0]).s2->pool_pages;
                const double w = draft ? run_draft(si, chain, so) : run_main(si, so);
                tk[{(int)sp.kind + 3, M}].push_back(w);
            }
            else
            {
                if (!prepped.count(key))
                {
                    if (draft) for (Draft& D : DR) s2_prepare(D.d, M, st);
                    else for (Model& m : R) s2_prepare(m, M, st);
                    G6RT_CK(cudaStreamSynchronize(st));
                    if (graph)
                    {
                        cudaGraphExec_t ex;
                        if (draft) capture([&] { enqueue_draft(M, si.context, chain); }, &ex, ("s2 " + key).c_str(), M);
                        else if (gsplit)            // DEC_GSPLIT as the solo target step: parts A (step in .. layers < ls), B
                        {
                            cudaGraphExec_t ex2;
                            capture([&] { enqueue(M, si.context, 0, gsplit); }, &ex, ("s2 split part A " + key).c_str(), M);
                            capture([&] { enqueue(M, si.context, 1, gsplit); }, &ex2, ("s2 split part B " + key).c_str(), M);
                            gx[key + "|B"] = ex2;
                        }
                        else capture([&] { enqueue(M, si.context); }, &ex, ("s2 " + key).c_str(), M);
                        gx[key] = ex;
                    }
                    prepped.insert(key);
                }
                G6RT_CK(g6h2d::copy(draft ? in_d : in, &si, sizeof si));
                G6RT_CK(g6h2d::copy(draft ? in_s2d : in_s2, &h, sizeof h));
                const auto t0 = std::chrono::steady_clock::now();
                if (graph)
                {
                    G6RT_CK(cudaGraphLaunch(gx[key], st));
                    if (gsplit && !draft) G6RT_CK(cudaGraphLaunch(gx[key + "|B"], st));
                }
                else if (draft) enqueue_draft(M, si.context, chain);
                else enqueue(M, si.context);
                G6RT_CK(cudaStreamSynchronize(st));
                tk[{(int)sp.kind, M}].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                check_fabric(draft ? "s2 draft" : "s2 target");
                G6RT_CK(cudaMemcpy(so, draft ? out_d : out, NR * sizeof(StepOut), cudaMemcpyDeviceToHost));
            }
            for (int r = 0; r < NR; ++r)
                if (so[r].attn_err) { fprintf(stderr, "m4sim: attention error word %08x, rank %d, s2 step %s\n", so[r].attn_err, r, key.c_str()); exit(3); }
            for (int j = 0; j < h.ns; ++j)
            {
                const int q = h.sess[j];
                int s;
                if (!draft) { s = ms[q]++; mrow0[q] = h.row0[j]; }
                else if (!chain) { s = ms[q] - 1; cj[q] = 0; }
                else s = ++cj[q];
                const std::string prefix = "q" + std::to_string(q) + " " + (chain ? "chain" : draft ? "draft" : "step");
                std::string line0;
                for (int r = 0; r < NR; ++r)
                {
                    std::string line;
                    s2_step_line(draft ? DR[r].d : R[r], so[r], s, h.row0[j], h.rows[j], line);
                    line = prefix + line.substr(4);
                    if (r == 0) line0 = line;
                    else if (line != line0) { ++bad; printf("RANK %d DIFFERS: %s\n", r, line.c_str()); }
                }
                printf("%s\n", line0.c_str());
                if (draft) dcheck(prefix, s, h.row0[j], h.rows[j], so);
                if (rowhash && !draft)
                    for (int r = h.row0[j]; r < h.row0[j] + h.rows[j]; ++r)
                    {
                        std::vector<float> v(HID);
                        G6RT_CK(cudaMemcpy(v.data(), R[0].resid + (size_t)r * HID, HID * 4, cudaMemcpyDeviceToHost));
                        uint32_t u;
                        memcpy(&u, &so[0].lpt[r], 4);
                        printf("q%d row %d resid %016llx lpt %08x\n", q, si.pos[r], (unsigned long long)fnv(0xcbf29ce484222325ull, v.data(), HID * 4), u);
                    }
            }
            if (!draft) ++steps;
            return std::vector<int>(so[0].tok, so[0].tok + M);
        };
        hk.round = [&](int q, long rd, int base, int a, int K) { printf("q%d round %ld base %d accepted %d of %d\n", q, rd, base, a, K); };
        // S=1 transition contract (joint TP6 + TP4 ruling, TP4 option (a), provisional): a session alone (fresh, or the
        // survivor of 2 -> 1) runs today's path (s2on off on every model, the layers' own bindings, D.hprev, today's graphs)
        // with its run where it is: the layers' tables = its pages (s2_solo_pages), StepIn::page_bound = the pool's pages.
        // GR8_TEST_S2_SOLO1=0: stay on the S2 path at S=1 (screen). GR8_TEST_S2_RELOC=1: the fallback, relocate the survivor to base 0.
        // GR8_TEST_S2_GEN=a,b,..: per-session --gen (so the sessions finish at different rounds and 2 -> 1 happens).
        const bool solo1 = knob::test_s2_solo1();
        const bool reloc = knob::test_s2_reloc();
        if (const auto& g = knob::test_s2_gen())
            for (int q = 0; q < NSS && q < (int)g->size(); ++q) SS[q].n_gen = (int)(*g)[q];
        // GR8_TEST_S2_INSERT=q:after:unless:id,id,..[;..]: session q's insert rule (s2_batch.h), unless -1 = none
        if (const std::optional<std::string>& e = knob::test_s2_insert())
        {
            const std::string& spec = *e;
            for (size_t i = 0; i <= spec.size();)
            {
                const size_t j = std::min(spec.find(';', i), spec.size());
                const std::string one = spec.substr(i, j - i);
                int q, after, unless, n = 0;
                if (sscanf(one.c_str(), "%d:%d:%d:%n", &q, &after, &unless, &n) != 3 || !n || q < 0 || q >= NSS || after < 0)
                    die("GR8_TEST_S2_INSERT=q:after:unless:id,id,..[;..]");
                SS[q].ins.after = after; SS[q].ins.unless = unless; SS[q].ins.tokens = parse_ints(one.substr(n));
                if (SS[q].ins.tokens.empty() || (int)SS[q].ins.tokens.size() > INSERT_MAX) die("GR8_TEST_S2_INSERT: 1..64 tokens");
                fprintf(stderr, "# s2 insert: session %d after %d unless %d, %zu tokens\n", q, after, unless, SS[q].ins.tokens.size());
                i = j + 1;
            }
        }
        auto go_solo = [&](int q) {
            const auto t0 = std::chrono::steady_clock::now();
            const int B = R[0].s2->base[q];
            int pages = 0;
            if (reloc && B)
            {
                for (int k = 0; k < NSS; ++k) pages = std::max(pages, (int)SS[k].prompt.size() + SS[k].n_gen + 2 * mtp + 63);
                pages = std::min(pages / 64, R[0].s2->pages[q]);
                if (const auto n = knob::test_s2_reloc_pages()) pages = std::min((int)*n, R[0].s2->pages[q]);   // stall timing: copy N pages
                for (Model& m : R) s2_relocate(m, q, pages, st);
                for (Draft& D : DR) s2_relocate(D.d, q, pages, st);
            }
            solo_base = R[0].s2->base[q];
            const int solo_pages = R[0].s2->pages[q];
            const std::vector<int> run = R[0].s2->run[q];
            for (Model& m : R) { s2_solo_pages(m, run); m.s2on = false; }
            for (Draft& D : DR) { s2_solo_pages(D.d, run); s2_hprev_to_solo(D, q, st); D.d.s2on = false; }
            G6RT_CK(cudaStreamSynchronize(st));
            solo = q;
            fprintf(stderr, "# s2 -> S=1: session %d alone, run at base page %d (was %d), %s %d pages; %.3f ms (tables%s, hprev)\n", q, solo_base, B,
                    reloc && B ? "relocated" : "no copy,", pages, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                    reloc && B ? " + relocation" : "");
        };
        // GR8_TEST_S2_GROW_POOL=P: the sessions' runs from a pool of P pages, admitted in slot order (each must leave the pool safe)
        std::unique_ptr<g6s2::RunPool> gpool;
        std::vector<g6s2::Run> grun(NSS);
        std::vector<bool> gone(NSS, false);
        const uint64_t guard = 2 * (uint64_t)mtp;
        long grows = 0, stalls = 0;
        // slot q's pages := list on every model; grown: list extends the slot's pages, and the new ones are cleared first
        auto set_run = [&](int q, const std::vector<int>& list, bool grown) {
            std::vector<int> fresh;
            if (grown) fresh.assign(list.begin() + R[0].s2->run[q].size(), list.end());
            for (Model& m : R) { s2_zero_pages(m, fresh, st); s2_set_pages(m, q, list); if (solo == q) s2_solo_pages(m, list); }
            for (Draft& D : DR) { s2_zero_pages(D.d, fresh, st); s2_set_pages(D.d, q, list); if (solo == q) s2_solo_pages(D.d, list); }
            G6RT_CK(cudaStreamSynchronize(st));
        };
        if (const auto grow = knob::test_s2_grow_pool())
        {
            int pool = R[0].s2->pool_pages;
            for (const Draft& D : DR) pool = std::min(pool, D.d.s2->pool_pages);
            const int P = (int)*grow;
            if (P > pool) die("GR8_TEST_S2_GROW_POOL=P: 1..the pool's pages");
            gpool.reset(new g6s2::RunPool((uint32_t)P, (uint32_t)P, (uint32_t)P * 64));
            for (int q = 0; q < NSS; ++q)
            {
                const uint64_t n = SS[q].prompt.size(), worst = n + SS[q].n_gen + guard, rows = std::min(worst, n + 1 + guard);
                if (!gpool->fits(rows, worst)) die("GR8_TEST_S2_GROW_POOL: session " + std::to_string(q) + " does not leave the pool safe at admission");
                grun[q] = gpool->reserve(rows, worst);
                set_run(q, gpool->list(grun[q]), false);   // the pool is cleared at the start (s2_reset)
                fprintf(stderr, "# s2 grow: session %d starts with %u pages, worst case %llu\n", q, grun[q].pages, (unsigned long long)((worst + 63) / 64));
            }
        }
        std::vector<s2::Stats> sst(NSS);
        std::vector<std::vector<int>> gen(NSS);
        // GR8_CP_STEP_ROWS: contexts past cp_after run the CP block (s2/cp_rows.h); the cycle of capped rounds
#if defined(G6_CP) && G6_CP
        const uint64_t cp_after = g6s2::cp_after(R[0].bk, R[0].nbk, R[0].cp.on ? R[0].cp.step_R() : -1);
#else
        const uint64_t cp_after = UINT64_MAX;
#endif
        g6s2::CpRound cpr;
        long cp_capped = 0;
        {
            s2::Batch b(mtp, MX, hk);
            std::vector<int> qs(NSS);
            for (int q = 0; q < NSS; ++q) qs[q] = q;
            if (solo1 && NSS == 1) go_solo(0);
            b.admit(qs, SS);
            for (;;)
            {
                std::vector<int> act;
                for (int q : qs) if (b.active(q)) act.push_back(q);
                if (act.empty()) break;
                std::vector<int> order = qs;
                if (gpool)
                {
                    order.clear();
                    for (int q : act)
                    {
                        const auto r = gpool->grow(grun[q], (uint64_t)b.length(q) + guard);
                        if (!r) { ++stalls; continue; }
                        if (*r != grun[q]) { grun[q] = *r; set_run(q, gpool->list(*r), true); ++grows; }
                        order.push_back(q);
                    }
                    if (order.empty()) die("GR8_TEST_S2_GROW_POOL: every session sat the round out");
                }
                if (solo1 && solo < 0 && act.size() == 1) go_solo(act[0]);
                if (cp_step)                // GR8_CP_STEP_ROWS: the sessions this round takes, as g6m4's Driver::step
                {
                    std::vector<g6s2::CpCand> cand;
                    std::vector<int> cq;
                    for (int q : order)
                        if (b.active(q)) { cand.push_back({(uint64_t)q, (uint64_t)b.length(q) + (uint64_t)mtp > cp_after}); cq.push_back(q); }
                    if (!cand.empty())
                    {
                        const g6s2::CpPick pk = cpr.pick(cand, (uint32_t)cp_step, (uint32_t)mtp + 1, cp_seg);
                        cpr.commit(pk, cand);
                        order.clear();
                        for (size_t i = 0; i < cq.size(); ++i) if (pk.in[i]) order.push_back(cq[i]);
                        if (pk.capped) ++cp_capped;
                    }
                }
                b.round(order);
                for (int q = 0; gpool && q < NSS; ++q)
                    if (!gone[q] && !b.active(q)) { gpool->release(grun[q]); gone[q] = true; }
            }
            if (gpool) fprintf(stderr, "# s2 grow: %ld growths, %ld rounds sat out\n", grows, stalls);
            if (cp_step) fprintf(stderr, "# s2 GR8_CP_STEP_ROWS=%d%s: %ld capped rounds (contexts past %llu)\n", cp_step, cp_seg ? " seg" : "",
                                 cp_capped, (unsigned long long)cp_after);
            for (int q = 0; q < NSS; ++q) { gen[q] = b.result(q); sst[q] = b.stats(q); }
        }
        for (int q = 0; q < NSS; ++q)
        {
            printf("q%d generated", q);
            for (int t : gen[q]) printf(" %d", t);
            printf("\n");
            long tok = 0, rounds = sst[q].rounds;
            tok = sst[q].tokens;
            fprintf(stderr, "# s2 session %d: %ld rounds, %ld tokens, accepted", q, rounds, tok);
            for (size_t a = 0; a < sst[q].acc.size(); ++a) fprintf(stderr, " %zu:%ld", a, sst[q].acc[a]);
            fprintf(stderr, "\n");
        }
        size_t free1 = 0;
        G6RT_CK(cudaMemGetInfo(&free1, &total));
        fprintf(stderr, "# s2: %zu step layouts (%s), device free memory %.1f MiB lower after them (graphs, replay entries, bound layers)\n",
                prepped.size(), graph ? "graphs" : "plain launches", ((double)free0 - (double)free1) / 1048576.0);
        static const char* kn[6] = {"verify/prompt", "first draft", "chain", "S=1 today's path verify/prompt", "S=1 today's path first draft",
                                    "S=1 today's path chain"};
        for (auto& kv : tk)
        {
            std::vector<double> v = kv.second;
            std::sort(v.begin(), v.end());
            fprintf(stderr, "# s2 %s steps M=%d: %zu, p50 %.3f ms min %.3f ms (" M4_RIT ")\n", kn[kv.first.first], kv.first.second, v.size(),
                    v[v.size() / 2], v[0]);
        }
        printf("# m4sim: %d steps, %d rank lines differ from rank 0\n", steps, bad);
        return bad ? 1 : 0;
    }
#endif
    if (minv >= 0)                      // --minv (header): the row-count sweep, per --prompt
    {
        u64 sc = 0;
        for (size_t q = 0; q < plans.size(); ++q)
        {
            const Plan& p = plans[q];
            const int n = (int)p.prompt.size();
            for (Model& m : R) reset(m, st);
            G6RT_CK(cudaStreamSynchronize(st));
            printf("seq %zu prompt %d tokens, minv from row %d\n", q, n, minv);
            auto rows = [&](int a, int M) {   // prompt rows a..a+M-1, teacher-forced, as step_inputs makes a prompt step
                StepIn si;
                memset(&si, 0, sizeof si);
                si.step = ++sc; si.M = M;
                for (int r = 0; r < M; ++r)
                {
                    si.tok[r] = p.prompt[a + r];
                    si.pos[r] = a + r;
                    si.tgt[r] = a + r + 1 < n ? p.prompt[a + r + 1] : -1;
                    si.srow[r] = glue::SampleRow{p.inv_temp, p.seed, 0u, a + r + 1, 0, p.top_p, 0};
                }
                si.context = a + M;
                return si;
            };
            StepOut so[NR];
            int s = 0;
            for (int a = 0; a < minv; a += p.chunk, ++s)
            {
                const StepIn si = rows(a, std::min(p.chunk, minv - a));
                run_main(si, so);
                lines("prefix", false, so, s, si.M);
                if (row_lines_on) row_lines(q, s, si, so);
                ++steps;
            }
            for (int M : minv_rows)
            {
                if (minv + M > n) continue;
                const StepIn si = rows(minv, M);
                const double ms = run_main(si, so);
                lines("minv", false, so, s, M);
                row_lines(q, s, si, so);
                fprintf(stderr, "# seq %zu minv step %d M %d: %.3f ms for the ranks in turn\n", q, s, M, ms);
                ++s; ++steps;
            }
        }
        printf("# m4sim: %d steps, %d rank lines differ from rank 0\n", steps, bad);
        return bad ? 1 : 0;
    }
    if (!serve.empty()) serve_ready(serve);
    for (size_t q = 0;; ++q)
    {
        Plan p;
        if (serve.empty())
        {
            if (q >= plans.size()) break;
            p = plans[q];
        }
        else
        {
            ServeReq rq;
            if (!serve_next(serve, q, glue::VOCAB, rq)) break;
            pt.start(serve + "/req." + std::to_string(q));
            p = plan;
            p.prompt = rq.prompt; p.n_gen = rq.n_gen; p.seed = rq.seed;
            p.inv_temp = rq.temp > 0.f ? 1.f / rq.temp : 0.f;
            p.top_p = rq.top_p;
            em.open(serve, q, true, rq);
            if (p.prompt.empty() || p.n_gen < 1 || (int)p.prompt.size() + p.n_gen + 2 * mtp > cap)
            {
                em.end("error", 0, 0, 0, nullptr);
                continue;
            }
            if (MP) p.first = (int)p.prompt.size() - 1;
        }
        // prefix reuse: rows 0..skip-1 hold the same tokens as the previous sequence (prompt + generated), so their cache rows stay
        // (every layer's KV and index keys, and the MTP layer's); processing restarts at row skip and overwrites the rest
        int skip = 0;
        if (reuse && q > 0)
        {
            // hist = the previous prompt + what it generated; its last token was never fed, so it has no cache row
            while (skip < (int)hist.size() - 1 && skip < (int)p.prompt.size() - 1 && hist[skip] == p.prompt[skip]) ++skip;
        }
        if (!skip)
        {
            if (rt[0]) rt_start();
#if defined(DEC_S2) && defined(G6_CP) && G6_CP
            if (knob::test_s2_xlist())                 // xlist gate: clear the run only (s2_reset_pages, its classes)
            {
                const int most = std::max(R[0].s2->pool_pages, DR[0].d.s2->pool_pages);
                for (Model& m : R) s2_reset_pages(m, pf_xlist_pages, st, most);
                for (Draft& D : DR) s2_reset_pages(D.d, pf_xlist_pages, st, most);
            }
            else if (knob::test_s2_pfbase())           // base-page gate: clear the run only (s2_reset_pages)
            {
                const int most = std::max(R[0].s2->pool_pages, DR[0].d.s2->pool_pages);
                for (Model& m : R) s2_reset_pages(m, s2_run_list(pf_base, pf_pages), st, most);
                for (Draft& D : DR) s2_reset_pages(D.d, s2_run_list(pf_base, pf_pages), st, most);
            }
            else
#endif
            {
                for (Model& m : R) reset(m, st);
                for (Draft& D : DR) reset(D.d, st);
            }
        }
        if (skip && rt[0] && rt[0]->local)   // release: the rows below skip stay, the tail past it goes
        {
            // GR8_TEST_RT_ADOPT_SLOT=1: the next sequence takes the records over in another slot, as a g6m4 grant at the
            // boundary its run retires on does (rt_adopt from the retiring slot); the old slot's retirement then finds
            // nothing. Else in place
            const int to = knob::test_rt_adopt_slot() ? 1 - rt_q : rt_q;
            for (Model& m : R)
            {
                RtTier& t = *rt[m.rank];
                rt_adopt(m, t, rt_q, to, t.seq[rt_q].list, skip, st);
                rt_end(t, rt_q == to ? 2 : rt_q, st);   // the old slot's retirement
            }
            rt_q = to;
        }
        if (p.first < skip) p.first = skip;
        if (serve.empty()) pt.start("");
        else pt.lap("open");
        G6RT_CK(cudaStreamSynchronize(st));
        pt.lap("reset");
        if (skip && (knob::test_kv_tier_check() || knob::test_kv_ranks_cmp()))
            kv_tier_check(R, DR, (skip + 63) / 64, cap, st);
        if (skip) printf("seq %zu prompt %zu tokens, %d reused\n", q, p.prompt.size(), skip);
        else printf("seq %zu prompt %zu tokens\n", q, p.prompt.size());
        const int npf = p.first;
        for (int a = skip; a < npf; a += MP)
        {
            if (two && npf - a > MP)             // two sub-batches as two lanes
            {
                const int MA = MP, MB = npf - a - MP < MP ? npf - a - MP : MP;
                std::vector<int> pos(MA + MB);
                for (int r = 0; r < MA + MB; ++r) pos[r] = a + r;
                rt_spill_all(a, a + MA + MB);
                for (Model& m : R)
                {
                    pf_inputs(PF[m.rank], MA, p.prompt.data() + a, pos.data());
                    pf_inputs(PF2[m.rank], MB, p.prompt.data() + a + MA, pos.data() + MA);
                }
                pt.lap("inputs_h2d");
                const auto t0 = std::chrono::steady_clock::now();
                enqueue_pf2(MA, MB, a + MA, a + MA + MB, ls0, ls0b);
                G6RT_CK(cudaStreamSynchronize(st));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                pt.lap("prefill");
                ls0 += NL; ls0b += NL;
                if (mtp)
                    for (int lane = 0; lane < 2; ++lane)
                    {
                        const int M = lane ? MB : MA, a0 = lane ? a + MA : a;
                        for (Model& m : R) pf_draft_inputs(DQ[m.rank], M, p.prompt.data() + a0 + 1, pos.data() + (a0 - a));
                        for (Model& m : R) pf_draft(DR[m.rank], DQ[m.rank], (lane ? PF2 : PF)[m.rank].x, M, a0 + M, st);
                        G6RT_CK(cudaStreamSynchronize(st));
                        for (Draft& D : DR) if (const unsigned ae = attn_errors(D.d)) { fprintf(stderr, "m4sim: MTP layer attention error word %08x, prefill rows %d..\n", ae, a0); return 3; }
                    }
                pt.lap("draft_prefill");
                if (const auto& dd = knob::test_pf_draftdump(); mtp && dd)   // measurement only (PF_DRAFTKV screen): the MTP
                    for (Model& m : R)                                           // layer's caches -> <dir>/r<rank>.s<seq>.{kv,idx}
                    {
                        const G6Attn& c = DR[m.rank].d.layers[0].ab.args;
                        const size_t slots = (size_t)c.page_size * c.page_count;
                        const std::string b = *dd + "/r" + std::to_string(m.rank) + ".s" + std::to_string(q);
                        for (int k = 0; k < 2; ++k)
                        {
                            const void* src = k ? c.index_cache : c.mla_cache;
                            if (!src) continue;
                            std::vector<uint8_t> h(slots * (k ? g6kv::IDX_ROW : g6kv::ROW));
                            G6RT_CK(cudaMemcpy(h.data(), src, h.size(), cudaMemcpyDeviceToHost));
                            FILE* f = fopen((b + (k ? ".idx" : ".kv")).c_str(), "wb");
                            if (!f) die("GR8_TEST_PF_DRAFTDUMP: cannot write " + b);
                            fwrite(h.data(), 1, h.size(), f); fclose(f);
                        }
                    }
                unsigned e;
                G6RT_CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
                if (e) { fprintf(stderr, "m4sim: fabric error word %08x in prefill rows %d.. of seq %zu\n", e, a, q); return 3; }
                double hash_ms = 0;
                for (int lane = 0; lane < 2; ++lane)
                {
                    std::vector<Prefill>& L = lane ? PF2 : PF;
                    const int M = lane ? MB : MA, a0 = lane ? a + MA : a;
                    // test hook GR8_TEST_PF_HASH_POKE=rank,row: +1 ulp on the first word of that lane-0 row on that rank before
                    // the cross-rank check (must print RANK n DIFFERS)
                    if (const auto& pk = knob::test_pf_hash_poke(); pk && pk->size() >= 2 && lane == 0)
                    {
                        const int pr = (int)(*pk)[0], row = (int)(*pk)[1];
                        if (pr >= 0 && pr < NR && row >= 0 && row < M)
                        {
                            uint32_t w;
                            uint32_t* at = reinterpret_cast<uint32_t*>(L[pr].resid) + static_cast<size_t>(row) * HID;
                            G6RT_CK(cudaMemcpy(&w, at, 4, cudaMemcpyDeviceToHost));
                            ++w;
                            G6RT_CK(g6h2d::copy(at, &w, 4));
                            fprintf(stderr, "# poke: rank %d row %d +1 ulp\n", pr, a0 + row);
                        }
                    }
                    const auto th = std::chrono::steady_clock::now();
                    const uint64_t h0 = pf_hash(L[0], M);
                    hash_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
                    for (Model& m : R)
                    {
                        if (const unsigned ae = attn_errors(m)) { fprintf(stderr, "m4sim: attention error word %08x, rank %d, prefill rows %d..\n", ae, m.rank, a0); return 3; }
                        if (pf_hash(L[m.rank], M) != h0) { ++bad; printf("RANK %d DIFFERS in prefill rows %d..%d\n", m.rank, a0, a0 + M - 1); }
                    }
                    printf("prefill rows %d..%d resid %016llx\n", a0, a0 + M - 1, (unsigned long long)h0);
                    pf_resdump(L[0], M, q, a0);
                }
                fprintf(stderr, "# seq %zu prefill %d + %d rows (two lanes): %.3f ms for the " M4_RIT "\n", q, MA, MB, ms);
                fprintf(stderr, "# seq %zu pf_hash rank 0 both lanes (what one g6m4 rank does): %.3f ms\n", q, hash_ms);
                pt.lap("checks_hash_x6");
                a += MP;
                continue;
            }
            const int M = npf - a < MP ? npf - a : MP;
            std::vector<int> pos(M);
            for (int r = 0; r < M; ++r) pos[r] = a + r;
            rt_spill_all(a, a + M);
            for (Model& m : R) pf_inputs(PF[m.rank], M, p.prompt.data() + a, pos.data());
            const auto t0 = std::chrono::steady_clock::now();
            enqueue_pf(M, a + M, ls0);
            G6RT_CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ls0 += NL;
            if (mtp)
            {
                for (Model& m : R) pf_draft_inputs(DQ[m.rank], M, p.prompt.data() + a + 1, pos.data());
                for (Model& m : R) pf_draft(DR[m.rank], DQ[m.rank], PF[m.rank].x, M, a + M, st);
                G6RT_CK(cudaStreamSynchronize(st));
                for (Draft& D : DR) if (const unsigned ae = attn_errors(D.d)) { fprintf(stderr, "m4sim: MTP layer attention error word %08x, prefill rows %d..\n", ae, a); return 3; }
            }
            unsigned e;
            G6RT_CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
            if (e) { fprintf(stderr, "m4sim: fabric error word %08x in prefill rows %d.. of seq %zu\n", e, a, q); return 3; }
            const uint64_t h0 = pf_hash(PF[0], M);
            for (Model& m : R)
            {
                if (const unsigned ae = attn_errors(m)) { fprintf(stderr, "m4sim: attention error word %08x, rank %d, prefill rows %d..\n", ae, m.rank, a); return 3; }
                if (pf_hash(PF[m.rank], M) != h0) { ++bad; printf("RANK %d DIFFERS in prefill rows %d..%d\n", m.rank, a, a + M - 1); }
            }
            printf("prefill rows %d..%d resid %016llx\n", a, a + M - 1, (unsigned long long)h0);
            pf_resdump(PF[0], M, q, a);
            fprintf(stderr, "# seq %zu prefill %d rows: %.3f ms for the " M4_RIT "\n", q, M, ms);
        }
        // GR8_TEST_KV_HASH=1 (measurement, after the prefill): per layer, FNV of the stored latent record of
        // every prompt position < npf in logical order, read from every rank that stores it (all ranks in a replicated
        // build; the owner, plus every rank below R, under CP); holders must agree byte for byte
        if (knob::test_kv_hash() && npf > 0)
        {
            G6RT_CK(cudaStreamSynchronize(st));
            for (int i = 0; i < NL; ++i)
            {
                uint64_t h = 0xcbf29ce484222325ull;
                int mism = 0;
                std::vector<std::vector<uint8_t>> kv(NR);
                std::vector<std::vector<int>> tb(NR);
                for (Model& m : R)
                {
                    const G6Attn& c = m.layers[i].ab.args;
                    kv[m.rank].resize((size_t)c.page_count * c.page_size * g6kv::ROW);
                    tb[m.rank].resize(c.table_size);
                    G6RT_CK(cudaMemcpy(kv[m.rank].data(), c.mla_cache, kv[m.rank].size(), cudaMemcpyDeviceToHost));
                    G6RT_CK(cudaMemcpy(tb[m.rank].data(), c.block_table, tb[m.rank].size() * 4, cudaMemcpyDeviceToHost));
                }
                const int ps = R[0].layers[i].ab.args.page_size;
                for (int x = 0; x < npf; ++x)
                {
                    const uint8_t* ref = nullptr;
                    for (int r = 0; r < NR; ++r)
                    {
                        const int pg = tb[r][x / ps];
                        if (pg < 0) continue;
                        const uint8_t* rec = kv[r].data() + ((size_t)pg * ps + x % ps) * g6kv::ROW;
                        if (!ref) ref = rec;
                        else if (memcmp(ref, rec, g6kv::ROW)) ++mism;
                    }
                    if (!ref) die("GR8_TEST_KV_HASH: position " + std::to_string(x) + " stored by no rank");
                    h = fnv(h, ref, g6kv::ROW);
                }
                printf("kvhash seq %zu layer %d positions %d %016llx%s\n", q, layers[i], npf, (unsigned long long)h,
                       mism ? " HOLDERS DIFFER" : "");
                if (mism) ++bad;
            }
        }
        if (mtp)
        {
            StepOut so[NR], sd[NR];
            auto rm = [&](const StepIn& si, int s, double& ms) {
                rt_spill_all(si.pos[0], si.context);
                ms += run_main(si, so);
                if (rlf) route_log_line(rlf, R[0], layers, q, s, si.M, si.pos[0], p.prompt.size());
                lines("step", false, so, s, si.M);
                if (row_lines_on) row_lines(q, s, si, so);
                if (top > 0) for (Model& m : R) { std::string tl; top_lines(m, s, si.M, top, tl); fputs(tl.c_str(), stdout); }
#if G6_MODEL_FLASH
                logit_dump(s, mtp_rows(si, so[0], (int)p.prompt.size(), mtp > 0 && !p.rs));
#else
                logit_dump(s, si.M);
#endif
                return so[0];
            };
            auto rd = [&](const StepIn& di, bool chain, int s, double& ms) {
                ms += run_draft(di, chain, sd);
                const int t = lines(chain ? "chain" : "draft", true, sd, s, di.M);
                dcheck(chain ? "chain" : "draft", s, 0, di.M, sd);
                if (!mtp_dump.empty() && di.step == 1)               // the first prompt step's draft pass
                {
                    const int M = di.M;
                    dumpf("a.tok.i32", DR[0].d.tok, M * 4); dumpf("a.pos.i32", DR[0].d.pos, M * 4);
                    dumpf("a.main_x.f16", R[0].x, (size_t)M * HID * 2);
                    dumpf("a.eh_in.f16", DR[0].d.eh_in, (size_t)M * 2 * HID * 2); dumpf("a.eh_out.f16", DR[0].d.eh_out, (size_t)M * HID * 2);
                    dumpf("a.resid.f32", DR[0].d.resid, (size_t)M * HID * 4); dumpf("a.x.f16", DR[0].d.x, (size_t)M * HID * 2);
                    dumpf("a.hprev.f16", DR[0].hprev, HID * 2);
                }
                if (!mtp_dump.empty() && di.step == 2 && chain)      // ... and the chain step after it (one prompt step only)
                {
                    dumpf("b.tok.i32", DR[0].d.tok, 4); dumpf("b.pos.i32", DR[0].d.pos, 4);
                    dumpf("b.eh_in.f16", DR[0].d.eh_in, 2 * HID * 2); dumpf("b.eh_out.f16", DR[0].d.eh_out, HID * 2);
                }
                return DraftOut{t, sd[0].lp[di.M - 1]};
            };
            std::function<bool(const int*, int, int)> emit;
            if (em.on) emit = [&](const int* t, int k, int) { pt.first_token(q); return em.push(t, k); };
            pt.lap("pre_decode");
            const std::vector<int> gen = mtp_sequence(p, mtp, step0, dstep, rm, rd, mtp_stats, steps, emit, &spec);
            hist = p.prompt; hist.insert(hist.end(), gen.begin(), gen.end());
            printf("generated");
            for (int t : gen) printf(" %d", t);
            printf("\n");
            em.end(nullptr, mtp_stats.rounds, mtp, mtp_stats.tokens, mtp_stats.acc, mtp_stats.drafted);
            continue;
        }
        const int PS = prompt_steps(p), NS = total_steps(p);
        int last_tok = 0, ns_run = NS;
        std::vector<int> gen;
        int pfw_skip = 0;   // GR8_TEST_DS41_M4_PFW: prompt steps the W-row chunks replaced
        (void)pfw_skip;
        for (int s = 0; s < NS; ++s)
        {
            const int M = step_rows(p, s);
            const StepIn si = step_inputs(p, s, last_tok, step0);
            rt_spill_all(si.pos[0], si.context);
#if G6_MODEL_DS41
            // GR8_TEST_DS41_M4_PFW=W (test only, the bounded replay check): at step 0 the prompt's first
            // floor((n-1)/W)*W tokens run as W-row non-final prefill chunks the way g6m4's prefill hook runs them (tok / pos / tgt / step /
            // cells set from the host, nonfinal_plan() split by GR8_DS_PF_TAIL, no head; 0 = unsplit); the prompt steps they cover are skipped
            // and the remaining steps run normally. Prints "pfw" lines: per chunk, rank and layer, fnv of the attention / MoE partial,
            // and of the trunk after the chunk. GR8_DS_PF_TAIL = 0 and = W must print the same lines (and the same logits after).
            if (pfw && s == 0)
            {
                const int n = (int)p.prompt.size(), npf = (n - 1) / pfw * pfw;
                if (p.first || p.chunk <= 0 || pfw % p.chunk || npf < pfw) die("GR8_TEST_DS41_M4_PFW: needs first 0, W a multiple of --chunk and a prompt of more than W tokens");
                for (int k = 0; k * pfw < npf; ++k)
                {
                    const int first = k * pfw, Mw = pfw, ctx = first + Mw;
                    const u64 seq = step_inputs(p, first / p.chunk, 0, step0).step;   // the id of a prompt step this chunk replaces: never reused
                    std::vector<int> pos(Mw), tgt(Mw, -1);
                    for (int r = 0; r < Mw; ++r) pos[r] = first + r;
                    const int pages = (ctx + 63) / 64;
                    std::vector<G6AttnStepCell> cells(R[0].nl, G6AttnStepCell{ctx, pages, pages, 0});
                    std::vector<std::vector<ds41::Op>> keep_plan(NR);
                    std::vector<ds41::Index> keep_idx(NR);
                    ds41::br::Split split;
                    for (Model& m : R)
                    {
                        G6RT_CK(cudaMemcpyAsync(m.tok, p.prompt.data() + first, Mw * sizeof(int), cudaMemcpyHostToDevice, st));
                        G6RT_CK(cudaMemcpyAsync(m.pos, pos.data(), Mw * sizeof(int), cudaMemcpyHostToDevice, st));
                        G6RT_CK(cudaMemcpyAsync(m.tgt, tgt.data(), Mw * sizeof(int), cudaMemcpyHostToDevice, st));
                        G6RT_CK(cudaMemcpyAsync(m.stepp, &seq, sizeof seq, cudaMemcpyHostToDevice, st));
                        G6RT_CK(cudaMemcpyAsync(m.cells, cells.data(), cells.size() * sizeof(cells[0]), cudaMemcpyHostToDevice, st));
                        if (ds41_idx_set_chunk(&m, ctx) != 0) die("GR8_TEST_DS41_M4_PFW: index chunk bound refused");
                        const auto nf = ds41::dsp::pf::nonfinal_plan(m.ds41_plan, false);
                        const std::string ck = ds41::dsp::pf::check_nonfinal_plan(m.ds41_plan, nf, false);
                        if (!ck.empty()) die("GR8_TEST_DS41_M4_PFW: " + ck);
                        split = pf_tail ? ds41::br::split_plan(nf, layers) : ds41::br::Split{nf, nf.size(), -1};
                        if (pf_tail) { const std::string c2 = ds41::br::check_split(nf, split, layers); if (!c2.empty()) die("GR8_TEST_DS41_M4_PFW: " + c2); }
                        keep_plan[m.rank] = m.ds41_plan; keep_idx[m.rank] = m.ds41_idx;
                        m.ds41_plan = split.ops; m.ds41_idx = ds41::index(split.ops);
                    }
                    const int late = split.on() ? ds41::br::late_rows(Mw, pf_tail) : Mw;
                    for (Model& m : R)
                    {
                        if (split.on()) { prepare_ds41_prefill(m, Mw, st, 0, split.i_late); prepare_ds41_prefill(m, late, st, split.i_late, m.nl); }
                        else prepare_ds41_prefill(m, Mw, st);
                        m.ds41_pf_late = late;
                    }
                    auto h = [&](const void* d, size_t nb) {
                        std::vector<uint8_t> b(nb);
                        G6RT_CK(cudaMemcpy(b.data(), d, nb, cudaMemcpyDeviceToHost));
                        return (unsigned long long)fnv(0xcbf29ce484222325ull, b.data(), nb);
                    };
                    for (Model& m : R) ds41_unit(m, ds41::U_EMBED, 0, Mw, st);
                    for (int i = 0; i < NL; ++i)
                    {
                        const int Mi = split.on() && i >= split.i_late ? late : Mw;
                        if (split.on() && i == split.i_late) ds41_attn_set_win_floor(ds41::br::win_floor(ctx, Mw, pf_tail));
                        const size_t part = (size_t)Mi * HID * 2;
                        for (Model& m : R) ds41_unit(m, ds41::U_ATTN, i, Mi, st);
                        deliver(2 * i, part);
                        for (Model& m : R) ds41_unit(m, ds41::U_CONS_A, i, Mi, st);
                        for (Model& m : R) ds41_unit(m, ds41::U_MLP, i, Mi, st);
                        deliver(2 * i + 1, part);
                        G6RT_CK(cudaStreamSynchronize(st));
                        for (Model& m : R)
                            printf("pfw seq %zu chunk %d first %d rank %d L %d rows %d attn %016llx ffn %016llx\n", q, k, first, m.rank, R[0].layers[i].l, Mi,
                                   h(m.sc.part[0], part), h(m.sc.part[1], part));
                        // U_CONS_F(i_late - 1) ends with ST_PF_COMPACT (W rows); the last layer has none (nonfinal_plan drops ST_FINISH)
                        if (!R[0].ds41_idx.get(ds41::U_CONS_F, i).empty()) for (Model& m : R) ds41_unit(m, ds41::U_CONS_F, i, Mi, st);
                    }
                    ds41_attn_set_win_floor(0);
                    G6RT_CK(cudaStreamSynchronize(st));
                    check_fabric("pfw");
                    for (Model& m : R)
                    {
                        printf("pfw seq %zu chunk %d first %d rank %d trunk rows %d %016llx\n", q, k, first, m.rank, late,
                               h(m.resid4, (size_t)late * geom::HC * HID * sizeof(ds_mhc::trunk_t)));
                        m.ds41_pf_late = 0;
                        if (ds41_idx_set_chunk(&m, 0) != 0) die("GR8_TEST_DS41_M4_PFW: index chunk reset refused");
                        m.ds41_plan = keep_plan[m.rank]; m.ds41_idx = keep_idx[m.rank];
                    }
                }
                pfw_skip = npf / p.chunk;
                for (Model& m : R) prepare(m, M, st);   // back to the decode shapes (ready[][] stays as it was)
                G6RT_CK(cudaStreamSynchronize(st));
            }
            if (pfw && s < pfw_skip) continue;
#endif
            const int k = bucket(si.context, false);
            if (!ready[k][M])
            {
                for (Model& m : R) prepare(m, M, st);
                G6RT_CK(cudaStreamSynchronize(st));
                if (graph)
                    for (int pc = gsplit ? 0 : -1; pc < (gsplit ? 2 : 0); ++pc)       // DEC_GSPLIT: parts A, B
                    {
                        cudaGraph_t g;
#if G6_MODEL_DS41
                        if (ds41_span_on() && pc != 1) ds41_span_begin(span_sets[&exec[k][M]]);   // part B's units are not stamped
#endif
                        G6RT_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                        enqueue(M, si.context, pc, gsplit);
#if G6_MODEL_DS41
                        ds41_span_end(st);
#endif
                        G6RT_CK(cudaStreamEndCapture(st, &g));
                        size_t nodes = 0;
                        G6RT_CK(cudaGraphGetNodes(g, nullptr, &nodes));
                        G6RT_CK(cudaGraphInstantiate(pc == 1 ? &exec2[k][M] : &exec[k][M], g, 0));
                        G6RT_CK(cudaGraphDestroy(g));
                        fprintf(stderr, "# graph%s for M=%d bucket %d: %zu nodes (six ranks + loopback)\n", pc < 0 ? "" : pc ? " split part B" : " split part A",
                                M, R[0].bk[k], nodes);
                    }
                ready[k][M] = true;
            }
            put_in(in, si);
            const auto t0 = std::chrono::steady_clock::now();
            if (graph) launch_main(k, M);
            else enqueue(M, si.context);
            G6RT_CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            unsigned e;
            G6RT_CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
            if (e) { fprintf(stderr, "m4sim: fabric error word %08x at seq %zu step %d\n", e, q, s); return 3; }
            StepOut so[NR];
            G6RT_CK(cudaMemcpy(so, out, sizeof so, cudaMemcpyDeviceToHost));

            std::string line0;
            for (Model& m : R)
            {
                if (so[m.rank].attn_err) { fprintf(stderr, "m4sim: attention error word %08x, rank %d seq %zu step %d\n", so[m.rank].attn_err, m.rank, q, s); return 3; }
                std::string line;
                const int t = step_line(m, so[m.rank], s, M, line);
                if (m.rank == 0) { line0 = line; last_tok = t; }
                else if (line != line0) { ++bad; printf("RANK %d DIFFERS: %s\n", m.rank, line.c_str()); }
            }
            printf("%s\n", line0.c_str());
            if (row_lines_on) row_lines(q, s, si, so);
            if (top > 0) for (Model& m : R) { std::string tl; top_lines(m, s, M, top, tl); fputs(tl.c_str(), stdout); }
            logit_dump(s, M);
            if (s >= PS - 1) gen.push_back(last_tok);
            fprintf(stderr, "# seq %zu step %d M %d: %.3f ms for the " M4_RIT "\n", q, s, M, ms);
            if (s >= PS + 2) t1.push_back(ms);
            if (s >= PS - 1 && em.on) pt.first_token(q);
            if (s >= PS - 1 && em.on && em.push(&last_tok, 1)) { ns_run = s + 1; break; }
        }
        step0 += ns_run;
        steps += ns_run;
        em.end(nullptr, 0, 0, 0, nullptr);
        hist = p.prompt; hist.insert(hist.end(), gen.begin(), gen.end());
        printf("generated");
        for (int t : gen) printf(" %d", t);
        printf("\n");
    }
#if G6_MODEL_DS41
    ds41_span_flush();   // GR8_DS_SPAN: the last step's spans (no-op when off)
#endif
    if (pf_prof().on) { pf_prof().print(M4_RIT ","); qo_prof().print(); }
    if (!t1.empty())
    {
        std::sort(t1.begin(), t1.end());
        fprintf(stderr, "# single-row step, " M4_RIT ", %s: p50 %.3f ms min %.3f ms (%.1f us per rank per layer at p50), %d layers\n",
                graph ? "one graph" : "plain launches", t1[t1.size() / 2], t1[0], t1[t1.size() / 2] * 1000 / NR / NL, NL);
    }
    if (mtp) mtp_stats.print(mtp, M4_RIT);
    for (int r = 0; r < NR && rt[0]; ++r)
        fprintf(stderr, "# GR8_RT_STORE rank %d: %llu rows spilled, %llu fetched, %llu read locally (no slot); %llu pages released, "
                        "%d of %d local pages at most\n", r, (unsigned long long)rt[r]->spilled, (unsigned long long)rt_fetched(*rt[r]),
                (unsigned long long)rt_local(*rt[r]), (unsigned long long)rt[r]->released, rt[r]->peak, rt[r]->local);
    for (int r = 0; r < NR && rt[0]; ++r)
        if (rt[r]->check) rt_check_print(("spilled rows, rank " + std::to_string(r)).c_str(), rt[r]->spill_ck);
    if (rt[0] && rt[0]->sel_layers)
        fprintf(stderr, "# GR8_RT_SELSTAT: %llu sampled layer fills selected %llu of %llu released rows (%.1f%%)\n",
                (unsigned long long)rt[0]->sel_layers, (unsigned long long)rt[0]->sel_rows, (unsigned long long)rt[0]->sel_rel,
                100.0 * rt[0]->sel_rows / std::max<uint64_t>(1, rt[0]->sel_rel));
    if (rt[0] && rt[0]->hold)
        for (int r = 0; r < NR; ++r)
            fprintf(stderr, "# GR8_RT_CHECK rank %d: every record had one holder after every change; %llu group pages read back, %llu differed\n", r,
                    (unsigned long long)rt[r]->readback, (unsigned long long)rt[r]->readback_bad);
    for (int r = 0; r < NR && rt[0]; ++r)
        if (rt[r]->hold && rt[r]->stage_ck.rows)
        {
            rt_check_print(("staged prefill rows, rank " + std::to_string(r)).c_str(), rt[r]->stage_ck);
            fprintf(stderr, "# GR8_RT_CHECK rank %d: %llu staged pages under 10 dB or with a rope byte off\n", r, (unsigned long long)rt[r]->stage_bad);
        }
    if (spec.on) fprintf(stderr, "%s\n", spec.summary().c_str());
    if (rlf) fclose(rlf);
    if (ldump) fclose(ldump);
#if G6_MODEL_FLASH
    if(draft_in_dump && fclose(draft_in_dump)) die("draft input dump close failed");
    if(draft_logit_dump && fclose(draft_logit_dump)) die("draft logit dump close failed");
#endif
    if (rdf) fclose(rdf);
    if (idf) fclose(idf);
    if (nc) fprintf(stderr, "# top_p misses %u (target, rank 0) %u (draft, rank 0)\n", topp_misses(R[0]), mtp ? topp_misses(DR[0].d) : 0u);
#if G6_NR == 4
    for (int r = 0; r < NR; ++r) if (qp_roll[r]) qp_roll_print(*qp_roll[r], r);
#endif
    printf("# m4sim: %d steps, %d rank lines differ from rank 0\n", steps, bad);
    if (xt_dev[0])                      // GR8_XTRACE: GPU records of every simulated rank, after the run
    {
        G6RT_CK(cudaDeviceSynchronize());
        const std::string pth = knob::xtrace_out().value_or("/tmp") + "/g6xtrace.m4sim.txt";
        if (FILE* o = fopen(pth.c_str(), "w"))
        {
            fprintf(o, "# g6xtrace v1 m4sim nr=%d ncoll=%d steps=%d (loopback: no proxy records)\n", NR, NC, g6::XT_STEPS);
            for (int r = 0; r < NR; ++r) g6::xt_dump_gpu(o, xt_dev[r], NC, NR, r);
            fclose(o);
            fprintf(stderr, "m4sim: GR8_XTRACE dump -> %s\n", pth.c_str());
        }
    }
    return bad ? 1 : 0;
}
