// S2 batched decode. Included by rank.cuh under -DDEC_S2; every hook there is inert unless
// Model::s2on. Host code plus four new kernels (k_s2_cells in s2_cells.cuh, k_s2_draft_hid, k_s2_draft_keep); the attention
// kernels read per-row bounds (attn.cu, DEC_S2 only).
//
// A step carries the rows of up to S2N sessions, session-major, each session's rows contiguous in position order
// (s2_batch.h Step). Everything but attention is row-invariant (Stage 0) and runs over all M rows as today, with the
// MoE k1 split of the step's row class (A1: S2In::cls, bind::make_layer split_m). Attention runs once per layer over all
// rows of the step (batched, below; GR8_TEST_S2_ATTN_PERSESSION=1: once per session over the session's rows of q_b / kv_a / index
// inputs, then a device copy of its output rows) into the concatenated attention rows (cat) that o_proj's fragment table reads.
// KV: per layer the pool is the layer's OWN binding (y.ab, created by build at s2_pool_slots x the per-session
// reservation, the --cap pages, identity block table). Session slot q owns a list of pool pages (S2Model::run[q], the
// allocator's list: s2/pool.h). Slot q's view = the pool binding's args with the slot's block table
// (one per slot, shared by every layer's view, run_pages entries, -1 past the list), table_size = run_pages (logical
// bound), page_count = the pool's pages (fixed physical bound of the args), and its own index list / output / error
// words. The step cell bounds the live context: table_size = pages(ctx), page_count = the pool's pages (k_s2_cells;
// today's path: k_step_in from StepIn::page_bound). A new list rewrites table CONTENTS only (fixed addresses), so no
// replay entry or graph is re-made.
// S=1 (fresh or 2 -> 1) runs today's path and graphs on the layers' own bindings. s2_solo_pages writes the session's list
// into the layers' tables and the driver sets StepIn::page_bound to the pool's pages.
// Per-session cells [slot][layer] are written by k_s2_cells from the device S2In of the step (written by the driver before
// the launch, like StepIn); the per-session calls run without graphs and without replay entries.
// Batched attention (default; GR8_TEST_S2_ATTN_PERSESSION=1 keeps the per-session calls above): ONE attention call per layer for
// all rows of the step. Per layer one batch view (its own index list and error word, output = cat) and one replay entry keyed
// (bucket of the longest session, layer, M): independent of which sessions and how many rows each has. The per-row bounds and
// block table live in device data (G6AttnRow per row, s2_cells.cuh) that k_s2_cells writes from S2In before the launch, so one
// captured graph serves every session mix of the same M and bucket; the outputs land in the concatenated rows (cat) directly,
// and a shared-index layer reads its source layer's index row by step row.
// Runs past R (S2 below R, the pool's page classes): a split run past R shares batched steps with runs below R. Its slot
// table holds its CP map (s2_set_exclusive; the slot tables span the layers' tables, table_cap). A step whose bucket is
// past R (s2_cp_step) runs launch_attn_cp on the layer's CP batch view (cbv: the batch view with the binding's CP split)
// and its replay entry (cbrp), the rows' tables and bounds per row as above; other steps keep the replicated batch view.
// Draft model (MTP layer): the eh_proj hidden rows are gathered into hcat by a kernel before k_mtp_in (first form:
// the main model's x rows of the session, chain: the session's kept row), and a kernel keeps each session's last row;
// both read S2In (k_s2_draft_hid, k_s2_draft_keep).
#pragma once
#include <map>
#include <memory>
#include <tuple>
#include "s2_cells.cuh"
#include "s2/kv_copy_rows.h"
#include "../kvman-rs/g6kvman.h"
#include "../knobs-rs/gr8_knobs.h"

namespace g6rt
{

// Graph key of an S2 step = (kind, M, bucket) and nothing else: the session layout (sess / row0 / rows / ctx / base / src0)
// is data in S2In, read on the device by k_s2_cells, k_s2_draft_hid and k_s2_draft_keep.
// A graph is valid for any layout of its M rows over the sessions (the host checks the layout against the key at launch).
// The step's bucket (S2Model::bucket) is the largest bucket of its sessions' contexts.
//
// The attention reads its per-row contexts and tables from the per-row cells (s2_cells.cuh, one call per layer). The
// promise holds in the batched form (default). The per-session form (GR8_TEST_S2_ATTN_PERSESSION=1) bakes the layout into its
// replay entries: it is for runs without graphs only (s2_init refuses it with graphs).
constexpr bool S2_ATTN_LAYOUT_FREE = true;
// selected positions per row of a view's index list (Flash: the kpool selection, kvfmt.h)
#if G6_MODEL_FLASH
constexpr int S2_SEL = g6kv::SEL;
#else
constexpr int S2_SEL = 2048;
#endif

struct S2Model
{
    bool graph = false;
    int nslots = 0;
    S2In h{};                         // host copy of the current step (set by the driver before prepare / launch)
    const S2In* in = nullptr;         // device (or pinned host) copy, read by k_s2_cells
    int bk[S2N] = {};                 // graph form: per slot, the bucket of its context in the current step
    int bucket = 0;                   // graph form: the bucket of the current step (the largest of its sessions' contexts)
    int pool_pages = 0;               // pages of the pool (the layers' own bindings)
    int run_pages = 0;                // the most pages one session's run below R can hold
    int table_cap = 0;                // entries of each slot's table and the views' table_size bound: run_pages, or (S2 below R)
                                      // the layers' table_size, so a split run past R (its CP map) shares the batched steps
    std::vector<int> run[S2N];        // per slot, its pages in table order (empty = unbound: table all -1); s2_set_pages
    int base[S2N] = {};               // per slot, run[q][0]
    int pages[S2N] = {};              // per slot, run[q].size()
    bool exclusive[S2N] = {};         // per slot: a run past R (s2_set_exclusive), solo on the tables as built
    bool ex_split[S2N] = {};          // per slot: that run on the pool's page classes (its own list): its tables are its CP map
    int rp[S2N] = {};                 // per slot, that run's prefix pages: the R it was granted at / 64 (GR8_CP_R2)
    int* table[S2N] = {};             // [nslots] device: the slot's block table, table_cap entries, shared by every layer's view
    int* zero_list = nullptr;         // [pool_pages] device: the pages s2_reset_pages clears
    uint4** copy_tab = nullptr;       // GR8_KV_SHARE_PAGES: [2 * nl] device: each pool binding's latent and index cache (s2_copy_rows)
    g6kvcopy::Copy* copy_buf = nullptr;   // [copy_cap] device: one launch's page copies
    int copy_cap = 0;
    G6AttnStepCell* cells = nullptr;  // [S2N][nl] device
    bool batch = true;                // one attention call per layer for the whole step (false: per session)
    // with batch: the per-session views' one shared ids [MX][S2_SEL] and output [MX][HMAX][256] (never read, see s2_init)
    int* view_ids = nullptr;
    __half* view_out = nullptr;
    G6AttnStepCell* bcells = nullptr; // [nl] device: the batched cells, rows = rowcells + l * MX
    G6AttnRow* rowcells = nullptr;    // [nl][MX] device: per step row, its session's bounds and block table
    const int** tabs = nullptr;       // [S2N][nl] device: the slots' block tables (fixed addresses)
    std::vector<G6AttnBinding*> bv;   // [nl] the batch views
    std::map<std::tuple<int, int, int>, std::unique_ptr<G6AttnReplay>> brp;           // (bucket of the longest session, layer, M)
    // CP builds: the CP batch views (pool binding args with cp_nr / cp_rank kept, rows' tables per row, output = cat) and
    // their replay entries, for steps whose bucket is past R (s2_cp_step): launch_attn_cp runs them on the fabric
    std::vector<G6AttnBinding*> cbv;  // [nl], empty = no CP
    std::map<std::tuple<int, int, int>, std::unique_ptr<G6AttnReplay>> cbrp;          // (bucket, layer, M)
    unsigned** errs = nullptr;        // [S2N][nl] device; unused slots -> zero
    unsigned* zero = nullptr;
    __half* cat = nullptr;            // [MX][heads * 256] the step's attention rows, session-major
    std::vector<std::vector<G6AttnBinding*>> sab;            // [nl][S2N] the slots' views
    std::vector<G6AttnBinding*> pool;                        // [nl] the layers' own bindings (the pool)
    std::vector<std::vector<int>> tab0;                      // [nl] S2 below R: the pool tables as built (base-0 solo = today)
    std::vector<std::unique_ptr<G6AttnBinding>> views;       // shallow views of a pool binding (never released / reset)
    std::map<std::tuple<int, int, int>, std::unique_ptr<bind::Layer>> L;              // (layer, M, cls)
    __half *hcat = nullptr, *hprev_b = nullptr;              // draft model: [MX][HID], [S2N][HID]
    __half *replay_x = nullptr; int *replay_on = nullptr;    // E8: dedicated lazy-MTP replay buffer (never writes m.x)
#if G6_MODEL_FLASH
    float *hcatn = nullptr, *hprevn_b = nullptr;             // Flash draft model: the FP32 hidden rows, [MX][HID], [S2N][HID]
#endif
    // remote rows release (rt_rows.cuh), set on the main and the draft model alike: a split run's list is its prefix,
    // rt_window pages below place for the main model's tail (the rows tier maps them, through rt_tail), then the
    // drafter's whole tail above place, so no page of the drafter is one the main model releases. 0 = off
    int rt_window = 0;
    // the main model's tail entries of the run with this list (logical page -> page, -1 none), or null: all -1
    std::function<const std::vector<int>*(const std::vector<int>& list)> rt_tail;
    unsigned long long* last_rows = nullptr;                 // draft model, GR8_MTP_LASTROW: bit r = row r is its session's last
    __half* dh2_x = nullptr;                                 // draft model, GR8_MTP_LASTROW + GR8_DRAFT_HEAD2 (M > MXM): [S2N][HID]
    int* dh2_map = nullptr;                                  // [MX]: compacted slot [0, ns) for terminal rows, -1 otherwise
};

// pages base, base + 1, .., base + pages - 1: the contiguous run the allocator grants
inline std::vector<int> s2_run_list(int base_page, int pages)
{
    std::vector<int> t(std::max(pages, 0));
    for (int i = 0; i < pages; ++i) t[i] = base_page + i;
    return t;
}
// 1..most distinct pages, each below `bound` (the model's own pool; a run past R on the page classes carries the
// drafter's pages too, so its callers pass the larger of the two models' pools)
inline void s2_check_pages(const S2Model& s, const std::vector<int>& list, int most, int bound, const char* who)
{
    if (list.empty() || (int)list.size() > most)
        die(std::string(who) + ": " + std::to_string(list.size()) + " pages, want 1.." + std::to_string(most));
    std::vector<bool> seen(bound);
    for (int p : list)
    {
        if (p < 0 || p >= bound || seen[p]) die(std::string(who) + ": page " + std::to_string(p) + " outside the pool or repeated");
        seen[p] = true;
    }
}
// the `at`-th page of `list` below `place` (0-based), -1 when the list has none: a run's pages below place, in list
// order, are its prefix then its shard of the tail past R
inline int s2_list_place(const std::vector<int>& list, int at, int place)
{
    int seen = 0;
    for (int p : list)
        if (p < place && seen++ == at)
            return p;
    return -1;
}
// the table of a run past R on the page classes over its list, n entries: on a CP binding prefix pages lp < rp at
// list[lp], an owned tail page (lp % nr == rank) at the (rp + j)-th page of the list below the pool's pages (j its owned
// index), every other page G6_CP_REMOTE; on a binding without CP (the MTP layer, and the whole draft model) page lp at
// list[lp]. -1 past the list.
inline std::vector<int> s2_cp_map(const S2Model& s, const G6Attn& a, const std::vector<int>& list, int rp, size_t n)
{
    std::vector<int> t(n, -1);
#if defined(G6_CP) && G6_CP
    if (s.rt_window)   // release: the prefix as below, the main tail from the rows tier, the drafter's past the window
    {
        const std::vector<int>* tail = a.cp_nr && s.rt_tail ? s.rt_tail(list) : nullptr;
        for (size_t lp = 0; lp < t.size(); ++lp)
        {
            if ((int)lp < rp) t[lp] = lp < list.size() ? list[lp] : -1;
            else if (!a.cp_nr) t[lp] = lp + s.rt_window < list.size() ? list[lp + s.rt_window] : -1;
            else if ((int)lp % a.cp_nr == a.cp_rank) t[lp] = tail && lp < tail->size() ? (*tail)[lp] : -1;
            else t[lp] = G6_CP_REMOTE;
        }
        return t;
    }
    if (a.cp_nr)
    {
        // Single O(|list| + n) pass matching s2_list_place(list, rp + j++, s.pool_pages):
        // skip the first rp entries below s.pool_pages (the prefix), then yield each
        // subsequent entry below s.pool_pages in list order for owned tail pages.
        size_t idx = 0;
        int skipped = 0;
        while (idx < list.size() && skipped < rp)
            if (list[idx++] < s.pool_pages) ++skipped;
        for (size_t lp = 0; lp < t.size(); ++lp)
        {
            if ((int)lp < rp)
                t[lp] = lp < list.size() ? list[lp] : -1;
            else if ((int)lp % a.cp_nr == a.cp_rank)
            {
                while (idx < list.size() && list[idx] >= s.pool_pages) ++idx;
                t[lp] = idx < list.size() ? list[idx++] : -1;
            }
            else
                t[lp] = G6_CP_REMOTE;
        }
        return t;
    }
#else
    (void)a; (void)rp;
#endif
    for (size_t i = 0; i < t.size() && i < list.size(); ++i) t[i] = list[i];
    return t;
}
// slot q's pages in table order. Host, at a round boundary, outside any capture, no step in flight, on every rank, main
// AND draft model. One copy covers the entries that change. Entries past the list are -1: a step that reads one fails with
// attention error bit 2 (past run_pages, replay validation error 32 or page() error 1). The pages keep their bytes, since
// the scheduler's prefill / decode writes every row the session reads. The CALLER keeps a session's context <= its
// pages x 64 before the launch, and the allocator keeps slots apart.
inline void s2_set_pages(Model& m, int q, const std::vector<int>& list)
{
    S2Model& s = *m.s2;
    if (q < 0 || q >= s.nslots) die("s2_set_pages: slot out of range");
    s2_check_pages(s, list, s.run_pages, s.pool_pages, "s2_set_pages");
    const std::vector<int>& old = s.run[q];
    auto at = [](const std::vector<int>& v, size_t i) { return i < v.size() ? v[i] : -1; };
    // after a run past R on the page classes, run[q] holds that run's whole list and the table holds its CP map, not
    // the list, so the diff has nothing to go on: rewrite the whole table
    const bool unknown = s.ex_split[q];
    size_t lo = 0, hi = unknown ? (size_t)s.table_cap : std::max(old.size(), list.size());
    if (!unknown)
    {
        while (lo < hi && at(old, lo) == at(list, lo)) ++lo;
        while (hi > lo && at(old, hi - 1) == at(list, hi - 1)) --hi;
    }
    if (hi > lo)
    {
        std::vector<int> t(hi - lo);
        for (size_t i = lo; i < hi; ++i) t[i - lo] = at(list, i);
        G6RT_CK(g6h2d::copy(s.table[q] + lo, t.data(), t.size() * 4));
    }
    s.run[q] = list;
    s.base[q] = list[0];
    s.pages[q] = (int)list.size();
    s.exclusive[q] = false;
    s.ex_split[q] = false;
}
// slot q holds a run past its R, rp prefix pages. On the pool's page classes (the run carries its own list) it shares the pool with runs
// below R: alone, the layers' tables become its CP map (s2_solo_cp_pages, written at its prefill and at the mode
// switch); with other sessions, the slot's table holds the same CP map (written here, table_cap entries) and the
// batched steps read it (the CP batch views when the step's bucket is past R, s2_cp_step). `most` (the larger of the
// two models' pools) bounds the list, whose draft-only pages sit past the main model's. Else the run is pages 0, 1, ..
// on the layers' tables as built (s2_solo_built), S=1 only. ex_split records which, so the mode switch rebuilds what
// bind decided (the pool's mode at the grant), not what the stored list's shape suggests.
inline void s2_set_exclusive(Model& m, int q, const std::vector<int>& list, int most, int rp)
{
    S2Model& s = *m.s2;
    if (q < 0 || q >= s.nslots) die("s2_set_exclusive: slot out of range");
    if (!m.s2_below) die("s2_set_exclusive: only S2 below R has runs past R");
    s2_check_pages(s, list, most, most, "s2_set_exclusive");
    // one table per slot serves every layer's view: the layers must agree on the CP split
    const G6Attn& a0 = s.pool[0]->args;
#if defined(G6_CP) && G6_CP
    for (const G6AttnBinding* p : s.pool)
        if (p->args.cp_nr != a0.cp_nr || p->args.cp_rank != a0.cp_rank) die("s2_set_exclusive: the layers' CP splits differ");
#endif
    if (rp < 1 || rp > m.s2_below / 64) die("s2_set_exclusive: prefix pages outside 1..GR8_S2_BELOW / 64");
    const std::vector<int> t = s2_cp_map(s, a0, list, rp, (size_t)s.table_cap);
    G6RT_CK(g6h2d::copy(s.table[q], t.data(), t.size() * 4));
    s.run[q] = list;
    s.base[q] = list.empty() ? 0 : list[0];
    s.pages[q] = (int)list.size();
    s.exclusive[q] = true;
    s.ex_split[q] = true;
    s.rp[q] = rp;
}
// slot q holds a run past R: S=1 only, on the layers' tables as built (s2_solo_built). Its view table is 0, 1, ..
inline void s2_set_exclusive(Model& m, int q)
{
    s2_set_pages(m, q, s2_run_list(0, m.s2->run_pages));
    m.s2->exclusive[q] = true;
}

// the first attention binding's args (Flash: the KDA layers have none)
inline const G6Attn& s2_args0(const Model& m)
{
    for (const Layer& y : m.layers)
        if (y.ab.storage) return y.ab.args;
    die("s2: no attention binding");
}
// once per model, after build, before any S2 step: nslots session slots (views on the pool). The layers' own bindings
// stay allocated but unused while s2on.
inline void s2_init(Model& m, int nslots, cudaStream_t st)
{
    if (nslots < 1 || nslots > S2N) die("s2: 1..S2N session slots");
    S2Model* s = new S2Model();
    s->graph = m.graph;
    s->nslots = nslots;
    s->cells = dmalloc<G6AttnStepCell>((size_t)S2N * m.nl);
    {
        s->batch = !knob::test_s2_attn_persession();
        if (!s->batch && s->graph) die("s2: GR8_TEST_S2_ATTN_PERSESSION=1 bakes the session layout into replay entries; use it without graphs");
#if G6_MODEL_FLASH
        if (!s->batch) die("s2: Flash runs batched attention only (GR8_TEST_S2_ATTN_PERSESSION=1 is GLM's)");
#endif
    }
    s->errs = dmalloc<unsigned*>((size_t)S2N * m.nl);
    s->zero = dmalloc<unsigned>(1);
    int heads = 0;
    for (const Layer& y : m.layers) heads = std::max(heads, y.ab.args.heads);
    s->cat = dmalloc<__half>((size_t)MX * heads * 256);
    s->hcat = dmalloc<__half>((size_t)MX * HID);
    s->hprev_b = dmalloc<__half>((size_t)S2N * HID);
    s->last_rows = dmalloc<unsigned long long>(1);
    s->dh2_x = dmalloc<__half>((size_t)S2N * HID);
    s->dh2_map = dmalloc<int>(MX);
#if G6_MODEL_FLASH
    s->hcatn = dmalloc<float>((size_t)MX * HID);
    s->hprevn_b = dmalloc<float>((size_t)S2N * HID);
#endif
    s->sab.assign(m.nl, std::vector<G6AttnBinding*>(S2N, nullptr));
    s->bv.assign(m.nl, nullptr);
    std::vector<const int*> tabs((size_t)S2N * m.nl, nullptr);
    std::vector<unsigned*> er((size_t)S2N * m.nl, s->zero);
    if (m.s2_below)
    {
        // S2 below R (CP builds): the pool is each layer's own binding as built. A run holds at most
        // s2_below rows, all on the replicated path (pages < R/64 of the CP map are replicated; the views clear cp_nr), so
        // runs may sit on any physical page. Pool pages = the FEWEST physical pages of any rank (the CP tail split
        // differs by one page across ranks), so every rank grants the same runs.
        if (m.s2_below % 64 || m.s2_below / 64 > m.s2_run_pages) die("s2: s2_below must be a multiple of 64 and <= the capacity");
        s->run_pages = m.s2_below / 64;
        const G6Attn& a0 = s2_args0(m);
        s->pool_pages = a0.page_count;
#if defined(G6_CP) && G6_CP
        if (a0.cp_nr)
        {
            if (m.s2_below > m.cp.R) die("s2: s2_below > GR8_CP_R (the runs must stay on the replicated path)");
            const int rp = m.cp.R / 64;
            s->pool_pages = std::min(rp + (a0.table_size - rp) / a0.cp_nr, a0.page_count);   // m.cp.phys may cap it
        }
#endif
    }
    else
    {
#if !G6_MODEL_FLASH
        // Flash: the sessions share the --cap pool (build_flash), each run at most all of it; the page allocator decides
        if (m.s2_pool_slots < nslots) die("s2: set Model::s2_pool_slots >= the session slots before build");
#endif
        s->run_pages = m.s2_run_pages;
        s->pool_pages = m.layers[0].ab.args.page_count;
#if G6_MODEL_FLASH
        // Flash: the KDA layers have no KV binding; the pool is the DSA layers'
        for (const Layer& y : m.layers)
            if (y.ab.storage) { s->pool_pages = y.ab.args.page_count; break; }
#endif
    }
    // S2 below R: a slot's table spans the layers' tables (a split run past R holds its CP map there, s2_set_exclusive)
    s->table_cap = m.s2_below ? s2_args0(m).table_size : s->run_pages;
    if (s->table_cap < s->run_pages) die("s2: the layers' tables are shorter than one run");
    size_t bytes = 0, vbytes = (size_t)s->pool_pages * 4;
    s->zero_list = dmalloc<int>(s->pool_pages);
    for (int q = 0; q < nslots; ++q)
    {
        s->table[q] = dmalloc<int>(s->table_cap);
        G6RT_CK(cudaMemset(s->table[q], 0xff, (size_t)s->table_cap * 4));
        vbytes += (size_t)s->table_cap * 4;
    }
    for (int i = 0; i < m.nl; ++i)
    {
        Layer& y = m.layers[i];
#if G6_MODEL_FLASH
        if (!y.ab.storage) continue;   // a KDA layer: no pool, views or error word (er stays zero, tabs null)
#endif
        if ((m.s2_below ? y.ab.args.page_count < s->pool_pages : y.ab.args.page_count != s->pool_pages) || s->pool_pages < s->run_pages)
            die("s2: pool bindings differ or are smaller than one run");
        if (m.s2_below && y.ab.args.table_size != s->table_cap) die("s2: the layers' table sizes differ");
        s->pool.push_back(&y.ab);
        if (m.s2_below)             // the layer's table as built (CP map / identity): s2_solo_built restores it
        {
            s->tab0.emplace_back(y.ab.args.table_size);
            G6RT_CK(cudaMemcpy(s->tab0.back().data(), y.ab.args.block_table, s->tab0.back().size() * 4, cudaMemcpyDeviceToHost));
        }
        G6AttnBinding* p = &y.ab;
        bytes += p->storage_bytes;
#if G6_MODEL_FLASH
        // Flash: batched attention only, so no per-slot view; the rows' tables are the slots'
        for (int q = 0; q < nslots; ++q) tabs[(size_t)q * m.nl + i] = s->table[q];
#else
        for (int q = 0; q < nslots; ++q)
        {
            s->views.emplace_back(new G6AttnBinding());
            G6AttnBinding* v = s->views.back().get();
            *v = *p;
            v->capacity = y.ab.capacity;
            v->storage_bytes = 0;
            // a view only runs S2 decode steps (StepIn holds <= MX rows); the layer binding is sized for the prefill
            // attention chunk (pf_attn_rows, 1024 served) -> MX rows here, not y.ab.max_rows (78 x 8 views x 14 MB = 8.9 GB/rank)
            v->max_rows = MX;
            G6Attn& a = v->args;
            a.rows = MX;
            a.context = y.ab.capacity;
            a.table_size = s->table_cap;
            a.page_count = p->args.page_count;
            a.block_table = s->table[q];
            // with the batch view a session's view runs no attention call (s2_step's callers are the per-session path):
            // it keeps its table and its reset, and all of them share one ids and output
            if (s->batch && !s->view_ids)
            {
                s->view_ids = dmalloc<int>((size_t)MX * S2_SEL);
                s->view_out = dmalloc<__half>((size_t)MX * g6nr::HMAX * 256);
                vbytes += (size_t)MX * S2_SEL * 4 + (size_t)MX * g6nr::HMAX * 256 * 2;
            }
            a.indices = s->batch ? s->view_ids : dmalloc<int>((size_t)MX * S2_SEL);
            a.output = s->batch ? s->view_out : dmalloc<__half>((size_t)MX * a.heads * 256);
            a.error = dmalloc<unsigned>(1);
            vbytes += (s->batch ? 0 : (size_t)MX * S2_SEL * 4 + (size_t)MX * a.heads * 256 * 2) + 4;
#if defined(G6_CP) && G6_CP
            a.cp_nr = 0; a.cp_rank = 0;   // S2 below R: replicated path (a no-op on non-CP bindings)
#endif
            G6RT_CK(cudaMemset(a.indices, 0xff, (size_t)MX * S2_SEL * 4));
            s->sab[i][q] = v;
            tabs[(size_t)q * m.nl + i] = a.block_table;
            if (!s->batch) er[(size_t)q * m.nl + i] = a.error;
        }
#endif
        if (s->batch)   // the layer's batch view: all rows of a step, output straight into cat, error word of slot 0's entry
        {
            s->views.emplace_back(new G6AttnBinding());
            G6AttnBinding* v = s->views.back().get();
            *v = *p;
            v->capacity = y.ab.capacity;
            v->storage_bytes = 0;
            v->max_rows = MX;
            G6Attn& a = v->args;
            a.rows = MX;
            a.context = y.ab.capacity;
            a.table_size = s->table_cap;
            a.page_count = p->args.page_count;
            a.block_table = s->table[0];   // never read: every row has its own table (G6AttnRow)
            a.indices = dmalloc<int>((size_t)MX * S2_SEL);
#if G6_MODEL_FLASH
            a.output = p->args.output;     // Flash o_proj reads the layer's own output (flash_dsa.cuh make_dsa)
#else
            a.output = s->cat;
#endif
            a.error = dmalloc<unsigned>(1);
            vbytes += (size_t)MX * S2_SEL * 4 + 4;
#if defined(G6_CP) && G6_CP
            a.cp_nr = 0; a.cp_rank = 0;
#endif
            G6RT_CK(cudaMemset(a.indices, 0xff, (size_t)MX * S2_SEL * 4));
            s->bv[i] = v;
            er[i] = a.error;
#if defined(G6_CP) && G6_CP
            // the layer's CP batch view (S2 below R on a CP binding): the batch view's rows and error word, the pool
            // binding's CP split (cp_nr / cp_rank) and physical page count. Runs the steps whose bucket is past R
            // (s2_cp_step) through launch_attn_cp: rows of a split run past R read its CP map, the other rows their
            // runs below R (replicated pages, merged by LSE across the ranks)
            if (m.s2_below && p->args.cp_nr)
            {
                if (MX > p->args.query_tile) die("s2: CP decode needs the step's rows <= the attention query tile");
                if (s->cbv.empty()) s->cbv.assign(m.nl, nullptr);
                s->views.emplace_back(new G6AttnBinding());
                G6AttnBinding* c = s->views.back().get();
                *c = *v;
                G6Attn& ca = c->args;
                ca.cp_nr = p->args.cp_nr; ca.cp_rank = p->args.cp_rank;
                ca.index_table = nullptr;      // index keys sit on the rows' tables' pages
                ca.indices = dmalloc<int>((size_t)MX * S2_SEL);
                vbytes += (size_t)MX * S2_SEL * 4;
                G6RT_CK(cudaMemset(ca.indices, 0xff, (size_t)MX * S2_SEL * 4));
                s->cbv[i] = c;
            }
            else if (!s->cbv.empty()) die("s2: CP and non-CP layers in one model");
#endif
        }
    }
    for (size_t i = 0; i < s->cbv.size(); ++i)   // (Flash: a KDA layer has no binding, so no view)
        if (!s->cbv[i] && m.layers[i].ab.storage) die("s2: CP and non-CP layers in one model");
    if (s->batch)
    {
        s->rowcells = dmalloc<G6AttnRow>((size_t)m.nl * MX);
        s->bcells = dmalloc<G6AttnStepCell>(m.nl);
        s->tabs = dmalloc<const int*>(tabs.size());
        std::vector<G6AttnStepCell> bc(m.nl);
        memset(bc.data(), 0, bc.size() * sizeof(G6AttnStepCell));
        for (int l = 0; l < m.nl; ++l) bc[l].rows = s->rowcells + (size_t)l * MX;
        G6RT_CK(g6h2d::copy(s->bcells, bc.data(), bc.size() * sizeof(G6AttnStepCell)));
        G6RT_CK(g6h2d::copy(s->tabs, tabs.data(), tabs.size() * sizeof(const int*)));
    }
    m.s2 = s;
    // default layout (the m4sim stub): slot q at q x run_pages, full runs, when slots x run fits the pool. Otherwise every
    // slot stays unbound (table all -1) until s2_set_pages.
    const bool fits = (int64_t)nslots * s->run_pages <= s->pool_pages;
    if (fits) for (int q = 0; q < nslots; ++q) s2_set_pages(m, q, s2_run_list(q * s->run_pages, s->run_pages));
    G6RT_CK(g6h2d::copy(s->errs, er.data(), er.size() * sizeof(unsigned*)));
    G6RT_CK(cudaStreamSynchronize(st));
    if (m.rank == 0)
        fprintf(stderr, "# s2: %d session slots, runs of at most %d pages in a pool of %d pages (%s), %d layers: %.3f GB of their attention storage (allocated at bind), %.3f GB new slot views (%d rows), attention %s\n",
                nslots, s->run_pages, s->pool_pages, fits ? "contiguous runs, base = slot x run" : "slots unbound until s2_set_pages", m.nl,
                bytes / 1e9, vbytes / 1e9, MX, s->batch ? "batched (one call per layer)" : "per session");
    m.s2on = true;
}
// new sequences: every view's index list / output / error word (the pool caches: reset(), the layers' own bindings)
inline void s2_reset(Model& m, cudaStream_t st)
{
    for (auto& v : m.s2->views)
    {
        const G6Attn& a = v->args;
        G6RT_CK(cudaMemsetAsync(a.indices, 0xff, (size_t)v->max_rows * S2_SEL * 4, st));
        G6RT_CK(cudaMemsetAsync(a.output, 0, (size_t)v->max_rows * a.heads * 256 * 2, st));
        G6RT_CK(cudaMemsetAsync(a.error, 0, 4, st));
    }
}

// grid (pages of the list), block 256: page list[blockIdx.x] of a latent cache (g6kv::ROW B per row) and an index cache (132 B
// per row, or none) := 0
__global__ void __launch_bounds__(256) k_zero_pages(const int* list, uint4* mla, uint4* index)
{
    const size_t p = (size_t)list[blockIdx.x];
    for (size_t k = threadIdx.x; k < 64 * g6kv::ROW / 16; k += blockDim.x) mla[p * (64 * g6kv::ROW / 16) + k] = make_uint4(0, 0, 0, 0);
    if (index) for (size_t k = threadIdx.x; k < 64 * g6kv::IDX_ROW / 16; k += blockDim.x) index[p * (64 * g6kv::IDX_ROW / 16) + k] = make_uint4(0, 0, 0, 0);
}
// a new session's pages on the layers' own bindings: today's reset() limited to those pages (other sessions' pages
// stay), plus the bindings' per-step words. The whole pool = today's reset(). A run past R on the page classes holds
// pages past this model's pool too (the drafter's tail copy): they are skipped here and cleared on the model that has
// them. Host, at an admission fence, on every rank, main AND draft model, before the session's prefill.
inline void s2_reset_pages(Model& m, const std::vector<int>& list, cudaStream_t st, int most)
{
    const S2Model& s = *m.s2;
    s2_check_pages(s, list, most, most, "s2_reset_pages");
    std::vector<int> mine;
    mine.reserve(list.size());
    for (int p : list)
        if (p < s.pool_pages)
            mine.push_back(p);
    if ((int)mine.size() == s.pool_pages)
    {
        reset(m, st);
        return;
    }
    G6RT_CK(g6h2d::copy(s.zero_list, mine.data(), mine.size() * 4, st));
    for (G6AttnBinding* p : s.pool)
    {
        const G6Attn& a = p->args;
        k_zero_pages<<<(unsigned)mine.size(), 256, 0, st>>>(s.zero_list, static_cast<uint4*>(a.mla_cache), static_cast<uint4*>(a.index_cache));
        G6RT_CK(cudaGetLastError());
        G6RT_CK(cudaMemsetAsync(a.indices, 0xff, (size_t)p->max_rows * S2_SEL * 4, st));
        G6RT_CK(cudaMemsetAsync(a.output, 0, (size_t)p->max_rows * a.heads * 256 * 2, st));
        G6RT_CK(cudaMemsetAsync(a.error, 0, 4, st));
    }
}

// pages a run takes when it grows: the latent and index caches of those pages := 0 on the layers' own bindings, as
// s2_reset_pages clears a new run, without its per-step words (other sessions' steps are under way). Host, between
// rounds, on every rank, main AND draft model.
inline void s2_zero_pages(Model& m, const std::vector<int>& list, cudaStream_t st)
{
    const S2Model& s = *m.s2;
    if (list.empty()) return;
    s2_check_pages(s, list, s.pool_pages, s.pool_pages, "s2_zero_pages");
    G6RT_CK(g6h2d::copy(s.zero_list, list.data(), list.size() * 4, st));
    for (G6AttnBinding* p : s.pool)
    {
        k_zero_pages<<<(unsigned)list.size(), 256, 0, st>>>(s.zero_list, static_cast<uint4*>(p->args.mla_cache), static_cast<uint4*>(p->args.index_cache));
        G6RT_CK(cudaGetLastError());
    }
}
// page a -> page b of every layer's latent and index caches, for each (a, b) of moves (a shrunk run's drafter rows,
// s2/pool.h shrink). Host, at an event fence, on the stream; no step in flight
inline void s2_copy_pages(Model& m, const std::vector<std::pair<int, int>>& moves, int most, cudaStream_t st)
{
    for (const auto& [a, b] : moves)
        if (a < 0 || b < 0 || a >= most || b >= most || a == b) die("s2_copy_pages: page outside the pool or onto itself");
    for (const G6AttnBinding* p : m.s2->pool)
    {
        const G6Attn& g = p->args;
        for (const auto& [a, b] : moves)
        {
            if (b >= g.page_count || a >= g.page_count) die("s2_copy_pages: page past this model's pool");
            const size_t kv = 64 * g6kv::ROW, ix = 64 * g6kv::IDX_ROW;
            G6RT_CK(cudaMemcpyAsync((char*)g.mla_cache + (size_t)b * kv, (const char*)g.mla_cache + (size_t)a * kv, kv, cudaMemcpyDeviceToDevice, st));
            if (g.index_cache)
                G6RT_CK(cudaMemcpyAsync((char*)g.index_cache + (size_t)b * ix, (const char*)g.index_cache + (size_t)a * ix, ix, cudaMemcpyDeviceToDevice, st));
        }
    }
}
// GR8_KV_SHARE_PAGES: grid (bindings, copies), block 256: rows [0, rows) of page `from` -> page `to` of binding x's latent
// and index caches (kv_copy_rows.h). No two copies of one launch write one page or read a page another writes.
__global__ void __launch_bounds__(256) k_kv_copy_page_rows(uint4* const* tab, const g6kvcopy::Copy* copies)
{
    g6kvcopy::copy_page_rows<uint4>(tab[2 * blockIdx.x], tab[2 * blockIdx.x + 1], g6kv::ROW, g6kv::IDX_ROW, copies[blockIdx.y],
                                    threadIdx.x, blockDim.x);
}
// the pool's copy-on-write copies (s2/pool.h RunPool::copies(), in order) on the layers' own bindings: one launch per
// run of copies whose sources no earlier copy of the run writes. Host, at an admission fence or between rounds, on every
// rank, main AND draft model, after the store copies (kv_drain) and before anything writes a `to` page.
inline void s2_copy_rows(Model& m, const std::vector<g6kv_copy>& copies, cudaStream_t st)
{
    S2Model& s = *m.s2;
    if (copies.empty()) return;
    for (const g6kv_copy& c : copies)
        if (c.from == c.to || c.rows == 0 || c.rows > 64 || (int)c.from >= s.pool_pages || (int)c.to >= s.pool_pages)
            die("s2_copy_rows: a copy outside the pool, onto itself or of no rows");
    const int nb = (int)s.pool.size();
    if (!s.copy_tab)
    {
        std::vector<uint4*> t(2 * nb);
        for (int l = 0; l < nb; ++l)
        {
            t[2 * l] = static_cast<uint4*>(s.pool[l]->args.mla_cache);
            t[2 * l + 1] = static_cast<uint4*>(s.pool[l]->args.index_cache);
        }
        s.copy_tab = dmalloc<uint4*>(t.size());
        G6RT_CK(cudaMemcpy(s.copy_tab, t.data(), t.size() * sizeof(uint4*), cudaMemcpyHostToDevice));
    }
    if ((int)copies.size() > s.copy_cap)
    {
        if (s.copy_buf) G6RT_CK(cudaFree(s.copy_buf));
        s.copy_cap = std::max<int>(64, (int)copies.size());
        s.copy_buf = dmalloc<g6kvcopy::Copy>(s.copy_cap);
    }
    std::vector<g6kvcopy::Copy> h(copies.size());
    for (size_t i = 0; i < copies.size(); ++i) h[i] = {copies[i].from, copies[i].to, copies[i].rows};
    G6RT_CK(g6h2d::copy(s.copy_buf, h.data(), h.size() * sizeof(g6kvcopy::Copy), st));
    size_t i = 0;
    while (i < h.size())
    {
        size_t j = i + 1;
        auto writes = [&](uint32_t p) { for (size_t k = i; k < j; ++k) if (h[k].to == p) return true; return false; };
        while (j < h.size() && !writes(h[j].from) && !writes(h[j].to)) ++j;
        k_kv_copy_page_rows<<<dim3((unsigned)nb, (unsigned)(j - i)), 256, 0, st>>>(s.copy_tab, s.copy_buf + i);
        G6RT_CK(cudaGetLastError());
        i = j;
    }
}
// Plain in-RAM dynamic shrink (GR8_CP_R2 without GR8_RT_LOCAL): migrate every live owned logical page [0, live_pages)
// whose physical page changes from t_old[lp] to t_new[lp]. Runs independent DAG waves through s2_copy_rows (one launch
// for all layers x all pages in the wave) and breaks any permutation cycle with a temporary 1-page device buffer.
inline void s2_migrate_pages(Model& m, const std::vector<int>& t_old, const std::vector<int>& t_new, int live_pages, cudaStream_t st)
{
    const S2Model& s = *m.s2;
    struct Move { int src, dst; };
    std::vector<Move> pending;
    const int n = std::min<int>(live_pages, (int)std::min(t_old.size(), t_new.size()));
    for (int lp = 0; lp < n; ++lp)
    {
        const int dst = t_new[lp];
        if (dst < 0 || dst == G6_CP_REMOTE) continue;
        const int src = t_old[lp];
        if (src < 0 || src == G6_CP_REMOTE) die("s2_migrate_pages: owned post-shrink page was not local before shrink");
        if (src >= s.pool_pages || dst >= s.pool_pages) die("s2_migrate_pages: page outside the model's pool");
        if (src != dst) pending.push_back({src, dst});
    }
    if (pending.empty()) return;
    while (!pending.empty())
    {
        std::vector<g6kv_copy> wave;
        std::vector<Move> rest;
        rest.reserve(pending.size());
        for (const Move& mv : pending)
        {
            bool blocked = false;
            for (const Move& other : pending)
                if (other.src == mv.dst) { blocked = true; break; }
            if (!blocked) wave.push_back(g6kv_copy{(uint32_t)mv.src, (uint32_t)mv.dst, 64});
            else rest.push_back(mv);
        }
        if (!wave.empty())
        {
            s2_copy_rows(m, wave, st);
            pending.swap(rest);
            continue;
        }
        // Pure cycle fallback (disjoint cycles): break one cycle starting at pending[0] via a 1-page scratch buffer.
        const size_t kv = 64 * g6kv::ROW, ix = 64 * g6kv::IDX_ROW;
        char *tmp_kv = nullptr, *tmp_ix = nullptr;
        G6RT_CK(cudaMalloc(&tmp_kv, kv));
        G6RT_CK(cudaMalloc(&tmp_ix, ix));
        std::vector<Move> cyc;
        std::vector<bool> used(pending.size(), false);
        int cur = 0;
        while (cur >= 0 && !used[cur])
        {
            used[cur] = true;
            cyc.push_back(pending[cur]);
            int next = -1;
            for (size_t i = 0; i < pending.size(); ++i)
                if (!used[i] && pending[i].src == pending[cur].dst) { next = (int)i; break; }
            cur = next;
        }
        for (const G6AttnBinding* p : s.pool)
        {
            const G6Attn& g = p->args;
            // Save cyc.back().src -> tmp, shift backwards, then tmp -> cyc.back().dst (= cyc[0].src).
            G6RT_CK(cudaMemcpyAsync(tmp_kv, (const char*)g.mla_cache + (size_t)cyc.back().src * kv, kv, cudaMemcpyDeviceToDevice, st));
            if (g.index_cache)
                G6RT_CK(cudaMemcpyAsync(tmp_ix, (const char*)g.index_cache + (size_t)cyc.back().src * ix, ix, cudaMemcpyDeviceToDevice, st));
            for (int i = (int)cyc.size() - 2; i >= 0; --i)
            {
                G6RT_CK(cudaMemcpyAsync((char*)g.mla_cache + (size_t)cyc[i].dst * kv, (const char*)g.mla_cache + (size_t)cyc[i].src * kv, kv, cudaMemcpyDeviceToDevice, st));
                if (g.index_cache)
                    G6RT_CK(cudaMemcpyAsync((char*)g.index_cache + (size_t)cyc[i].dst * ix, (const char*)g.index_cache + (size_t)cyc[i].src * ix, ix, cudaMemcpyDeviceToDevice, st));
            }
            G6RT_CK(cudaMemcpyAsync((char*)g.mla_cache + (size_t)cyc.back().dst * kv, tmp_kv, kv, cudaMemcpyDeviceToDevice, st));
            if (g.index_cache)
                G6RT_CK(cudaMemcpyAsync((char*)g.index_cache + (size_t)cyc.back().dst * ix, tmp_ix, ix, cudaMemcpyDeviceToDevice, st));
        }
        G6RT_CK(cudaStreamSynchronize(st));
        G6RT_CK(cudaFree(tmp_kv));
        G6RT_CK(cudaFree(tmp_ix));
        rest.clear();
        for (size_t i = 0; i < pending.size(); ++i)
            if (!used[i]) rest.push_back(pending[i]);
        pending.swap(rest);
    }
}
// re-base slot q's run, keeping its pages (s2_relocate)
inline void s2_set_base(Model& m, int q, int base_page)
{
    const S2Model& s = *m.s2;
    if (q < 0 || q >= s.nslots || !s.pages[q]) die("s2_set_base: slot out of range or unbound (use s2_set_pages)");
    s2_set_pages(m, q, s2_run_list(base_page, s.pages[q]));
}
// S=1 on today's path with the session's pages (fresh, or the 2 -> 1 survivor's): the layers' own tables = the list, -1
// over the rest. Same rules as s2_set_pages. The driver then sets StepIn::page_bound = pool_pages on every step of it.
inline void s2_solo_pages(Model& m, const std::vector<int>& list)
{
    S2Model& s = *m.s2;
    s2_check_pages(s, list, s.run_pages, s.pool_pages, "s2_solo_pages");
    // Group layers sharing the same table length so one table build + one pinned staging copy
    // and one stream sync updates all layers instead of N_layers synchronous copies.
    std::map<size_t, std::vector<void*>> groups;
    for (size_t l = 0; l < s.pool.size(); ++l)
        groups[m.s2_below ? s.tab0[l].size() : (size_t)s.pool_pages].push_back(const_cast<int*>(s.pool[l]->args.block_table));
    for (const auto& kv : groups)
    {
        std::vector<int> t(kv.first, -1);   // the CP map has table_size entries
        std::copy(list.begin(), list.end(), t.begin());
        G6RT_CK(g6h2d::copy_broadcast(kv.second.data(), kv.second.size(), t.data(), t.size() * 4));
    }
}
// S=1 for a run past R (S2 below R only): the layers' tables as built, with the CP map
inline void s2_solo_built(Model& m)
{
    const S2Model& s = *m.s2;
    if (!m.s2_below) die("s2_solo_built: only S2 below R has runs past R");
    std::vector<g6h2d::BatchItem> items;
    items.reserve(s.pool.size());
    for (size_t l = 0; l < s.pool.size(); ++l)
        items.push_back({const_cast<int*>(s.pool[l]->args.block_table), s.tab0[l].data(), s.tab0[l].size() * 4});
    G6RT_CK(g6h2d::copy_many(items.data(), items.size()));
}

// S=1 for a run past R on the page classes: the layers' tables become the run's CP map over its list (s2_cp_map).
// The driver keeps StepIn::page_bound = pool_pages on every step of it,
// as for any solo run. `most`, rp: as s2_set_exclusive's.
inline void s2_solo_cp_pages(Model& m, const std::vector<int>& list, int most, int rp)
{
    S2Model& s = *m.s2;
    if (!m.s2_below) die("s2_solo_cp_pages: only S2 below R has runs past R");
    s2_check_pages(s, list, most, most, "s2_solo_cp_pages");
    // Build s2_cp_map once per distinct (cp_nr, cp_rank, table_size) and broadcast via one
    // pinned staging transfer + sync instead of recomputing and syncing per layer.
    struct Group { const G6Attn* args; size_t len; std::vector<void*> dsts; };
    std::map<std::tuple<int, int, size_t>, Group> groups;
    for (size_t l = 0; l < s.pool.size(); ++l)
    {
        const G6Attn& a = s.pool[l]->args;
#if defined(G6_CP) && G6_CP
        const std::tuple<int, int, size_t> key{a.cp_nr, a.cp_rank, s.tab0[l].size()};
#else
        const std::tuple<int, int, size_t> key{0, 0, s.tab0[l].size()};
#endif
        Group& g = groups[key];
        if (!g.args) { g.args = &a; g.len = s.tab0[l].size(); }
        g.dsts.push_back(const_cast<int*>(a.block_table));
    }
    for (const auto& kv : groups)
    {
        const Group& g = kv.second;
        const std::vector<int> t = s2_cp_map(s, *g.args, list, rp, g.len);
        G6RT_CK(g6h2d::copy_broadcast(g.dsts.data(), g.dsts.size(), t.data(), t.size() * 4));
    }
}

// pages [B, B + pages) -> [0, pages) of a page-major cache (page_bytes per page), overlap-safe: chunks of at most B pages
// (dst < src, a chunk's source never overlaps its destination), ascending (a chunk never reads a page an earlier chunk wrote)
inline void s2_reloc_copy(char* cache, size_t page_bytes, int B, int pages, cudaStream_t st)
{
    for (int p0 = 0; p0 < pages; p0 += B)
    {
        const int n = std::min(B, pages - p0);
        G6RT_CK(cudaMemcpyAsync(cache + (size_t)p0 * page_bytes, cache + (size_t)(B + p0) * page_bytes, (size_t)n * page_bytes,
                                cudaMemcpyDeviceToDevice, st));
    }
}
// the 2->1 transition (m4sim GR8_TEST_S2_RELOC=1): the survivor in slot q (a run at base B != 0) moves to base 0, its first
// `pages` pages of every layer's MLA cache (g6kv::ROW B per row) and index cache (132 B per row, full-index layers), then
// s2_set_base(q, 0). Host, at a round boundary, outside capture, before any new admission, for the main and the draft
// model of every rank.
inline void s2_relocate(Model& m, int q, int pages, cudaStream_t st)
{
    S2Model& s = *m.s2;
    const int B = s.base[q];
    if (s.run[q] != s2_run_list(B, s.pages[q])) die("s2_relocate: the run is not contiguous");
    if (B == 0) return;
    if (pages < 0 || pages > s.pages[q]) die("s2_relocate: pages out of the run");
    for (G6AttnBinding* p : s.pool)
    {
        s2_reloc_copy(static_cast<char*>(p->args.mla_cache), 64 * g6kv::ROW, B, pages, st);
        if (p->args.index_cache) s2_reloc_copy(static_cast<char*>(p->args.index_cache), 64 * g6kv::IDX_ROW, B, pages, st);
    }
    s2_set_base(m, q, 0);
}
// the draft kept row across the S=1 <-> S2 transitions: S2 keeps it per slot (hprev_b), today's path in Draft::hprev
inline void s2_hprev_to_solo(Draft& D, int q, cudaStream_t st)
{
#if G6_MODEL_FLASH
    G6RT_CK(cudaMemcpyAsync(D.hprevn, D.d.s2->hprevn_b + (size_t)q * HID, HID * 4, cudaMemcpyDeviceToDevice, st));
#else
    G6RT_CK(cudaMemcpyAsync(D.hprev, D.d.s2->hprev_b + (size_t)q * HID, HID * 2, cudaMemcpyDeviceToDevice, st));
#endif
}
inline void s2_hprev_from_solo(Draft& D, int q, cudaStream_t st)
{
#if G6_MODEL_FLASH
    G6RT_CK(cudaMemcpyAsync(D.d.s2->hprevn_b + (size_t)q * HID, D.hprevn, HID * 4, cudaMemcpyDeviceToDevice, st));
#else
    G6RT_CK(cudaMemcpyAsync(D.d.s2->hprev_b + (size_t)q * HID, D.hprev, HID * 2, cudaMemcpyDeviceToDevice, st));
#endif
}

// the K1 steering fields of two bindings agree (the S2 layer against today's layer of the same M)
inline bool s2_steer_same(const bind::K1& a, const bind::K1& b)
{
    return a.a.steer_dir == b.a.steer_dir && a.a.steer_scale == b.a.steer_scale && a.a.steer_part == b.a.steer_part &&
           a.a.steer_count == b.a.steer_count && a.a.steer_slot == b.a.steer_slot &&
           a.a.steer_slot_alpha == b.a.steer_slot_alpha && std::memcmp(&a.a.steer_alpha, &b.a.steer_alpha, sizeof(float)) == 0;
}
// an S2 layer i after make_layer (s2_layer): the head-count check, GR8_QA_SPLIT narrowing as layer_base, the MoE
// finalize's shared-scope steering (k1_steer, refused unless it equals today's layer `base` of the same M), and the
// DEC_SLOT slots of `base`
inline void s2_bind(Model& m, int i, const bind::Layer& base, bind::Layer& L)
{
    const Layer& y = m.layers[i];
    if (L.heads != y.ab.args.heads) die("kernel binder and attention binder disagree on the head count");
    qs_narrow(m, i, L);                                 // GR8_QA_SPLIT: this rank's tiles of the input GEMVs, as layer_base
    k1_steer(m, i, L.k1);                               // shared-scope steering of the MoE finalize, as layer_base
    if (!s2_steer_same(L.k1, base.k1))
        die("s2: rank " + std::to_string(m.rank) + " layer " + std::to_string(y.l) + ": K1 steering differs from today's layer");
#ifdef DEC_SLOT
    bind::set_slots(L, base.o_proj.slot, base.k1.a.slot);
#endif
}
// the bound layer of the step's row class (A1): today's arguments except the k1 split (split_m = cls) and o_proj's
// fragment source (the concatenated attention rows). The MoE finalize's shared-scope steering is today's (k1_steer in
// s2_bind): without it the S2 layers keep make_k1's zero steering fields, and batched decode (2+ sessions) would run the
// steered MoE layers' shared-expert finalize unsteered while solo decode and prefill steer it.
inline const bind::Layer& s2_layer(Model& m, int i, int M)
{
    S2Model& s = *m.s2;
    const auto key = std::make_tuple(i, M, s.h.cls);
    auto it = s.L.find(key);
    if (it != s.L.end()) return *it->second;
    const bind::Layer& base = layer_base(m, i, M);      // today's layer of M rows (DEC_SLOT slots, DEC_RSPLIT shares)
    Layer& y = m.layers[i];
    bind::Io io;
    io.x = m.x; io.q_a = m.q_a; io.q_a_n = m.q_a_n; io.kv_a = m.kv_a; io.q_b = m.q_b;
    io.idx_q = m.idx_q; io.idx_k = m.idx_k; io.idx_w = m.idx_w;
    io.attn = s.cat;
    io.attn_part = m.sc.part[0];
    io.x2 = m.x2; io.logits = m.logits; io.plan = bind::plan_ptrs(m.plan);
    io.mlp_part = m.sc.part[1];
    static const int fuse = (int)knob::fuse();
    std::unique_ptr<bind::Layer> L(new bind::Layer());
    if (const char* e = bind::make_layer(y.T, M, m.sc, io, *L, fuse, s.h.cls))
        die("s2: rank " + std::to_string(m.rank) + " layer " + std::to_string(y.l) + ": " + e);
    s2_bind(m, i, base, *L);
    return *(s.L[key] = std::move(L));
}
// boot receipt, after the S2 graphs are captured: of the bound S2 layers (every (layer, M, cls) key), the MoE ones and
// those whose finalize carries a shared-scope steering direction
inline void s2_steer_count(const Model& m, int& moe, int& steered)
{
    moe = steered = 0;
    if (!m.s2) return;
    for (const auto& kv : m.s2->L)
    {
        const bind::K1& k = kv.second->k1;
        if (!k.on || k.dense) continue;
        ++moe;
        steered += k.a.steer_dir != nullptr;
    }
}

// attention step of the j-th session of the step on layer i (its rows of the step's inputs, its slot's binding)
inline G6AttnStep s2_step(Model& m, int i, int j, int context)
{
    const S2Model& s = *m.s2;
    const Layer& y = m.layers[i];
    const int q = s.h.sess[j], r0 = s.h.row0[j], n = s.h.rows[j];
    G6AttnStep a{};
    a.rows = n; a.context = context;
    a.q_b = m.q_b + (size_t)r0 * y.ab.args.heads * 256;
    a.kv_a = m.kv_a + (size_t)r0 * KVA;
    a.positions = m.pos + r0;
    if (y.indexer) { a.index_q = m.idx_q + (size_t)r0 * IDXQ; a.index_k = m.idx_k + (size_t)r0 * IDXK; a.index_weight = m.idx_w + (size_t)r0 * IDXW; }
    else { a.reuse_indices = s.sab[y.index_src][q]->args.indices; a.reuse_rows = n; }
    return a;
}

// the batched attention step of layer i: every row of the step (q_b / kv_a / index inputs and positions as the step has
// them), the batch view (cp: the CP batch view); context is only the placeholder of the replay entry (the rows'
// contexts are device data)
inline G6AttnStep s2_bstep(Model& m, int i, int M, bool cp = false)
{
    const S2Model& s = *m.s2;
    const Layer& y = m.layers[i];
    G6AttnStep a{};
    a.rows = M; a.context = M;
    a.s2_batched = 1;                 // replayed with the batched cell: the fixed-K decode kernels (decode-small.cuh)
    a.q_b = m.q_b; a.kv_a = m.kv_a; a.positions = m.pos;
    if (y.indexer) { a.index_q = m.idx_q; a.index_k = m.idx_k; a.index_weight = m.idx_w; }
    else { a.reuse_indices = (cp ? s.cbv : s.bv)[y.index_src]->args.indices; a.reuse_rows = M; }
    return a;
}
// the step's bucket: the largest of its sessions' (the entry scans that capacity for every row). The native driver sets
// S2Model::bucket; drivers that only set bk (m4sim) leave it 0
inline int s2_bucket(const S2Model& s)
{
    if (s.bucket > 0) return s.bucket;
    int b = 0;
    for (int j = 0; j < s.h.ns; ++j) b = std::max(b, s.bk[s.h.sess[j]]);
    return b;
}
inline int s2_step_rows(const S2Model& s) { return s.h.ns <= 0 ? 0 : s.h.row0[s.h.ns - 1] + s.h.rows[s.h.ns - 1]; }
// the step runs the CP block (launch_attn_cp on the CP batch views): CP batch views, CP on, and the step's bucket past
// CpState::step_R. The fabric side enqueues the CP collectives when the step's largest context is past it (g6m4
// cp_enqueue); it is a bucket boundary (context_buckets.h), so the two agree. Rows below their own R in such a step
// take the CP numerics (LSE merge).
// s2_cp_bucket: the same for a step whose bucket is bk (NativeDispatch::capture_all skips the widths past
// GR8_CP_STEP_ROWS where it holds)
inline bool s2_cp_bucket(const Model& m, int bk)
{
#if defined(G6_CP) && G6_CP
    const S2Model& s = *m.s2;
    return s.batch && !s.cbv.empty() && m.cp.on && !m.cp.force_nocp && m.bk[bk] > m.cp.step_R();
#else
    (void)m; (void)bk;
    return false;
#endif
}
inline bool s2_cp_step(const Model& m) { return s2_cp_bucket(m, s2_bucket(*m.s2)); }
// Whether a main decode step at bucket `bk` needs the CP attention block and CP fabric collectives.
// For buckets in (R2, R] (cp_dual_bucket), returns false whenever every active session in the step has all of its
// live tokens within its replicated prefix (rp * 64), letting unsharded sessions run at full non-CP speed.
inline bool s2_step_needs_cp(const Model& m, int bk, int solo, const S2In& layout, int solo_ctx)
{
#if defined(G6_CP) && G6_CP
    if (!m.cp.on || m.bk[bk] <= m.cp.step_R()) return false;
    if (!cp_dual_bucket(m, bk)) return true;
    const S2Model& s = *m.s2;
    if (solo >= 0) return s.ex_split[solo] && solo_ctx > s.rp[solo] * 64;
    for (int j = 0; j < layout.ns; ++j)
    {
        const int q = layout.sess[j];
        if (s.ex_split[q] && layout.ctx[j] > s.rp[q] * 64) return true;
    }
    return false;
#else
    (void)m; (void)bk; (void)solo; (void)layout; (void)solo_ctx;
    return false;
#endif
}
// the CP batch view's replay entry of layer i for the current step (s2_prepare made it)
inline G6AttnReplay* s2_cp_replay(Model& m, int i, int M)
{
    S2Model& s = *m.s2;
    if (s2_step_rows(s) != M) die("s2: the sessions' rows do not add up to the step's rows");
    auto it = s.cbrp.find(std::make_tuple(s2_bucket(s), i, M));
    if (it == s.cbrp.end()) die("s2_prepare was not called before a CP step");
    return it->second.get();
}

// the batched replay entry of layer i for the current step (s2_prepare made it); nullptr: per-session calls, a CP step,
// or no entry yet (posidx_step: then the step keeps idx_q)
inline const G6AttnReplay* s2_replay(Model& m, int i, int M)
{
    const S2Model& s = *m.s2;
    if (!s.batch || s2_cp_step(m)) return nullptr;
    auto it = s.brp.find(std::make_tuple(s2_bucket(s), i, M));
    return it == s.brp.end() ? nullptr : it->second.get();
}

inline void s2_attention(Model& m, int i, int M, cudaStream_t st)
{
    S2Model& s = *m.s2;
    if (s.batch)
    {
        if (s2_step_rows(s) != M) die("s2: the sessions' rows do not add up to the step's rows");
        auto it = s.brp.find(std::make_tuple(s2_bucket(s), i, M));
        if (it == s.brp.end()) die("s2_prepare was not called before a step");
        G6RT_CK(g6_attn_replay_run(it->second.get(), st));
        return;
    }
    const int W = m.layers[i].ab.args.heads * 256;
    int n = 0;
    for (int j = 0; j < s.h.ns; ++j)
    {
        G6AttnBinding* b = s.sab[i][s.h.sess[j]];
        const G6AttnStep a = s2_step(m, i, j, s.h.ctx[j]);
        G6RT_CK(g6_attn_bind_run(b, &a, st));
        G6RT_CK(cudaMemcpyAsync(s.cat + (size_t)s.h.row0[j] * W, b->args.output, (size_t)s.h.rows[j] * W * 2, cudaMemcpyDeviceToDevice, st));
        n += s.h.rows[j];
    }
    if (n != M) die("s2: the sessions' rows do not add up to the step's rows");
}

// once per step layout, outside any capture (the driver sets s2->h and s2->bk first): bound layers of the class and the
// replay entries (batched: one per layer; per session: none, the calls are plain)
inline void s2_prepare(Model& m, int M, cudaStream_t st)
{
    S2Model& s = *m.s2;
#if G6_MODEL_FLASH
    // Flash: today's bound layers of M rows (no row class) and one replay entry per DSA layer on its batch view; the
    // step's rows and the kpool indexer inputs as dsa_step has them, the rows' bounds and tables in the batched cell
    // A step whose bucket is past R (s2_cp_step) takes the CP batch view's entry instead (flash_dsa.cuh launch_dsa_cp)
    prepare_flash(m, M, st);
    const int bk = s2_bucket(s);
    const bool cp = s2_cp_step(m);
#if defined(G6_CP) && G6_CP
    if (cp && M > m.cp.colls.mmax) die("s2: a CP step of " + std::to_string(M) + " rows exceeds the CP fabric's mmax " + std::to_string(m.cp.colls.mmax));
#endif
    auto& map = cp ? s.cbrp : s.brp;
    for (int i = 0; i < m.nl; ++i)
    {
        if (!s.bv[i]) continue;
        const auto key = std::make_tuple(bk, i, M);
        if (map.count(key)) continue;
        std::unique_ptr<G6AttnReplay> r(new G6AttnReplay());
        memset(r.get(), 0, sizeof *r);
        G6AttnStep a = dsa_step(m, M, M);
        a.s2_batched = 1;
        G6RT_CK(g6_attn_bind_replay_init(cp ? s.cbv[i] : s.bv[i], &a, s.bcells + i, m.bk[bk], r.get(), st));
        map[key] = std::move(r);
    }
#else
    route_ovl_init(m);
    head_for(m, M);
    for (int i = 0; i < m.nl; ++i)
    {
        s2_layer(m, i, M);
        if (s.batch)
        {
            const int bk = s2_bucket(s);
            const bool cp = s2_cp_step(m);
#if defined(G6_CP) && G6_CP
            if (cp && M > m.cp.colls.mmax) die("s2: a CP step of " + std::to_string(M) + " rows exceeds the CP fabric's mmax " + std::to_string(m.cp.colls.mmax) +
                                                     " (GR8_CP_MMAX, GR8_CP_STEP_ROWS)");
#endif
            auto& map = cp ? s.cbrp : s.brp;
            const auto key = std::make_tuple(bk, i, M);
            if (map.count(key)) continue;
            std::unique_ptr<G6AttnReplay> r(new G6AttnReplay());
            memset(r.get(), 0, sizeof *r);
            const G6AttnStep a = s2_bstep(m, i, M, cp);
            G6RT_CK(g6_attn_bind_replay_init(cp ? s.cbv[i] : s.bv[i], &a, s.bcells + i, m.bk[bk], r.get(), st));
            map[key] = std::move(r);
        }
    }
#endif
}

inline void s2_launch_cells(Model& m, cudaStream_t st)
{
    const S2Model& s = *m.s2;
    k_s2_cells<<<1, 128, 0, st>>>(S2Cells{reinterpret_cast<const uint32_t*>(s.in), s.cells, m.shared, m.nl, s.bcells, s.rowcells,
                                          s.tabs, MX, s.pool_pages});
}
inline StepEnd s2_step_end(Model& m, StepEnd e)
{
    e.errs = m.s2->errs;
    e.nl = m.nl * S2N;
    return e;
}

// sessions in the current S2 step (rank.cuh launch_draft_step: a chain step has one row per session)
inline int s2_sessions(const Model& m) { return m.s2->h.ns; }
// draft model: the eh_proj hidden rows of the step, gathered into hcat. Device-driven (S2In), so a captured graph holds
// for any layout: output row b of hcat = the main model's x row src0[j] + (b - row0[j]) (first form) or session j's kept
// row (chain: one row per session). grid MX, one block per row, rows past the step's last row return. T: __half (GLM's x
// rows), float (Flash's normalized rows, Draft::main_xn / hprevn)
template <class T>
struct S2Hid
{
    const uint32_t* in;
    T* hcat;
    const T* hprev_b;
    const T* main_x;
    int chain;
    const T* replay_x;
    const int* replay_on;
};
template <class T>
__global__ void __launch_bounds__(256) k_s2_draft_hid(S2Hid<T> a)
{
    __shared__ S2In sh;
    const int t = threadIdx.x;
    s2in_copy(reinterpret_cast<uint32_t*>(&sh), a.in, t, 256);
    __syncthreads();
    const int b = blockIdx.x;
    int j = 0;
    while (j < sh.ns && b >= sh.row0[j] + sh.rows[j]) ++j;
    if (j >= sh.ns) return;
    const T* base_x = (a.replay_on && *a.replay_on) ? a.replay_x : a.main_x;
    const T* src = a.chain ? a.hprev_b + (size_t)sh.sess[j] * HID : base_x + (size_t)(sh.src0[j] + b - sh.row0[j]) * HID;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(a.hcat + (size_t)b * HID);
    for (int i = t; i < HID * (int)sizeof(T) / 16; i += 256) d4[i] = s4[i];
}
inline const __half* s2_draft_hid(Draft& D, bool chain, cudaStream_t st)
{
    S2Model& s = *D.d.s2;
    k_s2_draft_hid<<<MX, 256, 0, st>>>(S2Hid<__half>{reinterpret_cast<const uint32_t*>(s.in), s.hcat, s.hprev_b, D.main_x, chain ? 1 : 0, s.replay_x, s.replay_on});
    return s.hcat;
}
#if G6_MODEL_FLASH
// Flash: the FP32 rows flash_mtp::input reads (the main model's normalized rows, or the session's kept row)
inline const float* s2_draft_hidn(Draft& D, bool chain, cudaStream_t st)
{
    S2Model& s = *D.d.s2;
    k_s2_draft_hid<<<MX, 256, 0, st>>>(S2Hid<float>{reinterpret_cast<const uint32_t*>(s.in), s.hcatn, s.hprevn_b, D.main_xn, chain ? 1 : 0, nullptr, nullptr});
    return s.hcatn;
}
#endif
// draft model: every session keeps its last row (the next chain step's hidden). grid S2N, block j = the j-th session
template <class T>
struct S2Keep
{
    const uint32_t* in;
    const T* x;
    T* hprev_b;
};
template <class T>
__global__ void __launch_bounds__(256) k_s2_draft_keep(S2Keep<T> a)
{
    __shared__ S2In sh;
    const int t = threadIdx.x;
    s2in_copy(reinterpret_cast<uint32_t*>(&sh), a.in, t, 256);
    __syncthreads();
    const int j = blockIdx.x;
    if (j >= sh.ns) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(a.x + (size_t)(sh.row0[j] + sh.rows[j] - 1) * HID);
    uint4* d4 = reinterpret_cast<uint4*>(a.hprev_b + (size_t)sh.sess[j] * HID);
    for (int i = t; i < HID * (int)sizeof(T) / 16; i += 256) d4[i] = s4[i];
}
inline void s2_draft_keep(Draft& D, cudaStream_t st)
{
    S2Model& s = *D.d.s2;
#if G6_MODEL_FLASH
    // Flash keeps the FP32 normalized row (Draft::hprevn on the solo path)
    k_s2_draft_keep<<<S2N, 256, 0, st>>>(S2Keep<float>{reinterpret_cast<const uint32_t*>(s.in), D.d.xn, s.hprevn_b});
#else
    k_s2_draft_keep<<<S2N, 256, 0, st>>>(S2Keep<__half>{reinterpret_cast<const uint32_t*>(s.in), D.d.x, s.hprev_b});
#endif
}
// GR8_MTP_LASTROW (rank.cuh launch_mlp_block): the rows of the step that are their session's last (S2In, device), as the
// router plan's keep mask. grid 1, block 32
__global__ void __launch_bounds__(32) k_s2_last_rows(const uint32_t* in, unsigned long long* out)
{
    if (threadIdx.x) return;
    const int ns = (int)__ldcv(in + offsetof(S2In, ns) / 4);
    unsigned long long b = 0ull;
    for (int j = 0; j < ns && j < S2N; ++j)
        b |= 1ull << ((int)__ldcv(in + offsetof(S2In, row0) / 4 + j) + (int)__ldcv(in + offsetof(S2In, rows) / 4 + j) - 1);
    *out = b;
}
inline const unsigned long long* s2_last_rows(Model& m, cudaStream_t st)
{
    S2Model& s = *m.s2;
    k_s2_last_rows<<<1, 32, 0, st>>>(reinterpret_cast<const uint32_t*>(s.in), s.last_rows);
    return s.last_rows;
}
inline const int* s2_ns_dev(const Model& m)
{
    static_assert(offsetof(g6rt::S2In, ns) == 0, "S2In::ns must stay at offset 0 for s2_ns_dev");
    return m.s2 ? reinterpret_cast<const int*>(m.s2->in) : nullptr;
}

// GR8_MTP_LASTROW + GR8_DRAFT_HEAD2 (M > head2::MXM): compact each session's terminal row into dh2_x[0..ns-1]
// (zero-filling [ns..ns_cap)) and build dh2_map[0..M-1] (-1 for nonterminal rows, j for session j's terminal row).
__global__ void __launch_bounds__(256) k_s2_dh2_compact(const uint32_t* in, const __half* x, __half* dst, int* row_map, int M)
{
    __shared__ S2In sh;
    const int t = threadIdx.x;
    s2in_copy(reinterpret_cast<uint32_t*>(&sh), in, t, 256);
    __syncthreads();
    const int j = blockIdx.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)j * HID);
    if (j < sh.ns)
    {
        const int last = sh.row0[j] + sh.rows[j] - 1;
        const uint4* s4 = reinterpret_cast<const uint4*>(x + (size_t)last * HID);
        for (int i = t; i < HID * 2 / 16; i += 256) d4[i] = s4[i];
    }
    else
    {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = t; i < HID * 2 / 16; i += 256) d4[i] = z;
    }
    if (j == 0)
    {
        if (t < M) row_map[t] = -1;
        __syncthreads();
        if (t < sh.ns && t < S2N) row_map[sh.row0[t] + sh.rows[t] - 1] = t;
    }
}
inline bool s2_dh2_prepare_compact(Model& m, int M, const __half** x_out, const int** map_out, int* rows_out, cudaStream_t st)
{
    if (!m.s2 || m.s2->nslots > head2::MXM) return false;
    S2Model& s = *m.s2;
    const int ns_cap = s.nslots;
    k_s2_dh2_compact<<<ns_cap, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(s.in), m.x, s.dh2_x, s.dh2_map, M);
    *x_out = s.dh2_x;
    *map_out = s.dh2_map;
    *rows_out = ns_cap;
    return true;
}

// after the step's stream is synchronized: step_line over the rows r0..r0+n-1 of a step (tokens, logprobs, target
// logprobs, residual hash of those rows), so a session's line in a batched step compares with its solo line
inline int s2_step_line(Model& m, const StepOut& o, int s, int r0, int n, std::string& line)
{
    std::vector<float> r((size_t)n * HID);
    G6RT_CK(cudaMemcpy(r.data(), m.resid + (size_t)r0 * HID, r.size() * 4, cudaMemcpyDeviceToHost));
    char b[96];
    snprintf(b, sizeof b, "step %d M %d tok", s, n);
    line = b;
    for (int i = r0; i < r0 + n; ++i) { snprintf(b, sizeof b, " %d", o.tok[i]); line += b; }
    line += " lp";
    for (int i = r0; i < r0 + n; ++i)
    {
        uint32_t u;
        memcpy(&u, &o.lp[i], 4);
        snprintf(b, sizeof b, " %.5f/%08x", o.lp[i], u);
        line += b;
    }
    line += " lpt";
    for (int i = r0; i < r0 + n; ++i)
    {
        uint32_t u;
        memcpy(&u, &o.lpt[i], 4);
        snprintf(b, sizeof b, " %.5f/%08x", o.lpt[i], u);
        line += b;
    }
    snprintf(b, sizeof b, " resid %016llx", (unsigned long long)fnv(0xcbf29ce484222325ull, r.data(), r.size() * 4));
    line += b;
    return o.tok[r0 + n - 1];
}

}   // namespace g6rt
