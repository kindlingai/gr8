#include "../dispram.h"
// gr8 rank step: one rank's decode step over a list of real layers + head, as launch helpers.
// Used unchanged by the NR-process runtime (engine/runtime/g6m4.cu, real fabric; NR = G6_NR, six or four) and by the
// one-process NR-simulated-rank driver (engine/runtime/m4sim.cu, loopback fabric), so their outputs must be bit-identical.
//
// Step, M rows of one sequence at consecutive positions, collective c = 2*i for layer i's attention
// partial, 2*i+1 for its MLP partial, 2*NL for the head all-gather:
//   launch_embed
//   per layer i:  launch_attn_block (projections, attention, o_proj, partial -> send slot, doorbell)
//                 launch_consume(2i, mlp_norm)          wait for the peers, residual += NR partials, norm
//                 launch_mlp_block  (router, plan, experts + shared / dense MLP, partial -> send slot, doorbell)
//                 launch_consume(2i+1, next norm)
//   launch_head_local (lm_head slice, local argmax / LSE / Gumbel record -> send slot, doorbell), launch_head_merge
// Everything a kernel reads is device memory; the two partials are staged in device memory and copied into the
// (pinned) send slot by one CTA (k_put_publish; 16 CTAs above 8 rows), which also rings the doorbell.
// Step inputs come from one StepIn block (pinned host memory on the real fabric, device memory in the simulation),
// copied to device cells by k_step_in, the first kernel of the step; k_step_out, the last, writes the sampled ids,
// logprobs and the OR of the attention error words to a StepOut block. Nothing else crosses the host boundary, so
// the step is either plain launches (Model::graph = false, attention through g6_attn_bind_run with the host's
// context) or ONE captured graph per row count M (Model::graph = true, attention through the attention replay entry,
// which reads context / page counts from a device cell that k_step_in writes; engine/attn/REPLAY.md).
// Call prepare(m, M, st) outside a capture before the first step with M rows.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp8.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "context_buckets.h"
#include "../attn/kvfmt.h"
#include "draft_shape.h"
#include "serve.h"
#include "penalty.h"
#include "spec_len.h"
#include "rank_host.h"
#include "../knobs-rs/gr8_knobs.h"
#include "../h2d.h"
#include "host_reclaim.h"
#include "../kernels/glue.cuh"
#include "../kernels/bind.cuh"
#include "../kernels/ptab.cuh"
#include "../kernels/dec_dense_opt.cuh"
#include "../kernels/dtr_exact_opt.cuh"
#include "../kernels/moe_rtr_fin_opt.cuh"
#include "../kernels/moe_union_cap.cuh"
#include "../kernels/l2pf.cuh"
#include "../kernels/head_i4.cuh"
#include "../kernels/head2.cuh"
#include "../attn/bind.h"
#include "../attn/ops.h"
#if !G6_MODEL_FLASH && !G6_MODEL_DS41 && !G6_MODEL_INK2
#include "glm_kv.h"
#endif
#if G6_MODEL_DS41
#include "ds41_ops.h"          // host-only (the step plan and op table); must stay outside namespace g6rt
#include "ds41_pack_layout.h"   // the ragged W segment table (C8 pack), host-only; decode keeps uniform ds_ns
#include "ds41_coll_order.h"   // host-only: the order the step rings its collectives in (the fabric proxy order vector)
#include "ds41_engram_boot.h"  // host-only: the GR8_DS_ENGRAM boot reads (the decode fabric's Engram collectives)
#include "ds41_wait.h"         // host-only: who waits for the peers before a consume kernel (GR8_DS_WAIT_K); outside namespace g6rt
#include "ds41_rs.h"           // host + device rules of the prefill RS+AG (GR8_DS_PF_RS); outside namespace g6rt (ds41_rs.cuh uses ::ds41::rs)
#include "ds41_rowshard.h"     // default-off row-sharded mHC host geometry and boundary-state size
#include "ds41_b12_dispatch.h" // main-model W-row-only mHC decomposition switch, outside namespace g6rt
#include "../kernels/ds41_moe_kernels.h"   // global-scope kernels of the MoE op adapters (ds41_moe_ops.cuh, included by ds41_step.cuh)
#include "../kernels/bind_prefill.cuh"   // bindp::Expert: the trellis layers' prefill MoE (ds41_moe_ops.cuh trellis_prefill)
#include "../mhc/ds_mhc.cuh"
#if G6_MODEL_DS41
#include "ds41_vision.cuh"      // DS41 image input: the vision tower + aligner (ds41v::Tower), outside namespace g6rt
#include <chrono>
#include "image_input.h"         // image input, host side: g6rt::ImageIn (a request's spans)
#endif
#include "../mhc/ds_mhc_decomp.cuh" // the two-stage mHC k_step; the ds_mhc wrappers stay the base path
#include "ds41_dspark.h"        // host rules of DSpark (ds41::dsp); like ds41_ops.h it must stay outside namespace g6rt
#include "ds41_dspark_api.h"    // ds41dsp::Dsp and the DSpark device API (declarations only; the kernels are compiled in the attention TU, never here)
#include "../attn/ds41_attn_plan.h"     // the attention types and decode-GEMV kernels at global scope, after ds41_attn_types.h (pulled in by the api header above):
#include "../attn/ds41_attn_gv.cuh"      // ds41_attn_ops.cuh is included inside namespace g6rt, and its own includes are then no-ops, so every ds41a name must already be in ::ds41a
#include "../engram/engram_dev.cuh"   // the Engram engine (host store + side-stream kernels); global scope, like ds41_ops.h
#include "../engram/engram_ring.h"    // the token ring (host and device code path; tests/test_ring.cpp)
#endif
#if G6_MODEL_FLASH
#include "flash_kv.h"
#include "../mhc/mhc.cuh"
#include "../kda/kda.cuh"
#include "../kda/proj_prefill.cuh"
#include "../kernels/flash_mlp.cuh"
#include "../kernels/flash_mtp.cuh"
#endif
#if defined(G6_CP) && G6_CP
#include "../kernels/cpglue.cuh"
#endif

namespace g6rt
{

#define G6RT_CK(x) do { cudaError_t e_ = (cudaError_t)(x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(99); } } while (0)

// GB10 memory is the host's: a boot that runs it out is killed by the OOM killer, along with whatever else it picks.
// After the weights and the KV pool, the rest of the boot (CUDA graphs, prefill staging, the drafter) took 4-5 GiB at
// TP=3 and 6-7.6 GiB at TP=4 with DFlash2; GR8_MEM_MIN (GiB, default 8) is the floor. The KV pool is checked layer by
// layer as it is allocated, so a box under the floor stops before the OOM killer acts, and says why.
inline double mem_min_gib() { return knob::mem_min(); }

inline void check_headroom(int rank, int capacity, bool log)
{
    const double gib = kb_gib(host_mem().avail_kb);
    static const double need = mem_min_gib();
    if (log) fprintf(stderr, "# rank %d: MemAvailable %.1f GiB after the weights and the KV pool\n", rank, gib);
    if (gib >= 0 && gib < need)
    {
        char b[256];
        snprintf(b, sizeof b, "rank %d: %.2f GiB left after the weights and part of a KV pool of %d tokens; the rest of the "
                 "boot needs %.1f: lower --cap or use a smaller --variant", rank, gib, capacity, need);
        die(b);
    }
}

constexpr int NBK = 9;              // decode context buckets (graph form), at most: 7 doublings, the cap, an R off them
constexpr int MX = G6_MX, QA = geom::QA, KVA = geom::KVA, IDXQ = geom::IDX_HEADS * geom::IDX_DIM, IDXK = geom::IDX_DIM, IDXW = geom::IDX_HEADS;
static_assert(MX <= 48, "k_head_merge: one warp, one row per lane, rows in chunks of 32 (glue.cuh head_merge)");
constexpr int ATT_QT = MX > 16 ? MX : 16;   // decode attention query tile (CP decode needs rows <= tile; attn allows <= 64); 16 = today's

struct TensorRef
{
    const void* p = nullptr;          // device pointer; nullptr = the pack has no such tensor
    int nd = 0;
    long long shape[4] = {0, 0, 0, 0};
    bool bf16 = false;
    bool fp32 = false;               // explicit F32, not merely non-BF16
    int fmt = 0;                      // routed-expert format of the manifest entry (g6::Entry::expert_format = bind::FMT_*)
};
using Find = std::function<TensorRef(const std::string&)>;

// GR8_TEST_ZERO_DELAY_MS=N (a test of #49's race): dmalloc's zeroing waits behind an N ms kernel on the legacy stream, so
// any write to new memory that is not ordered after the zeroing loses to it every time.
__global__ void k_test_spin(unsigned long long ns)
{
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); while (t - t0 < ns);
}
inline void test_zero_delay()
{
    static const int ms = (int)knob::test_zero_delay_ms();
    if (ms > 0) k_test_spin<<<1, 1, 0, nullptr>>>(ms * 1000000ull);
}

// cudaMemset runs on the legacy default stream and returns before it finishes. The engine's streams are non-blocking, so
// nothing orders a later write on them after the zeroing: wait for it here, or the zeros can land on top of that write.
template <typename T> inline T* dmalloc(size_t n)
{
    T* p;
    G6RT_CK(cudaMalloc(&p, n * sizeof(T)));
    test_zero_delay();
    G6RT_CK(cudaMemset(p, 0, n * sizeof(T)));
    G6RT_CK(cudaStreamSynchronize(nullptr));
    return p;
}
inline std::string lname(int l, const char* t) { char b[96]; snprintf(b, sizeof b, "L%03d.%s", l, t); return b; }

// device staging [M][6144] BF16 -> this rank's send slot of collective c (16-byte stores), then the doorbell.
// grid 1 (M <= 8) or 16, block 128: glue::publish rings the doorbell from the last CTA to arrive.
__global__ void __launch_bounds__(128) k_put_publish(const uint4* src, g6::FabricDev f, const u64* stepp, int c, int n16,
                                                     unsigned* ticket)
{
    const u64 step = *stepp;
    uint4* dst = reinterpret_cast<uint4*>(glue::send_slot(f, step, c));
    for (int i = blockIdx.x * 128 + threadIdx.x; i < n16; i += gridDim.x * 128) dst[i] = src[i];
    glue::publish(f, c, g6::coll_seq(step, c, f.ncoll), ticket);
}

// host -> GPU, once per step. Steering scales extend this existing control block and transfer; no steering-only copy.
struct StepIn
{
    u64 step;
    int M, context;                   // rows of this step; context = last row's position + 1
    int tok[MX], pos[MX];
    glue::SampleRow srow[MX];
    int tgt[MX];                      // teacher forcing: the id each row should predict (< 0 = none)
    float steering_scale[MX];         // exact canonical FP32 request scale for each target row; padding is +0
    int steering_slot[MX];            // the row's loaded profile (steering::Identity::slot)
#ifdef DEC_S2
    int page_bound, pad_s2;           // S2 solo run: the pool's pages, the cells' page_count (0 = the context's pages, today)
#endif
#if G6_MODEL_FLASH
    int kda_src;                      // KDA ring (Model::kda_ring > 1): the slot that holds the committed state
    int kslot[MX];                    // KDA slot of each row (the verify step: row r -> slot r; else kda_src). Zeros = slot 0
    int krun[MX];                     // KDA ring, several sessions in one step: at a session's first row m > 0, 1 + the
                                      // slot its state loads from (kda_src is row 0's); 0 = the row carries (Args::src)
    int sess[MX];                     // the S2 session of each row: its DSA layers' raw index ring (attn/kvfmt.h); zeros = 0
#endif
#if G6_MODEL_DS41
    int sess[MX];                     // DS41 SESS > 1: the S2 slot of each row (its attention / index / Engram slab); zeros = slot 0
#endif
};
struct StepOut
{
    int tok[MX];
    float lp[MX];
    float lpt[MX];                    // logprob of tgt (-inf if none)
    unsigned attn_err, pad_;          // OR of every layer's attention error word (0 = clean)
};
struct StepCtl
{
    const uint32_t* in;               // StepIn
    u64* stepp;
    int *tok, *pos, *tgt;
    float* steering_scale;
    int* steering_slot;
    glue::SampleRow* srow;
    G6AttnStepCell* cells;            // [nl] attention step cells (graph form)
    const int* shared;                // [nl] 1 = the layer reuses another layer's index list
    int nl;
#if G6_MODEL_FLASH
    int *row_slot, *kda_src;          // Flash KDA: StepIn::kslot -> row_slot, kda_src (nullptr = none)
    int* rsess;                       // Flash: StepIn::sess -> Model::rsess (nullptr = none)
#endif
#if G6_MODEL_DS41
    int* sess;                        // DS41: StepIn::sess -> Model::sess (nullptr = none)
#endif
};
// grid 1, block 128
__global__ void __launch_bounds__(128) k_step_in(StepCtl c)
{
    __shared__ StepIn sh;
    const int t = threadIdx.x;
    for (int i = t; i < (int)(sizeof(StepIn) / 4); i += 128) reinterpret_cast<uint32_t*>(&sh)[i] = __ldcv(c.in + i);
    __syncthreads();
    if (t == 0) *c.stepp = sh.step;
    for (int i = t; i < MX; i += 128) { c.tok[i] = sh.tok[i]; c.pos[i] = sh.pos[i]; c.srow[i] = sh.srow[i]; c.tgt[i] = sh.tgt[i];
                                         c.steering_scale[i] = sh.steering_scale[i]; c.steering_slot[i] = sh.steering_slot[i]; }
#if G6_MODEL_FLASH
    if (c.row_slot) for (int i = t; i < MX; i += 128) c.row_slot[i] = sh.kslot[i];
    if (c.kda_src) for (int i = t; i < MX; i += 128) c.kda_src[i] = i ? sh.krun[i] - 1 : sh.kda_src;
    if (c.rsess) for (int i = t; i < MX; i += 128) c.rsess[i] = sh.sess[i];
#endif
#if G6_MODEL_DS41
    if (c.sess) for (int i = t; i < MX; i += 128) c.sess[i] = sh.sess[i];
#endif
    const int pages = (sh.context + 63) / 64;
    for (int l = t; l < c.nl; l += 128)
    {
        c.cells[l].context = sh.context;
#ifdef DEC_S2
        c.cells[l].page_count = sh.page_bound ? sh.page_bound : pages;   // a solo run's table holds -1 past its pages
#else
        c.cells[l].page_count = pages;
#endif
        c.cells[l].table_size = pages;
        c.cells[l].reuse_rows = c.shared[l] ? sh.M : 0;
    }
}
struct StepEnd
{
    const int* tok;
    const float *lp, *lpt;
    unsigned* const* errs;            // [nl] device pointers to the layers' attention error words
    int nl, M;
    StepOut* out;
};
// grid 1, block 128
__global__ void __launch_bounds__(128) k_step_out(StepEnd a)
{
    __shared__ unsigned e;
    const int t = threadIdx.x;
    if (t == 0) e = 0;
    __syncthreads();
    unsigned x = 0;
    for (int l = t; l < a.nl; l += 128) x |= *a.errs[l];
    if (x) atomicOr(&e, x);
    __syncthreads();
    if (t < a.M) { a.out->tok[t] = a.tok[t]; a.out->lp[t] = a.lp[t]; a.out->lpt[t] = a.lpt[t]; }
    if (t == 0) { a.out->attn_err = e; a.out->pad_ = 0; }
}

struct Layer
{
    int l = 0, index_src = -1;        // index_src: position in Model::layers of the full-index layer whose list is reused
    bool moe = false, indexer = false;
#if G6_MODEL_FLASH
    bool kda = false;
    kda::KdaLayer kda_w;
    flash_mhc::Weights hc[2];
    flash_mlp::Weights flash_mlp_w;
    flash_mlp::Block flash_mlp[MX + 1];
#endif
#if G6_MODEL_DS41
    struct Hc { const void* fn = nullptr; bool fn_f32 = true; const float *base = nullptr, *scale = nullptr; const __nv_bfloat16* norm = nullptr; };
    Hc hc[2];                         // hc_attn, hc_ffn: mHC fn [24][4*HID] (F32 or BF16), base [24], scale [3], and the sub-layer's norm
    bool hc_in_fused = false;         // hc_attn of this layer runs inside the previous layer's consume_ffn (ds41_step.cuh)
    void *ds41_attn = nullptr, *ds41_moe = nullptr;   // opaque per-layer state of the attention / index ops and the MoE ops; set by Table::bind_attn / bind_moe
#endif
    bind::LayerTensors T;
    std::shared_ptr<ptab::Table> ptab;   // EL3 (#151): the layer's piece table (GR8_PTAB), shared by a copy of the Model (DS41 lane B
                                         // shares the weights); T.ptab points at it when built
    bind::Layer L[MX + 1];
    bool built[MX + 1] = {};
    G6AttnPack ap{};
    G6AttnBinding ab{};
    G6AttnReplay rp[NBK][MX + 1] = {};  // graph form: one replay entry per context bucket and row count
    bool rp_on[NBK][MX + 1] = {};
    const __nv_bfloat16 *attn_norm = nullptr, *mlp_norm = nullptr, *q_a_norm = nullptr;
    const float* router_bias = nullptr;
};

#if defined(G6_CP) && G6_CP
// context-parallel decode. Set on, R, s3, colls BEFORE build (the driver sizes the CP fabric
// from colls); set vs (one kernel view per CP collective, fabc or the loopback) after build. A step runs the CP block
// when its context > R (plain form) / its bucket capacity > R (graph form; R is a bucket boundary, so the two agree).
struct CpState
{
    bool on = false;
    int R = 0, s3 = 1;                // s3: GR8_CP_S3 (1 = head-group overlap order, 0 = S1 order; same arithmetic)
    // GR8_CP_R2: the smaller R a session may take (0 = none). R stays the bindings' layout; a session at R2 has R2 / 64
    // prefix pages in its own table. Buckets in (R2, R] capture both CP and non-CP graphs (force_nocp = true during the
    // non-CP capture) so unsharded sessions skip CP collectives until a sharded session shares their step.
    int R2 = 0;
    bool force_nocp = false;
    int step_R() const { return R2 ? R2 : R; }
    int pf_R = 0;                     // the R of the session whose prefill quantum runs (0 = R): which pages it stages
    g6::CpColls colls;                // numbering + capacities (colls.mmax >= any M of a CP step)
    std::vector<g6::VSlotDev> vs;     // [colls.ncoll()]
    unsigned* tickets = nullptr;      // [colls.ncoll()] publish tickets, device, zero
    uint64_t* cand = nullptr;         // [nr][MX][2048] candidate lists, own at [rank] (layout [s][M][2048] per step)
    float *qbuf = nullptr, *part_all = nullptr, *part_tmp = nullptr;   // [MX][HMAX][576], [nr][cp_blk(MX, HMAX)], [nr-1][same]
    // GR8_CP_ONECHAIN=1 (read at build, default 0): the nr-1 remote head groups as ONE attention call (g6_attn_cp_groups)
    // instead of one call each; the same bits. qall: the gathered q / rope [one_rows][(nr-1) HMAX][576]; one_buf: its scratch
    bool one = false;
    int one_rows = 0;
    float* qall = nullptr;
    char* one_buf = nullptr;
    size_t one_bytes = 0;
    // prefill staging (step 4, prefill.cuh cp_pf_*): two latent pools of one layer at capacity (each followed by one
    // layer's index pages at pf_ixoff), the identity table, and every layer's CP args while the prefill view is swapped in
    // (pf_staged); pf_ixon: this staged view stages the index keys (not an S2 run below R)
    char* pf_pool[2] = {};
    size_t pf_ixoff = 0;
    bool pf_ixon = false;
    int* pf_ident = nullptr;
    std::vector<G6Attn> pf_saved;
    bool pf_staged = false;
    unsigned long long pf_g = 0;      // global pool-use counter: layer i of a sub-batch is use pf_g0 + pf_use[i], pool (use % 2)
    unsigned long long pf_g0 = 0;     //   (not i % 2: 79 layers is odd); pf_g0 = pf_g at cp_pf_enter, pf_g += pf_nuse at exit
    // the staged layers in order (cp_pf_alloc): pf_use[i] = layer i's place among the layers with a KV binding (GLM: every
    // layer, so i; Flash: the DSA layers), -1 for one without (a KDA layer)
    std::vector<int> pf_use;
    int pf_nuse = 0;
    void* pf_net = nullptr;           // g6m4: CpPfNet (prefill.cuh), the real-fabric gather; null = loopback (m4sim)
    int phys = 0;                     // remote rows release: physical pages of each CP binding (0 = every tail page)
    // remote rows release (rt_rows.cuh): after the real-fabric fill of layer i's pool (the pages below start this rank
    // holds), the pages it released, from the rows store; null = none
    std::function<void(int i, int start, char* pool, size_t ixoff, cudaStream_t st)> rt_stage;
};
// binder rule (engine/attn/bind.cu): the layers that run their own indexer
inline bool cp_full_index(int l) { return geom::full_index(l); }
// the layers with an attention block, and so with CP collectives (Flash: the DSA layers; the KDA layers carry O(1) state)
#if G6_MODEL_FLASH
inline bool cp_attn_layer(int l) { return !geom::is_kda(l); }
#else
inline bool cp_attn_layer(int) { return true; }
#endif
// floats of one partial block (c [M][H][512], m [M][H], l [M][H]), padded to 16 B as cp_lse (attn.cu) indexes it
inline size_t cp_blk(int M, int H) { return ((size_t)M * H * 514 + 3) & ~(size_t)3; }
// heads of rank d's group at model layer l (bind.cu: group (d - l) % NR, larger groups first)
inline int cp_heads(int d, int l) { return g6nr::width(g6nr::HEADS, (d - l % g6nr::NR + g6nr::NR) % g6nr::NR); }
#endif

// GR8_QA_SPLIT (default 0 = off): the GEMVs on the layer input read weights every rank holds in full (q_a, kv_a, idx.wk,
// idx.weights_proj: ~17-19 MB a layer, the same bytes on every rank). With the split each rank runs its own output
// tiles of them (bind::narrow: the same bits per tile) and an all-gather on its own fabric (collective i = layer i)
// puts every rank's columns into the full q_a / kv_a / idx_k / idx_w rows before the q_a norm. 1: all four GEMVs;
// 2: q_a only, published first, then kv_a / idx_k / idx_w in full while the gather is on the wire.
// Rank s holds tiles start(T, j) .. + width(T, j) of each part (T = its 16-output tiles), j = (s - layer) mod NR.
// The weights stay replicated (nothing changes at load); only what each rank reads changes.
// GR8_IDXQ_SPLIT=1 (default 0): the indexer's wq_b (idx_q, [4096] outputs, 8.65 MB on each indexer layer) the same way, on
// the same fabric: published right after its tiles, gathered after q_b (head-sharded, local), which runs in between.
// GR8_MTP_SPLIT=1 (default 0): the MTP draft layer (its own Model and gather fabric): eh_proj ([6144] outputs, 78 MB),
// then q_a / kv_a / idx (mode 1) and idx_q, one collective each in that (publish) order.
// Collectives are numbered in GPU publish order (the proxy posts them in order): per step, eh (draft), then per layer
// q_a (if on), idx_q (if on and an indexer layer).
constexpr int QS_MAXP = 4, QS_MAXR = 8;
struct QsGeo                          // one layer's gather, by value into the two kernels
{
    int np = 0, wmax = 0;             // parts; wire row width in columns (the most any rank sends: the payload is M x wmax)
    int ld[QS_MAXP] = {};             // full width of part p (its row stride in dst[p])
    __half* dst[QS_MAXP] = {};        // q_a, kv_a, idx_k, idx_w rows [M][ld]
    int c0[QS_MAXR][QS_MAXP] = {}, n[QS_MAXR][QS_MAXP] = {};   // sender s, part p: first column, columns (multiples of 16)
};
struct QSplit
{
    int mode = 0;                     // set before build (GR8_QA_SPLIT): 0 off, 1 q_a + kv_a + idx_k + idx_w, 2 q_a only
    bool iq = false;                  // set before build (GR8_IDXQ_SPLIT): idx.wq_b of the indexer layers
    bool eh = false;                  // set before build, MTP draft model only (GR8_MTP_SPLIT): eh_proj
    g6::FabricDev g{};                // qs_attach after build: the gather fabric, ncoll = ncoll()
    unsigned* tickets = nullptr;      // [ncoll] publish tickets, device, zero
    std::vector<QsGeo> geo;           // [ncoll] (build)
    std::vector<int> cqa, ciq;        // [nl] collective of layer i's q_a / idx_q gather (-1 = none)
    int ceh = -1;                     // collective of the eh_proj gather (-1 = none)
    bool on() const { return mode || iq || eh; }
    int ncoll() const { return (int)geo.size(); }
    int wmax() const { int w = 0; for (const QsGeo& G : geo) w = std::max(w, G.wmax); return w; }
    // the gathers of layer i's attention block, in the order its gets run (q_a, then idx_q)
    std::vector<int> layer_gathers(int i) const
    {
        std::vector<int> v;
        if (!on()) return v;
        if (cqa[i] >= 0) v.push_back(cqa[i]);
        if (ciq[i] >= 0) v.push_back(ciq[i]);
        return v;
    }
};
// The loopback driver (m4sim) runs every rank on one stream, so a rank's gather get cannot wait for a peer whose put
// comes later in that stream. It launches a block that holds gathers in phases instead: phase p is the part between the
// get of the block's gather p - 1 (included) and the get of its gather p (excluded); between two phases it delivers the
// gather on the loopback. want = -1 (default, g6m4): the whole block in order, as before.
struct QsPh
{
    int want = -1, cur = 0;
    bool on() const { return want < 0 || want == cur; }
    void next() { ++cur; }
};
constexpr unsigned ERR_QS = 0x66000000u;   // error word code: gather wait timeout (low bits (collective << 8) | peer)
// the gather of np parts of layer l: part p has T[p] tiles of 16 outputs, rows of width W[p] at D[p]
inline QsGeo qs_geo(int l, int np, const int* T, const int* W, __half* const* D)
{
    QsGeo G;
    G.np = np;
    for (int p = 0; p < np; ++p) { G.ld[p] = W[p]; G.dst[p] = D[p]; }
    for (int s = 0; s < g6nr::NR; ++s)
    {
        const int j = (s + g6nr::NR - l % g6nr::NR) % g6nr::NR;
        int w = 0;
        for (int p = 0; p < np; ++p)
        {
            G.c0[s][p] = g6nr::start(T[p], j) * 16;
            G.n[s][p] = g6nr::width(T[p], j) * 16;
            w += G.n[s][p];
        }
        G.wmax = std::max(G.wmax, w);
    }
    return G;
}

#ifdef DEC_S2
struct S2Model;                       // s2.cuh: S2 batched decode state (sessions' rows in one step)
#endif
struct Model
{
    int rank = -1, nl = 0;
#ifdef DEC_S2
    S2Model* s2 = nullptr;            // s2_init; s2on: steps go through the S2 hooks (layer_for, attention, step in / out)
    bool s2on = false;
    bool dspine_uncap = false;
    int s2_pool_slots = 1;            // set before build: > 1 = the layers' own attention bindings hold the S2 pool
    int s2_run_pages = 0;             // build: the MOST pages one session's run can hold (the capacity argument; each view's table)
    int s2_pool_pages = 0;            // set before build: pages of the pool (0 = s2_pool_slots x s2_run_pages); >= s2_run_pages
    int kv_pages = 0;                 // set before build (GR8_CAP_TOTAL, the drafter): KV pages behind one run's table, the
                                      // context and scratch kept (s2_pool_pages grows them too); 0 = the table's own
    bool s2_pf_table = false;         // S2 below R: staged prefill reads index keys through the run's table (prefill.cuh
                                      // cp_pf_enter); false = logical pages, as an exclusive run past R
    int s2_below = 0;                 // set before s2_init: S2 below R (CP builds): every session's run <= s2_below rows on the
                                      // replicated (non-CP) path; the pool is the layer's own binding as built (s2.cuh)
#endif
    bool graph = false;               // attention through the replay entry (set before prepare)
    bool wide = false;                // set before build: tr3.fc1 K3 records into the wide order, in place (bind::widen_fc1)
    std::shared_ptr<ptab::Pool> ppool;   // EL3 (#151): the slab pool of the piece tables (GR8_PTAB=2/3); shared like ptab
    std::map<int, std::shared_ptr<ptab::Table>> direct_ptab;   // GR8_PTAB=3 direct slab load: pre-populated per-layer tables
    // graph form: captured attention capacities, ascending, the last = the binding's capacity. GR8_DEC_BK=B (read at
    // build, default 2048): B, 2B, 4B, ... (7 at most) below the capacity, then the capacity, and CP's R when it is not one
    // of them; 0 = one bucket (the capacity). A step runs the graph of the smallest bucket >= its context (bucket_of);
    // cur = the bucket a capture is recording
    int nbk = 1, bk[NBK] = {}, cur = 0;
    const StepIn* in = nullptr;       // set by the driver: pinned host memory or device memory
    StepOut* out = nullptr;           //   same
    G6AttnStepCell* cells = nullptr;  // [nl] device
    int* shared = nullptr;            // [nl] device
    char* dscratch = nullptr;         // GR8_DEC_SHARED_SCRATCH=1: the one decode attention scratch of all layers (build)
    size_t dscratch_bytes = 0;
    // with dscratch: every layer's selected ids [dio_rows][2048] int32 and attention output [dio_rows][HMAX][256] FP16
    void *dio_ids = nullptr, *dio_out = nullptr;
    int dio_rows = 0;
    bool dscratch_lent = false;       // the MTP draft: dscratch and dio_* are the main model's (build_draft)
    int scratch_rows = MX;            // row limit for bind::scratch_bytes / scratch_at (<= MX); default MX
    bool scratch_lent = false;        // the MTP draft: scratch is the main model's (build_draft)
    // The main model checks GR8_MEM_MIN as its KV pool is allocated. The MTP draft is built after the prefill lanes, and
    // both are part of the rest of the boot that floor reserves, so the draft does not check it again.
    bool headroom = true;
#if !G6_MODEL_FLASH && !G6_MODEL_DS41 && !G6_MODEL_INK2
    glmkv::Map kv_chunks;             // GR8_KV_CHUNKS=1 (EL5 #153): VMM-backed resizable KV cache regions
#endif
    unsigned** errs = nullptr;        // [nl] device
    g6::FabricDev f{};
    u64* stepp = nullptr;             // device step counter
    unsigned* tickets = nullptr;      // [2*nl+1] publish tickets, device, zero
    float* resid = nullptr;           // [MX][HID]; Flash: final stream mean for diagnostics
    float* steering_scale = nullptr;  // [MX], refreshed by the existing k_step_in launch
    int* steering_slot = nullptr;     // [MX] row profiles, refreshed with steering_scale
    std::vector<const float*> steering_dir; // [nl], empty until verified boot activation; [profiles][HID] per layer
    std::vector<float> steering_alpha;      // [nl], immutable alphas of profile 0
    int steering_profiles = 0;
    std::vector<float> steering_alphas;     // [nl][profiles], 0 where a profile leaves the layer out
    std::vector<const float*> steering_slot_alpha; // [nl] device [profiles] alphas; empty with one profile
    steering::Scope steering_scope = steering::Scope::Full;
    float* steering_part = nullptr;         // [MX][HB], deterministic shared-scope finalize reductions
    unsigned* steering_count = nullptr;     // [MX], shared across stream-ordered layer finalizers
#if G6_MODEL_FLASH
    float *resid4 = nullptr, *hc_inv = nullptr, *hc_mix = nullptr, *hc_pre = nullptr;
    float *hc_post = nullptr, *hc_comb = nullptr, *xn = nullptr, *xn2 = nullptr;
    unsigned* hc_done = nullptr;
    bool flash_draft = false;
    flashkv::Map fkv;                     // GR8_GLM53F_KV_CHUNKS=1: the DSA bindings' caches in chunks (flash_kv.h)
    float *mtp_cat = nullptr;
    const uint16_t* mtp_eh = nullptr;     // BF16 eh [HID][2*HID] (lossless dense), or
    bind::Gv mtp_eh_mx;                   // the MXFP8 eh records (quantized dense) on the fp16 fragments of mtp_cat
    u32* mtp_cat_f = nullptr;
    int* row_slot = nullptr;          // [MX], single-session decode uses slot zero (MTP ring: StepIn::kslot)
    int* kda_src = nullptr;           // device [MX], Args::src: StepIn::kda_src at row 0, StepIn::krun - 1 after it
    int* rsess = nullptr;             // device [MX]: StepIn::sess, the session of each row (G6AttnStep::raw_sess)
    int kda_ring = 0;                 // set before build: > 1 = KDA state slots for the MTP verify ring (--mtp K: K + 1)
    int kda_sessions = 1;             // set before build: S2 sessions: the first with kda_ring slots, the rest kda_ring_rest
    int kda_ring_rest = 0;            // set before build: the other sessions' slots (0 = kda_ring; FlashSlots)
    __half* idx_g = nullptr;
    kda::KdaState kda_st;
    kda::KdaScratch kda_sc;
    flash_mlp::Workspace flash_mlp_sc;
#endif
#if G6_MODEL_DS41
    bool ds41 = false;                    // set by build_ds41: the main model of DeepSeek-V4.1 Flash (ds41_step.cuh)
    bool ds41_draft = false;              // set by build_ds41(dspark = 2): the DSpark draft Model (layers 40..42); ncoll() is DRAFT_NCOLL
    ds_mhc::trunk_t* resid4 = nullptr;    // the mHC trunk [hc_rows][4][HID]: float, or __nv_bfloat16 under -DDS_MHC_TRUNK_BF16 (ds_mhc.cuh); BF16-valued either way
    float *hc_mix = nullptr, *hc_pre = nullptr, *hc_post = nullptr, *hc_comb = nullptr;
    float* hc_part = nullptr;             // ds_mhc::Buffers::part, [hc_rows][26][HID/64]
    unsigned* hc_done = nullptr;          // ds_mhc::done_words(hc_rows) tile counters, zeroed by build_ds41
    int hc_rows = 0;                      // rows the mHC buffers below and above hold: GR8_DS_PREFILL_W or MX (build_ds41); the ds_mhc ops answer 1 for more
    __nv_bfloat16* hc_y = nullptr;        // [hc_rows][HID] the sub-layer input row (ds_mhc::prepare output), read by attention / MoE
    std::vector<ds41::Op> ds41_plan;      // plan() of this model's layers
    ds41::Index ds41_idx;
    bool ds41_fuse = false;               // consume(s-1)+prepare(s) in one launch (GR8_DS_MHC_FUSE, default on)
    bool ds41_b12_mhc = false;            // GR8_DS_MHC_DECOMP=1: main-model prefill rows > MX use the two-stage decomposition (ds_mhc_decomp.cuh); decode and the draft use ds_mhc.cuh
    unsigned long long ds41_b12_kernel_launches = 0; // host count: actual stage-1/stage-2 CUDA launch statements reached
    bool ds41_waitk = false;              // wait for the peers in k_wait_peers (1 CTA) before each consume kernel (GR8_DS_WAIT_K, default off)
    u64* ds41_relay = nullptr;            // GR8_DS_WAIT_K=2: the relay word (device, 1 x u64, zeroed): CTA (0,0) of each consume kernel stores coll_seq here once the peers' tails are in; null = off
    __nv_bfloat16* ds41_gsum = nullptr;   // GR8_DS_PF_GATHER=1: [hc_rows][HID] the reduced BF16 block output of a W-row consume (k_ds41_gather); null = off
    // GR8_DS_PF_RS=1 (ds41_rs.h): prefill layer exchanges c < ds41_rs_k run as reduce-scatter + all-gather; c_ag = ds41_rs_nc + c.
    // ds41_rs_tickets [ds41_rs_k]: the publish tickets of the AG collectives (device, zero). ds41_rs_k = 0 = off (default)
    int ds41_rs_k = 0, ds41_rs_nc = 0;
    unsigned* ds41_rs_tickets = nullptr;
    bool ds41_rowshard = false, ds41_rowshard_chunk = false, ds41_rowshard_state = false;
    bool ds41_y_mxfp8 = false, ds41_y_quant_ready = false;
    uint8_t *ds41_y_codes = nullptr, *ds41_y_scales = nullptr;
    int ds41_state_c = -1;
    int ds41_rowshard_pending_c = -1;     // non-fused Engram boundary: publish y after local prepare
    unsigned* ds41_state_ticket = nullptr;
    // GR8_DS_PF_DIRECT=1 (ds41_step.cuh ds41_op_direct): on an eager W-row prefill chunk (ds41_dchunk, host; ds41_dseq = its step)
    // the attention output and the MoE combine write this rank's partial straight into the pinned send slot of c, flat [rows][HID],
    // and the publish only rings. ds41_dir_used[k] (host; 0 attention, 1 MoE): set by the producer wrapper, cleared by the publish.
    // The RS collectives of such a chunk are flat (Fabric::Rs::flat). ds41_direct = false = off (default)
    bool ds41_direct = false, ds41_dchunk = false;
    u64 ds41_dseq = 0;
    bool ds41_dir_used[2] = {false, false};
    bool ds41_pub16 = false;              // boot-bound GR8_DS41_PUB16=1: publishes of 8 rows or fewer copy with 16 CTAs, not 1 (same bytes, same doorbell); false = off
    bool ds41_stage = false;              // GR8_DS_DEC_STAGE=1: main-Model decode consumes (1..MX rows) read the slots with 16-byte loads through smem (Ds41Staged); false = off
    int ds41_pf_late = 0;                 // bounded replay (ds41_pf_split.h): rows of range B of the prefill chunk being run, set by the hook around ds41::run; 0 = none
    bool ds41_reset_seen = false;         // reset() has run once: from the second call on it clears the attention / index caches (ds41_attn_clear / ds41_idx_clear)
    Find ds41_find;                       // the tensor finder build_ds41 got: the attention, index and MoE ops read their weights through it in bind_attn / bind_moe
    ds41dsp::Dsp dsp;                     // DSpark: tap/draft/markov pointers; filled by ds41dsp_ops::build
    std::shared_ptr<ds41::engram::Engram> engram;   // GR8_DS_ENGRAM=1 only (ds41_engram_ops.cuh)
    int32_t* win = nullptr;               // Engram: [MX][4] token window of the step's rows (tokens at pos, pos-1, pos-2, pos-3; -1 before the start)
    int32_t* ehist = nullptr;             // Engram: [ds_slots][ENG_RING = 64] token rings by absolute position, one per S2 slot (k_engram_win)
    int ds_slots = 1;                     // set before build_ds41: S2 sessions (--s2-sessions); the attention / index / Engram state has one slab per slot
    int ds_pf_slot = 0;                   // slot of the active single-lane wide prefill chunk (dc.prefill); read when routing through shared ring_pf
    int* sess = nullptr;                  // device [hc_rows]: the slot of each row (k_step_in from StepIn::sess; a prefill chunk: its slot). Read only when ds_slots > 1
    // DS41 image input (ds41_step.cuh Ds41Vision): set on the host around one eager prefill launch, 0 / unused otherwise, so
    // no captured graph ever holds an image row. vis_tab: device [VIS_TAB_MAX] of {slot, first position, rows, pool row};
    // vis_pool: device bf16 [*][HID] span rows; vis_flag: device [hc_rows], 1 = the row is an image row (router bias_vl).
    int vis_n = 0;
    int4* vis_tab = nullptr;
    const __nv_bfloat16* vis_pool = nullptr;
    uint8_t* vis_flag = nullptr;
    int* vis_etok = nullptr;            // device [hc_rows]: m.tok with -1 at the image rows, Engram's window only (ds41_engram_tok)
    int ds_ns = 1;                        // sessions of the step being launched or captured: rows r = j * (M / ds_ns) .. are session j's (uniform rows per session)
    bool ds_moe_decode_step = false;      // scheduler Kind::Decode, set before eager launch or graph capture
    bool ds41_idx_pipe_b = false;         // boot-bound GR8_DS41_IDX_PIPE_B=1; the four dense index-source logits only
    bool ds41_admit_keep_scratch = false; // boot-bound GR8_DS41_ADMIT_KEEP_SCRATCH=1; a slot clear (ds41_idx_clear, slot >= 0) skips the indexer step scratch
    bool ds41_pack_enabled = false;        // GR8_DS_C8PACK=1, boot-bound: carve the 64-row per-session index scratch only when on
    int ds41_sess_rows = MX;               // the most rows one session has in a step of several sessions (ds_ns > 1): the per-session index scratch carve
    const ds41::pack::Layout* ds41_pack = nullptr; // the eager ragged W pack only; null for every decode graph and single-session W chunk
#endif
    __half *x = nullptr, *x2 = nullptr, *q_a = nullptr, *q_a_n = nullptr, *kv_a = nullptr, *q_b = nullptr;
    __half *idx_q = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    float *logits = nullptr, *hlog = nullptr, *lp = nullptr, *lpt = nullptr;
    glue::RoutePlan* plan = nullptr;
    int* rlog = nullptr;              // GR8_ROUTE_LOG (measurement): pinned [nl][RLOG] copies of plan n_slots / pad / slot_expert
    glue::SampleRow* srow = nullptr;
    // grammar masks (grammar.h; the main model only, set before any capture, so the S = 1 and the S2 graphs both carry
    // the kernel): row r with gm_on[r] samples only the ids whose bit is set in gm_bits[r * gm_words ..]. Mapped host
    // memory, rewritten before each step by s2/dispatch.h through the host addresses
    const int* gm_on = nullptr;
    const uint32_t* gm_bits = nullptr;
    int gm_words = 0;
    int* gm_on_host = nullptr;
    uint32_t* gm_bits_host = nullptr;
    // presence / frequency penalties (penalty.h), the main model only, set before any capture as the grammar masks are.
    // s2/dispatch.h rewrites the row and session tables (mapped host memory) before each main step. pen_counts holds
    // every slot's counts of its generated ids over this rank's vocab slice ([S2N][vn])
    const PenRow* pen_rows = nullptr;
    const PenSess* pen_sess = nullptr;
    int* pen_counts = nullptr;
    PenRow* pen_rows_host = nullptr;
    PenSess* pen_sess_host = nullptr;
    glue::TkRes* tk = nullptr;        // top lists of the step's rows with SampleRow::topk > 0 (main model only; null = none)
    int *tok = nullptr, *pos = nullptr, *tok_out = nullptr, *tgt = nullptr;
    void* scratch = nullptr;
    bind::Scratch sc;
    std::vector<Layer> layers;
    const __nv_bfloat16 *emb = nullptr, *final_norm = nullptr;
    const int8_t* emb_i8 = nullptr;
    const float* emb_scale = nullptr;
    bind::HeadTensors head_t;
    bind::Head head[MX + 1];
    __half *eh_in = nullptr, *eh_out = nullptr;   // MTP draft model only: eh_proj input [MX][12288] and output [MX][6144]
    int vlo = 0, vn = 0;
    // GR8_DRAFT_HEAD_I4 (MTP draft model only, set before prepare): the head GEMV reads these INT4 g32 records of the same
    // vocab slice instead of head_t.lm_head (build_draft_head_i4); dh_tpc / dh_ks = its CTA split. nullptr = MXFP8
    const uint8_t* dh_i4 = nullptr;
    int dh_tpc = 1, dh_ks = 32;
    // GR8_DRAFT_HEAD2 (MTP draft model only, set before prepare; build_draft_head2): steps of up to head2::MXM rows run the
    // two-stage head (kernels/head2.cuh) instead of the head GEMV; dh2_mode 2 also runs the MXFP8 GEMV into dh2_ref and
    // counts the rows whose MXFP8 argmax is not a candidate (dh2_cnt, measurement)
    int dh2_mode = 0;
    head2::Bufs dh2;
    float* dh2_ref = nullptr;
    unsigned* dh2_cnt = nullptr;
    bind::Gv dh2_gv[MX + 1];
    int nc = 0;                       // top_p candidates per rank per row (0 = top_p off); set before the first step
    unsigned* topp_miss = nullptr;    // device counter: top_p rows whose nucleus went past the candidates
    void (*dfl_tap)(Model&, int, int, cudaStream_t) = nullptr;   // --dflash: after layer i, copy the residual rows the drafter reads (dflash.cuh)
    bool rs = false;                  // --spec-accept rejection (set before capture): the head accepts each row's draft by
                                      // rejection sampling (the glue.cuh _rs head kernels)
    relax::Rule rx;                   // GR8_DS_RELAXED_ACCEPT (DS41 main model only, set before capture; rx.on = 0: the exact head):
                                      // k_head_local_rx + k_head_relax accept a greedy row's draft by the relaxed rule. Not exact
    QSplit qs;                        // GR8_QA_SPLIT (main model only; mode 0 = today's replicated GEMVs)
    dec_dense_opt::State ddo;         // GR8_DEC_DENSE_OPT (default off): bit-exact fused decode dense kernels
    dtr_exact_opt::State dteo;        // GR8_DTR_EXACT_OPT (default off): bit-exact dense trellis o_proj & q_b kernels
    moe_rtr_fin_opt::State mrfo;      // GR8_MOE_RTR_FIN_OPT (default off): bit-exact fused MoE router+plan & K1 finalize
    bind::K1Ovl ovl;                  // GR8_ROUTE_OVL (route_ovl_init; mode 0 = off): the shared expert's side stream
    bool route_last = false;          // GR8_MTP_LASTROW (MTP draft model only, set before capture): only each session's last row
                                      // of a step takes routed experts (launch_mlp_block, mtp_lastrow_env)
    int ecoll = 0;                    // DS41 Engram (GR8_DS_ENGRAM=1): 2 extra collectives after the head slot, c = 2*nl+1+e; else 0
    int ncoll() const {
#if G6_MODEL_DS41
        if (ds41_draft) return ds41::dsp::DRAFT_NCOLL;   // the DSpark draft block has its own fabric
#endif
        return 2 * nl + 1 + ecoll;
    }
#if defined(G6_CP) && G6_CP
    CpState cp;
#endif
};

#if G6_MODEL_FLASH
inline void build_flash(Model&,int,const std::vector<int>&,const Find&,int,const g6::FabricDev&,u64*,cudaStream_t,int);
inline void prepare_flash(Model&,int,cudaStream_t);
inline void bind_dsa_layer(Model&,int,const Find&,int,cudaStream_t);
inline void prepare_dsa_layer(Model&,int,int,cudaStream_t);
inline void launch_embed_flash(Model&,int,cudaStream_t);
inline void launch_consume_flash_draft(Model&,int,int,cudaStream_t);
inline void launch_consume_mhc(Model&,int,int,cudaStream_t);
inline void launch_kda_block(Model&,int,int,cudaStream_t);
inline void launch_dsa_block(Model&,int,int,int,cudaStream_t,int phase=-1);
inline void launch_moe_block(Model&,int,int,cudaStream_t);
inline void launch_dense_block(Model&,int,int,cudaStream_t);
inline void launch_step_flash(Model&,int,int,cudaStream_t,int,int,const std::function<void(int,int)>&);
#endif

#if G6_MODEL_DS41
inline void build_ds41(Model&,int,const std::vector<int>&,const Find&,int,const g6::FabricDev&,u64*,cudaStream_t,int,int dspark=0,int ag=0,bool rowshard=false);   // dspark: 0 off, 1 main verify, 2 DSpark draft; ag and rowshard count added main-fabric collectives
inline void prepare_ds41(Model&,int,cudaStream_t);
inline void ds41_unit(Model&,ds41::Unit,int,int,cudaStream_t);
inline void launch_step_ds41(Model&,int,int,cudaStream_t,int,int,const std::function<void(int,int)>&);
inline const ds41::Table& ds41_table();
#endif

// Decode stage profile marks. A mark ends a stage: the time since the previous mark goes to its stage.
// DP_A_*: inside the attention call (attn.cu g6_attn_mark), stages 0..8 of its replay form.
// DP_K_*/DP_M_*/DP_D_*/DP_MHC_OI: the Flash decode path only (kda.cuh / flash_mlp.cuh via g6_flash_mark,
// launch_consume_mhc); set nowhere in the GLM path, whose stages keep their meaning.
enum DecStage { DP_OTHER, DP_QA, DP_IDXKW, DP_QB, DP_ATTN, DP_OPROJ, DP_WAIT_A, DP_NORM_A, DP_ROUTER, DP_EXPERTS, DP_PUT_M,
                DP_WAIT_M, DP_NORM_M, DP_HEAD_L, DP_HEAD_M, DP_STEP, DP_A_APPEND, DP_A_INDEX, DP_A_SELECT, DP_A_ABSORB,
                DP_A_SCORES, DP_A_NORMALIZE, DP_A_CONTEXT, DP_A_MERGE, DP_A_VPROJ, DP_QAG,
                DP_K_PROJ, DP_K_PREP, DP_K_STEP, DP_K_OUT, DP_K_OPROJ,
                DP_M_ROUTER, DP_M_PLAN, DP_M_XHALF, DP_M_XFRAG, DP_M_FC1, DP_M_FC2, DP_M_FIN,
                DP_D_GATE, DP_D_DOWN, DP_D_OUT, DP_DSA_OPROJ, DP_MHC_OI, DP_GAP, NDP };
inline const char* dp_name(int k)
{
    static const char* n[NDP] = {"other", "q_a+kv_a", "idx_k+idx_w", "q_b+idx_q", "attention", "o_proj+put", "wait(attn)",
                                 "reduce+norm(attn)", "router+plan", "experts", "put(mlp)", "wait(mlp)", "reduce+norm(mlp)",
                                 "head local", "head merge", "step in/out+embed", "attn append", "attn index scores",
                                 "attn select/reuse", "attn absorb", "attn mla scores", "attn normalize", "attn context",
                                 "attn merge", "attn value project", "q_a gather+norm", "kda proj", "kda prep",
                                 "kda step", "kda out", "kda oproj", "moe router", "moe plan", "moe xhalf", "moe xfrag",
                                 "k1 fc1 (fused)", "k1 fc2", "k1 fin", "dense gate", "dense down", "dense out",
                                 "dsa oproj", "mhc out_inv", "gap between main steps"};
    return n[k];
}
inline void dp_print(const char* tag, const char* how, const double (*t)[NDP], const long* steps)
{
    for (int M = 1; M <= MX; ++M)
    {
        if (!steps[M]) continue;
        double tot = 0;
        for (int k = 0; k < DP_GAP; ++k) tot += t[M][k];
        fprintf(stderr, "# %s decode stage profile (%s), M=%d, %ld steps, ms per step:", tag, how, M, steps[M]);
        for (int k = 0; k < NDP; ++k)
            if (t[M][k] > 0) fprintf(stderr, " %s %.3f (%.1f%%),", dp_name(k), t[M][k] / steps[M], 100 * t[M][k] / (tot > 0 ? tot : 1));
        fprintf(stderr, " step %.3f\n", tot / steps[M]);
    }
}

// GR8_DEC_PROF=1 (g6m4, plain launches only): synchronizes the stream at every mark, so it is a breakdown of where a
// step's time goes, never a speed number. Totals per row count M (set by the driver).
struct DecProf
{
    bool on = false;
    int M = 1;
    double t[MX + 1][NDP] = {}, last = 0;
    long steps[MX + 1] = {};
    static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec * 1e3 + s.tv_nsec * 1e-6; }
};
inline DecProf& dec_prof() { static DecProf p; return p; }

// GR8_DEC_EVPROF=N (graph form): the same marks as event record nodes in the captured main-step graphs, read by the host
// after each main step, so stages are timed as the graph runs. Every main-step graph carries the same mark sequence
// (checked at capture). Prints the totals every N main steps. DP_GAP is GPU time from the end of one main step to the
// start of the next: draft steps plus host work.
struct EvProf
{
    int every = 0;
    bool rec = false;                 // inside a main-step capture
    int n = 0;                        // marks so far in the capture
    std::vector<cudaEvent_t> ev;
    std::vector<int> stage;
    cudaEvent_t after = nullptr;      // recorded by the host when it has read a step (start of the next gap)
    bool have_after = false;
    double t[MX + 1][NDP] = {};
    long steps[MX + 1] = {}, total = 0;
};
inline EvProf& ev_prof()
{
    static EvProf p = [] {
        EvProf e;
        e.every = (int)knob::dec_evprof();
        if (e.every > 0) G6RT_CK(cudaEventCreate(&e.after));
        return e;
    }();
    return p;
}
inline void dmark(int k, cudaStream_t st)
{
    EvProf& e = ev_prof();
    if (e.rec)
    {
        if (e.n == (int)e.ev.size())
        {
            cudaEvent_t x;
            G6RT_CK(cudaEventCreate(&x));
            e.ev.push_back(x);
            e.stage.push_back(k);
        }
        else if (e.stage[e.n] != k) die("GR8_DEC_EVPROF: main-step graphs carry different mark sequences");
        G6RT_CK(cudaEventRecordWithFlags(e.ev[e.n++], st, cudaEventRecordExternal));
    }
    DecProf& p = dec_prof();
    if (!p.on) return;
    G6RT_CK(cudaStreamSynchronize(st));
    const double n = DecProf::now();
    if (p.last > 0) p.t[p.M][k] += n - p.last;
    p.last = n;
}
inline void attn_mark(int k, void* st) { dmark(DP_A_APPEND + k, (cudaStream_t)st); }
// host, after a main step of M rows has finished (stream synchronized)
inline void evprof_read(int M, cudaStream_t st, int rank)
{
    EvProf& e = ev_prof();
    if (e.every <= 0 || e.ev.empty()) return;
    float ms = 0;
    if (e.have_after && cudaEventElapsedTime(&ms, e.after, e.ev[0]) == cudaSuccess && ms > 0) e.t[M][DP_GAP] += ms;
    for (size_t j = 1; j < e.ev.size(); ++j)
        if (cudaEventElapsedTime(&ms, e.ev[j - 1], e.ev[j]) == cudaSuccess) e.t[M][e.stage[j]] += ms;
    ++e.steps[M];
    G6RT_CK(cudaEventRecord(e.after, st));
    e.have_after = true;
    if (++e.total % e.every == 0)
    {
        char tag[32];
        snprintf(tag, sizeof tag, "rank %d", rank);
        dp_print(tag, "graph events", e.t, e.steps);
    }
}

inline const void* need(const Find& find, const std::string& name)
{
    const TensorRef t = find(name);
    if (!t.p) die("pack has no tensor " + name);
    return t.p;
}
inline bind::Tensor as_bind(const TensorRef& r)
{
    bind::Tensor b;
    b.p = r.p; b.nd = r.nd; b.fmt = r.fmt;
    for (int i = 0; i < 4; ++i) b.shape[i] = r.shape[i];
    return b;
}

// GR8_PTAB (EL3, #151): builds layer y's piece table from its tr3 tensors as they are now (call after the wide reorder:
// a SCATTER slab holds the order the kernels read) and points y.T.ptab at it; the Flash build also points its decode
// binder's copy (flash_mlp_w.experts) at it. Off: nothing (the pack layout). Dies on a build error. Synchronous.
inline void build_ptab(Model& m, Layer& y, int rank, bool say, cudaStream_t st)
{
    const ptab::Mode pm = ptab::mode_env();
    if (pm == ptab::OFF || !y.T.t[bind::T_TR3_TAB].p) return;
    if (y.ptab)
    {
        y.T.ptab = y.ptab->dev;
#if G6_MODEL_FLASH
        y.flash_mlp_w.experts.ptab = y.ptab->dev;
#endif
        if (say)
            fprintf(stderr, "# rank %d: GR8_PTAB=%d (direct): layer %d routed experts through a piece table (%d x %d x 2 entries, %zu MB of slabs)\n",
                    rank, (int)pm, y.l, y.ptab->rows, y.ptab->eb, y.ptab->slab_bytes >> 20);
        return;
    }
    const bind::Tensor& tab = y.T.t[bind::T_TR3_TAB];
    if (!m.ppool)
    {
        m.ppool = std::make_shared<ptab::Pool>();
        m.ppool->vmm = knob::img_vmm() > 0;
    }
    auto t = std::make_shared<ptab::Table>();
    if (const char* e = ptab::build(*t, tab.p, y.T.t[bind::T_TR3_KMIX].p, static_cast<const uint8_t*>(y.T.t[bind::T_TR3_FC1].p),
                                    static_cast<const uint8_t*>(y.T.t[bind::T_TR3_FC2].p), static_cast<int>(tab.shape[0]), g6nr::EB, pm, *m.ppool, st))
        die("layer " + std::to_string(y.l) + ": " + e);
    y.ptab = t;
    y.T.ptab = t->dev;
#if G6_MODEL_FLASH
    y.flash_mlp_w.experts.ptab = t->dev;          // decode K1 binds from this copy (flash_mlp::make -> make_k1(w.experts))
#endif
    if (say)
        fprintf(stderr, "# rank %d: GR8_PTAB=%d: layer %d routed experts through a piece table (%d x %d x 2 entries%s%s)\n", rank, (int)pm, y.l,
                t->rows, t->eb, (pm == ptab::SCATTER || pm == ptab::CONTIG) ? (", " + std::to_string(t->slab_bytes >> 20) + " MB of slabs").c_str() : "",
                t->reshuffles ? (", " + std::to_string(t->reshuffles) + " reshuffles").c_str() : "");
}

// capacity = longest sequence (tokens) the attention caches of this model hold; max_rows = most rows one attention
// call may carry (MX for decode only, the prefill sub-batch size with prefill.cuh)
inline void build(Model& m, int rank, const std::vector<int>& ids, const Find& find, int capacity, const g6::FabricDev& f,
                  u64* stepp, cudaStream_t st, int max_rows = MX)
{
#if G6_MODEL_FLASH
    build_flash(m,rank,ids,find,capacity,f,stepp,st,max_rows); return;
#endif
#if G6_MODEL_DS41
    build_ds41(m,rank,ids,find,capacity,f,stepp,st,max_rows); return;
#endif
    m.rank = rank; m.nl = (int)ids.size(); m.f = f; m.stepp = stepp;
    {
        const int b = (int)knob::dec_bk();
        int cp_r = 0;
#if defined(G6_CP) && G6_CP
        if (m.cp.on) cp_r = m.cp.step_R();
#endif
        m.nbk = context_buckets(m.bk, b, capacity, cp_r, NBK - 2, (int)knob::dec_bk_max());   // a power-of-two R: the 8-slot list of before
#if defined(G6_CP) && G6_CP
        // GR8_CP_R2: keep R as a bucket boundary too, so buckets in (R2, R] can run unsharded (non-CP) when every
        // active session in the step is replicated up to its context.
        if (m.cp.on && m.cp.R2 > 0 && m.cp.R > m.cp.R2 && m.cp.R < capacity &&
            std::find(m.bk, m.bk + m.nbk, m.cp.R) == m.bk + m.nbk)
        {
            if (m.nbk == NBK) { std::move(m.bk + 1, m.bk + m.nbk, m.bk); --m.nbk; }
            m.bk[m.nbk++] = m.cp.R;
            std::sort(m.bk, m.bk + m.nbk);
        }
#endif
    }
    m.cells = dmalloc<G6AttnStepCell>(m.nl);
    m.shared = dmalloc<int>(m.nl);
    m.errs = dmalloc<unsigned*>(m.nl);
    if (f.ncoll != m.ncoll()) die("fabric ncoll must be 2 * layers + 1");
    m.tickets = dmalloc<unsigned>(m.ncoll());
    m.resid = dmalloc<float>((size_t)MX * HID);
    m.steering_scale = dmalloc<float>(MX);
    m.steering_slot = dmalloc<int>(MX);
    m.x = dmalloc<__half>((size_t)MX * HID);
    m.x2 = dmalloc<__half>((size_t)MX * HID);
    m.q_a = dmalloc<__half>((size_t)MX * QA);
    m.q_a_n = dmalloc<__half>((size_t)MX * QA);
    m.kv_a = dmalloc<__half>((size_t)MX * KVA);
    m.q_b = dmalloc<__half>((size_t)MX * g6nr::QBW);
    m.idx_q = dmalloc<__half>((size_t)MX * IDXQ);
    m.idx_k = dmalloc<__half>((size_t)MX * IDXK);
    m.idx_w = dmalloc<__half>((size_t)MX * IDXW);
    m.logits = dmalloc<float>((size_t)MX * glue::NEXP);
    m.plan = dmalloc<glue::RoutePlan>(1);
    m.srow = dmalloc<glue::SampleRow>(MX);
    m.tk = dmalloc<glue::TkRes>(1);
    m.topp_miss = dmalloc<unsigned>(1);
    m.tok = dmalloc<int>(MX);
    m.pos = dmalloc<int>(MX);
    m.tok_out = dmalloc<int>(MX);
    m.lp = dmalloc<float>(MX);
    m.lpt = dmalloc<float>(MX);
    m.tgt = dmalloc<int>(MX);
    const int sc_rows = m.scratch_rows < 1 ? 1 : (m.scratch_rows > MX ? MX : m.scratch_rows);
    if (m.scratch_lent)
    {
        if (!(m.nl == 1 && ids[0] == geom::MTP_LAYER)) die("scratch_lent: only the MTP draft borrows the main model's decode scratch");
        if (!m.scratch || m.sc.rows < sc_rows) die("scratch_lent: the main model's decode scratch is smaller than the draft's");
    }
    else
    {
        m.scratch = dmalloc<char>(bind::scratch_bytes(sc_rows));
        m.sc = bind::scratch_at(m.scratch, sc_rows);
    }
    m.layers = std::vector<Layer>(m.nl);      // sized once: the attention bindings must not move
    // GR8_DEC_SHARED_SCRATCH=1 (PLAN-600K L1): ONE decode attention scratch, and one set of selected ids and attention
    // output, for every layer of the main model and the MTP draft. Their attention calls never overlap: decode runs the
    // layers one after another on one stream, the draft's steps run on that stream after the main step's, and the prefill
    // lanes take a layer's attention in turn (pf_step2s: A_i, B_i, A_i+1). Each call re-initializes the scratch and writes
    // its own ids and output before reading them; a reuse layer reads the last full-index layer's ids, which no layer in
    // between writes. The drivers die without --pfv2 (the v1 prefill lanes would run two layers' attention at once).
    const int attn_rows = max_rows < MX ? MX : max_rows;
#ifdef DEC_S2
    // S2 pool (decision on the S=1 transition contract): the binding holds s2_pool_slots runs of the reservation;
    // the context buckets stay those of one run, so the S=1 graphs keep today's buckets. Under CP the pool is the CP
    // binding itself (S2 below R, s2.cuh), so no slot multiple there.
    m.s2_run_pages = (capacity + 63) / 64;
#if defined(G6_CP) && G6_CP
    if (m.cp.on && (m.s2_pool_slots > 1 || m.s2_pool_pages)) die("DEC_S2 + GR8_CP: s2_pool_slots > 1 is not the CP pool (S2 below R uses the CP binding)");
#endif
    if (m.s2_pool_pages && m.s2_pool_pages < m.s2_run_pages) die("s2: s2_pool_pages < one session's run");
    if (m.kv_pages && (m.s2_pool_pages || m.s2_pool_slots > 1 || m.kv_pages < m.s2_run_pages))
        die("s2: kv_pages needs one run's binding and at least its pages");
#if !(defined(G6_CP) && G6_CP)
    if (m.kv_pages) die("s2: kv_pages needs a GR8_CP build");
#endif
    const int cap_ab = m.s2_pool_pages ? m.s2_pool_pages * 64 : m.s2_pool_slots > 1 ? m.s2_pool_slots * m.s2_run_pages * 64 : capacity;
#else
    const int cap_ab = capacity;
#endif
    if (knob::dec_shared_scratch())
    {
        const size_t need = std::max(g6_attn_bind_scratch_need(g6nr::HMIN, cap_ab, attn_rows, ATT_QT),
                                     g6_attn_bind_scratch_need(g6nr::HMAX, cap_ab, attn_rows, ATT_QT));
        if (!need) die("GR8_DEC_SHARED_SCRATCH: bad attention shape");
        if (m.dscratch_lent)
        {
            if (!(m.nl == 1 && ids[0] == geom::MTP_LAYER)) die("GR8_DEC_SHARED_SCRATCH: only the MTP draft borrows the shared scratch");
            if (m.dscratch_bytes < need || m.dio_rows < attn_rows) die("GR8_DEC_SHARED_SCRATCH: the main model's scratch is smaller than the draft's");
        }
        else
        {
            m.dscratch_bytes = need;
            m.dscratch = dmalloc<char>(m.dscratch_bytes);     // zeroed
            m.dio_rows = attn_rows;
            m.dio_ids = dmalloc<int>((size_t)attn_rows * 2048);
            m.dio_out = dmalloc<__half>((size_t)attn_rows * g6nr::HMAX * 256);
        }
    }
    int last_index = -1;
    for (int i = 0; i < m.nl; ++i)
    {
        Layer& y = m.layers[i];
        y.l = ids[i];
        y.T = bind::layer_tensors(y.l, [&](const char* n) { return as_bind(find(n)); });
        if (auto it = m.direct_ptab.find(y.l); it != m.direct_ptab.end())
        {
            y.ptab = it->second;
            y.T.ptab = y.ptab->dev;
        }
        if (const char* e = bind::scan_widths(y.T)) die("layer " + std::to_string(y.l) + ": " + e);
        // GR8_V2_SHARED=trellis: prefill runs an exlr8 v2 layer's shared expert as a trellis pass (no FP8 copy)
        if (y.T.sh_trellis && knob::v2_shared() != "trellis")
            if (const char* e = bind::make_shared_fp8(y.T, st)) die("layer " + std::to_string(y.l) + ": " + e);
        if (m.wide)           // GR8_NOWIDE2=1 keeps fc2 in the old order (A/B; outputs are bit-identical either way)
        {
            bind::widen_fc1(y.T, st);
            if (!knob::nowide2()) bind::widen_fc2(y.T, st);
#if !G6_MODEL_FLASH && !G6_MODEL_DS41
            // GR8_TR3_WIDE4=1: in-place K4 wide order (0 extra bytes) on block-scale expert-tile layers when fc2 is widened.
            // Under GR8_V2_SHARED=trellis, widen routed experts only (0..NEXP-1) so row NEXP stays in stock K4 order for
            // the trellis shared-expert prefill segment pass.
            if (knob::tr3_wide4() && knob::pf_wt() && !knob::nowide2() && y.T.t[bind::T_TR3_SG].p)
            {
                const bool routed_only = y.T.sh_trellis && knob::v2_shared() == "trellis";
                bind::widen_k4_fc1(y.T, st, routed_only);
                bind::widen_k4_fc2(y.T, st, routed_only);
            }
#endif
            G6RT_CK(cudaStreamSynchronize(st));
        }
        // GR8_PTAB (EL3, #151): the routed experts read through a per-layer piece table (ptab.cuh); 1 = entries into the
        // image, 2 = pieces copied into scattered slabs from the pool. Off: the pack layout, as before. After the wide
        // reorder, so a slab holds the order the kernels read.
        build_ptab(m, y, rank, i == 0 || i == m.nl - 1, st);
#if DEC_I4PAIR
        bind::i4pair(y.T, st);
        G6RT_CK(cudaStreamSynchronize(st));
#endif
        if (const char* e = bind::check_shared_signs(y.T, st)) die("layer " + std::to_string(y.l) + ": " + e);

        y.moe = y.T.t[bind::T_TR3_TAB].p != nullptr;
        y.indexer = y.T.t[bind::T_IDX_WQ_B].p != nullptr || y.T.t[bind::T_IDX_WQ_B_I8].p != nullptr;
        if (y.indexer) last_index = i;
        else if (last_index < 0) die("layer " + std::to_string(y.l) + " shares an index list but no full-index layer precedes it");
        else y.index_src = last_index;
        auto at = [&](const char* suffix) {
            G6AttnTensor t{};
            const std::string name = lname(y.l, suffix);
            const TensorRef r = find(name);
            if (!r.p) return t;               // only the index norms may be absent (shared-index layers)
            if (!r.bf16 || r.nd > 3) die("bad attention weight " + name);
            t.data = r.p; t.ndim = r.nd;
            for (int d = 0; d < r.nd; ++d) t.shape[d] = r.shape[d];
            return t;
        };
        // #50 (GR8_KVB=fp8): UK / UV as E4M3 u8 with f32 block scales (kv_b.uk.scale, kv_b.uv.scale), else BF16
        auto at_kvb = [&](const char* suffix, G6AttnTensor& w, G6AttnTensor& s) {
            const std::string name = lname(y.l, suffix);
            const TensorRef r = find(name), rs = find(name + ".scale");
            if (!r.p || r.nd != 3) die("bad attention weight " + name);
            if (r.bf16) { w = at(suffix); return; }
            if (!rs.p || rs.nd != 3 || rs.shape[0] != r.shape[0])
                die("attention weight " + name + " is not BF16 and has no .scale (GR8_KVB=fp8 form)");
            const bool uk_t = r.shape[1] == 512 && r.shape[2] == 192 && rs.shape[1] == 4 && rs.shape[2] == 192;
            if (!uk_t && (rs.shape[1] != r.shape[1] || rs.shape[2] != 4))
                die("attention weight " + name + " is not BF16 and has no [h][d][4] .scale (GR8_KVB=fp8 form)");
            w.data = r.p; w.ndim = 3; s.data = rs.p; s.ndim = 3;
            for (int d = 0; d < 3; ++d) { w.shape[d] = r.shape[d]; s.shape[d] = rs.shape[d]; }
        };
        y.ap = G6AttnPack{{}, {}, at("kv_a_norm"), at("idx.k_norm.w"), at("idx.k_norm.b"), {}, {}};
        y.ap.ext_indices = m.dio_ids; y.ap.ext_output = m.dio_out; y.ap.ext_rows = m.dio_rows; y.ap.ext_heads = g6nr::HMAX;
        at_kvb("kv_b.uk", y.ap.uk, y.ap.uks);
        at_kvb("kv_b.uv", y.ap.uv, y.ap.uvs);
        if (!y.ap.uks.data != !y.ap.uvs.data) die("layer " + std::to_string(y.l) + ": kv_b.uk and kv_b.uv differ in form");
#if !G6_MODEL_FLASH && !G6_MODEL_DS41 && !G6_MODEL_INK2
        const bool vmm_kv = knob::kv_chunks();
        if (vmm_kv)
        {
            int dev = 0;
            G6RT_CK(cudaGetDevice(&dev));
            int bind_cap = cap_ab, bind_pages = 0, bind_cp_R = 0, bind_cp_nr = 0, bind_cp_phys = 0;
            uint32_t phys = (uint32_t)((cap_ab + 63) / 64);
#if defined(G6_CP) && G6_CP
            if (m.cp.on)
            {
                if (y.indexer != cp_full_index(y.l)) die("GR8_CP: layer " + std::to_string(y.l) + " indexer flag disagrees with the binder rule");
                if (m.cp.colls.q.size() != (size_t)m.nl || (m.cp.colls.cand[i] >= 0) != y.indexer) die("GR8_CP: colls do not match the layer list");
                bind_cap = capacity; bind_cp_R = m.cp.R; bind_cp_nr = g6nr::NR; bind_cp_phys = m.cp.phys;
                const int ts = (capacity + 63) / 64, rp = m.cp.R / 64;
                int p = 0;
                for (int lp = 0; lp < ts; ++lp)
                    if (lp < rp || lp % g6nr::NR == rank)
                        if (!m.cp.phys || p < m.cp.phys) ++p;
                phys = (uint32_t)p;
            }
#ifdef DEC_S2
            else if (m.kv_pages)
            {
                bind_pages = m.kv_pages;
                phys = (uint32_t)m.kv_pages;
            }
#endif
#endif
            G6KvChunks *mla = nullptr, *idx = nullptr;
            if (m.kv_chunks.add(phys, y.indexer, dev, &mla, &idx))
                die("GR8_KV_CHUNKS layer " + std::to_string(y.l) + ": " + m.kv_chunks.err);
            G6RT_CK(g6_attn_bind_create_vmm(&y.ab, &y.ap, rank, y.l, bind_cap, bind_pages, attn_rows, ATT_QT,
                                            bind_cp_R, bind_cp_nr, bind_cp_phys, st, m.dscratch, m.dscratch_bytes,
                                            mla, idx));
        }
        else
#endif
#if defined(G6_CP) && G6_CP
        if (m.cp.on)
        {
            if (y.indexer != cp_full_index(y.l)) die("GR8_CP: layer " + std::to_string(y.l) + " indexer flag disagrees with the binder rule");
            if (m.cp.colls.q.size() != (size_t)m.nl || (m.cp.colls.cand[i] >= 0) != y.indexer) die("GR8_CP: colls do not match the layer list");
            G6RT_CK(g6_attn_bind_create_cp_phys(&y.ab, &y.ap, rank, y.l, capacity, attn_rows, ATT_QT, m.cp.R, g6nr::NR, m.cp.phys, st, m.dscratch, m.dscratch_bytes));
        }
#ifdef DEC_S2
        else if (m.kv_pages)
            G6RT_CK(g6_attn_bind_create_pages(&y.ab, &y.ap, rank, y.l, cap_ab, m.kv_pages, attn_rows, ATT_QT, st, m.dscratch, m.dscratch_bytes));
#endif
        else
#endif
        G6RT_CK(g6_attn_bind_create_ext(&y.ab, &y.ap, rank, y.l, cap_ab, attn_rows, ATT_QT, st, m.dscratch, m.dscratch_bytes));
        if (m.headroom) check_headroom(rank, capacity, false);
        y.attn_norm = (const __nv_bfloat16*)need(find, lname(y.l, "attn_norm"));
        y.mlp_norm = (const __nv_bfloat16*)need(find, lname(y.l, "mlp_norm"));
        y.q_a_norm = (const __nv_bfloat16*)need(find, lname(y.l, "q_a_norm"));
        if (y.moe) y.router_bias = (const float*)need(find, lname(y.l, "router.bias"));
    }
    {
        std::vector<int> sh(m.nl);
        std::vector<unsigned*> er(m.nl);
        for (int i = 0; i < m.nl; ++i) { sh[i] = !m.layers[i].indexer; er[i] = m.layers[i].ab.args.error; }
        G6RT_CK(g6h2d::copy(m.shared, sh.data(), m.nl * sizeof(int)));
        G6RT_CK(g6h2d::copy(m.errs, er.data(), m.nl * sizeof(unsigned*)));
    }
    if (m.qs.on())
    {
        // the gathers' plan, in publish order (QSplit); the fabric comes after build (qs_attach)
        QSplit& Q = m.qs;
        if (Q.mode < 0 || Q.mode > 2) die("GR8_QA_SPLIT must be 0, 1 or 2");
        if (g6nr::NR > QS_MAXR) die("GR8_QA_SPLIT: more than 8 ranks");
        Q.geo.clear();
        Q.cqa.assign(m.nl, -1);
        Q.ciq.assign(m.nl, -1);
        Q.ceh = -1;
        if (Q.eh)
        {
            if (!m.eh_out) die("GR8_MTP_SPLIT: eh_proj split on a model without eh_proj (the MTP draft only)");
            const int T = HID / 16, W = HID;
            __half* D = m.eh_out;
            Q.ceh = (int)Q.geo.size();
            Q.geo.push_back(qs_geo(ids[0], 1, &T, &W, &D));
        }
        const int T[QS_MAXP] = {QA / 16, KVA / 16, IDXK / 16, IDXW / 16}, W[QS_MAXP] = {QA, KVA, IDXK, IDXW};
        __half* D[QS_MAXP] = {m.q_a, m.kv_a, m.idx_k, m.idx_w};
        const int TQ = IDXQ / 16, WQ = IDXQ;
        __half* DQ = m.idx_q;
        for (int i = 0; i < m.nl; ++i)
        {
            const Layer& y = m.layers[i];
            if (Q.mode)
            {
                Q.cqa[i] = (int)Q.geo.size();
                Q.geo.push_back(qs_geo(y.l, Q.mode == 2 ? 1 : y.indexer ? 4 : 2, T, W, D));
            }
            if (Q.iq && y.indexer)
            {
                Q.ciq[i] = (int)Q.geo.size();
                Q.geo.push_back(qs_geo(y.l, 1, &TQ, &WQ, &DQ));
            }
        }
        Q.tickets = dmalloc<unsigned>(std::max(1, Q.ncoll()));
        if (rank == 0)
            fprintf(stderr, "# rank 0: %s: split by output tiles over %d ranks:%s%s%s; %d gathers per step (wire row up to %d columns)\n",
                    m.nl == 1 && ids[0] == 78 ? "GR8_MTP_SPLIT (draft)" : "GR8_QA_SPLIT / GR8_IDXQ_SPLIT", g6nr::NR, Q.eh ? " eh_proj" : "",
                    Q.mode == 2 ? " q_a" : Q.mode ? " q_a, kv_a, idx.wk, idx.weights_proj" : "", Q.iq ? " idx.wq_b" : "", Q.ncoll(), Q.wmax());
    }
#if defined(G6_CP) && G6_CP
    if (m.cp.on)
    {
        // colls.mmax may exceed MX: it sizes the CP fabric only (A3: M up to 24 for S2); these buffers hold <= MX rows
        // NR=6: head groups of 10 / 11 heads rotate by layer -> size for the widest (HMAX); partial blocks are
        // padded to 16 B (cp_blk)
        const int H = g6nr::HMAX, NR = g6nr::NR;
        m.cp.tickets = dmalloc<unsigned>(m.cp.colls.ncoll());
        m.cp.cand = dmalloc<uint64_t>((size_t)NR * MX * 2048);
        m.cp.qbuf = dmalloc<float>((size_t)MX * H * KVA);
        m.cp.part_all = dmalloc<float>((size_t)NR * cp_blk(MX, H));
        m.cp.part_tmp = dmalloc<float>((size_t)(NR - 1) * cp_blk(MX, H));
        m.cp.one = knob::cp_onechain();
        if (m.cp.one)
        {
            // equal groups (TP=4: 16 heads each) whose head batches line up with the H-head calls'
            if (g6nr::HMIN != g6nr::HMAX || !g6_attn_cp_groups_ok(H))
                die("GR8_CP_ONECHAIN=1 needs equal head groups of a multiple of 16 heads (TP=4) and GR8_ATTN_FLIP off");
            m.cp.one_rows = std::min(MX, m.cp.colls.mmax);   // a CP step carries <= colls.mmax rows (its fabric size)
            m.cp.qall = dmalloc<float>((size_t)m.cp.one_rows * (NR - 1) * H * 576);
            m.cp.one_bytes = g6_attn_cp_groups_bytes((NR - 1) * H, m.cp.one_rows);
            m.cp.one_buf = dmalloc<char>(m.cp.one_bytes);
        }
        fprintf(stderr, "# rank %d: GR8_CP on, R %d, %s order, %d CP collectives (mmax %d)%s\n", rank, m.cp.R, m.cp.s3 ? "S3" : "S1",
                m.cp.colls.ncoll(), m.cp.colls.mmax, m.cp.one ? ", one chain over the remote head groups (GR8_CP_ONECHAIN)" : "");
        if (m.cp.R2 && rank == 0)
            fprintf(stderr, "# rank 0: GR8_CP_R2 %d: a session may take R %d, and every step past it runs the CP block\n", m.cp.R2, m.cp.R2);
        if (m.cp.one && rank == 0)
            fprintf(stderr, "# rank 0: GR8_CP_ONECHAIN: %d rows, %.1f MB (gathered q + scratch)\n", m.cp.one_rows,
                    ((double)m.cp.one_rows * (NR - 1) * H * 576 * 4 + m.cp.one_bytes) / 1e6);
    }
#endif
    // storage_bytes holds a layer's own decode scratch; layers on the shared scratch (m.dscratch) have none in it
    size_t ab = 0;
    for (const Layer& y : m.layers) ab += y.ab.storage_bytes;
    fprintf(stderr, "# rank %d: attention storage for %d layers at capacity %d: %.3f GB\n", rank, m.nl, capacity, ab / 1e9);
    if (knob::dispram_min_bytes() > 0 && g6dispram::claimed_bytes() < (size_t)knob::dispram_min_bytes())
    {
        const size_t have = g6dispram::claimed_bytes(), req = (size_t)knob::dispram_min_bytes();
        g6dispram::release_all();
        fprintf(stderr, "g6: dispram shortfall: live mapped %zu bytes < required %zu bytes\n", have, req);
        fflush(stderr);
        std::_Exit(75);
    }
    if (const size_t db = g6dispram::claimed_bytes())
        fprintf(stderr, "# rank %d: dispram: %.1f MiB claimed (%.1f MiB VMM mapped) across %zu attention bindings\n",
                rank, (double)db / (1024.0 * 1024.0), (double)g6dispram::mapped_bytes() / (1024.0 * 1024.0),
                g6dispram::claimed_spans());
    if (m.headroom) check_headroom(rank, capacity, true);
    if (m.dscratch)
    {
        const size_t io = (size_t)m.dio_rows * 2048 * 4 + (size_t)m.dio_rows * g6nr::HMAX * 256 * 2;
        size_t real = m.dscratch_lent ? 0 : m.dscratch_bytes + io;
        for (const Layer& y : m.layers) real += y.ab.storage_bytes;
        if (m.dscratch_lent)
            fprintf(stderr, "# rank %d: attention allocated %.3f GB, on the main model's shared scratch, ids and output\n", rank, real / 1e9);
        else
            fprintf(stderr, "# rank %d: shared decode scratch %.3f GB, ids and output %.3f GB; attention allocated (storage + shared) %.3f GB\n",
                    rank, m.dscratch_bytes / 1e9, io / 1e9, real / 1e9);
    }
    {
        // per-layer expert format: a count on every rank, the layer list on rank 0. Ranks do not compare formats, so a
        // mixed set of packs shows only as different counts in the rank logs.
        int ne4 = 0, nmoe = 0;
        std::string e4, tr3;
        for (const Layer& y : m.layers)
        {
            if (!y.moe) continue;
            ++nmoe;
            ne4 += y.T.e4m3;
            (y.T.e4m3 ? e4 : tr3) += " " + std::to_string(y.l);
        }
        if (ne4) fprintf(stderr, "# rank %d: routed experts exlr8-e4m3 in %d of %d MoE layers\n", rank, ne4, nmoe);
        if (ne4 && rank == 0) fprintf(stderr, "# rank 0: exlr8-e4m3 layers:%s; TR3 layers:%s\n", e4.c_str(), tr3.empty() ? " none" : tr3.c_str());
        // the codebook of each exlr8-e4m3 layer, when any is not mcg (a mixed model lists every codebook it uses)
        std::string cbs[TR3_NCB];
        for (const Layer& y : m.layers)
            if (y.moe && y.T.e4m3) cbs[y.T.cb] += " " + std::to_string(y.l);
        if (rank == 0 && (!cbs[TR3_MUL1].empty() || !cbs[TR3_PMCGX].empty()))
            for (int c = 0; c < TR3_NCB; ++c)
                if (!cbs[c].empty()) fprintf(stderr, "# rank 0: codebook %s layers:%s\n", bind::codebook_name(c), cbs[c].c_str());
    }
    {
        // the decode forms of q_b, o_proj and the dense MLP (bind::make_layer's choice; GR8_DTR=0 turns trellis off)
        const bool dt = knob::dtr();
        int q[4] = {}, o[4] = {}, d[4] = {};      // trellis, int8 gG, int4 g32, MXFP8
        for (const Layer& y : m.layers)
        {
            const bind::LayerTensors& T = y.T;
            ++q[dt && T.mats.q_b.w ? 0 : T.t[bind::T_Q_B_I8].p ? 1 : T.t[bind::T_Q_B_I4].p ? 2 : 3];
            ++o[dt && T.mats.o_proj.w ? 0 : T.t[bind::T_O_PROJ_I8].p ? 1 : T.t[bind::T_O_PROJ].p ? 2 : 3];
            if (!y.moe) ++d[dt && T.mats.gate.w ? 0 : T.t[bind::T_D_GATE_I8].p ? 1 : T.t[bind::T_D_FC1].p ? 2 : 3];
        }
        fprintf(stderr, "# rank %d: dense decode weights (trellis / int8 gG / int4 g32 / MXFP8): q_b %d / %d / %d / %d, o_proj %d / %d / %d / %d, dense MLP %d / %d / %d / %d\n",
                rank, q[0], q[1], q[2], q[3], o[0], o[1], o[2], o[3], d[0], d[1], d[2], d[3]);
    }
    {
        const TensorRef er = find("G.embed");
        if (er.p) { m.emb = (const __nv_bfloat16*)er.p; m.emb_i8 = nullptr; m.emb_scale = nullptr; }
        else { m.emb = nullptr; m.emb_i8 = (const int8_t*)need(find, "G.embed.i8"); m.emb_scale = (const float*)need(find, "G.embed.scale"); }
    }
    m.final_norm = (const __nv_bfloat16*)need(find, "G.final_norm");
    m.head_t = bind::head_tensors([&](const char* n) { return as_bind(find(n)); });
    if (!m.head_t.lm_head.p && !m.head_t.lm_head_i8.p) die("pack has no G.lm_head.mx.gv or G.lm_head.i8.gv");
    if (!bind::vocab_slice(rank, m.vlo, m.vn)) die("rank must be 0.." + std::to_string(g6nr::NR - 1));
    m.hlog = dmalloc<float>((size_t)MX * m.vn);
    G6RT_CK(dec_dense_opt::setup(m.ddo, m.nl));
    G6RT_CK(dtr_exact_opt::setup(m.dteo));
    G6RT_CK(moe_rtr_fin_opt::setup(m.mrfo));
}

// after build, before any launch: the gather fabric (ncoll = m.qs.ncoll(), slots of at least MX rows of the widest wire row);
// err: the error word GPU-side gather wait timeouts write (the one the step loop checks)
inline void qs_attach(Model& m, const g6::FabricDev& g, unsigned* err)
{
    QSplit& Q = m.qs;
    if (g.ncoll != Q.ncoll() || g.nr != g6nr::NR || g.rank != m.rank) die("GR8_QA_SPLIT: the gather fabric does not match the plan");
    if ((size_t)MX * Q.wmax() * 2 + 8 > g.stride) die("GR8_QA_SPLIT: the gather fabric's slots are too small");
    Q.g = g;
    Q.g.error = err;
}
// slot bytes the gather fabric of m needs
inline size_t qs_slot_bytes(const Model& m) { return (size_t)MX * m.qs.wmax() * 2; }

// GR8_QA_SPLIT: a bound layer's input GEMVs narrowed to this rank's output tiles (QsGeo), and their gv_multi launch rebuilt
// from the narrowed GEMVs (mode 2: q_a alone, then kv_a / idx_k / idx_w in full as x_rest). Same bits per output tile.
// GR8_QA_SPLIT_TPC (default 1): tiles per CTA of the narrowed GEMVs (more CTAs for the smaller grids; no output change).
inline void qs_narrow(Model& m, int i, bind::Layer& L)
{
    static const int tpc = (int)knob::qa_split_tpc();
    const Layer& y = m.layers[i];
    if (m.qs.iq && m.qs.ciq[i] >= 0)          // GR8_IDXQ_SPLIT: idx.wq_b, alone in its launch
    {
        const QsGeo& G = m.qs.geo[m.qs.ciq[i]];
        const int t0 = G.c0[m.rank][0] / 16, nt = G.n[m.rank][0] / 16;
        if (L.idx_q.O == IDXQ) bind::narrow(L.idx_q, t0, nt, tpc);
        else if (L.idx_q.O == nt * 16) bind::narrow_sharded(L.idx_q, IDXQ, t0, nt, tpc);
        else die("GR8_IDXQ_SPLIT: layer " + std::to_string(y.l) + " idx.wq_b output width " + std::to_string(L.idx_q.O) +
                 " is neither [4096] nor rank slice [" + std::to_string(nt * 16) + "]");
    }
    else if (L.idx_q.on && L.idx_q.O != IDXQ)
        die("layer " + std::to_string(y.l) + " idx.wq_b.mx.gv is pre-sharded (" + std::to_string(L.idx_q.O) + " rows) but GR8_IDXQ_SPLIT=0");
    if (!m.qs.mode)
    {
        if (L.q_a.O != QA)
            die("layer " + std::to_string(y.l) + " q_a.mx.gv is pre-sharded (" + std::to_string(L.q_a.O) + " rows) but GR8_QA_SPLIT=0");
        return;
    }
    const QsGeo& G = m.qs.geo[m.qs.cqa[i]];
    const int qa_t0 = G.c0[m.rank][0] / 16, qa_nt = G.n[m.rank][0] / 16;
    if ((L.q_a.O != QA && L.q_a.O != qa_nt * 16) || L.kv_a.O != KVA || (y.indexer && (!L.idx_k.on || L.idx_k.O != IDXK || !L.idx_w.on || L.idx_w.O != IDXW)))
        die("GR8_QA_SPLIT: layer " + std::to_string(y.l) + " input GEMVs are not q_a [2048 or rank slice] / kv_a [576] / idx.wk [128] / idx.weights_proj [32]");
    const bool multi = L.x_in.n > 0;          // today's choice (M <= 8, GR8_GV_MULTI): keep it
    bind::Gv* part[QS_MAXP] = {&L.q_a, &L.kv_a, &L.idx_k, &L.idx_w};
    for (int p = 0; p < G.np; ++p)
    {
        if (p == 0 && L.q_a.O == qa_nt * 16) bind::narrow_sharded(L.q_a, QA, qa_t0, qa_nt, tpc);
        else bind::narrow(*part[p], G.c0[m.rank][p] / 16, G.n[m.rank][p] / 16, tpc);
    }
    L.x_in = GvMulti();
    L.x_rest = GvMulti();
    if (!multi) return;
    if (m.qs.mode == 2)
    {
        bind::make_gv_multi({&L.q_a}, L.M, L.x_in);
        bind::make_gv_multi({&L.kv_a, &L.idx_k, &L.idx_w}, L.M, L.x_rest);
    }
    else bind::make_gv_multi({&L.q_a, &L.kv_a, &L.idx_k, &L.idx_w}, L.M, L.x_in);
}

// Shared-scope steering of layer i's MoE decode finalize (tr3.cuh tr3_fin_body): the profile's direction and alpha, the
// step's per-row scales (k_step_in) and the dot scratch. Every decode binding of the layer takes these same fields: today's
// layer (layer_base) and the S2 batched layers (s2_layer), so a row is steered by the same arithmetic whichever path runs
// it. A dense layer, full scope (the MLP consume steers instead) or a model without directions (no profile, the draft
// model) keeps make_k1's zero fields: the stock finalize, unchanged arguments.
inline void k1_steer(const Model& m, int i, bind::K1& k)
{
    if (!m.layers[i].moe || m.steering_scope != steering::Scope::Shared || i >= (int)m.steering_dir.size()) return;
    k.a.steer_dir = m.steering_dir[i]; k.a.steer_scale = m.steering_scale;
    k.a.steer_alpha = m.steering_alpha[i]; k.a.steer_part = m.steering_part; k.a.steer_count = m.steering_count;
    if (!m.steering_slot_alpha.empty()) { k.a.steer_slot = m.steering_slot; k.a.steer_slot_alpha = m.steering_slot_alpha[i]; }
}

// Layer i's writer steering for decode rows: each row's scale, and with several profiles its slot into the layer's
// direction and alpha tables.
inline glue::SteerArgs decode_steer(const Model& m, int i)
{
    glue::SteerArgs a{m.steering_dir[i], m.steering_scale, 0.f, m.steering_alpha[i]};
    if (!m.steering_slot_alpha.empty()) { a.row_slot = m.steering_slot; a.slot_alpha = m.steering_slot_alpha[i]; }
    return a;
}

// One request's direction of layer i (nullptr: no profile steers the layer) and alpha (0: its profile leaves it out).
inline const float* steer_dir_of(const Model& m, int i, int slot)
{
    return m.steering_dir[i] ? m.steering_dir[i] + (size_t)slot * HID : nullptr;
}
inline float steer_alpha_of(const Model& m, int i, int slot)
{
    return m.steering_alphas[(size_t)i * m.steering_profiles + slot];
}

// today's layer i after make_layer: K1 steering, the head-count check, GR8_QA_SPLIT narrowing, DEC_SLOT slots
// (layer_base; s2_bind is the S2 layers' counterpart; s2_steer_test drives both)
inline void base_bind(Model& m, int i, bind::Layer& L)
{
    const Layer& y = m.layers[i];
    k1_steer(m, i, L.k1);
    if (L.heads != y.ab.args.heads) die("kernel binder and attention binder disagree on the head count");
    qs_narrow(m, i, L);
#ifdef DEC_SLOT
    // DEC_SLOT: o_proj and the K1 finalize / dense fc2 write the partial into the send slot (decslot.cuh)
    auto slot = [&](int c) {
        dslot::Slot q;
        q.send = m.f.send; q.bell = m.f.doorbell; q.stepp = m.stepp; q.half = g6::fab_slot_base(m.f, m.f.ncoll); q.off = g6::fab_slot_base(m.f, c);
        q.ncoll = m.f.ncoll; q.c = c; q.ticket = m.tickets + c; q.xt = m.f.xt;
        return q;
    };
    bind::set_slots(L, slot(2 * i), slot(2 * i + 1));
#endif
}

#ifdef DEC_S2
inline const bind::Layer& s2_layer(Model& m, int i, int M);
inline const bind::Layer& layer_base(Model& m, int i, int M);
inline bool s2_cp_step(const Model& m);
inline G6AttnReplay* s2_cp_replay(Model& m, int i, int M);
inline const G6AttnReplay* s2_replay(Model& m, int i, int M);
inline const bind::Layer& layer_for(Model& m, int i, int M) { return m.s2on ? s2_layer(m, i, M) : layer_base(m, i, M); }
#define G6RT_LAYER_BASE layer_base
#else
#define G6RT_LAYER_BASE layer_for
#endif
inline const bind::Layer& G6RT_LAYER_BASE(Model& m, int i, int M)
{
    Layer& y = m.layers[i];
    if (!y.built[M])
    {
        bind::Io io;
        io.x = m.x; io.q_a = m.q_a; io.q_a_n = m.q_a_n; io.kv_a = m.kv_a; io.q_b = m.q_b;
        io.idx_q = m.idx_q; io.idx_k = m.idx_k; io.idx_w = m.idx_w;
        io.attn = (const __half*)y.ab.args.output;
        io.attn_part = m.sc.part[0];
        io.x2 = m.x2; io.logits = m.logits; io.plan = bind::plan_ptrs(m.plan);
        io.mlp_part = m.sc.part[1];
        // GR8_FUSE=1 (default): fused K1 launch (bytes equal); 0: separate launches; 2: fused + KS1=2 WG=2 split at M=2,3 (different rounding, not bit-equal)
        static const int fuse = (int)knob::fuse();
        if (const char* e = bind::make_layer(y.T, M, m.sc, io, y.L[M], fuse))
            die("rank " + std::to_string(m.rank) + " layer " + std::to_string(y.l) + ": " + e);
        base_bind(m, i, y.L[M]);
        y.built[M] = true;
    }
    return y.L[M];
}

inline void launch_embed(Model& m, int M, cudaStream_t st)
{
#if G6_MODEL_FLASH
    if(m.resid4) { launch_embed_flash(m,M,st); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { ds41_unit(m,ds41::U_EMBED,0,M,st); return; }
#endif
    glue::EmbedArgs a{m.tok, m.emb, m.layers[0].attn_norm, m.resid, m.x, glue::RMS_EPS, m.emb_i8, m.emb_scale};
#ifdef DEC_SLOT
    const bind::Layer& b0 = layer_for(m, 0, M);
    if (b0.xf_x.on)
    {
        a.M = M;
        a.out = nullptr;   // L0 x_in reads xf_x directly; m.x is never read before L77 final_norm
        a.xf16 = b0.xf_x.f16;
        a.xbf16 = (m.qs.mode == 2 && dec_dense_opt::xin_eligible(m.ddo, 0, b0, m.layers[0].indexer))
                  ? nullptr : b0.xf_x.bf16;
    }
#endif
    if (M == 8 || M >= 14)
        glue::k_embed_norm_1cta<<<M, glue::RN_CL * glue::RN_T, 0, st>>>(a);
    else
        glue::k_embed_norm<<<dim3(glue::RN_CL, M), glue::RN_T, 0, st>>>(a);
}

#ifdef DEC_SLOT
// DEC_SLOT < 2: the producer already wrote the send slot; one CTA rings the doorbell. DEC_SLOT >= 2: nothing.
inline void slot_publish(Model& m, int c, cudaStream_t st)
{
#if DEC_SLOT < 2
    k_put_publish<<<1, 128, 0, st>>>(nullptr, m.f, m.stepp, c, 0, m.tickets + c);
#endif
}
#endif
inline void put_publish(Model& m, const uint16_t* staging, int c, int M, cudaStream_t st)
{
    k_put_publish<<<M <= 8 ? 1 : 16, 128, 0, st>>>(reinterpret_cast<const uint4*>(staging), m.f, m.stepp, c, M * (HID * 2 / 16), m.tickets + c);
}

#ifdef DEC_S2
inline void s2_attention(Model& m, int i, int M, cudaStream_t st);
inline void s2_launch_cells(Model& m, cudaStream_t st);
inline StepEnd s2_step_end(Model& m, StepEnd e);
#endif
inline G6AttnStep attn_step(Model& m, int i, int M, int context)
{
    Layer& y = m.layers[i];
    G6AttnStep s{};
    s.rows = M; s.context = context;
    s.q_b = m.q_b; s.kv_a = m.kv_a; s.positions = m.pos;
    if (y.indexer) { s.index_q = m.idx_q; s.index_k = m.idx_k; s.index_weight = m.idx_w; }
    else { s.reuse_indices = m.layers[y.index_src].ab.args.indices; s.reuse_rows = M; }
    return s;
}

// GR8_QA_SPLIT gather, collective c of the gather fabric g. Payload of rank s: part after part, [M][n[s][p]] fp16 rows of
// its columns, packed; the wire size is M x wmax x 2 for every sender (the tail sits there).
// grid G, block 256: this rank's columns of the step's rows -> its send slot, then the doorbell (last CTA, ticket)
__global__ void __launch_bounds__(256) k_qs_put(QsGeo a, g6::FabricDev g, const u64* stepp, int c, int M, unsigned* ticket)
{
    const u64 step = *stepp;
    uint4* dst = reinterpret_cast<uint4*>(glue::send_slot(g, step, c));
    const int me = g.rank;
    int base = 0;
    for (int p = 0; p < a.np; ++p)
    {
        const int w8 = a.n[me][p] / 8, nu = M * w8;
        for (int u = blockIdx.x * 256 + threadIdx.x; u < nu; u += gridDim.x * 256)
        {
            const int r = u / w8, k = u - r * w8;
            dst[base + u] = *reinterpret_cast<const uint4*>(a.dst[p] + (size_t)r * a.ld[p] + a.c0[me][p] + 8 * k);
        }
        base += nu;
    }
    glue::publish(g, c, g6::coll_seq(step, c, g.ncoll), ticket);
}
// grid G, block 256: wait for every peer's slot of collective c (each CTA, as k_vwaitget), then its columns -> the rows.
// Ordering as wait_peers' other readers: acquire (sys) by the spinning threads, __syncthreads, then __ldcv reads.
__global__ void __launch_bounds__(256) k_qs_get(QsGeo a, g6::FabricDev g, const u64* stepp, int c, int M, size_t wire)
{
    const u64 step = *stepp;
    glue::wait_peers(g, step, c, g6::coll_seq(step, c, g.ncoll), wire, ERR_QS);
    for (int s = 0; s < g.nr; ++s)
    {
        if (s == g.rank) continue;
        const uint4* src = reinterpret_cast<const uint4*>(glue::peer_slot(g, step, c, s));
        int base = 0;
        for (int p = 0; p < a.np; ++p)
        {
            const int w8 = a.n[s][p] / 8, nu = M * w8;
            for (int u = blockIdx.x * 256 + threadIdx.x; u < nu; u += gridDim.x * 256)
            {
                const int r = u / w8, k = u - r * w8;
                *reinterpret_cast<uint4*>(a.dst[p] + (size_t)r * a.ld[p] + a.c0[s][p] + 8 * k) = __ldcv(src + base + u);
            }
            base += nu;
        }
    }
}
// payload bytes of the gather collectives of a step with M rows (Fabric::enqueue_step on the gather fabric)
// solo_cache: solo GR8_MTP_LASTROW first-form draft runs eh_proj over all M rows and layer 78's q_a / idx_q over 1 row
inline std::vector<uint32_t> qs_sizes(const Model& m, int M, bool solo_cache = false)
{
    std::vector<uint32_t> s(m.qs.ncoll());
    for (int c = 0; c < m.qs.ncoll(); ++c)
    {
        const int rows = (solo_cache && c != m.qs.ceh) ? 1 : M;
        s[c] = (uint32_t)(rows * m.qs.geo[c].wmax * 2);
    }
    return s;
}
// gather collective c: this rank's columns out (the tiles' GEMVs ran before it on the stream)
inline void qs_put(Model& m, int c, int M, cudaStream_t st)
{
    k_qs_put<<<M <= 8 ? 1 : 4, 256, 0, st>>>(m.qs.geo[c], m.qs.g, m.stepp, c, M, m.qs.tickets + c);
}
// gather collective c: wait for the peers, their columns in
inline void qs_get(Model& m, int c, int M, cudaStream_t st)
{
    k_qs_get<<<M <= 8 ? 1 : 4, 256, 0, st>>>(m.qs.geo[c], m.qs.g, m.stepp, c, M, (size_t)M * m.qs.geo[c].wmax * 2);
}
inline const bind::Head& head_for(Model& m, int M);
// the MTP draft model (layer 78 as a one-layer Model with eh_proj): GR8_MTP_L2PF's windows (kernels/l2pf.cuh)
inline bool l2pf_is_draft(const Model& m) { return m.eh_out != nullptr; }
// chained-window state ids (l2pf::State tag = step << 8 | id + 1): the main model's layers 0..nl-1, the draft's layer at
// L2PF_DRAFT_ID, the head-merge tails at L2PF_TAIL_ID (+ 1 in a draft step), so no window resumes another queue's position
constexpr int L2PF_DRAFT_ID = 200, L2PF_TAIL_ID = 250;
// T_HEAD: the head records a step of M rows reads first. GR8_DRAFT_HEAD2: the screen's codes and scales, which k_screen
// sweeps from row 0 up together (an eighth of the rows of each first, then the rest); else the head GEMV's records.
inline void l2pf_add_head(Model& m, int M, l2pf::Plan& P)
{
    if (m.dh2_mode && M <= head2::MXM)
    {
        const size_t r1 = (size_t)m.vn / 8, cb = (size_t)head2::NCH * 16, sb = (size_t)head2::NG * 2;
        const uint8_t* codes = reinterpret_cast<const uint8_t*>(m.dh2.codes);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(m.dh2.scales);
        P.add(l2pf::T_HEAD, codes, r1 * cb);
        P.add(l2pf::T_HEAD, scales, r1 * sb);
        P.add(l2pf::T_HEAD, codes + r1 * cb, head2::code_bytes(m.vn) - r1 * cb);
        P.add(l2pf::T_HEAD, scales + r1 * sb, head2::scale_bytes(m.vn) - r1 * sb);
        return;
    }
    const bind::Head& H = head_for(m, M);
    if (H.lm_head.on) P.add(l2pf::T_HEAD, H.lm_head.w, bind::gv_bytes(H.lm_head));
}
// layer i's queue: its weights in read order (l2pf::plan_layer); the MTP draft's also its eh_proj records first (this rank's
// tiles under GR8_MTP_SPLIT) and its head's last; the main model's last layer its head's under GR8_L2PF bit 16 (W_H)
inline l2pf::Plan l2pf_plan(Model& m, int i, int M)
{
    const Layer& y = m.layers[i];
    l2pf::Plan P = l2pf::plan_layer(layer_for(m, i, M), y.ab.args.uk, y.ab.args.uv, y.ab.args.uks, y.ab.args.uvs);
    if (l2pf_is_draft(m))
    {
        const bind::Head& H = head_for(m, M);
        if (H.eh.on) P.add(l2pf::T_EH, H.eh.w, bind::gv_bytes(H.eh));
        l2pf_add_head(m, M, P);
    }
    else if (i + 1 == m.nl && (l2pf::cfg().win >> l2pf::W_H & 1)) l2pf_add_head(m, M, P);
    return P;
}
// GR8_L2PF (kernels/l2pf.cuh): window w of layer i's prefetch queue, from target `from`, ending when collective c of f has
// arrived (f = nullptr: the attention window, its budget only). Only between l2pf::arm and l2pf::join (launch_step; the
// MTP draft step with GR8_MTP_L2PF, whose layer windows need its bit 1).
inline void l2pf_window(Model& m, int w, int from, int i, int M, const g6::FabricDev* f, int c, size_t payload, cudaStream_t st)
{
    const l2pf::Cfg& g = l2pf::cfg();
    if (!g.armed || !(g.win >> w & 1)) return;
    const bool draft = l2pf_is_draft(m);
    if (draft && !(g.mtp & 1)) return;
    l2pf::Stop s;
    if (f) { s.f = *f; s.c = c; s.payload = payload; }
    s.stepp = m.stepp;
    l2pf::window(w, from, (draft ? L2PF_DRAFT_ID : 0) + i, l2pf_plan(m, i, M), s, st);
}
// GR8_MTP_L2PF bit 2: in the head merge's wait (main step and draft step), the next draft step's front (l2pf::Cfg::front:
// this rank's eh_proj records, then its x_in), budget GR8_MTP_L2PF_US, ended by the head all-gather's arrival
inline void l2pf_tail(Model& m, int M, cudaStream_t st)
{
    const l2pf::Cfg& g = l2pf::cfg();
    const bool draft = l2pf_is_draft(m);
    const bool use_dsp = !draft && g.dsp_front_on;
    if (!g.armed || !(g.mtp & 2) || (!use_dsp && !g.front_on)) return;
    l2pf::Stop s;
    s.f = m.f; s.c = 2 * m.nl; s.stepp = m.stepp;
    s.hrows = m.srow; s.htk = m.tk; s.hm = M; s.hnc = m.nc;        // as head_args: the merge waits for head_wait_bytes
    l2pf::window_us(g.mtp_us, l2pf::T_EH, L2PF_TAIL_ID + (draft ? 1 : 0), use_dsp ? g.dsp_front : g.front, s, st);
}

// GR8_ATTN_POSIDX (attn.cu use_posidx, E1): layer i's attention call in this step takes the positional index (an indexer
// layer whose replay entry has a capacity <= 2048), so it does not read idx_q and the step skips idx_q's GEMV. Decided at
// launch / capture from the replay entry the call runs (g6_attn_posidx_takes on its fixed arguments), so the GEMV is only
// skipped where the call takes it; a plain call (no replay entry) keeps the GEMV (unread when the call takes it). The CP
// block never asks (launch_attn_cp: its indexer runs).
inline bool posidx_step(Model& m, int i, int M)
{
    if (!g6_attn_posidx() || !m.layers[i].indexer) return false;
#ifdef DEC_S2
    if (m.s2on)
    {
        const G6AttnReplay* r = s2_replay(m, i, M);
        return r && g6_attn_posidx_takes(&r->fixed);
    }
#endif
    const Layer& y = m.layers[i];
    return m.graph && y.rp_on[m.cur][M] && g6_attn_posidx_takes(&y.rp[m.cur][M].fixed);
}

// GR8_QA_SPLIT: this rank's tiles of the input GEMVs, publish, (mode 2: kv_a / idx in full,) gather, q_a norm
// P (QsPh): the phase the loopback driver wants; the get starts the next phase
// noiq (posidx_step): idx_q is skipped, so the q_a gather window prefetches from q_b
inline void launch_layer_in_qs(Model& m, int i, const Layer& y, const bind::Layer& b, int M, cudaStream_t st, QsPh& P, bool noiq = false,
                               bool* qa_rot_done = nullptr)
{
    const QSplit& Q = m.qs;
    const int c = Q.cqa[i];
    if (P.on())
    {
        if (Q.mode == 2 && dec_dense_opt::xin_eligible(m.ddo, i, b, y.indexer))
        {
            dec_dense_opt::launch_xin(m.ddo, i, b, y.indexer, M, Q.g, m.stepp, Q.tickets, c, st);
            dmark(DP_QA, st);
            dmark(DP_IDXKW, st);
        }
        else
        {
            if (b.x_in.n) bind::launch(b.x_in, st);
            else
            {
                bind::launch(b.q_a, st);
                if (Q.mode == 1) { bind::launch(b.kv_a, st); bind::launch(b.idx_k, st); bind::launch(b.idx_w, st); }
            }
            qs_put(m, c, M, st);
            dmark(DP_QA, st);
            if (Q.mode == 2)
            {
                if (b.x_rest.n) bind::launch(b.x_rest, st);
                else { bind::launch(b.kv_a, st); bind::launch(b.idx_k, st); bind::launch(b.idx_w, st); }
            }
            dmark(DP_IDXKW, st);
        }
        l2pf_window(m, l2pf::W_Q, noiq ? l2pf::T_QB : l2pf::T_IDXQ, i, M, &Q.g, c, (size_t)M * Q.geo[c].wmax * 2, st);
    }
    P.next();
    if (!P.on()) return;
    qs_get(m, c, M, st);
    if (m.ddo.on)
    {
        dec_dense_opt::launch_qa_norm_rot(m.q_a, y.q_a_norm, m.q_a_n, b, m.sc, y.T.mats.q_b, M, st);
        if (qa_rot_done) *qa_rot_done = true;
    }
    else glue::k_rmsnorm_rows<__half><<<M, 256, 0, st>>>(m.q_a, QA, QA, y.q_a_norm, glue::RMS_EPS, m.q_a_n, QA);
    dmark(DP_QAG, st);
}

// q_a_norm's fragment table, q_b (this rank's heads) and idx_q. GR8_IDXQ_SPLIT on an indexer layer: idx_q's tiles first,
// published, then q_b while the gather is on the wire, then the gather (the outputs are the same; only the order changes)
// noiq (posidx_step): no idx_q GEMV. Under GR8_IDXQ_SPLIT its gather still runs (put of the unread idx_q columns, get), so
// the gather fabric's collectives keep their order and sizes on every rank
inline void launch_qb_idxq(Model& m, int i, const bind::Layer& b, int M, cudaStream_t st, QsPh& P, bool noiq = false,
                           bool qa_rot_done = false)
{
    const int c = m.qs.iq ? m.qs.ciq[i] : -1;
    if (!P.on())                              // not this phase: only the gather's get may be (it starts the next one)
    {
        if (c < 0) return;
        P.next();
        if (P.on()) qs_get(m, c, M, st);
        return;
    }
    if (m.dteo.on || m.ddo.on)
    {
        if (c >= 0 && noiq) qs_put(m, c, M, st);
        bool did_put = false;
        bool handled = false;
        if (m.dteo.on)
            handled = dtr_exact_opt::launch_qb_idxq(m.dteo, b, m.sc, m.layers[i].T.mats.q_b, m.q_a_n, M, noiq, qa_rot_done,
                                                    c >= 0 ? &m.qs.g : nullptr, m.stepp, m.qs.tickets, c, did_put, st);
        if (!handled && m.ddo.on)
            handled = dec_dense_opt::launch_qb_idxq(m.ddo, b, m.sc, m.layers[i].T.mats.q_b, m.q_a_n, M, noiq, qa_rot_done,
                                                    c >= 0 ? &m.qs.g : nullptr, m.stepp, m.qs.tickets, c, did_put, st);
        if (handled)
        {
            if (c >= 0)
            {
                if (!noiq && !did_put) qs_put(m, c, M, st);
                l2pf_window(m, l2pf::W_Q, l2pf::T_UK, i, M, &m.qs.g, c, (size_t)M * m.qs.geo[c].wmax * 2, st);
                P.next();
                if (P.on()) qs_get(m, c, M, st);
            }
            return;
        }
        if (c >= 0 && noiq)
        {
            if (!qa_rot_done) bind::launch(b.xf_qa, st);
            bind::launch_q_b(b, st);
            l2pf_window(m, l2pf::W_Q, l2pf::T_UK, i, M, &m.qs.g, c, (size_t)M * m.qs.geo[c].wmax * 2, st);
            P.next();
            if (P.on()) qs_get(m, c, M, st);
            return;
        }
    }
    if (!qa_rot_done) bind::launch(b.xf_qa, st);
    if (c < 0)
    {
        bind::launch_q_b(b, st);
        if (!noiq) bind::launch(b.idx_q, st);
        return;
    }
    if (!noiq) bind::launch(b.idx_q, st);
    qs_put(m, c, M, st);
    bind::launch_q_b(b, st);
    l2pf_window(m, l2pf::W_Q, l2pf::T_UK, i, M, &m.qs.g, c, (size_t)M * m.qs.geo[c].wmax * 2, st);
    P.next();
    if (P.on()) qs_get(m, c, M, st);
}

// the GEMVs on the layer input (q_a + its norm, kv_a, the indexer's k and weights): one gv_multi launch when bound
inline void launch_layer_in(Model& m, int i, const Layer& y, const bind::Layer& b, int M, cudaStream_t st, QsPh& P, bool noiq = false,
                            bool* qa_rot_done = nullptr)
{
    if (m.qs.mode) { launch_layer_in_qs(m, i, y, b, M, st, P, noiq, qa_rot_done); return; }
    if (!P.on()) return;
    if (b.x_in.n)
    {
        bind::launch(b.x_in, st);
        glue::k_rmsnorm_rows<__half><<<M, 256, 0, st>>>(m.q_a, QA, QA, y.q_a_norm, glue::RMS_EPS, m.q_a_n, QA);
        dmark(DP_QA, st);
        dmark(DP_IDXKW, st);
        return;
    }
    bind::launch(b.q_a, st);
    glue::k_rmsnorm_rows<__half><<<M, 256, 0, st>>>(m.q_a, QA, QA, y.q_a_norm, glue::RMS_EPS, m.q_a_n, QA);
    bind::launch(b.kv_a, st);
    dmark(DP_QA, st);
    bind::launch(b.idx_k, st);
    bind::launch(b.idx_w, st);
    dmark(DP_IDXKW, st);
}

#if defined(G6_CP) && G6_CP
inline bool cp_dual_bucket(const Model& m, int bk)
{
    return m.cp.on && m.cp.R2 > 0 && m.bk[bk] > m.cp.R2 && m.bk[bk] <= m.cp.R;
}
inline bool cp_active(const Model& m, int context)
{
    return m.cp.on && !m.cp.force_nocp && (m.graph ? m.bk[m.cur] : context) > m.cp.step_R();
}
// the step takes the CP block. S2 below R: when its bucket is past R (a split run past R among its sessions,
// s2_cp_step), on the CP batch views; m.cur is not the S2 step's bucket (S2Model::bucket), so cp_active does not apply
inline bool cp_block(const Model& m, int context)
{
#ifdef DEC_S2
    if (m.s2on) return s2_cp_step(m);
#endif
    return cp_active(m, context);
}
// The CP attention block, in three phases so the loopback driver can deliver between them (phase -1 = all,
// in order, as the real fabric runs it):
//   0: projections, cp_front (append, absorb) -> q(i) put; cp_index -> cand(i) put (full layers); S3 + shared layer: my
//      own head group now (its q is local, the q all-gather is on the wire)
//   1: full layers: wait cand(i), merge; own group (if not done); wait q(i); remote groups d = (rank + k) % nr, k = 1..:
//      S3 publishes each partial as soon as it is computed, S1 computes all three, then publishes them
//   2: wait the nr-1 partials of my heads, LSE merge in shard order, value_project, then o_proj and publish(2i) as today
// S3 and S1 run the same kernels on the same inputs (only the order differs), so they are byte-identical (gate A).
// qph (phase 0 only, QsPh): the GR8_QA_SPLIT / GR8_IDXQ_SPLIT gather phase of phase 0 the loopback driver wants (-1 = all)
inline void launch_attn_cp(Model& m, int i, int M, int context, int phase, cudaStream_t st, int qph = -1)
{
    Layer& y = m.layers[i];
    CpState& C = m.cp;
    const bind::Layer& b = layer_for(m, i, M);
    const int r = m.rank, nr = g6nr::NR, H = y.ab.args.heads, G = 16;
    if (H != cp_heads(r, y.l)) die("GR8_CP: layer " + std::to_string(y.l) + " binding heads disagree with the group rule");
    // S2 (a step past R with several sessions' rows): the layer's CP batch view, rows' tables and bounds per row in its
    // cell, with or without graphs (s2_cp_step)
    G6AttnReplay* srp = nullptr;
#ifdef DEC_S2
    if (m.s2on) srp = s2_cp_replay(m, i, M);
#endif
    G6Attn* a = srp ? &srp->fixed : m.graph ? &y.rp[m.cur][M].fixed : &y.ab.args;
    const G6AttnStepCell* cell = srp ? srp->cell : m.graph ? y.rp[m.cur][M].cell : nullptr;
    void* scr = srp ? srp->scratch : y.ab.scratch;
    const size_t sb = srp ? srp->scratch_bytes : y.ab.scratch_bytes;
    const int cq = C.colls.q[i], cc = C.colls.cand[i];
    // NR=6: q payloads and partials are sized by the group they belong to (10 or 11 heads); the wire size (tail offset) of
    // every collective is M x its row bytes (CpColls, sized for the widest group)
    const size_t qn = (size_t)M * H * 512 * 4, rn = (size_t)M * H * 64 * 4, cb = (size_t)M * C.colls.cand_row;
    const size_t qw = (size_t)M * C.colls.q_row, pw = (size_t)M * C.colls.part_row;
    const size_t blk = cp_blk(M, H), tblk = cp_blk(M, g6nr::HMAX);
    auto part_of = [&](int s) { return C.part_all + s * blk; };
    auto cpart = [&](int k) { return C.colls.part[(size_t)i * (nr - 1) + k - 1]; };
    const float *q = nullptr, *rope = nullptr;
    if (phase < 0 && qph >= 0) die("launch_attn_cp: a gather phase needs CP phase 0");
    QsPh P{qph};
    if (phase <= 0)
    {
        if (!srp && m.graph && !y.rp_on[m.cur][M]) die("prepare(m, M) was not called before a graph step");
        if (P.on())
        {
            dmark(DP_OTHER, st);
#ifdef DEC_SLOT
            if (i == 0 && l2pf_is_draft(m))
            {
                bind::Xfrag xf = b.xf_x;
                if (m.qs.mode == 2 && dec_dense_opt::xin_eligible(m.ddo, i, b, y.indexer)) xf.bf16 = nullptr;
                bind::launch(xf, st);
            }
#else
            bind::launch(b.xf_x, st);
#endif
        }
        bool qa_rot_done = false;
        launch_layer_in(m, i, y, b, M, st, P, false, &qa_rot_done);
        launch_qb_idxq(m, i, b, M, st, P, false, qa_rot_done);
        if (!P.on()) return;                  // an earlier gather phase of phase 0
        dmark(DP_QB, st);
        for (int k = DP_A_APPEND; k <= DP_A_VPROJ; ++k) dmark(k, st);   // the replicated path's attention marks (CP: all in DP_ATTN)
        if (!srp && !m.graph)
        {
            const G6AttnStep s = attn_step(m, i, M, context);
            G6RT_CK(g6_attn_bind_prepare(&y.ab, &s, st));
        }
        G6RT_CK(g6_attn_cp_front(a, cell, scr, sb, st));
        G6RT_CK(g6_attn_cp_qabs(a, scr, &q, &rope));
        cpglue::k_vput<<<G, 256, 0, st>>>(q, qn, rope, rn, C.vs[cq], m.stepp, C.tickets + cq);
        G6RT_CK(g6_attn_cp_index(a, cell, scr, sb, C.cand, st));
        if (cc >= 0) cpglue::k_vput<<<G, 256, 0, st>>>(C.cand + (size_t)r * M * 2048, cb, nullptr, 0, C.vs[cc], m.stepp, C.tickets + cc);
        if (C.s3 && cc < 0) G6RT_CK(g6_attn_cp_group(a, cell, scr, sb, q, rope, part_of(r), st));
    }
    if (phase == 0) return;
    if (phase <= 1)
    {
        if (!q) G6RT_CK(g6_attn_cp_qabs(a, scr, &q, &rope));
        if (cc >= 0)
        {
            const g6::VSlotDev& v = C.vs[cc];
            cpglue::k_vwait<<<1, 32, 0, st>>>(v, m.stepp, cb, -1, cpglue::ERR_CP);
            for (int j = 0; j < v.nsrc; ++j)
                cpglue::k_vget<<<G, 256, 0, st>>>(v, j, m.stepp, C.cand + (size_t)v.src[j] * M * 2048, cb);
            G6RT_CK(g6_attn_cp_merge_index(a, cell, C.cand, st));
        }
        // At TP=2 on full-index layers (cc >= 0), peer q was already in flight during cp_index + cand exchange;
        // compute and publish peer's partial first so local cp_group overlaps the partial's RDMA transfer.
        const bool defer_local = nr == 2 && C.s3 && cc >= 0;
        if ((!C.s3 || cc >= 0) && !defer_local) G6RT_CK(g6_attn_cp_group(a, cell, scr, sb, q, rope, part_of(r), st));
        const g6::VSlotDev& vq = C.vs[cq];
        cpglue::k_vwait<<<1, 32, 0, st>>>(vq, m.stepp, qw, -1, cpglue::ERR_CP);
        if (C.one)
        {
            // GR8_CP_ONECHAIN: remote group k (rank (r + k) % nr) = heads (k - 1) H .. kH - 1 of one call; its partial goes
            // to part_tmp block k - 1 (the S1 layout) and is published below, in the S1 order
            if (M > C.one_rows) die("GR8_CP_ONECHAIN: " + std::to_string(M) + " rows, sized for " + std::to_string(C.one_rows));
            cpglue::VHeads src{};
            for (int k = 1; k < nr; ++k)
            {
                src.j[k - 1] = cpglue::vsrc_index(vq, (r + k) % nr);
                if (src.j[k - 1] < 0 || cp_heads((r + k) % nr, y.l) != H) die("GR8_CP_ONECHAIN: q all-gather slot or head group");
            }
            const int ha = (nr - 1) * H;
            float* rall = C.qall + (size_t)M * ha * 512;
            cpglue::k_vget_heads<<<dim3(G, nr - 1), 256, 0, st>>>(vq, src, m.stepp, C.qall, rall, M, H);
            G6Attn ad = *a;   // the remote groups' heads of absorbed q over MY keys
            ad.heads = ha;
            G6RT_CK(g6_attn_cp_groups(&ad, cell, C.one_buf, C.one_bytes, C.qall, rall, C.part_tmp, H, (int64_t)tblk, st));
        }
        else
        for (int k = 1; k < nr; ++k)
        {
            const int d = (r + k) % nr, j = cpglue::vsrc_index(vq, d), hd = cp_heads(d, y.l);
            if (j < 0) die("GR8_CP: q all-gather has no slot for rank " + std::to_string(d));
            const size_t qd = (size_t)M * hd * 512 * 4, rd = (size_t)M * hd * 64 * 4;
            G6Attn ad = *a;   // d's head group: hd heads of absorbed q over MY keys (no per-head weights in cp_group)
            ad.heads = hd;
            float* out = C.s3 ? C.part_tmp : C.part_tmp + (size_t)(k - 1) * tblk;
            cpglue::k_vget<<<G, 256, 0, st>>>(vq, j, m.stepp, C.qbuf, qd + rd);
            G6RT_CK(g6_attn_cp_group(&ad, cell, scr, sb, C.qbuf, C.qbuf + qd / 4, out, st));
            if (C.s3) cpglue::k_vput<<<G, 256, 0, st>>>(out, (size_t)M * hd * 514 * 4, nullptr, 0, C.vs[cpart(k)], m.stepp, C.tickets + cpart(k));
        }
        if (!C.s3 || C.one)
            for (int k = 1; k < nr; ++k)
                cpglue::k_vput<<<G, 256, 0, st>>>(C.part_tmp + (size_t)(k - 1) * tblk, (size_t)M * cp_heads((r + k) % nr, y.l) * 514 * 4,
                                                   nullptr, 0, C.vs[cpart(k)], m.stepp, C.tickets + cpart(k));
        if (defer_local) G6RT_CK(g6_attn_cp_group(a, cell, scr, sb, q, rope, part_of(r), st));
    }
    if (phase == 1) return;
#ifdef CP_F1A
    {
        static_assert(g6nr::NR - 1 <= 7, "VParts holds 7 partials");
        cpglue::VParts p{};   // F1a: the nr-1 waits + gets below in one launch (same slots, same bytes, same destinations)
        for (int k = 1; k < nr; ++k)
        {
            p.v[k - 1] = C.vs[cpart(k)];
            if (p.v[k - 1].nsrc != 1) die("GR8_CP F1a: partial collective with " + std::to_string(p.v[k - 1].nsrc) + " sources");
            p.dst[k - 1] = part_of(p.v[k - 1].src[0]);
        }
        cpglue::k_vwaitget<<<dim3(G, nr - 1), 256, 0, st>>>(p, m.stepp, pw, (size_t)M * H * 514 * 4, cpglue::ERR_CP);
    }
#else
    for (int k = 1; k < nr; ++k)
    {
        const g6::VSlotDev& v = C.vs[cpart(k)];
        cpglue::k_vwait<<<1, 32, 0, st>>>(v, m.stepp, pw, -1, cpglue::ERR_CP);
        cpglue::k_vget<<<G, 256, 0, st>>>(v, 0, m.stepp, part_of(v.src[0]), (size_t)M * H * 514 * 4);   // partials of MY heads
    }
#endif
    G6RT_CK(g6_attn_cp_finish(a, cell, scr, sb, C.part_all, st));
    dmark(DP_ATTN, st);
    bind::launch(b.xf_attn, st);
    if (!dtr_exact_opt::launch_o_proj(m.dteo, b, m.sc, M, st) &&
        !dec_dense_opt::launch_o_proj(m.ddo, b, m.sc, M, st))
        bind::launch_o_proj(b, st);
#ifdef DEC_SLOT
    slot_publish(m, 2 * i, st);
#else
    put_publish(m, m.sc.part[0], 2 * i, M, st);
#endif
    dmark(DP_OPROJ, st);
}
#else
inline bool cp_dual_bucket(const Model&, int) { return false; }
#endif

// rows at positions m.pos[0..M-1] (device), context = last position + 1 (plain form; the graph form reads the cell)
// qph (QsPh): the gather phase the loopback driver wants (-1 = the whole block, as the real fabric runs it)
inline void launch_attn_block(Model& m, int i, int M, int context, cudaStream_t st, int qph = -1)
{
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) { if(m.layers[i].kda) launch_kda_block(m,i,M,st); else launch_dsa_block(m,i,M,context,st); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { ds41_unit(m,ds41::U_ATTN,i,M,st); return; }
#endif
#if defined(G6_CP) && G6_CP
    if (cp_block(m, context))
    {
        if (qph >= 0) die("launch_attn_block: a gather phase of the CP block goes through launch_attn_cp phase 0");
        launch_attn_cp(m, i, M, context, -1, st);
        return;
    }
#endif
    Layer& y = m.layers[i];
    const bind::Layer& b = layer_for(m, i, M);
    const bool noiq = posidx_step(m, i, M);   // GR8_ATTN_POSIDX
    QsPh P{qph};
    if (P.on())
    {
        dmark(DP_OTHER, st);
#ifdef DEC_SLOT
        if (i == 0 && l2pf_is_draft(m))
        {
            bind::Xfrag xf = b.xf_x;
            if (m.qs.mode == 2 && dec_dense_opt::xin_eligible(m.ddo, i, b, y.indexer)) xf.bf16 = nullptr;
            bind::launch(xf, st);      // main L0: fused into launch_embed; later layers: launch_consume(2i-1)
        }
#else
        bind::launch(b.xf_x, st);
#endif
    }
    bool qa_rot_done = false;
    launch_layer_in(m, i, y, b, M, st, P, noiq, &qa_rot_done);
    launch_qb_idxq(m, i, b, M, st, P, noiq, qa_rot_done);
    if (!P.on()) return;                      // an earlier gather phase
    dmark(DP_QB, st);
    l2pf_window(m, l2pf::W_T, l2pf::T_UK, i, M, nullptr, 0, 0, st);
#ifdef DEC_S2
    if (m.s2on) s2_attention(m, i, M, st);
    else
#endif
    if (m.graph)
    {
        if (!y.rp_on[m.cur][M]) die("prepare(m, M) was not called before a graph step");
        G6RT_CK(g6_attn_replay_run(&y.rp[m.cur][M], st));
    }
    else
    {
        const G6AttnStep s = attn_step(m, i, M, context);
        G6RT_CK(g6_attn_bind_run(&y.ab, &s, st));
    }
    dmark(DP_ATTN, st);
    bind::launch(b.xf_attn, st);
    if (!dtr_exact_opt::launch_o_proj(m.dteo, b, m.sc, M, st) &&
        !dec_dense_opt::launch_o_proj(m.ddo, b, m.sc, M, st))
        bind::launch_o_proj(b, st);
#ifdef DEC_SLOT
    slot_publish(m, 2 * i, st);
#else
    put_publish(m, m.sc.part[0], 2 * i, M, st);
#endif
    dmark(DP_OPROJ, st);
}

inline void launch_consume(Model& m, int c, int M, const __nv_bfloat16* w, __half* out, cudaStream_t st)
{
#if G6_MODEL_FLASH
    if(m.flash_draft) { launch_consume_flash_draft(m,c,M,st); return; }
    if(m.resid4) { launch_consume_mhc(m,c,M,st); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { ds41_unit(m,c%2==0?ds41::U_CONS_A:ds41::U_CONS_F,c/2,M,st); return; }   // w / out unused: the mHC kernels write hc_y
#endif
    glue::ArNormArgs a{m.f, m.stepp, c, M, m.resid, w, out, glue::RMS_EPS};
    const int i = c / 2;
    if (i < (int)m.steering_dir.size() &&
        (c % 2 == 0 || m.steering_scope == steering::Scope::Full || !m.layers[i].moe))
        a.steer = decode_steer(m, i);
#ifdef DEC_SLOT
    // fold: write ONLY the fragment tables actually read by the next block (0-ULP, eliminates ~91 MB/step dead writes at M=48):
    //   c%2==0: dense trellis MLP (xf_x2.on==0) reads io.x2 directly; Trellis MoE (k1.sh) reads io.x2 + router reads xb_x2 only.
    //   c%2==1: dec_dense_opt::launch_xin (qs.mode==2) converts xf_x->bf16 in registers and never reads xb_x.
    if (c % 2 == 0)
    {
        const bind::Layer& lb = layer_for(m, i, M);
        if (lb.xf_x2.on)
        {
            a.xf16 = (lb.k1.on && lb.k1.sh) ? nullptr : lb.xf_x2.f16;
            a.xbf16 = lb.xf_x2.bf16;
        }
    }
    else if (i + 1 < m.nl)
    {
        const bind::Layer& lb = layer_for(m, i + 1, M);
        if (lb.xf_x.on)
        {
            a.out = nullptr;   // L1..L76 x_in reads xf_x directly; m.x is never read before L77 final_norm
            a.xf16 = lb.xf_x.f16;
            a.xbf16 = (m.qs.mode == 2 && dec_dense_opt::xin_eligible(m.ddo, i + 1, lb, m.layers[i + 1].indexer))
                      ? nullptr : lb.xf_x.bf16;
        }
    }
    else if (i + 1 == m.nl)
    {
        const bind::Head& H = head_for(m, M);
        if (H.xf_h.on && !(m.dh2_mode == 1 && M <= head2::MXM))
        {
            a.xf16 = H.xf_h.f16;
            a.xbf16 = H.xf_h.bf16;
        }
    }
#endif
    dmark(DP_OTHER, st);
    // GR8_WARM=1|2 (read at launch / graph capture): L2 warm-up of the next weights while the wait runs (bind.cuh warm_*,
    // loads only, no output change). 2i: this layer's router + shared fc1; 2i+1: the next layer's q_a (2: + kv_a, q_b)
    static const int warm = (int)knob::warm();
    if (warm && c < 2 * m.nl)
    {
        if (c % 2 == 0) bind::warm_mlp(layer_for(m, c / 2, M), st);
        else if (c / 2 + 1 < m.nl) bind::warm_proj(layer_for(m, c / 2 + 1, M), st, warm >= 2);
    }
    // GR8_L2PF: this layer's router and shared expert (2i), the next layer's front (2i+1) while this rank waits
    if (c % 2 == 0) l2pf_window(m, l2pf::W_A, l2pf::T_ROUTER, c / 2, M, &m.f, c, (size_t)M * HID * 2, st);
    else if (c / 2 + 1 < m.nl) l2pf_window(m, l2pf::W_M, l2pf::T_XIN, c / 2 + 1, M, &m.f, c, (size_t)M * HID * 2, st);
    // the last layer's MLP wait: the head's records (the MTP draft: its W_M under GR8_MTP_L2PF 1; the main model: W_H)
    else if (c / 2 + 1 == m.nl)
        l2pf_window(m, l2pf_is_draft(m) ? l2pf::W_M : l2pf::W_H, l2pf::T_HEAD, c / 2, M, &m.f, c, (size_t)M * HID * 2, st);
    const bool split_wait = ev_prof().rec || dec_prof().on || (l2pf::cfg().armed && M >= 6);
    if (split_wait)
    {
        glue::k_wait_peers<<<1, 32, 0, st>>>(m.f, m.stepp, c, (size_t)M * HID * 2, glue::ERR_AR);
        dmark(c % 2 == 0 ? DP_WAIT_A : DP_WAIT_M, st);
    }
    else
    {
        a.wait_code = glue::ERR_AR;
    }
    if ((M == 8 || M >= 14) && !a.steer.dir)
        glue::k_ar_add_norm_1cta<<<M, glue::RN_CL * glue::RN_T, 0, st>>>(a);
    else
        glue::k_ar_add_norm<<<dim3(glue::RN_CL, M), glue::RN_T, 0, st>>>(a);
    dmark(c % 2 == 0 ? DP_NORM_A : DP_NORM_M, st);
}

// GR8_ROUTE_OVL=1|2 (read once; unset / 0 = off): bind::K1Ovl, the trellis shared expert on a forked stream while the
// router GEMV and the plan kernel run (1: its fc1 + fc2, 2: its fc1 only; same bytes out). prepare / s2_prepare make the
// side stream and its events, outside any capture; layers it does not apply to (bind::k1_ovl_on) run as before.
inline void route_ovl_init(Model& m)
{
    static const int mode = (int)knob::route_ovl();
    if (!mode || m.ovl.side) return;
    G6RT_CK(cudaStreamCreateWithFlags(&m.ovl.side, cudaStreamNonBlocking));
    G6RT_CK(cudaEventCreateWithFlags(&m.ovl.fork, cudaEventDisableTiming));
    G6RT_CK(cudaEventCreateWithFlags(&m.ovl.join, cudaEventDisableTiming));
    m.ovl.mode = mode;
}

constexpr int RLOG = 4 + SMAX;           // RoutePlan head: n_slots (slots, an expert can take several), pad_[3], slot_expert[SMAX]
#ifdef DEC_S2
inline const unsigned long long* s2_last_rows(Model& m, cudaStream_t st);
inline bool s2_dh2_prepare_compact(Model& m, int M, const __half** x_out, const int** map_out, int* rows_out, cudaStream_t st);
inline const int* s2_ns_dev(const Model& m);
#endif
// GR8_MTP_LASTROW=1 (default 0; needs --mtp; every rank, read at boot before any capture): the MTP draft step routes only
// the last row of each session (the step's last row on today's path; on the S2 path each session's last row, from S2In,
// so a chain step routes all of its rows). Every reader of a draft step takes only those rows: d[1] and its log-probability
// (s2_batch.h, mtp_sequence) and the kept hidden row (launch_draft_keep). The other rows of a first form are there to
// write layer 78's caches, and those are written in the attention block from the layer input, before the experts. So
// their experts are skipped (k_router_plan keep: no slot, the shared expert only; a row's K1 bytes do not depend on the
// other rows' routes, as S2 sessions in one step rely on), and the caches, the last row's hidden, its token and its
// log-probability are the bytes of the full step. The other rows' outputs (unread) change. A first form of a+1 rows reads
// the routed experts of one row instead of a+1. In the S2 runtime signature.
inline bool mtp_lastrow_env() { return knob::mtp_lastrow(); }
inline void launch_mlp_block(Model& m, int i, int M, cudaStream_t st)
{
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) { if(m.layers[i].moe) launch_moe_block(m,i,M,st); else launch_dense_block(m,i,M,st); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { ds41_unit(m,ds41::U_MLP,i,M,st); return; }
#endif
    Layer& y = m.layers[i];
    const bind::Layer& b = layer_for(m, i, M);
#ifndef DEC_SLOT
    bind::launch(b.xf_x2, st);                 // DEC_SLOT: launch_consume(2i) wrote the fragment tables
#endif
    const bool ovl = y.moe && bind::k1_ovl_on(b.k1, m.ovl);
    if (ovl) bind::k1_ovl_fork(b.k1, m.ovl, st);      // GR8_ROUTE_OVL: the shared expert reads only x2, not the plan
    if (y.moe)
    {
        unsigned long long keep = 0ull;        // GR8_MTP_LASTROW: the rows that take routed experts (0 = all)
        const unsigned long long* keep_dev = nullptr;
        if (m.route_last)
        {
#ifdef DEC_S2
            if (m.s2on) keep_dev = s2_last_rows(m, st);
            else
#endif
            keep = 1ull << (M - 1);
        }
        const int* s2_ns = nullptr;
#ifdef DEC_S2
        if (m.s2on && m.dspine_uncap) s2_ns = s2_ns_dev(m);
#endif
        if (!moe_rtr_fin_opt::launch_router_plan(m.mrfo, b.router, y.router_bias, M, m.logits, m.plan, keep, keep_dev, st, -1, -1, s2_ns) &&
            !moe_union_cap::launch_router_plan(b.router, y.router_bias, M, m.logits, m.plan, keep, keep_dev, st, s2_ns))
        {
            bind::launch(b.router, st);
            glue::k_router_plan<<<1, glue::NEXP, 0, st>>>(m.logits, y.router_bias, M, m.plan, keep, keep_dev);
        }
        if (m.rlog) G6RT_CK(cudaMemcpyAsync(m.rlog + (size_t)i * RLOG, m.plan, RLOG * sizeof(int), cudaMemcpyDeviceToHost, st));
    }
    dmark(DP_ROUTER, st);
    if (!moe_rtr_fin_opt::launch_mlp(m.mrfo, b, ovl ? &m.ovl : nullptr, st))
        bind::launch_mlp(b, st, ovl ? &m.ovl : nullptr);
    dmark(DP_EXPERTS, st);
#ifdef DEC_SLOT
    slot_publish(m, 2 * i + 1, st);
#else
    put_publish(m, m.sc.part[1], 2 * i + 1, M, st);
#endif
    dmark(DP_PUT_M, st);
}

// GR8_ROUTE_LOG=<file> (measurement only; set before prepare/capture so the graphs carry the copies): one JSON line per
// MTP main step, {"q","s","M","pos0","n","L":{"<layer>":[distinct routed expert ids ascending]}} over the MoE layers
inline void route_log_alloc(Model& m)
{
    if (!m.rlog) G6RT_CK(cudaHostAlloc((void**)&m.rlog, (size_t)m.nl * RLOG * sizeof(int), cudaHostAllocDefault));
}
inline FILE* route_log_open(Model& m)
{
    const auto& e = knob::route_log();
    if (!e) return nullptr;
    FILE* f = fopen(e->c_str(), "w");
    if (!f) die("GR8_ROUTE_LOG: cannot open " + *e);
    route_log_alloc(m);
    return f;
}
// n_slots counts slots, and an expert split over several slots repeats its id in consecutive slots: the distinct ids
// of one logged plan head r (RLOG ints) are the slot ids that differ from the one before
inline int route_distinct(const int* r)
{
    const int n = r[0] < SMAX ? r[0] : SMAX;
    int d = 0;
    for (int k = 0; k < n; ++k) d += k == 0 || r[4 + k] != r[4 + k - 1];
    return d;
}
// distinct routed experts per MoE layer (layer order) of the last step whose graph carries the rlog copies; host, after the step's fence
inline void route_counts(const Model& m, std::vector<int>& out)
{
    out.clear();
    for (int i = 0; i < m.nl; ++i)
        if (m.layers[i].moe) out.push_back(route_distinct(m.rlog + (size_t)i * RLOG));
}
inline void route_log_line(FILE* f, const Model& m, const std::vector<int>& ids, size_t q, int s, int M, int pos0, size_t n)
{
    fprintf(f, "{\"q\":%zu,\"s\":%d,\"M\":%d,\"pos0\":%d,\"n\":%zu,\"L\":{", q, s, M, pos0, n);
    bool first = true;
    for (int i = 0; i < m.nl; ++i)
    {
        if (!m.layers[i].moe) continue;
        const int* r = m.rlog + (size_t)i * RLOG;
        fprintf(f, "%s\"%d\":[", first ? "" : ",", ids[i]);
        int nd = 0;     // an expert with more than 8 tokens takes consecutive slots (same id): log it once
        for (int k = 0; k < r[0] && k < SMAX; ++k)
            if (k == 0 || r[4 + k] != r[3 + k]) fprintf(f, "%s%d", nd++ ? "," : "", r[4 + k]);
        fputc(']', f);
        first = false;
    }
    fputs("},\"S\":{", f);    // routed slots per layer (r[0]); slots - distinct ids = same-id splits
    first = true;
    for (int i = 0; i < m.nl; ++i)
        if (m.layers[i].moe) { fprintf(f, "%s\"%d\":%d", first ? "" : ",", ids[i], m.rlog[(size_t)i * RLOG]); first = false; }
    fputs("}}\n", f);
}

inline const __nv_bfloat16* norm_after(const Model& m, int i) { return i + 1 < m.nl ? m.layers[i + 1].attn_norm : m.final_norm; }

// GR8_DFL_BODY_I4: a bound MXFP8 GEMV rebound to INT4 g32 records of the same rows (k_mx_to_i4 over
// its O/16 tiles x K/32 groups, the GR8_DRAFT_HEAD_I4 arithmetic; DEC_I4PAIR builds repack them for its ks): same split,
// fragment table and output, only the weights' codec changes. One copy per (records, tiles, ks), so GEMVs that bind the
// same records share it (the drafter's kv record: its context and block GEMVs).
// Device memory for the life of the process; the MXFP8 records stay (they sit in the pack image). Returns the bytes made.
inline size_t gv_to_i4(bind::Gv& g, const char* who, cudaStream_t st)
{
    struct Made { const uint8_t* mx; int tiles, ks; const uint8_t* i4; };
    static std::vector<Made> made;
    if (!g.on) return 0;
    if (g.codec != bind::MXFP8) die(std::string(who) + ": a GEMV that is not on MXFP8 records");
    const int tiles = g.O / 16, ng = g.K / 32;
    for (const Made& x : made)
        if (x.mx == g.w && x.tiles == tiles && x.ks == g.ks) { g.codec = bind::INT4; g.w = x.i4; return 0; }
#if DEC_I4PAIR
    if ((size_t)ng / g.ks * head_i4::I4GR > 48 * 1024) die(std::string(who) + ": k part too long for k_i4pair's shared memory");
#endif
    uint8_t* rec = dmalloc<uint8_t>(head_i4::bytes(tiles, ng));
    head_i4::launch(g.w, rec, tiles, ng, st);
    G6RT_CK(cudaGetLastError());
#if DEC_I4PAIR
    launch_i4pair(rec, tiles, ng, g.ks, st);   // make_gv kept ng % ks == 0
    G6RT_CK(cudaGetLastError());
#endif
    G6RT_CK(cudaStreamSynchronize(st));
    made.push_back(Made{g.w, tiles, g.ks, rec});
    g.codec = bind::INT4; g.w = rec;
    return head_i4::bytes(tiles, ng);
}

inline glue::HeadArgs head_args(Model& m, int M)
{
    return glue::HeadArgs{m.f, m.stepp, 2 * m.nl, M, m.hlog, m.vn, m.vlo, m.vn, m.srow, m.tickets + 2 * m.nl, m.tok_out, m.lp,
                          m.tgt, m.lpt, m.nc, m.topp_miss, m.tk};
}
inline const bind::Head& head_for(Model& m, int M)
{
    bind::Head& H = m.head[M];
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) {
        if(!H.M) {
            H.M=M; H.vlo=m.vlo; H.vn=m.vn;
            const int i8g = bind::int8_grp_of_bytes(m.head_t.lm_head.shape[2]);
            const int codec = m.head_t.lm_head_scale.p ? bind::FP8R : (i8g > 0 ? bind::int8_codec_of(i8g) : (m.head_t.lm_head.shape[2] == 528 ? bind::MXFP8 : bind::BF16W));
            const float* rscale = static_cast<const float*>(m.head_t.lm_head_scale.p);
            if(const char* e=bind::make_gv(m.head_t.lm_head,codec,1,32,M,m.sc.xf_head,m.hlog,gv::O_F32,H.lm_head,rscale)) die(e);
            if(!H.lm_head.on || H.lm_head.K!=HID || H.lm_head.O!=m.vn) die("Flash head: bad G.lm_head shape");
        }
        return H;
    }
#endif
#if G6_MODEL_DS41
    if(m.ds41) {   // the lm_head is BF16 (record shape[2] 512) in the checkpoint pack: the Flash branch's GEMV; ds_mhc::finish writes the fragments
        if(!H.M) {
            H.M=M; H.vlo=m.vlo; H.vn=m.vn;
            const int i8g = bind::int8_grp_of_bytes(m.head_t.lm_head.shape[2]);
            const int codec = m.head_t.lm_head_scale.p ? bind::FP8R : (i8g > 0 ? bind::int8_codec_of(i8g) : (m.head_t.lm_head.shape[2] == 528 ? bind::MXFP8 : bind::BF16W));
            const float* rscale = static_cast<const float*>(m.head_t.lm_head_scale.p);
            const bool wide = codec == bind::BF16W && M > 8;     // measured: (2,16) is 1.35 ms vs 1.52 ms at M=32
            if(const char* e=bind::make_gv(m.head_t.lm_head,codec,wide?2:1,wide?16:32,M,m.sc.xf_head,m.hlog,gv::O_F32,H.lm_head,rscale)) die(e);
            if(!H.lm_head.on || H.lm_head.K!=HID || H.lm_head.O!=m.vn) die("DS41 head: bad G.lm_head shape");
        }
        return H;
    }
#endif
    if (!H.M)
    {
        bind::HeadIo io;
        io.h = m.x; io.logits = m.hlog;
        io.eh_in = m.eh_in; io.eh = m.eh_out;
        if (const char* e = bind::make_head(m.head_t, m.rank, M, m.sc, io, H)) die("rank " + std::to_string(m.rank) + " head: " + e);
        if (m.qs.eh)                  // GR8_MTP_SPLIT: this rank's tiles of eh_proj (same bits per tile, bind::narrow)
        {
            const QsGeo& G = m.qs.geo[m.qs.ceh];
            const int t0 = G.c0[m.rank][0] / 16, nt = G.n[m.rank][0] / 16;
            static const int tpc = (int)knob::qa_split_tpc();
            if (!H.eh.on) die("GR8_MTP_SPLIT: no eh_proj");
            if (H.eh.O == HID) bind::narrow(H.eh, t0, nt, tpc);
            else if (H.eh.O == nt * 16) bind::narrow_sharded(H.eh, HID, t0, nt, tpc);
            else die("GR8_MTP_SPLIT: eh_proj output width " + std::to_string(H.eh.O) + " is neither [6144] nor rank slice [" + std::to_string(nt * 16) + "]");
        }
        else if (m.eh_out && H.eh.on && H.eh.O != HID)
            die("L078.eh.mx.gv is pre-sharded (" + std::to_string(H.eh.O) + " rows) but GR8_MTP_SPLIT=0");
        if (m.dh_i4)                  // GR8_DRAFT_HEAD_I4: the same slice's INT4 records, same fragment table and logits
        {
            bind::Tensor t;
            t.p = m.dh_i4; t.nd = 3;
            t.shape[0] = m.vn / 16; t.shape[1] = HID / 32; t.shape[2] = head_i4::I4GR;
            if (const char* e = bind::make_gv(t, bind::INT4, m.dh_tpc, m.dh_ks, M, m.sc.xf_head, m.hlog, gv::O_F32, H.lm_head))
                die("rank " + std::to_string(m.rank) + " INT4 draft head: " + e);
            if (H.lm_head.O != H.vn || H.lm_head.K != HID) die("INT4 draft head is not this rank's vocab slice");
        }
        if (m.dh2_mode == 2 && M <= head2::MXM)   // GR8_DRAFT_HEAD2=2: the MXFP8 GEMV of the slice, as the target's head binds it
            if (const char* e = bind::make_gv(m.head_t.lm_head, bind::MXFP8, 1, 32, M, m.sc.xf_head, m.dh2_ref, gv::O_F32, m.dh2_gv[M]))
                die("rank " + std::to_string(m.rank) + " GR8_DRAFT_HEAD2 check GEMV: " + e);
    }
    return H;
}
// once per row count, outside any capture: kernel arguments and (graph form) the attention replay entries
inline void prepare(Model& m, int M, cudaStream_t st)
{
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) { prepare_flash(m,M,st); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { prepare_ds41(m,M,st); return; }
#endif
    route_ovl_init(m);
    head_for(m, M);
    if (m.route_last && M > 1 && !m.s2on && m.nl == 1)
    {
        layer_for(m, 0, M - 1);
        prepare(m, 1, st);
    }
    for (int i = 0; i < m.nl; ++i)
    {
        Layer& y = m.layers[i];
        layer_for(m, i, M);
        if (!m.graph) continue;
        for (int k = 0; k < m.nbk; ++k)
        {
            if (y.rp_on[k][M]) continue;
            const G6AttnStep s = attn_step(m, i, M, M);
            G6RT_CK(g6_attn_bind_replay_init(&y.ab, &s, m.cells + i, m.bk[k], &y.rp[k][M], st));
            y.rp_on[k][M] = true;
        }
    }
}
// graph form: the bucket whose graph runs a step of this context (smallest captured capacity >= context)
inline int bucket_of(const Model& m, int context)
{
    for (int k = 0; k < m.nbk; ++k) if (m.bk[k] >= context) return k;
    return m.nbk - 1;
}
// after the stream is synchronized: the first layer's nonzero attention error word (0 = clean), by host copies; *layer =
// its index in m.layers (-1 when clean)
inline unsigned attn_errors_at(Model& m, int* layer)
{
    for (size_t i = 0; i < m.layers.size(); ++i)
    {
        unsigned e = 0;
        G6RT_CK(cudaMemcpy(&e, m.layers[i].ab.args.error, 4, cudaMemcpyDeviceToHost));
        if (e) { if (layer) *layer = (int)i; return e; }
    }
    if (layer) *layer = -1;
    return 0;
}
inline unsigned attn_errors(Model& m) { return attn_errors_at(m, nullptr); }
#if G6_MODEL_DS41
inline int ds41_attn_clear(void* model, void* stream, int slot = -1);   // attn/ds41_attn_ops.cuh (included by ds41_step.cuh, after reset())
inline int ds41_idx_clear(void* model, void* stream, int slot = -1);    // attn/ds41_idx_ops.cuh. slot: SESS > 1, one S2 slot (-1 = all)
inline int ds41_idx_clear_shared(void* model, void* stream);             // attn/ds41_idx_ops.cuh: what a slot clear clears outside the slot's slabs
#endif
// new sequence: clear every layer's attention caches (load time / between requests, not inside a capture)
inline void reset(Model& m, cudaStream_t st)
{
    // DS41 has no G6AttnBinding (ops_ds41.cu: bind_reset is nullptr, so the call below aborts in g6_attn_missing); its caches are
    // the attention and index ops' own dmalloc'd (zeroed) buffers, so the first call needs no clear. Every later call (a new sequence,
    // not a prefix reuse) zeroes them with ds41_attn_clear (ring, compressor state, compressed rows) and ds41_idx_clear (index caches,
    // layer-20 shadow, scratch, top-k list): cudaMemsetAsync only, so no step may be in flight and no graph capture may be open.
#if G6_MODEL_DS41
    if (m.ds41)
    {
        if (m.ds41_reset_seen)
        {
            if (int e = ds41_attn_clear(&m, st)) die("DS41 reset: ds41_attn_clear code " + std::to_string(e));
            if (int e = ds41_idx_clear(&m, st)) die("DS41 reset: ds41_idx_clear code " + std::to_string(e));
        }
        m.ds41_reset_seen = true;
        return;
    }
#endif
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) {
        if(m.kda_st.S) kda::reset(m.kda_st,0,st);
        for(Layer& y:m.layers) if(!y.kda) G6RT_CK(g6_attn_bind_reset(&y.ab,st));
        return;
    }
#endif
    for (Layer& y : m.layers) G6RT_CK(g6_attn_bind_reset(&y.ab, st));   // DS41: the same (a layer with no bound cache has a zero binding)
}
#if G6_MODEL_FLASH
// Flash serve: reset() with the attention caches cleared on pages [0, pages) only. Every later page must already be
// zero (no step wrote it since a full reset); reset_dirty_layer checks that (GR8_GLM53F_RESET_CHECK)
inline void reset_pages(Model& m, int pages, cudaStream_t st)
{
    if (!(m.resid4 || m.flash_draft)) { reset(m, st); return; }
    if (m.kda_st.S) kda::reset(m.kda_st, 0, st);
    for (Layer& y : m.layers) if (!y.kda) G6RT_CK(g6_attn_bind_reset_pages(&y.ab, pages, st));
}
// -1 if every attention cache byte on pages [from, ...) is zero, else the first layer that has a nonzero byte (synchronizes)
inline int reset_dirty_layer(Model& m, int from, unsigned* flag, cudaStream_t st)
{
    for (size_t i = 0; i < m.layers.size(); ++i)
    {
        if (m.layers[i].kda) continue;
        unsigned h = 0;
        G6RT_CK(cudaMemsetAsync(flag, 0, 4, st));
        G6RT_CK(g6_attn_bind_check_clear(&m.layers[i].ab, from, flag, st));
        G6RT_CK(cudaMemcpyAsync(&h, flag, 4, cudaMemcpyDeviceToHost, st));
        G6RT_CK(cudaStreamSynchronize(st));
        if (h) return (int)i;
    }
    return -1;
}
#endif
inline void launch_step_in(Model& m, cudaStream_t st)
{
#if G6_MODEL_FLASH
    k_step_in<<<1, 128, 0, st>>>(StepCtl{reinterpret_cast<const uint32_t*>(m.in), m.stepp, m.tok, m.pos, m.tgt,
                                         m.steering_scale, m.steering_slot, m.srow, m.cells, m.shared, m.nl, m.row_slot, m.kda_src,
                                         m.rsess});
#elif G6_MODEL_DS41
    k_step_in<<<1, 128, 0, st>>>(StepCtl{reinterpret_cast<const uint32_t*>(m.in), m.stepp, m.tok, m.pos, m.tgt,
                                         m.steering_scale, m.steering_slot, m.srow, m.cells, m.shared, m.nl, m.ds_slots > 1 ? m.sess : nullptr});
#else
    k_step_in<<<1, 128, 0, st>>>(StepCtl{reinterpret_cast<const uint32_t*>(m.in), m.stepp, m.tok, m.pos, m.tgt,
                                         m.steering_scale, m.steering_slot, m.srow, m.cells, m.shared, m.nl});
#endif
#ifdef DEC_S2
    if (m.s2on) s2_launch_cells(m, st);
#endif
}
inline void launch_step_out(Model& m, int M, cudaStream_t st)
{
#ifdef DEC_S2
    if (m.s2on) { k_step_out<<<1, 128, 0, st>>>(s2_step_end(m, StepEnd{m.tok_out, m.lp, m.lpt, m.errs, m.nl, M, m.out})); return; }
#endif
    k_step_out<<<1, 128, 0, st>>>(StepEnd{m.tok_out, m.lp, m.lpt, m.errs, m.nl, M, m.out});
}

// grid M, block 256: row m's logits of the ids its grammar refuses become -inf, so every sampling path (greedy, top_p,
// the rejection sampling of drafts) and every logprob sees the grammar's distribution
__global__ void __launch_bounds__(256) k_grammar_mask(float* logits, int ldl, int vlo, int vn, const int* on, const uint32_t* bits,
                                                      int words)
{
    const int m = blockIdx.x;
    if (!on[m]) return;
    const uint32_t* b = bits + (size_t)m * words;
    float* row = logits + (size_t)m * ldl;
    for (int i = threadIdx.x; i < vn; i += 256)
    {
        const int v = vlo + i;
        if (!((b[v >> 5] >> (v & 31)) & 1u)) row[i] = -INFINITY;
    }
}

// grid M, block 256: the penalties and the think-end boost of row m (penalty.h). From the session's sampling row on,
// every generated id loses presence + frequency * count from its logit, the thinking coefficients added while the row
// is inside the think block (no draft before it in this step is the close). The count adds the slot's device counts,
// the tokens committed since their last update (PenSess::news) and the drafts the rows before m in this step carry
// (tok). Pass 2 writes each pending id from its raw logit, so a penalized logit is one subtraction either way. Inside
// the block the close's logit then gains pen_boost at n = the thinking tokens committed plus the drafts before the
// row, and the sequence penalty's tokens (found on the host, PenRow::seq_tok) lose theirs. A row with none of these
// returns at once.
__global__ void __launch_bounds__(256) k_penalty(float* logits, int ldl, int vlo, int vn, const int* tok, const PenRow* rows,
                                                 const PenSess* sess, const int* counts)
{
    const int m = blockIdx.x;
    const PenRow pr = rows[m];
    if (pr.slot < 0 || m < pr.first) return;
    __shared__ int s_tok[PEN_NEW_MAX + MX];
    __shared__ float s_raw[PEN_NEW_MAX + MX];
    const PenSess& ps = sess[pr.slot];
    const int nnew = ps.nnew, n = nnew + (m - pr.first);
    const int* cnt = ps.reset ? nullptr : counts + (size_t)pr.slot * vn;
    float* row = logits + (size_t)m * ldl;
    for (int t = threadIdx.x; t < n; t += 256) s_tok[t] = t < nnew ? ps.news[t] : tok[pr.first + 1 + t - nnew];
    __syncthreads();
    const bool think = pen_in_think(pr.think_end, s_tok + nnew, n - nnew);
    const float presence = think ? pr.presence + pr.tpresence : pr.presence;
    const float frequency = think ? pr.frequency + pr.tfrequency : pr.frequency;
    const float boost = think ? pen_boost(pr.think_n + (m - pr.first), pr.boost_start, pr.boost_per1k, pr.boost_max) : 0.f;
    if (presence == 0.f && frequency == 0.f && boost == 0.f && pr.seq_tok[0] < 0 && pr.seq_tok[1] < 0 && pr.seq_tok[2] < 0) return;
    if (presence != 0.f || frequency != 0.f)
    {
        pen_pass0(row, vlo, vn, s_tok, n, s_raw, threadIdx.x, 256);
        __syncthreads();
        pen_pass1(row, vn, cnt, presence, frequency, threadIdx.x, 256);
        __syncthreads();
        pen_pass2(row, vlo, vn, cnt, s_tok, n, s_raw, presence, frequency, threadIdx.x, 256);
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    if (boost != 0.f && pr.think_end >= vlo && pr.think_end < vlo + vn) row[pr.think_end - vlo] += boost;
    for (int e = 0; e < PEN_SEQ; ++e)
        if (pr.seq_tok[e] >= vlo && pr.seq_tok[e] < vlo + vn) row[pr.seq_tok[e] - vlo] -= pr.seq_pen[e];
}
// grid M, block 256, after k_penalty read the counts: on the one row of each session that carries commit, the slot's
// counts take the tokens committed since the last update, from zero for a new request on the slot
__global__ void __launch_bounds__(256) k_penalty_commit(int vlo, int vn, const PenRow* rows, const PenSess* sess, int* counts)
{
    const PenRow pr = rows[blockIdx.x];
    if (pr.slot < 0 || !pr.commit) return;
    const PenSess& ps = sess[pr.slot];
    int* cnt = counts + (size_t)pr.slot * vn;
    if (ps.reset)
        for (int i = threadIdx.x; i < vn; i += 256) cnt[i] = 0;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int t = 0; t < ps.nnew; ++t)
        {
            const int v = ps.news[t];
            if (v >= vlo && v < vlo + vn) ++cnt[v - vlo];
        }
}

// m.x holds the final-norm output of the last layer's second consume
inline void launch_head_local(Model& m, int M, cudaStream_t st)
{
    const bind::Head& H = head_for(m, M);
    if (m.dh2_mode && M <= head2::MXM)        // GR8_DRAFT_HEAD2: screen, its best SL rescored, the record over them
    {
        if (m.dh2_mode == 2)
        {
#ifndef DEC_SLOT
            bind::launch(H.xf_h, st);
#endif
            bind::launch(m.dh2_gv[M], st);
        }
        head2::launch_front(m.dh2, m.x, HID, m.hlog, m.vn, m.vn, M, st);
        if (m.dh2_mode == 2) head2::k_check<<<M, 256, 0, st>>>(m.dh2_ref, m.vn, m.vn, m.dh2.cand, m.dh2_cnt, m.rank);
        head2::k_head_local_sl<<<M, 1024, 0, st>>>(head_args(m, M), m.dh2.cand, m.dh2.cl);
        dmark(DP_HEAD_L, st);
        return;
    }
#ifdef DEC_S2
    if (m.dh2_mode == 1 && m.s2on && m.route_last && M > head2::MXM)
    {
        const __half* cx = nullptr;
        const int* rmap = nullptr;
        int ns_cap = 0;
        if (s2_dh2_prepare_compact(m, M, &cx, &rmap, &ns_cap, st))
        {
            head2::launch_front(m.dh2, cx, HID, m.hlog, m.vn, m.vn, ns_cap, st);
            head2::k_head_local_sl_map<<<M, 1024, 0, st>>>(head_args(m, M), m.dh2.cand, m.dh2.cl, rmap);
            dmark(DP_HEAD_L, st);
            return;
        }
    }
#endif
#if G6_MODEL_FLASH
    if(m.resid4 || m.flash_draft) {
        if(m.flash_draft) {
            const bool f16_in = H.lm_head.codec == bind::MXFP8 || H.lm_head.codec == bind::FP8R || bind::is_int8_codec(H.lm_head.codec);
            flash_mhc::fragments(m.xn,M,HID,f16_in?m.sc.xf_head:nullptr,f16_in?nullptr:m.sc.xf_head,st);
        }
    } else
#endif
    {
#ifndef DEC_SLOT
#if G6_MODEL_DS41
        if(!m.ds41)    // ds_mhc::finish already wrote the head's fragment table
#endif
        bind::launch(H.xf_h, st);
#endif
    }
    bind::launch(H.lm_head, st);
    if (m.pen_rows)
    {
        k_penalty<<<M, 256, 0, st>>>(m.hlog, m.vn, m.vlo, m.vn, m.tok, m.pen_rows, m.pen_sess, m.pen_counts);
        k_penalty_commit<<<M, 256, 0, st>>>(m.vlo, m.vn, m.pen_rows, m.pen_sess, m.pen_counts);
    }
    if (m.gm_on) k_grammar_mask<<<M, 256, 0, st>>>(m.hlog, m.vn, m.vlo, m.vn, m.gm_on, m.gm_bits, m.gm_words);
    if (m.rx.on) glue::k_head_local_rx<<<M, 1024, 0, st>>>(head_args(m, M), m.tok, m.rx);
    else if (m.rs) glue::k_head_local_rs<<<M, 1024, 0, st>>>(head_args(m, M), m.tok);
    else glue::k_head_local<<<M, 1024, 0, st>>>(head_args(m, M));
    dmark(DP_HEAD_L, st);
}
inline void launch_head_merge(Model& m, int M, cudaStream_t st)
{
    l2pf_tail(m, M, st);              // GR8_MTP_L2PF 2 (a no-op unless armed)
    if (m.rs && m.nc > 0) glue::k_head_merge_tp_rs<<<M, 1024, 0, st>>>(head_args(m, M), m.tok);
    else if (m.rs) glue::k_head_merge_rs<<<1, 32, 0, st>>>(head_args(m, M), m.tok);
    else if (m.nc > 0) glue::k_head_merge_tp<<<M, 1024, 0, st>>>(head_args(m, M));
    else glue::k_head_merge<<<1, 32, 0, st>>>(head_args(m, M));
    if (m.rx.on) glue::k_head_relax<<<M, 256, 0, st>>>(head_args(m, M), m.tok, m.rx);   // after the exact merge: may swap in drafts
    dmark(DP_HEAD_M, st);
}
// host: top_p misses so far (rows whose nucleus reached past the candidates)
inline unsigned topp_misses(const Model& m)
{
    unsigned x = 0;
    G6RT_CK(cudaMemcpy(&x, m.topp_miss, 4, cudaMemcpyDeviceToHost));
    return x;
}

// the whole step of one rank in stream order (real fabric: the peers' partials arrive while this rank works).
// DEC_GSPLIT (GR8_DEC_SPLIT=ls): part 0 = step_in, embed, layers [0, ls); part 1 = layers [ls, nl), head, step_out; the two
// parts are captured as two graphs and launched back to back on one stream (part -1 = the whole step, as before)
inline void launch_step(Model& m, int M, int context, cudaStream_t st, int part = -1, int ls = 0,
                        const std::function<void(int,int)>& residual_copy = {}, int ls2 = 0)
{
#if G6_MODEL_FLASH
    if(m.resid4) { launch_step_flash(m,M,context,st,part,ls,residual_copy); return; }
#endif
#if G6_MODEL_DS41
    if(m.ds41) { launch_step_ds41(m,M,context,st,part,ls,residual_copy); return; }
#endif
    EvProf& ep = ev_prof();
    if (part == -1 || part == 0) ep.n = 0;
    ep.rec = ep.every > 0;
    if (ep.rec || knob::dec_prof()) g6_attn_mark = attn_mark;
    l2pf::arm();                      // GR8_L2PF: the windows below may fork; joined at the end of this part
    if (part == -1 || part == 0)
    {
        dmark(DP_OTHER, st);
        launch_step_in(m, st);
        launch_embed(m, M, st);
        if (residual_copy) residual_copy(0, M);
        dmark(DP_STEP, st);
    }
    const int l0 = part == 2 ? ls2 : (part == 1 ? ls : 0);
    const int l1 = part == 0 ? ls : (part == 1 && ls2 > 0 ? ls2 : m.nl);
    for (int i = l0; i < l1; ++i)
    {
        launch_attn_block(m, i, M, context, st);
        launch_consume(m, 2 * i, M, m.layers[i].mlp_norm, m.x2, st);
        if (residual_copy) residual_copy(2 * i + 1, M);
        launch_mlp_block(m, i, M, st);
        launch_consume(m, 2 * i + 1, M, norm_after(m, i), m.x, st);
        if (residual_copy) residual_copy(2 * i + 2, M);
        if (m.dfl_tap) m.dfl_tap(m, i, M, st);
    }
    if (part == -1 || (part == 1 && ls2 == 0) || part == 2)
    {
        launch_head_local(m, M, st);
        launch_head_merge(m, M, st);
        launch_step_out(m, M, st);
        dmark(DP_STEP, st);
    }
    l2pf::join(st);
    ep.rec = false;
}

// ---------------------------------------------------------------- MTP draft pass (M6): layer 78 as a one-layer Model
// Draft row t (position t in layer 78's OWN caches) takes the token at t+1 and the target model's post-final-norm
// hidden of row t and predicts the token at t+2:
//   x = eh_proj([enorm(emb(tok[t+1])) (zeros at position 0) | hnorm(hidden[t])]);  h = layer 78(x);
//   logits = lm_head(shared_head_norm(h));  a further draft step takes shared_head_norm(h) as its hidden.
// Two forms of the step: "first" reads the hidden rows from the target model's x (rows 0..M-1 of the step the target
// just ran), "chain" (one row) reads the row the previous draft step kept. Layer 78 must see every row the target
// processed (prompt rows too), so its caches stay complete; rows written by chain steps are overwritten by the next
// first pass (attention appends overwrite). v1: every draft step computes its own index list (the old build reuses
// the first pass's list in chain steps).
// The draft Model has its own fabric region (3 collectives), its own step counter and its own StepIn / StepOut:
// StepIn::tok = the NEXT tokens (tok[t+1]), pos = t, srow.pos = t + 2 (the position the row predicts).
struct Draft
{
    Model d;                          // layers = {78}; final_norm = L078.shared_head_norm
    const __half* main_x = nullptr;   // the target model's x (final-norm output rows of its last step)
    const __nv_bfloat16 *enorm = nullptr, *hnorm = nullptr;
    #if G6_MODEL_FLASH
    const float* main_xn = nullptr;
    float* hprevn = nullptr;
    #endif
    __half* hprev = nullptr;          // [6144] shared_head_norm output of the last row of the previous draft step
};

struct MtpInArgs
{
    const int *tok, *pos;
    const __nv_bfloat16 *emb, *enorm, *hnorm;
    const __half* hid;                // [M][6144]
    float eps;
    __half* out;                      // [M][12288]
    const int8_t* emb_i8 = nullptr;
    const float* emb_scale = nullptr;
};
// grid (2, M), block 256: half 0 = enorm(emb[tok]) (zeros at position 0), half 1 = hnorm(hid). fp32 math, fixed order.
__global__ void __launch_bounds__(256) k_mtp_in(MtpInArgs a)
{
    __shared__ float wsum[8];
    const int m = blockIdx.y, half = blockIdx.x;
    const int tid = a.tok[m];
    const __nv_bfloat16* e = a.emb ? (a.emb + (size_t)tid * HID) : nullptr;
    const int8_t* ei8 = a.emb_i8 ? (a.emb_i8 + (size_t)tid * HID) : nullptr;
    const float esc = a.emb_i8 ? a.emb_scale[tid] : 0.f;
    const __half* h = a.hid + (size_t)m * HID;
    const __nv_bfloat16* w = half ? a.hnorm : a.enorm;
    __half* out = a.out + (size_t)m * 2 * HID + (size_t)half * HID;
    const bool zero = half == 0 && a.pos[m] == 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < HID; i += 256)
    {
        const float v = half ? __half2float(h[i]) : (ei8 ? static_cast<float>(ei8[i]) * esc : __bfloat162float(e[i]));
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += wsum[i];
    const float inv = rsqrtf(tot * (1.f / HID) + a.eps);
    for (int i = threadIdx.x; i < HID; i += 256)
    {
        const float v = half ? __half2float(h[i]) : (ei8 ? static_cast<float>(ei8[i]) * esc : __bfloat162float(e[i]));
        out[i] = zero ? __float2half_rn(0.f) : __float2half_rn(v * inv * __bfloat162float(w[i]));
    }
}
// eh_proj output rows (fp16) -> the residual (fp32) and layer 78's input norm. grid (RN_CL, M), block RN_T.
__global__ void __cluster_dims__(glue::RN_CL, 1, 1) __launch_bounds__(glue::RN_T) k_mtp_resid_norm(const __half* in, const __nv_bfloat16* w,
                                                                                                  float* resid, __half* out, float eps)
{
    const int m = blockIdx.y;
    const int col0 = blockIdx.x * glue::RN_COLS + threadIdx.x * 8;
    const __half* src = in + (size_t)m * HID + col0;
    float x[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = __half2float(src[k]);
    float4* r = reinterpret_cast<float4*>(resid + (size_t)m * HID + col0);
    r[0] = make_float4(x[0], x[1], x[2], x[3]);
    r[1] = make_float4(x[4], x[5], x[6], x[7]);
    glue::cluster_rms_store(x, w, eps, out + (size_t)m * HID, col0);
}
// grid 1, block 256
__global__ void __launch_bounds__(256) k_mtp_keep(const __half* src, __half* dst)
{
    for (int i = threadIdx.x; i < HID; i += 256) dst[i] = src[i];
}

// f: a fabric region with 3 collectives and decode-sized slots; stepp: the draft pass's own device step counter
// max_rows: MX for decode only, the prefill sub-batch size when prompts go through the prefill path
inline void build_draft(Draft& D, const Model& main, const Find& find, int capacity, const g6::FabricDev& f, u64* stepp,
                        cudaStream_t st, int max_rows = MX)
{
    #if !G6_MODEL_FLASH
    if (!find(G6_MTP_L ".eh.mx.gv").p) die("pack has no " G6_MTP_L ".eh.mx.gv (MTP)");
    #endif
    D.d.wide = main.wide;
    D.d.headroom = false;
    D.d.ppool = main.ppool;
    D.d.direct_ptab = main.direct_ptab;
    D.d.eh_in = dmalloc<__half>((size_t)MX * 2 * HID);
    D.d.eh_out = dmalloc<__half>((size_t)MX * HID);
    if (main.dscratch)   // GR8_DEC_SHARED_SCRATCH: the draft's calls run after the main step's on its stream (build)
    {
        D.d.dscratch = main.dscratch; D.d.dscratch_bytes = main.dscratch_bytes;
        D.d.dio_ids = main.dio_ids; D.d.dio_out = main.dio_out; D.d.dio_rows = main.dio_rows;
        D.d.dscratch_lent = true;
    }
    if (main.scratch && main.sc.rows >= D.d.scratch_rows)   // main and MTP draft steps never run concurrently on the GPU
    {
        D.d.scratch = main.scratch;
        D.d.sc = main.sc;
        D.d.scratch_lent = true;
    }
    build(D.d, main.rank, std::vector<int>{geom::MTP_LAYER}, find, capacity, f, stepp, st, max_rows);
    // The draft has no CP binding, but its graph indices must use the target context buckets.
    D.d.nbk = main.nbk;
    std::copy(main.bk, main.bk + main.nbk, D.d.bk);
    D.d.final_norm = (const __nv_bfloat16*)need(find, G6_MTP_L ".shared_head_norm");
    D.enorm = (const __nv_bfloat16*)need(find, G6_MTP_L ".enorm");
    D.hnorm = (const __nv_bfloat16*)need(find, G6_MTP_L ".hnorm");
    D.hprev = dmalloc<__half>(HID);
    D.main_x = main.x;
#if G6_MODEL_FLASH
    D.main_xn = main.xn;
    D.hprevn = dmalloc<float>(HID);
    D.d.mtp_cat = dmalloc<float>((size_t)MX*2*HID);
    const auto eh=find(G6_MTP_L ".eh"), ehmx=find(G6_MTP_L ".eh.mx.gv");
    if(eh.p && eh.bf16 && eh.nd==2 && eh.shape[0]==HID && eh.shape[1]==2*HID) D.d.mtp_eh=(const uint16_t*)eh.p;
    else if(ehmx.p) {
        D.d.mtp_cat_f=dmalloc<u32>((size_t)(MX+7)/8*2*HID*4);
        if(const char* e=bind::make_gv(as_bind(ehmx),bind::MXFP8,2,16,MX,D.d.mtp_cat_f,D.d.resid,gv::O_F32,D.d.mtp_eh_mx)) die(e);
        if(D.d.mtp_eh_mx.K!=2*HID || D.d.mtp_eh_mx.O!=HID) die("Flash MTP eh.mx.gv must be [HID/16][2*HID/32][528]");
    }
    else die("Flash MTP eh must be BF16 [HID,2*HID] or MXFP8 records (eh.mx.gv)");
#endif
}

// GR8_DRAFT_HEAD_I4=1 (default 0; needs --mtp): the MTP draft's head GEMV reads INT4 g32 records of this rank's vocab slice,
// made at boot from its MXFP8 records (kernels/head_i4.cuh), instead of the MXFP8 records the target's head reads: 134 MB
// instead of 246 MB per draft step at TP4. The target's head and every verify step are unchanged, so the committed tokens
// are the target's at any acceptance; the drafts and their log-probabilities (which spec_len reads) can differ from the
// MXFP8 head's. They stay the same on every rank: each rank converts its own slice by the same arithmetic, and the
// head merge runs in rank order. GR8_DRAFT_HEAD_KS (32) and GR8_DRAFT_HEAD_TPC (1): the GEMV's k parts per tile and tiles
// per CTA (make_gv), for an A/B of the split; ks sets the summation order, so every rank must run the same values (the S2
// runtime signature carries all three). DEC_I4PAIR builds repack the records once for that ks (densev.cuh k_i4pair), as
// the int4 q_a / o_proj records are.
struct DraftHeadI4
{
    int on = 0, tpc = 1, ks = 32;
};
inline DraftHeadI4 draft_head_i4_env()
{
    DraftHeadI4 c;
    c.on = knob::draft_head_i4();
    c.ks = (int)knob::draft_head_ks();     // >= 2: k_i4pair's shared memory holds one k part (192 / ks groups)
    c.tpc = (int)knob::draft_head_tpc();
    if (c.tpc * c.ks > 32) die("GR8_DRAFT_HEAD_TPC x GR8_DRAFT_HEAD_KS must be <= 32 (warps of one CTA)");
    return c;
}
// INT4 g32 head records [vn/16][192][288] of a rank's MXFP8 lm_head slice mx (G.lm_head.mx.gv), DEC_I4PAIR-repacked for
// k-part count ks; device memory owned by the caller for the life of the process. Shared by the MTP draft
// (GR8_DRAFT_HEAD_I4) and the DFlash2 drafter (GR8_DFL_HEAD_I4, dflash.cuh dfl_head_i4): same slice, same ks, one copy.
inline const uint8_t* head_i4_records(const bind::Tensor& mx, int vn, int ks, int rank, const char* who, cudaStream_t st)
{
    if (!mx.p || mx.nd != 3 || mx.shape[0] * 16 != vn || mx.shape[1] != HID / 32 || mx.shape[2] != head_i4::MXGR)
        die(std::string(who) + ": G.lm_head.mx.gv is not this rank's [vn/16][192][528] MXFP8 slice");
    const int tiles = vn / 16, ng = HID / 32;
    uint8_t* rec = dmalloc<uint8_t>(head_i4::bytes(tiles, ng));
    head_i4::launch(static_cast<const uint8_t*>(mx.p), rec, tiles, ng, st);
    G6RT_CK(cudaGetLastError());
#if DEC_I4PAIR
    launch_i4pair(rec, tiles, ng, ks, st);      // the pair records gv_gemv reads for k-part count ks (ng % ks == 0: make_gv keeps it)
    G6RT_CK(cudaGetLastError());
#endif
    G6RT_CK(cudaStreamSynchronize(st));
    fprintf(stderr, "# rank %d: %s: INT4 g32 head records, %.1f MB (MXFP8 %.1f MB), ks %d\n", rank, who,
            head_i4::bytes(tiles, ng) / 1e6, (double)tiles * ng * head_i4::MXGR / 1e6, ks);
    return rec;
}
// after build_draft, before prepare / any capture of a draft step (head_for binds the records on first use)
inline void build_draft_head_i4(Draft& D, const DraftHeadI4& c, cudaStream_t st)
{
    Model& d = D.d;
    if (!c.on) return;
    for (int M = 1; M <= MX; ++M)
        if (d.head[M].M) die("GR8_DRAFT_HEAD_I4: the draft head was bound before its INT4 records were made");
    d.dh_i4 = head_i4_records(d.head_t.lm_head, d.vn, c.ks, d.rank, "GR8_DRAFT_HEAD_I4", st);
    d.dh_tpc = c.tpc; d.dh_ks = c.ks;
}
// GR8_DRAFT_HEAD2=1|2 (default 0; needs --mtp; every rank, read at boot): the MTP draft's head in two stages (kernels/head2.cuh):
// a 2-bit g32 screen of the rank's vocab slice (74.5 MB at TP4, made at boot from the MXFP8 head records), the exact
// MXFP8 logits of the screen's best head2::SL rows (read out of the target's records), and the head record over those
// candidates (the log-sum-exp over the whole row, screen logits outside them). Drafts only: the target's head and the
// verify steps are unchanged. A draft is the MXFP8 head's argmax whenever that token is among its slice's SL screen best
// (an offline replay of 24k recorded draft-head inputs: no miss). Draft steps of more than
// head2::MXM rows keep the head GEMV (INT4 with GR8_DRAFT_HEAD_I4, else MXFP8). 2 = also the MXFP8 GEMV of the slice per
// draft step and a count of the rows whose MXFP8 argmax is not a candidate (a line every 4096 rows; measurement only).
// T > 0: a draft is sampled among the candidates (top_p and top-k lists over the whole row, as today). In the S2 runtime
// signature.
inline int draft_head2_env() { return (int)knob::draft_head2(); }
// after build_draft, before prepare / any capture of a draft step
inline void build_draft_head2(Draft& D, int mode, cudaStream_t st)
{
    Model& d = D.d;
    if (!mode) return;
    const bind::Tensor& mx = d.head_t.lm_head;
    if (!mx.p || mx.nd != 3 || mx.shape[0] * 16 != d.vn || mx.shape[1] != HID / 32 || mx.shape[2] != head_i4::MXGR)
        die("GR8_DRAFT_HEAD2: G.lm_head.mx.gv is not this rank's [vn/16][192][528] MXFP8 slice");
    if (const char* e = head2::init()) die(std::string("GR8_DRAFT_HEAD2: ") + e);
    uint4* codes = dmalloc<uint4>(head2::code_bytes(d.vn) / 16);
    __half2* scales = dmalloc<__half2>(head2::scale_bytes(d.vn) / 4);
    head2::convert(static_cast<const uint8_t*>(mx.p), codes, scales, d.vn, st);
    G6RT_CK(cudaGetLastError());
    d.dh2.codes = codes; d.dh2.scales = scales; d.dh2.mx = static_cast<const uint8_t*>(mx.p);
    d.dh2.cand = dmalloc<int>((size_t)head2::MXM * head2::SL);
    d.dh2.cl = dmalloc<float>((size_t)head2::MXM * head2::SL);
    if (mode == 2)
    {
        d.dh2_ref = dmalloc<float>((size_t)head2::MXM * d.vn);
        d.dh2_cnt = dmalloc<unsigned>(2);
        G6RT_CK(cudaMemsetAsync(d.dh2_cnt, 0, 8, st));
    }
    G6RT_CK(cudaStreamSynchronize(st));
    d.dh2_mode = mode;
    fprintf(stderr, "# rank %d: GR8_DRAFT_HEAD2=%d: 2-bit g32 screen records %.1f MB, %d candidates rescored on MXFP8, steps of <= %d rows\n",
            d.rank, mode, head2::bytes(d.vn) / 1e6, head2::SL, head2::MXM);
}
#ifdef DEC_S2
inline const __half* s2_draft_hid(Draft& D, bool chain, cudaStream_t st);
#if G6_MODEL_FLASH
inline const float* s2_draft_hidn(Draft& D, bool chain, cudaStream_t st);
#endif
inline void s2_draft_keep(Draft& D, cudaStream_t st);
inline int s2_sessions(const Model& m);
#endif
// the draft step's "embedding": StepIn cells -> eh input -> eh_proj -> residual + layer 78 input norm
// qph (QsPh, GR8_MTP_SPLIT): 0 = up to the eh_proj gather's put, 1 = its get and the rest (-1 = all; the loopback driver)
inline void launch_draft_embed(Draft& D, int M, bool chain, cudaStream_t st, int qph = -1)
{
    Model& d = D.d;
#if G6_MODEL_FLASH
    #ifdef DEC_S2
    const float* hid=d.s2on?s2_draft_hidn(D,chain,st):chain?D.hprevn:D.main_xn;
    #else
    const float* hid=chain?D.hprevn:D.main_xn;
    #endif
    flash_mtp::input(d.tok,d.pos,d.emb,D.enorm,D.hnorm,hid,d.mtp_cat,M,st);
    if(d.mtp_eh) flash_mlp::k_linear<<<dim3((HID+7)/8,M),256,0,st>>>(d.mtp_cat,d.mtp_eh,d.resid,2*HID,HID);
    else {
        flash_mhc::fragments(d.mtp_cat,M,2*HID,d.mtp_cat_f,nullptr,st);
        bind::Gv g=d.mtp_eh_mx; g.M=M;
        bind::launch(g,st);
    }
    flash_mtp::norm(d.resid,d.layers[0].attn_norm,d.xn,d.x,M,st);
    flash_mhc::fragments(d.xn,M,HID,d.sc.xf_x,d.sc.xb_x,st);
    return;
#endif
    const bind::Head& H = head_for(d, M);
    if (!H.eh.on) die("the head binder has no eh_proj");
    QsPh P{qph};
    if (P.on())
    {
#ifdef DEC_S2
        const __half* hid = d.s2on ? s2_draft_hid(D, chain, st) : chain ? D.hprev : D.main_x;
        k_mtp_in<<<dim3(2, M), 256, 0, st>>>(MtpInArgs{d.tok, d.pos, d.emb, D.enorm, D.hnorm, hid, glue::RMS_EPS, d.eh_in, d.emb_i8, d.emb_scale});
#else
        k_mtp_in<<<dim3(2, M), 256, 0, st>>>(MtpInArgs{d.tok, d.pos, d.emb, D.enorm, D.hnorm, chain ? D.hprev : D.main_x, glue::RMS_EPS, d.eh_in, d.emb_i8, d.emb_scale});
#endif
        bind::launch(H.xf_eh, st);
        bind::launch(H.eh, st);
        if (d.qs.eh)
        {
            qs_put(d, d.qs.ceh, M, st);   // GR8_MTP_SPLIT: every rank's eh_proj columns
            // GR8_MTP_L2PF 1: the gather's wait is layer 78's W_M (its queue from x_in)
            l2pf_window(d, l2pf::W_M, l2pf::T_XIN, 0, M, &d.qs.g, d.qs.ceh, (size_t)M * d.qs.geo[d.qs.ceh].wmax * 2, st);
        }
    }
    if (d.qs.eh) P.next();
    if (!P.on()) return;
    if (d.qs.eh) qs_get(d, d.qs.ceh, M, st);
    k_mtp_resid_norm<<<dim3(glue::RN_CL, M), glue::RN_T, 0, st>>>(d.eh_out, d.layers[0].attn_norm, d.resid, d.x, glue::RMS_EPS);
}
inline void launch_draft_keep(Draft& D, int M, cudaStream_t st)
{
#ifdef DEC_S2
    if (D.d.s2on) { s2_draft_keep(D, st); return; }
#endif
#if G6_MODEL_FLASH
    G6RT_CK(cudaMemcpyAsync(D.hprevn,D.d.xn+(size_t)(M-1)*HID,HID*sizeof(float),cudaMemcpyDeviceToDevice,st));
#endif
    k_mtp_keep<<<1, 256, 0, st>>>(D.d.x + (size_t)(M - 1) * HID, D.hprev);
}
// Solo GR8_MTP_LASTROW cache-only nonterminal rows: copy row M - 1 to row 0 before running the terminal M = 1 pass,
// then scatter row 0's sampled token and log-probabilities back to slot M - 1 for step_out.
__global__ void __launch_bounds__(256) k_mtp_pick_last_row(float* resid, __half* x, int* tok, int* pos, int* tgt, glue::SampleRow* srow, int M)
{
    const int t = threadIdx.x, last = M - 1;
    uint4* r0 = reinterpret_cast<uint4*>(resid);
    const uint4* rL = reinterpret_cast<const uint4*>(resid + (size_t)last * HID);
    for (int i = t; i < HID * 4 / 16; i += 256) r0[i] = rL[i];
    uint4* x0 = reinterpret_cast<uint4*>(x);
    const uint4* xL = reinterpret_cast<const uint4*>(x + (size_t)last * HID);
    for (int i = t; i < HID * 2 / 16; i += 256) x0[i] = xL[i];
    if (t == 0)
    {
        tok[0] = tok[last];
        pos[0] = pos[last];
        tgt[0] = tgt[last];
        srow[0] = srow[last];
    }
}
__global__ void __launch_bounds__(32) k_mtp_scatter_last_out(int* tok_out, float* lp, float* lpt, int M)
{
    if (threadIdx.x == 0)
    {
        const int last = M - 1;
        tok_out[last] = tok_out[0];
        lp[last] = lp[0];
        lpt[last] = lpt[0];
    }
}
inline bool draft_solo_cache_only(const Model& d, int M, bool chain)
{
#if !G6_MODEL_FLASH && !G6_MODEL_DS41
    // mode == 1 splits kv_a / idx_k across ranks so rows 0..M-2 cannot append caches locally;
    // mode == 0 (unsplit) and mode == 2 (q_a split only; kv_a / idx_k local) both support solo cache-only.
    return !d.s2on && d.route_last && !chain && M > 1 && d.qs.mode != 1;
#else
    (void)d; (void)M; (void)chain;
    return false;
#endif
}
// the whole draft step of one rank in stream order (real fabric)
inline void launch_draft_step(Draft& D, int M, int context, bool chain, cudaStream_t st)
{
    Model& d = D.d;
#ifdef DEC_S2
    if (const char* e = draft_shape_error(M, chain, d.s2on, d.s2on ? s2_sessions(d) : 0)) die(e);
#else
    if (const char* e = draft_shape_error(M, chain, false, 0)) die(e);
#endif
    l2pf::arm(true);                  // GR8_MTP_L2PF (needs GR8_L2PF): the windows below may fork; joined at the end
    launch_step_in(d, st);
    launch_draft_embed(D, M, chain, st);
    // Solo GR8_MTP_LASTROW first-form draft (M > 1): rows 0..M-2 are cache-only (kv_a, idx_k, append_kv, append_index);
    // only row M - 1 needs q_a/q_b/idx_q, sparse attention, o_proj, ARs, MLP, and lm_head/head2. Bit-identical on row M-1
    // and on layer 78's KV + indexer caches.
    if (draft_solo_cache_only(d, M, chain))
    {
        Layer& y = d.layers[0];
        const bind::Layer& b_prev = layer_for(d, 0, M - 1);
        bind::launch(b_prev.xf_x, st);
        bind::launch(b_prev.kv_a, st);
        bind::launch(b_prev.idx_k, st);
        if (d.graph)
        {
            if (!y.rp_on[d.cur][M]) die("prepare(d, M) was not called before a draft graph step");
            G6RT_CK(g6_attn_replay_append(&y.rp[d.cur][M], M - 1, st));
        }
        else
        {
            const G6AttnStep s = attn_step(d, 0, M - 1, context);
            G6RT_CK(g6_attn_bind_prepare(&y.ab, &s, st));
            G6RT_CK(g6_attn_append(&y.ab.args, st));
        }
        k_mtp_pick_last_row<<<1, 256, 0, st>>>(d.resid, d.x, d.tok, d.pos, d.tgt, d.srow, M);
        launch_attn_block(d, 0, 1, context, st);
        launch_consume(d, 0, 1, d.layers[0].mlp_norm, d.x2, st);
        launch_mlp_block(d, 0, 1, st);
        launch_consume(d, 1, 1, d.final_norm, d.x, st);
        launch_head_local(d, 1, st);
        launch_head_merge(d, 1, st);
        k_mtp_scatter_last_out<<<1, 32, 0, st>>>(d.tok_out, d.lp, d.lpt, M);
        launch_step_out(d, M, st);
        k_mtp_keep<<<1, 256, 0, st>>>(d.x, D.hprev);
        l2pf::join(st);
        return;
    }
    launch_attn_block(d, 0, M, context, st);
    launch_consume(d, 0, M, d.layers[0].mlp_norm, d.x2, st);
    launch_mlp_block(d, 0, M, st);
    launch_consume(d, 1, M, d.final_norm, d.x, st);
    launch_head_local(d, M, st);
    launch_head_merge(d, M, st);
    launch_step_out(d, M, st);
    launch_draft_keep(D, M, st);
    l2pf::join(st);
}
// GR8_MTP_L2PF bit 2: the draft's front for the head-merge tails (l2pf_tail), once at boot after prepare(D.d, 1) and before
// any capture: this rank's eh_proj records (its tiles under GR8_MTP_SPLIT), then layer 78's input GEMVs (x_in)
inline void l2pf_set_front(Draft& D)
{
    Model& d = D.d;
    l2pf::Plan P;
    const bind::Head& H = head_for(d, 1);
    if (H.eh.on) P.add(l2pf::T_EH, H.eh.w, bind::gv_bytes(H.eh));
    const bind::Layer& b = G6RT_LAYER_BASE(d, 0, 1);
    for (const bind::Gv* g : {&b.q_a, &b.kv_a, &b.idx_k, &b.idx_w})
        if (g->on) P.add(l2pf::T_XIN, g->w, bind::gv_bytes(*g));
    l2pf::Cfg& c = l2pf::cfg();
    c.front = P;
    c.front_on = true;
    size_t n = 0;
    for (int t = 0; t < l2pf::NTG; ++t)
        for (int k = 0; k < 4; ++k) n += P.n[t][k];
    if (d.rank == 0)
        fprintf(stderr, "# rank 0: GR8_MTP_L2PF=%d: head-merge tails prefetch the draft's front (%.1f MB: eh_proj %.1f, x_in), <= %.0f us\n",
                c.mtp, n / 1e6, H.eh.on ? bind::gv_bytes(H.eh) / 1e6 : 0.0, c.mtp_us);
}
// StepIn of a draft step: rows at positions pos0.., next[r] = the token after row r, keyed to sample position + 2
inline StepIn draft_inputs(u64 step, int M, int pos0, const int* next, float inv_temp, uint32_t seed, float top_p = 0.f)
{
    StepIn in;
    memset(&in, 0, sizeof in);
    in.step = step; in.M = M;
    for (int r = 0; r < M; ++r)
    {
        in.tok[r] = next[r];
        in.pos[r] = pos0 + r;
        in.srow[r] = glue::SampleRow{inv_temp, seed, 0u, pos0 + r + 2, 0, top_p};
        in.tgt[r] = -1;
    }
    in.context = pos0 + M;
    return in;
}

// ---------------------------------------------------------------- the M4 test sequence (Plan: rank_host.h)
// step0: fabric steps used before this sequence (the fabric step counter never repeats within a process)
inline StepIn step_inputs(const Plan& p, int s, int last_tok, u64 step0 = 0)
{
    const int n = (int)p.prompt.size(), M = step_rows(p, s), ps = prompt_steps(p);
    StepIn in;
    memset(&in, 0, sizeof in);
    in.step = step0 + (u64)s + 1;
    in.M = M;
    for (int r = 0; r < M; ++r)
    {
        in.tok[r] = s < ps ? p.prompt[p.first + s * p.chunk + r] : last_tok;
        in.pos[r] = s < ps ? p.first + s * p.chunk + r : n + s - ps;
        in.tgt[r] = in.pos[r] + 1 < n ? p.prompt[in.pos[r] + 1] : -1;
        in.srow[r] = glue::SampleRow{p.inv_temp, p.seed, 0u, in.pos[r] + 1, 0, p.top_p, (in.tgt[r] >= 0 ? p.plp : p.lp) > 0 ? 1 : 0};
        in.steering_scale[r] = p.steering_scale;
        in.steering_slot[r] = p.steering_slot;
    }
    in.context = in.pos[M - 1] + 1;
    return in;
}
// payload bytes of the head collective of a step (the rows with a top list make every rank send it)
inline uint32_t head_size(const StepIn& si, int nc)
{
    bool any = false;
    for (int r = 0; r < si.M; ++r) any |= si.srow[r].topk > 0;
    return (uint32_t)glue::head_bytes_tk(si.M, nc, any);
}

// Collectives past the head slot (DS41 Engram, GR8_DS_ENGRAM=1: c = 2*nl+1+e) carry the summed [rows][6144] BF16 embedding rows (ds41_engram_ops.cuh).
// A no-op for every vector of 2*nl+1 sizes, i.e. whenever there is no Engram.
inline void extra_coll_sizes(std::vector<uint32_t>& sizes, int nl, int M)
{
    for (size_t c = (size_t)2 * nl + 1; c < sizes.size(); ++c) sizes[c] = (uint32_t)M * 6144 * 2;
}

// Host copy of what a step returned for logprobs (after the step's stream is synchronized): the rows' logprobs, and for
// rows with SampleRow::topk > 0 the top lists and ranks. Only fetched for --serve requests that ask.
static_assert(glue::LP_K == LP_MAX && glue::TK_ROWS == MX, "serve.h LP_MAX / rank.cuh MX follow glue::LP_K / TK_ROWS");
struct LpStep
{
    float lp[MX], lpt[MX];
    bool row_tk[MX];
    glue::TkRes tk;
};
inline void lp_fetch(Model& m, const StepOut& so, const StepIn& si, LpStep& L)
{
    bool any = false;
    for (int r = 0; r < MX; ++r) { L.lp[r] = so.lp[r]; L.lpt[r] = so.lpt[r]; L.row_tk[r] = r < si.M && si.srow[r].topk > 0; any |= L.row_tk[r]; }
    if (any) G6RT_CK(cudaMemcpy(&L.tk, m.tk, sizeof L.tk, cudaMemcpyDeviceToHost));
}
// row r of the fetched step as a response entry: its sampled token (target = false) or its teacher-forced target; k = entries wanted
inline LpRow lp_row(const LpStep& L, int r, bool target, int k)
{
    LpRow o;
    o.lp = target ? L.lpt[r] : L.lp[r];
    if (k > 0 && L.row_tk[r])
    {
        o.rank = target ? L.tk.rank_t[r] : L.tk.rank[r];
        for (int i = 0; i < k; ++i)
        {
            if (L.tk.id[r][i] < 0) break;
            o.id[o.n] = L.tk.id[r][i];
            o.tlp[o.n++] = L.tk.lp[r][i];
        }
    }
    return o;
}
inline uint64_t fnv(uint64_t h, const void* p, size_t n)
{
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001B3ull; }
    return h;
}
// after the step's stream is synchronized: the rank's result line (sampled ids, their logprobs and the logprobs of
// the teacher-forced targets as value + bits, hash of the M residual rows) from its StepOut (o: a host copy). Every rank of a run, and both drivers in both forms, must print
// the same lines. Returns the last row's token.
inline int step_line(Model& m, const StepOut& o, int s, int M, std::string& line)
{
#if G6_MODEL_DS41
    // the Engram engine fails closed: a failed NVMe read (errno) or a window token outside the vocabulary (-1) stops the run here
    if (m.engram)
        if (const int es = m.engram->status())
            die("DS41 Engram: step " + std::to_string(s) + ": " + ds41::engram::Engram::status_text(es));
#endif
    const int* tok = o.tok;
    const float* lp = o.lp;
    std::vector<float> r((size_t)M * HID);
    G6RT_CK(cudaMemcpy(r.data(), m.resid, r.size() * 4, cudaMemcpyDeviceToHost));
    char b[96];
    snprintf(b, sizeof b, "step %d M %d tok", s, M);
    line = b;
    for (int i = 0; i < M; ++i) { snprintf(b, sizeof b, " %d", tok[i]); line += b; }
    line += " lp";
    for (int i = 0; i < M; ++i)
    {
        uint32_t u;
        memcpy(&u, &lp[i], 4);
        snprintf(b, sizeof b, " %.5f/%08x", lp[i], u);
        line += b;
    }
    line += " lpt";
    for (int i = 0; i < M; ++i)
    {
        uint32_t u;
        memcpy(&u, &o.lpt[i], 4);
        snprintf(b, sizeof b, " %.5f/%08x", o.lpt[i], u);
        line += b;
    }
    snprintf(b, sizeof b, " resid %016llx", (unsigned long long)fnv(0xcbf29ce484222325ull, r.data(), r.size() * 4));
    line += b;
    return tok[M - 1];
}

// optional (--top K): for every row of the step, this rank's K largest raw logits of its vocab slice and the slice's
// log-sum-exp, by a host copy of m.hlog after the step's stream is synchronized. One "top" line per row; the ranks'
// lines differ (each holds its own slice), tools/m5/d8.py merges the six into the top-K logprobs of the position.
inline void top_lines(Model& m, int s, int M, int K, std::string& out)
{
    std::vector<float> lg((size_t)M * m.vn);
    G6RT_CK(cudaMemcpy(lg.data(), m.hlog, lg.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int> ix(m.vn);
    char b[64];
    for (int r = 0; r < M; ++r)
    {
        const float* row = lg.data() + (size_t)r * m.vn;
        for (int i = 0; i < m.vn; ++i) ix[i] = i;
        const int k = K < m.vn ? K : m.vn;
        std::partial_sort(ix.begin(), ix.begin() + k, ix.end(), [&](int x, int y) { return row[x] > row[y] || (row[x] == row[y] && x < y); });
        const double mx = row[ix[0]];
        double sm = 0;
        for (int i = 0; i < m.vn; ++i) sm += exp((double)row[i] - mx);
        snprintf(b, sizeof b, "top %d %d rank %d lse %.9g", s, r, m.rank, mx + log(sm));
        out += b;
        for (int i = 0; i < k; ++i) { snprintf(b, sizeof b, " %d:%.9g", m.vlo + ix[i], row[ix[i]]); out += b; }
        out += "\n";
    }
}

// ---------------------------------------------------------------- the MTP test sequence (M6), shared by both drivers
// Prompt: target steps of `chunk` rows, each followed by a first-form draft pass over the same rows (layer 78 sees
// every row). Then rounds until n_gen tokens are committed:
//   verify   one target step over [last committed token, d1..dK] at positions base..base+K
//   accept   a = the number of leading drafts that equal what the target sampled (exact: sampling is keyed by
//            position, and the drafts were sampled with the same keys); the a + 1 sampled tokens are committed.
//            With Plan::rs (--spec-accept rejection) the drafts are greedy and the target's head keeps a draft with
//            probability p(draft), else samples p without it (glue.cuh k_head_local_rs), so the same compare applies
//   draft    a first-form pass over the accepted rows 0..a (-> d1), then K - 1 chain steps (-> d2..dK)
// The rows of rejected drafts, and the chain steps' rows in layer 78, are overwritten by the next round.
// run_main(si, s, ms) runs a target step, prints its line(s) and returns the rank's StepOut; run_draft(di, chain, s, ms)
// runs a draft step, prints its line and returns the last row's token and log-probability (DraftOut); both add their
// wall time to ms.
// main_step / draft_step: the fabric step counters (never repeat within a process), updated.
struct MtpStats
{
    long rounds = 0, tokens = 0, drafted = 0, acc[MX] = {};   // drafted: drafts verified, summed over the rounds
    std::vector<double> t_verify, t_first, t_chain;
    void print(int K, const char* tag) const
    {
        if (!rounds) return;
        auto q = [](std::vector<double> v, double f) { std::sort(v.begin(), v.end()); return v[(size_t)(f * (v.size() - 1))]; };
        fprintf(stderr, "# mtp %d drafts: %ld rounds, %ld tokens, %.3f tokens per round; rounds by accepted drafts", K, rounds, tokens,
                (double)tokens / rounds);
        for (int a = 0; a <= K; ++a) fprintf(stderr, " %d:%ld", a, acc[a]);
        std::vector<double> tot(t_verify.size());
        double sum = 0;
        for (size_t i = 0; i < tot.size(); ++i) { tot[i] = t_verify[i] + t_first[i] + t_chain[i]; sum += tot[i]; }
        fprintf(stderr, "\n# mtp round, %s: p50 verify %.3f ms + first draft %.3f ms + chain %.3f ms; round p50 %.3f ms p90 %.3f ms; "
                        "%.2f tok/s over the rounds\n", tag, q(t_verify, .5), q(t_first, .5), q(t_chain, .5), q(tot, .5), q(tot, .9),
                tokens * 1000.0 / sum);
    }
};
// MTP draft step result: the last row's token and its log-probability under the raw distribution
struct DraftOut
{
    int tok;
    float lp;
};
#if G6_MODEL_FLASH
// rows of a main step that the MTP loop commits (GR8_RESID_DUMP / GR8_LOGIT_DUMP keep only these, so the dump rows are the
// committed positions in order): every row of a prompt step; of a verify step rows 0..a, a = the accepted drafts (the
// equality rule of mtp_sequence; on = --mtp with coupled acceptance)
inline int mtp_rows(const StepIn& si, const StepOut& so, int n_prompt, bool on)
{
    if (!on || si.pos[0] < n_prompt) return si.M;
    int a = 0;
    while (a < si.M - 1 && si.tok[a + 1] == so.tok[a]) ++a;
    return a + 1;
}
#endif
template <class RunMain, class RunDraft>
inline std::vector<int> mtp_sequence(const Plan& p, int K, u64& main_step, u64& draft_step, RunMain&& run_main, RunDraft&& run_draft,
                                     MtpStats& S, int& steps, const std::function<bool(const int*, int, int)>& emit = {},
                                     SpecLen* sl = nullptr)
{
    // emit (--serve): gets every batch of committed tokens and the row of the last run_main step each came from (the
    // rows are consecutive); true = the request is finished (stop id or max tokens)
    // sl (--spec-adaptive): K is the most drafts. The chain stops when sl->more() says so, and each round verifies the
    // sl->choose() of the drafts it has
    const int n = (int)p.prompt.size(), PS = prompt_steps(p);
    const u64 step0 = main_step;
    const bool ad = sl && sl->on;
    std::vector<int> tokens = p.prompt;          // committed tokens by position
    std::vector<int> d(K + 1, 0);                // d[j]: draft of position base + j
    std::vector<float> dl(K + 1, NAN);           // dl[j]: d[j]'s log-probability under the MTP head
    int nd = K;                                  // drafts made this round
#if G6_MODEL_FLASH
    int kcur = 0;                                // KDA ring: the slot with the committed state (prompt steps: slot 0)
#endif
    const float dtemp = p.rs ? 0.f : p.inv_temp; // rejection sampling: greedy drafts (they must not use the target's noise)
    auto chain_steps = [&](int base) {           // fills d[2..nd] from d[1]
        double ms = 0;
        nd = 1;
        for (int j = 1; j < K; ++j)
        {
            if (ad && !sl->more(dl.data(), j)) break;
            const StepIn ci = draft_inputs(++draft_step, 1, base - 1 + j, &d[j], dtemp, p.seed, p.top_p);
            const DraftOut o = run_draft(ci, true, j, ms);
            d[j + 1] = o.tok; dl[j + 1] = o.lp; nd = j + 1;
        }
        return ms;
    };
    int s = 0;
    for (; s < PS; ++s)
    {
        const StepIn si = step_inputs(p, s, 0, step0);
        main_step = si.step;
        double ms = 0;
        const StepOut so = run_main(si, s, ms);
        bool fin = false;
        if (s == PS - 1)
        {
            tokens.push_back(so.tok[si.M - 1]);
            if (emit) fin = emit(&so.tok[si.M - 1], 1, si.M - 1);
        }
        if (fin) { steps += s + 1; return std::vector<int>(tokens.begin() + n, tokens.end()); }
        int next[MX];
        for (int r = 0; r < si.M; ++r) next[r] = tokens[si.pos[r] + 1];
        const StepIn di = draft_inputs(++draft_step, si.M, si.pos[0], next, dtemp, p.seed, p.top_p);
        const DraftOut o = run_draft(di, false, s, ms);
        d[1] = o.tok; dl[1] = o.lp;
    }
    chain_steps((int)tokens.size() - 1);
    while ((int)tokens.size() - n < p.n_gen)
    {
        const int base = (int)tokens.size() - 1;
        double pe = 0;                           // the decision's expected tokens (log line)
        const int k = ad ? sl->choose(dl.data(), nd, nd, &pe) : K;
        StepIn si;
        memset(&si, 0, sizeof si);
        si.step = ++main_step; si.M = k + 1;
        for (int r = 0; r <= k; ++r)
        {
            si.tok[r] = r ? d[r] : tokens[base];
            si.pos[r] = base + r;
            si.srow[r] = glue::SampleRow{p.inv_temp, p.seed, 0u, base + r + 1, 0, p.top_p, p.lp > 0 ? 1 : 0};
            si.tgt[r] = -1;
            si.steering_scale[r] = p.steering_scale;
            si.steering_slot[r] = p.steering_slot;
#if G6_MODEL_FLASH
            si.kslot[r] = r;                     // slot r ends with the state after rows 0..r (Model::kda_ring > k)
#endif
        }
#if G6_MODEL_FLASH
        si.kda_src = kcur;
#endif
        si.context = base + k + 1;
        double tv = 0, tf = 0;
        const StepOut so = run_main(si, s, tv);
        int a = 0;
        while (a < k && d[a + 1] == so.tok[a]) ++a;
        for (int r = 0; r <= a; ++r) tokens.push_back(so.tok[r]);
#if G6_MODEL_FLASH
        kcur = a;
#endif
        if (ad) sl->observe(k, a, dl.data(), pe);
        if (ad) printf("round %ld base %d accepted %d of %d (drafted %d, expected %.2f tokens, hash %08x)\n", S.rounds, base, a, k, nd, pe,
                       SpecLen::hash(dl.data(), nd, k));
        else printf("round %ld base %d accepted %d of %d\n", S.rounds, base, a, K);
        S.drafted += k;
        if (emit && emit(so.tok, a + 1, 0))
        {
            ++S.rounds; S.tokens += a + 1; ++S.acc[a];
            S.t_verify.push_back(tv); S.t_first.push_back(0); S.t_chain.push_back(0);
            ++s;
            steps += s;
            const size_t end = std::min(tokens.size(), (size_t)n + p.n_gen);
            return std::vector<int>(tokens.begin() + n, tokens.begin() + end);
        }
        const StepIn di = draft_inputs(++draft_step, a + 1, base, so.tok, dtemp, p.seed, p.top_p);
        const DraftOut o = run_draft(di, false, s, tf);
        d[1] = o.tok; dl[1] = o.lp;
        const double tc = chain_steps((int)tokens.size() - 1);
        ++S.rounds; S.tokens += a + 1; ++S.acc[a];
        S.t_verify.push_back(tv); S.t_first.push_back(tf); S.t_chain.push_back(tc);
        ++s;
    }
    steps += s;
    return std::vector<int>(tokens.begin() + n, tokens.begin() + n + p.n_gen);
}

#if G6_MODEL_FLASH
#include "flash_dsa.cuh"
#include "flash_step.cuh"
#endif
#if G6_MODEL_DS41
#include "ds41_step.cuh"
#include "ds41_lane_view.cuh"   // GR8_DS_PF_LANES=2: lane B's Model view (host only, built at boot with the flag)
#endif

}   // namespace g6rt
#ifdef DEC_S2
#include "s2.cuh"
#endif
