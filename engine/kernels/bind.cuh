// gr8 binder: one rank's pack tensors of one layer -> ready kernel arguments + launch helpers.
// Decode path, M <= 8 rows (M <= G6_MX under DEC_S2, g6mx.h). Everything a kernel reads per thread (control words, plan, scratch, fragment tables)
// must be DEVICE memory; only the two partial outputs may point into a fabric send slot (see put_partial below).
//
//   bind::init();                                        once per process (shared-memory attribute of K1 fc1)
//   bind::Scratch sc = bind::scratch_at(block);          block = bind::scratch_bytes() of device memory, zeroed once
//   bind::LayerTensors T = bind::layer_tensors(l, find); find("L003.q_a.gptq") -> bind::Tensor (p = nullptr: absent)
//   bind::widen_fc1(T, st);                              optional, once per layer: K3 fc1 into the wide order, in place
//   bind::widen_fc2(T, st);                              optional, once per layer: K3 fc2 likewise
//   bind::scan_widths(T);                                once per layer: whether it needs the 2-bit kernels
//   bind::Layer L;  const char* err = bind::make_layer(T, M, sc, io, L);      err == nullptr: ready
//
// Step order (each call is one kernel launch on the stream; `->` = where the result lands):
//   launch(L.xf_x, st)                      io.x -> fragment tables (fp16; BF16 too on indexer layers)
//   launch(L.q_a, st)                       -> io.q_a   fp16 [8][2048]        (then glue::k_rmsnorm_rows -> io.q_a_n)
//   launch(L.kv_a, st)                      -> io.kv_a  fp16 [8][576]
//   launch(L.idx_k, st), launch(L.idx_w, st)   indexer layers -> io.idx_k fp16 [8][128], io.idx_w fp16 [8][32]
//   launch(L.xf_qa, st)                     io.q_a_n -> fragment table
//   launch(L.q_b, st)                       -> io.q_b   fp16 [8][H*256]       (H = L.heads local heads)
//   launch(L.idx_q, st)                     indexer layers -> io.idx_q fp16 [8][4096]
//   ... attention ...
//   launch(L.xf_attn, st), launch(L.o_proj, st)     io.attn [M][H*256] -> io.attn_part BF16 [8][6144]
//   ... all-reduce 1, mlp_norm ...
//   launch(L.xf_x2, st)                     io.x2 -> fragment tables (fp16; BF16 too on MoE layers)
//   launch(L.router, st)                    MoE -> io.logits fp32 [8][256]    (then glue::k_router_plan -> io.plan)
//   launch_k1(L.k1, st)                     fc1, fc2, finalize (dense layer: fc1, fc2) -> io.mlp_part BF16 [8][6144]
// A launch of a member with on == 0 (tensor not in this layer) does nothing. Output rows >= M are not written.
// Tensors read: q_a.gptq, o_proj.gptq (int4 g32 records), kv_a / q_b / idx.wq_b .mx.gv (MXFP8 records), router.w /
// idx.wk / idx.weights_proj .gv (BF16 records), shared|dense .gptq.fc1/.fc2, tr3.fc1/fc2/v1/v2/v3/table (+ tr3.kmix
// in exlr8 v2 packs).
// Draft layer instead of the .gptq records: q_a.mx.gv, o_proj.mx.gv, shared.gate.mx.gv, shared.up.mx.gv, shared.down.mx.gv.
// BF16-weight GEMVs (router, idx.wk, idx.weights_proj) take the activations rounded to BF16 (the bf16 mma takes
// both operands as bf16): their reference is bf16(x) @ W^T, fp32 accumulate.
//
// MTP draft layer (L078, not GPTQ): same calls, same step order, same Io. A layer without q_a.gptq / o_proj.gptq /
// shared.gptq.fc1 binds the MXFP8 W8A16 records instead: q_a.mx.gv, o_proj.mx.gv (the kv_a / q_b kernel, fp16
// activations) and shared.gate.mx.gv + shared.up.mx.gv + shared.down.mx.gv (the shared expert inside the K1 grids,
// as on the other MoE layers). Routed experts are TR3 as everywhere. Layer::w8 tells which layers took this path.
//
// Head + MTP projection (once per rank, same scratch block):
//   bind::HeadTensors HT = bind::head_tensors(find);     "G.lm_head.mx.gv", "L078.eh.mx.gv"
//   bind::Head H;  const char* err = bind::make_head(HT, rank, M, sc, hio, H);
//   launch(H.xf_h, st), launch(H.lm_head, st)   hio.h -> hio.logits fp32 [8][H.vn], this rank's vocab slice
//                                               (then glue::k_head_local: bind::head_args(H, a) fills logits/ldl/vlo/vn)
//   launch(H.xf_eh, st), launch(H.eh, st)       hio.eh_in [8][12288] -> hio.eh fp16 [8][6144]   (MTP eh_proj, full on each rank)
#pragma once
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include "k1.cuh"
#include "densev.cuh"
#include "dtr.cuh"
#include "../knobs-rs/gr8_knobs.h"
#if DEC_I4PAIR
#include <mutex>
#include <unordered_map>
#endif

namespace bind
{

// routed-expert format of a tr3.* tensor: the manifest entry's "expert_format" (absent = TR3, every pack before exlr8-e4m3;
// engine/loader/g6pack.cpp). exlr8-e4m3 is the mcg codebook; mul1 and pmcgx name theirs (tr3.cuh TR3_*). UNCHECKED: the
// release planner found the layer's width files missing, so nothing names its codebook (a partial copy of the release);
// its codebook is TR3_NCB, which no build has, so binding it fails.
enum { FMT_TR3 = 0, FMT_EXLR8_E4M3 = 1, FMT_EXLR8_MUL1 = 2, FMT_EXLR8_PMCGX = 3, FMT_EXLR8_UNCHECKED = 4, FMT_N };
inline bool fmt_e4m3(int fmt) { return fmt >= FMT_EXLR8_E4M3 && fmt < FMT_N; }
inline int fmt_codebook(int fmt)
{
    return fmt == FMT_EXLR8_MUL1 ? TR3_MUL1 : fmt == FMT_EXLR8_PMCGX ? TR3_PMCGX : fmt == FMT_EXLR8_UNCHECKED ? TR3_NCB : TR3_MCG;
}
inline const char* codebook_name(int cb) { return cb == TR3_MUL1 ? "mul1" : cb == TR3_PMCGX ? "pmcgx" : "mcg"; }

struct Tensor
{
    const void* p = nullptr;          // device pointer (nullptr: the pack has no such tensor)
    long long shape[4] = {0, 0, 0, 0};    // manifest shape
    int nd = 0;
    int fmt = FMT_TR3;                // routed-expert format (tr3.* tensors)
};

enum
{
    T_Q_A, T_KV_A, T_Q_B, T_O_PROJ, T_IDX_WQ_B, T_IDX_WK, T_IDX_WPROJ, T_ROUTER, T_S_FC1, T_S_FC2, T_D_FC1, T_D_FC2,
    T_TR3_FC1, T_TR3_FC2, T_TR3_V1, T_TR3_V2, T_TR3_V3, T_TR3_TAB,
    T_Q_A_MX, T_O_PROJ_MX, T_S_GATE_MX, T_S_UP_MX, T_S_DOWN_MX,         // MXFP8 twins, read only when the int4 record is absent
    T_TR3_KMIX,                                                         // exlr8 v2 packs only: fc1 width per (block, matrix)
    T_TR3_SG, T_TR3_V1B, T_TR3_V3B,                                     // exlr8 v2 layers with the trellis shared expert: hidden-
                                                                        // side vectors as signs + block scales (no tr3.v1 / v3)
    T_Q_B_I4,                                                           // exlr8 int4 g32 q_b (layers where int4 won the encode)
    T_Q_A_I8, T_KV_A_I8, T_Q_B_I8, T_O_PROJ_I8, T_IDX_WQ_B_I8,         // native exlr8 int8 gG records ([O/16][K/G][GR])
    T_D_GATE_I8, T_D_UP_I8, T_D_DOWN_I8,                               // native exlr8 int8 gG dense MLP records
    NT
};
static const char* const NAMES[NT] = {
    "q_a.gptq", "kv_a.mx.gv", "q_b.mx.gv", "o_proj.gptq", "idx.wq_b.mx.gv", "idx.wk.gv", "idx.weights_proj.gv", "router.w.gv",
    "shared.gptq.fc1", "shared.gptq.fc2", "dense.gptq.fc1", "dense.gptq.fc2",
    "tr3.fc1", "tr3.fc2", "tr3.v1", "tr3.v2", "tr3.v3", "tr3.table",
    "q_a.mx.gv", "o_proj.mx.gv", "shared.gate.mx.gv", "shared.up.mx.gv", "shared.down.mx.gv", "tr3.kmix", "tr3.sg", "tr3.v1b",
    "tr3.v3b", "q_b.gptq",
    "q_a.i8.gv", "kv_a.i8.gv", "q_b.i8.gv", "o_proj.i8.gv", "idx.wq_b.i8.gv",
    "dense.gate.i8.gv", "dense.up.i8.gv", "dense.down.i8.gv"};

struct LayerTensors
{
    Tensor t[NT];
    int fc1_wide = 0;                 // tr3.fc1 is in the wide order (widen_fc1 ran)
    int fc2_wide = 0;                 // tr3.fc2 is in the wide order (widen_fc2 ran)
    const uint8_t* const* ptab = nullptr;   // EL3 (#151): the layer's piece table (ptab.cuh), a fixed device address; nullptr = the
                                      // pack layout. make_k1 hands it to the kernels (K1Args::t_ptab)
    int fc1_wide4 = 0;                // tr3.fc1 K4 units are in the wide-K4 order (widen_k4_fc1 ran)
    int fc2_wide4 = 0;                // tr3.fc2 K4 units are in the wide-K4 order (widen_k4_fc2 ran)
    int e4m3 = 0;                     // routed experts are exlr8-e4m3 (tr3.table's format): K1 decodes with E4M3 rounding
    int cb = TR3_MCG;                 // their codebook (tr3.table's format; tr3.cuh TR3_*): the CB instantiations
    int k2 = 1;                       // some routed fc1 / fc2 unit has width 2 (exlr8 v2): the K2 instantiations.
                                      // 1 until scan_widths ran (correct for any pack); scan_widths sets the real value
    int k3 = 1;                       // some routed fc1 / fc2 unit has width 3 (scan_widths)
    int k2_pct = 0;                   // share of the rank's routed trellis bytes at width 2, percent (scan_widths)
    int sh_trellis = 0;               // tr3.table has row 256: the shared expert as trellis (exlr8 v2); scan_widths
                                      // sets it, a caller may clear it to run the s_* records instead (the A/B)
    long long sh_tr[6] = {};          // tr3.table row 256 (scan_widths)
    long long sh_kmix = 0;            // its tr3.kmix entry
    int sh_uniform = 0;               // every fc1 unit of row 256 has the table width (its tr3.kmix entry is 0)
    struct ShFp8                      // the shared expert's decoded tiles as MXFP8 GEMM operands (make_shared_fp8)
    {
        uint8_t *codes[3] = {}, *scales[3] = {};    // gate, up [I][6144]; down [6144][I]; E8M0 scales all 127
        int I = 0;                    // owned intermediate channels (row 256's blocks x 128)
    } shfp8;
#if DEC_I4PAIR
    int i4pair_ks[3] = {0, 0, 0};     // q_a.gptq, o_proj.gptq, q_b.gptq repacked into pair records for this k-part count (i4pair ran)
#endif
    dtr::LayerMats mats;              // dense trellis matrices (exlr8 release form, dtr::layer_mats); w = nullptr: absent
    const char* mats_err = nullptr;   // dtr::layer_mats refused the layer's trellis tensors (make_layer reports it)
};

// find(const char* name) -> Tensor, name = "L003.q_a.gptq" ...
template <class F> inline LayerTensors layer_tensors(int layer, F find)
{
    LayerTensors T;
    char n[64];
    for (int i = 0; i < NT; ++i)
    {
        snprintf(n, sizeof n, "L%03d.%s", layer, NAMES[i]);
        T.t[i] = find(n);
    }
    T.e4m3 = fmt_e4m3(T.t[T_TR3_TAB].fmt);
    T.cb = fmt_codebook(T.t[T_TR3_TAB].fmt);
    T.mats_err = dtr::layer_mats(layer, [&](const char* nm) { return find(nm); }, T.mats);
    return T;
}

// Optional, once per layer after its tensors are on the device and before make_layer: reorder the K3 records of
// tr3.fc1 in place into the wide order (tr3_wide.cuh; fc1 then reads 256 B per load instruction).
// The tensor memory must be writable device memory. Same results bit for bit. Wait for the stream before using T.
inline void widen_fc1(LayerTensors& T, cudaStream_t st)
{
    const Tensor &tab = T.t[T_TR3_TAB], &fc1 = T.t[T_TR3_FC1];
    if (!tab.p || (!fc1.p && !T.ptab) || T.fc1_wide) return;
    launch_tr3_widen(const_cast<void*>(fc1.p), static_cast<const long long*>(tab.p), static_cast<const long long*>(T.t[T_TR3_KMIX].p),
                     static_cast<int>(tab.shape[0]), g6nr::EB, st, T.ptab);
    T.fc1_wide = 1;
}
// The same for tr3.fc2 (k_tr3_widen2: the 8 k-tiles of an n-tile in three 64-bit loads). Same rules, same results bit for bit.
inline void widen_fc2(LayerTensors& T, cudaStream_t st)
{
    const Tensor &tab = T.t[T_TR3_TAB], &fc2 = T.t[T_TR3_FC2];
    if (!tab.p || (!fc2.p && !T.ptab) || T.fc2_wide) return;
    launch_tr3_widen2(const_cast<void*>(fc2.p), static_cast<const long long*>(tab.p), static_cast<int>(tab.shape[0]), g6nr::EB, st, T.ptab);
    T.fc2_wide = 1;
}
// Optional (GR8_TR3_WIDE4=1), once per layer after make_shared_fp8: reorder K4 records of tr3.fc1 / tr3.fc2 in place
// into 128-bit coalesced wide-K4 order (tr3_wide.cuh, 0 extra bytes). Same results bit for bit.
// routed_only: under GR8_V2_SHARED=trellis, widen routed experts 0..NEXP-1 only (fc*_wide4 = 2) so row NEXP stays in
// stock K4 order for the trellis shared-expert prefill segment pass.
inline void widen_k4_fc1(LayerTensors& T, cudaStream_t st, bool routed_only = false)
{
    const Tensor &tab = T.t[T_TR3_TAB], &fc1 = T.t[T_TR3_FC1];
    if (!tab.p || (!fc1.p && !T.ptab) || T.fc1_wide4) return;
    const int n = (routed_only && tab.shape[0] > geom::NEXP) ? geom::NEXP : static_cast<int>(tab.shape[0]);
    launch_tr4_widen(const_cast<void*>(fc1.p), static_cast<const long long*>(tab.p), static_cast<const long long*>(T.t[T_TR3_KMIX].p),
                     n, g6nr::EB, st, T.ptab);
    T.fc1_wide4 = (n < tab.shape[0]) ? 2 : 1;
}
inline void widen_k4_fc2(LayerTensors& T, cudaStream_t st, bool routed_only = false)
{
    const Tensor &tab = T.t[T_TR3_TAB], &fc2 = T.t[T_TR3_FC2];
    if (!tab.p || (!fc2.p && !T.ptab) || T.fc2_wide4) return;
    const int n = (routed_only && tab.shape[0] > geom::NEXP) ? geom::NEXP : static_cast<int>(tab.shape[0]);
    launch_tr4_widen2(const_cast<void*>(fc2.p), static_cast<const long long*>(tab.p), n, g6nr::EB, st, T.ptab);
    T.fc2_wide4 = (n < tab.shape[0]) ? 2 : 1;
}

// Host twin of tr3_unit for tr3.table row 256 (LayerTensors::sh_tr, sh_kmix): byte offset of its fc1 unit u in tr3.fc1
inline void sh_unit_off(const LayerTensors& T, int u, size_t& off)
{
    constexpr size_t MB = static_cast<size_t>(KSH) * 8 * 32;
    off = static_cast<size_t>(T.sh_tr[0]);
    for (int i = 0; i < u; ++i) off += static_cast<size_t>(T.sh_kmix ? (T.sh_kmix >> (4 * i)) & 15 : T.sh_tr[4]) * MB;
}

// Once per layer after its tensors are on the device: reads tr3.table (and tr3.kmix) back, checks every width is 2, 3
// or 4, and sets T.k2 (whether the layer needs the kernels with the 2-bit body). Synchronous. nullptr = ok.
// Every routed expert has at least two halves on every rank at TP3-7, so an expert with no blocks means a partial test
// pack (tools/convert/v2.py --routed): refused unless allow_empty (test programs).
inline const char* scan_widths(LayerTensors& T, bool allow_empty = false)
{
    const Tensor &tab = T.t[T_TR3_TAB], &km = T.t[T_TR3_KMIX];
    T.k2 = 0;
    T.k3 = 0;
    T.sh_trellis = 0;
    if (!tab.p) return nullptr;
    for (int i = T_TR3_FC1; i <= T_TR3_V3; ++i)     // the trellis bytes and their vectors (as make_k1 checks)
        if (T.t[i].p && T.t[i].fmt != tab.fmt) return "tr3.* tensors of one layer carry different expert formats (codebooks)";
    if (tab.fmt == FMT_EXLR8_UNCHECKED) return "the layer's width files were missing when the plan read their codebook";
    if (!tr3_cb_built(T.cb))
        return T.cb == TR3_MUL1 ? "routed experts in the mul1 codebook, which this build leaves out (G6_TR3_CBS)"
                                : "routed experts in the pmcgx codebook, which this build leaves out (G6_TR3_CBS)";
    if (tab.nd != 2 || tab.shape[1] != 6 || (tab.shape[0] != geom::NEXP && tab.shape[0] != geom::NEXP + 1)) return "tr3.table is not [NEXP or NEXP + 1][6]";
    if (tab.shape[0] == geom::NEXP + 1 && !T.e4m3) return "a trellis shared expert (tr3.table row NEXP) needs an exlr8-e4m3 layer";
    T.sh_trellis = tab.shape[0] == geom::NEXP + 1;
    const size_t n = static_cast<size_t>(tab.shape[0]);
    long long* h = new long long[n * 7];
    long long* k = h + n * 6;
    cudaError_t e = cudaMemcpy(h, tab.p, n * 6 * 8, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess && km.p) e = km.shape[0] == tab.shape[0] ? cudaMemcpy(k, km.p, n * 8, cudaMemcpyDeviceToHost) : cudaErrorInvalidValue;
    if (e != cudaSuccess) { delete[] h; return "scan_widths: cannot read tr3.table / tr3.kmix"; }
    const char* err = nullptr;
    double all = 0, two = 0;
    for (size_t i = 0; i < n && !err; ++i)
    {
        const long long* tr = h + i * 6;
        const long long kmi = km.p ? k[i] : 0;
        if (tr[3] <= 0)
        {
            if (!allow_empty && i < geom::NEXP) err = "a routed expert has no blocks on this rank (a partial test pack)";
            continue;
        }
        if (tr[3] > g6nr::EB) err = "an expert has more blocks than this build's EB";
        // kmix packs 8 bits per block in one 64-bit word
        if (kmi && tr[3] > 8) { err = "an expert with mixed widths (tr3.kmix) has more than 8 blocks on this rank"; continue; }
        auto chk = [&](long long w) {
            if (w < 2 || w > 4) err = "routed expert width outside 2..4";
            all += w;
            if (w == 2) { T.k2 = 1; two += w; }
            if (w == 3) T.k3 = 1;
        };
        for (long long b = 0; b < tr[3]; ++b) chk(tr[4]);                            // down blocks
        for (int u = 0; u < 2 * tr[3]; ++u) chk(kmi ? (kmi >> (4 * u)) & 15 : tr[4]);   // gate / up units
    }
    T.k2_pct = all > 0 ? static_cast<int>(100 * two / all) : 0;
    if (T.sh_trellis)
    {
        for (int i = 0; i < 6; ++i) T.sh_tr[i] = h[geom::NEXP * 6 + i];
        T.sh_kmix = km.p ? k[geom::NEXP] : 0;
        T.sh_uniform = T.sh_kmix == 0;
    }
    delete[] h;
    return err;
}

// The trellis shared expert's tiles decoded once into E4M3 bytes in the MXFP8 GEMM layout, codes[n][k] with k the
// input side, both sides still rotated (the prefill binder applies the rotations around the GEMMs). The codebook values
// are E4M3 already, so the copy is exact. Reads tr3.fc1 / fc2 in pack order: run it before widen_fc1 / widen_fc2.
// grid ceil(I * 6144 * 3 / 256), block 256: one thread per weight. CB = the layer's codebook.
template <int CB>
__global__ void __launch_bounds__(256) k_shared_fp8(const uint8_t* fc1, const uint8_t* fc2, long long o1, long long o2, int bits, int I,
                                                    uint8_t* cg, uint8_t* cu, uint8_t* cd,
                                                    const uint8_t* const* ptab_sh = nullptr)
{
    const long long i = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x, per = static_cast<long long>(I) * HID;
    if (i >= 3 * per) return;
    const int mat = static_cast<int>(i / per);
    const long long w = i % per;
    const size_t TB = 32 * bits, MBY = static_cast<size_t>(KSH) * 8 * TB;
    const int t = static_cast<int>(w & 255);
    const long long tile = w >> 8;
    const uint8_t* p;
    int k, n;
    const int lane = t >> 3, j = t & 7;
    const int kk = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1), nn = (lane >> 2) + 8 * (j >> 2);
    if (mat < 2)          // gate / up: block b, tile (k16, c) at fc1 + o1 + (2b + mat) MBY + (8 k16 + c) TB
    {
        const int b = static_cast<int>(tile / (KSH * 8)), r = static_cast<int>(tile % (KSH * 8)), k16 = r >> 3, c = r & 7;
        p = ptab_sh ? (ptab_sh[2 * b] + static_cast<size_t>(mat) * MBY + static_cast<size_t>(r) * TB)
                    : (fc1 + o1 + (2 * b + mat) * MBY + static_cast<size_t>(r) * TB);
        k = k16 * 16 + kk;
        n = b * 128 + c * 16 + nn;
    }
    else                  // down: block b, tile (n-tile nt, k-tile kt) at fc2 + o2 + b MBY + (8 nt + kt) TB
    {
        const int b = static_cast<int>(tile / (KSH * 8)), r = static_cast<int>(tile % (KSH * 8)), nt = r >> 3, kt = r & 7;
        p = ptab_sh ? (ptab_sh[2 * b + 1] + static_cast<size_t>(r) * TB)
                    : (fc2 + o2 + b * MBY + static_cast<size_t>(r) * TB);
        k = b * 128 + kt * 16 + kk;
        n = nt * 16 + nn;
    }
    // weight t from its state (the 16 stream bits ending at bit (t + 1) bits; pmcgx: the 20 ending at weight t | 1)
    const u32 h2 = tr3_weight<CB, true>(p, t, bits);              // low half = weight t, E4M3-rounded
    unsigned short e;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e) : "r"(h2));
    const uint8_t q8 = static_cast<uint8_t>(e & 0xff);
    if (mat == 0) cg[static_cast<size_t>(n) * HID + k] = q8;
    else if (mat == 1) cu[static_cast<size_t>(n) * HID + k] = q8;
    else cd[static_cast<size_t>(n) * I + k] = q8;
}

// After scan_widths, before widen_fc1 / widen_fc2: the shared expert's FP8 copy for the prefill GEMMs, when row 256 has
// one width for all its fc1 units (otherwise prefill runs it as a trellis pass). Allocates T.shfp8; synchronous.
// Device memory: 3 x I x 6144 bytes + scales, 9.7 MB per layer at TP4.
inline const char* make_shared_fp8(LayerTensors& T, cudaStream_t st)
{
    if (!T.sh_trellis || !T.sh_uniform) return nullptr;
    if (T.fc1_wide || T.fc2_wide || T.fc1_wide4 || T.fc2_wide4) return "make_shared_fp8 after widen: run it before widen_fc1 / widen_fc2";
    LayerTensors::ShFp8& F = T.shfp8;
    F.I = static_cast<int>(T.sh_tr[3]) * 128;
    const size_t nc = static_cast<size_t>(F.I) * HID;
    for (int m = 0; m < 3; ++m)
    {
        if (cudaMalloc(&F.codes[m], nc) != cudaSuccess || cudaMalloc(&F.scales[m], nc / 32) != cudaSuccess)
            return "make_shared_fp8: cudaMalloc failed";
        cudaMemsetAsync(F.scales[m], 127, nc / 32, st);
    }
    const uint8_t* const* ptab_sh = T.ptab ? (T.ptab + static_cast<size_t>(geom::NEXP) * g6nr::EB * 2) : nullptr;
    tr3_cb_dispatch(T.cb, [&](auto CB) {
        k_shared_fp8<decltype(CB)::value><<<static_cast<unsigned>((3 * nc + 255) / 256), 256, 0, st>>>(
            static_cast<const uint8_t*>(T.t[T_TR3_FC1].p), static_cast<const uint8_t*>(T.t[T_TR3_FC2].p), T.sh_tr[0], T.sh_tr[1],
            static_cast<int>(T.sh_tr[4]), F.I, F.codes[0], F.codes[1], F.codes[2], ptab_sh);
    });
    return cudaStreamSynchronize(st) == cudaSuccess ? nullptr : "make_shared_fp8: decode failed";
}

// exlr8-e4m3 layers share one hidden-side sign vector per layer (input of gate and up, output of down). Each block row of
// v1 and v3 must carry block row 0's signs. One CTA per row after row 0, counted into *bad.
__global__ void __launch_bounds__(256) k_shared_signs(const uint16_t* v1, const uint16_t* v3, unsigned* bad)
{
    const size_t row = blockIdx.x + 1;
    bool diff = false;
    for (int i = threadIdx.x; i < HID; i += 256)
    {
        diff |= ((v1[row * 2 * HID + i] ^ v1[i]) & 0x8000) != 0;
        diff |= ((v1[row * 2 * HID + HID + i] ^ v1[HID + i]) & 0x8000) != 0;
        diff |= ((v3[row * HID + i] ^ v3[i]) & 0x8000) != 0;
    }
    if (__syncthreads_or(diff) && threadIdx.x == 0) atomicAdd(bad, 1u);
}

// Optional, once per exlr8-e4m3 layer after its tensors are on the device: refuses a layer whose block rows disagree on
// the hidden-side signs (a mislabelled or edited pack). Synchronizes the stream.
inline const char* check_shared_signs(const LayerTensors& T, cudaStream_t st)
{
    // (a block-scale layer has no tr3.v1 / v3: its signs are one vector, tr3.sg, by construction)
    const Tensor &v1 = T.t[T_TR3_V1], &v3 = T.t[T_TR3_V3];
    if (!T.e4m3 || !v1.p || !v3.p || v1.shape[0] < 2) return nullptr;
    unsigned *d = nullptr, *h = nullptr;
    if (cudaMalloc(&d, sizeof(unsigned)) != cudaSuccess) return "check_shared_signs: cudaMalloc failed";
    if (cudaMallocHost(&h, sizeof(unsigned)) != cudaSuccess) { cudaFree(d); return "check_shared_signs: cudaMallocHost failed"; }
    cudaMemsetAsync(d, 0, sizeof(unsigned), st);
    k_shared_signs<<<static_cast<unsigned>(v1.shape[0] - 1), 256, 0, st>>>(static_cast<const uint16_t*>(v1.p),
                                                                        static_cast<const uint16_t*>(v3.p), d);
    cudaMemcpyAsync(h, d, sizeof(unsigned), cudaMemcpyDeviceToHost, st);
    const cudaError_t e = cudaStreamSynchronize(st);
    const unsigned bad = *h;
    cudaFree(d);
    cudaFreeHost(h);
    if (e != cudaSuccess) return "check_shared_signs: CUDA error";
    return bad ? "exlr8-e4m3 layer whose tr3.v1 / tr3.v3 block rows do not share one sign vector" : nullptr;
}

#if DEC_I4PAIR
// DEC_I4PAIR: once per layer after its tensors are on the device and before make_layer: repack the int4 q_a / o_proj
// records in place into pair records (densev.cuh k_i4pair) for the k-part count make_layer uses (8, halved like make_gv).
// Same rules as widen_fc1 (writable device memory, wait for the stream). Same results bit for bit.
// The repack is in place, so it runs once per device tensor per process: ranks that share a device tensor (m4sim keeps one
// copy of a tensor that is identical on all ranks) must not permute it again; they record the k-part count it was packed for.
inline void i4pair(LayerTensors& T, cudaStream_t st)
{
    static std::mutex mu;
    static std::unordered_map<const void*, int> packed;   // device pointer -> ks it was repacked for
    std::lock_guard<std::mutex> lk(mu);
    const int id[3] = {T_Q_A, T_O_PROJ, T_Q_B_I4};
    for (int j = 0; j < 3; ++j)
    {
        const Tensor& t = T.t[id[j]];
        if (!t.p || T.i4pair_ks[j] || t.nd != 3 || t.shape[2] != 288) continue;
        const int ng = static_cast<int>(t.shape[1]);
        int ks = 8;
        while (ks > 1 && ng % ks) ks >>= 1;
        const auto it = packed.find(t.p);
        if (it == packed.end())
        {
            launch_i4pair(const_cast<void*>(t.p), static_cast<int>(t.shape[0]), ng, ks, st);
            packed[t.p] = ks;
            T.i4pair_ks[j] = ks;
        }
        else T.i4pair_ks[j] = it->second;   // already packed (shared tensor); make_layer checks it against its ks
    }
}
#endif

// ------------------------------------------------------------------------------------------ scratch (device memory)
struct Scratch
{
    int* ctl;                         // [3] K1 plan cells (stay 0: one plan per call) + [1] zero
    int* fctl;                        // [FCTL_N] counters of the fused K1 launch (zero between steps)
    u32* xf_x;                        // fragment tables [K/16][32][2]: attn_norm x, fp16
    u32* xb_x;                        //   same rows rounded to BF16 (idx.wk, idx.weights_proj)
    u32* xf_qa;                       //   q_a_norm output, K = 2048
    u32* xf_attn;                     //   attention output, K = local heads * 256
    u32* xf_x2;                       //   mlp_norm x, fp16 (shared / dense MLP)
    u32* xb_x2;                       //   mlp_norm x rounded to BF16 (router)
    float* gpart;                     // K1Args::gpart
    __half *z, *act, *ypart;          // K1Args::z, act, ypart
    uint16_t* part[2];                // [8][6144] BF16 staging for the two fabric partials (put_partial)
    u32* xf_head;                     // fragment table of the lm_head input, K = 6144
    u32* xf_eh;                       //   of the MTP eh input, K = 12288
    dtr::Scratch dt;                  // dense trellis GEMVs: fp32 partials and block counters (dtr.cuh)
    u32* dxd;                         //   the dense MLP down's input fragment tables [ceil(rows/8)][DENSE_CH/16][32][2]
    int rows = G6_MX;                 // row limit the block was laid out for (scratch_layout): sizes below follow it
    int smax = SMAX;                  // K1 slot capacity: SMAX at <= 8 rows, min(SMAX, 8 rows + ceil(rows / 8)) above
    int ysh = SMAX * 8;               // ypart rows ahead of the shared expert's: SMAX * 8 at <= 8 rows, 0 above
};

// row limit -> scratch geometry. rows <= 8 is the layout of the 8-row build, byte for byte.
// Above 8 rows: 8 routed slots per row, plus one trellis shared-expert slot per 8 rows (exlr8 v2 layers, k1.cuh k1_nsh).
constexpr int SMAX8 = SMAX < 72 ? SMAX : 72;      // routed slots at <= 8 rows (SMAX itself in the default build)
inline int scratch_smax(int rows)
{
    const int n = 8 * rows + g6mx::tiles(rows);
    return rows <= 8 ? SMAX8 : (n < SMAX ? n : SMAX);
}
inline int scratch_ysh(int rows) { return rows <= 8 ? SMAX8 * 8 : 0; }

// dense trellis partials (floats) for up to `rows` rows: the largest launch of make_layer's matrices at the
// dtr::split_for splits
inline size_t dtr_part_floats(int rows)
{
    struct S { int K, N, side, epi, rot, nm; };
    const S sh[5] = {{geom::QA, g6nr::QBW, dtr::SIDE_OUT, dtr::EPI_OUT, 1, 1}, {g6nr::QBW, HID, dtr::SIDE_IN, dtr::EPI_OUT, 1, 1},
                     {HID, g6nr::DENSE_CH, dtr::SIDE_OUT, dtr::EPI_GLU, 1, 2}, {g6nr::DENSE_CH, HID, dtr::SIDE_IN, dtr::EPI_OUT, 0, 1},
                     {HID, HID, dtr::SIDE_OUT, dtr::EPI_OUT, 1, 3}};
    size_t n = 0;
    for (int M = 1; M <= rows; ++M)
        for (const S& x : sh)
        {
            int ks, sub;
            dtr::split_for(x.K, x.side, x.epi, x.rot, M, ks, sub);
            const size_t f = dtr::part_floats(x.N, x.nm, ks, M);
            if (f > n) n = f;
        }
    return n;
}
constexpr int DTR_CNT = 256;          // dense trellis block counters: q_b 0, o_proj 64, MLP gate + up 128, down 192

inline size_t scratch_layout(Scratch* s, char* base, int rows = G6_MX)
{
    size_t o = 0;
    auto take = [&](size_t bytes) { char* p = base ? base + o : nullptr; o += (bytes + 255) / 256 * 256; return p; };
    if (rows < 1) rows = 1;
    if (rows > G6_MX) rows = G6_MX;
    const int NT = g6mx::tiles(rows), smax = scratch_smax(rows), ysh = scratch_ysh(rows);
    const size_t xf = static_cast<size_t>(KSH) * 64 * 4 * NT;     // NT row tiles of 8, each a [K/16][32][2] table
    Scratch t;
    t.ctl = reinterpret_cast<int*>(take(4 * sizeof(int)));
    t.fctl = reinterpret_cast<int*>(take(FCTL_N * sizeof(int)));
    t.xf_x = reinterpret_cast<u32*>(take(xf));
    t.xb_x = reinterpret_cast<u32*>(take(xf));
    t.xf_qa = reinterpret_cast<u32*>(take(xf));
    // the o_proj input: K = HID at GLM, h * 256 at Flash (QBW: 4*HID at TP=1, flash_dsa.cuh)
    const size_t xf_sw = static_cast<size_t>(g6nr::SMALLW / 16) * 64 * 4 * NT;
    t.xf_attn = reinterpret_cast<u32*>(take(xf > xf_sw ? xf : xf_sw));
    t.xf_x2 = reinterpret_cast<u32*>(take(xf));
    t.xb_x2 = reinterpret_cast<u32*>(take(xf));
    t.gpart = reinterpret_cast<float*>(take(static_cast<size_t>(smax) * g6nr::EB * 2 * GPMAX * 8 * 128 * sizeof(float)));
    t.z = reinterpret_cast<__half*>(take(static_cast<size_t>(smax) * g6nr::EB * 8 * HID * 2));
    t.act = reinterpret_cast<__half*>(take((static_cast<size_t>(smax) * 8 * ACTW + static_cast<size_t>(8 * NT) * SACTW) * 2));
    t.ypart = reinterpret_cast<__half*>(take((static_cast<size_t>(ysh) + 8 * NT) * HID * 2));
    t.part[0] = reinterpret_cast<uint16_t*>(take(static_cast<size_t>(rows < 8 ? 8 : rows) * HID * 2));
    t.part[1] = reinterpret_cast<uint16_t*>(take(static_cast<size_t>(rows < 8 ? 8 : rows) * HID * 2));
    t.xf_head = reinterpret_cast<u32*>(take(xf));
    // the MTP eh input (2*HID) and, under GR8_GLM53F_DSA_OPROJ_ROT, the Flash o_proj input (QBW: 4*HID at TP=1)
    const size_t xf_op = static_cast<size_t>(g6nr::QBW / 16) * 64 * 4 * NT;
    t.xf_eh = reinterpret_cast<u32*>(take(2 * xf > xf_op ? 2 * xf : xf_op));
    t.dt.part_n = dtr_part_floats(rows);
    t.dt.part = reinterpret_cast<float*>(take(t.dt.part_n * sizeof(float)));
    t.dt.cnt_n = DTR_CNT;
    t.dt.cnt = reinterpret_cast<int*>(take(DTR_CNT * sizeof(int)));
    t.dxd = reinterpret_cast<u32*>(take(static_cast<size_t>(NT) * (g6nr::DENSE_CH / 16) * 64 * 4));
    t.rows = rows; t.smax = smax; t.ysh = ysh;
    if (s) *s = t;
    return o;
}
// One block per rank (58.3 MB at TP6). Simulated ranks that run one after another on one stream may share a block.
// Zero it once after allocation (the control cells must start at 0).
inline size_t scratch_bytes(int rows = G6_MX) { return scratch_layout(nullptr, nullptr, rows); }
inline Scratch scratch_at(void* block, int rows = G6_MX)
{
    Scratch s;
    scratch_layout(&s, static_cast<char*>(block), rows);
    return s;
}

// ------------------------------------------------------------------------------------------ fragment tables
// src fp16 rows [M][ld] (16-byte aligned, ld % 8 == 0) -> mma B fragment table [K/16][32][2] (layout of
// make_xfrag, engine/bench/host.h): fp16 bits into `f16`, the same values rounded to BF16 into `bf16` (either may be
// null). M > 8: ceil(M / 8) tables of 8 rows each, K / 16 * 64 u32 apart (tile t = rows 8 t .. 8 t + 7). Rows >= M are written as zero. One thread per (k16 step, row): two 16-byte loads, two 16-byte stores per table.
// Index formula (to fold the table write into another kernel): for k16 step ks, row m (0..7), c = 0..3, r = 0..1
//   table[((ks * 32 + m * 4 + c) * 2 + r)] = the two halfs x[m][16 * ks + 8 * r + 2 * c], x[..+ 1] (low half first).
// Lane = m * 4 + c (32 lanes per k16 step); the lanes of rows >= M hold zero.
struct Xfrag
{
    int on = 0;
    const __half* src = nullptr;
    int ld = 0, K = 0, M = 0;
    u32* f16 = nullptr;
    u32* bf16 = nullptr;
};

__device__ __forceinline__ u32 h2_to_bf2(u32 w)
{
    const float2 f = __half22float2(as_h2(w));
    return pack_bf2(f.x, f.y);
}

__global__ void __launch_bounds__(256) k_xfrag(Xfrag a)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int ks = i >> 3, row = i & 7;
    if (ks >= a.K / 16) return;
    const int tile = blockIdx.y, grow = tile * 8 + row;     // grid.y = row tile: rows 8 tile .. 8 tile + 7
    uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
    if (grow < a.M)
    {
        const uint4* s = reinterpret_cast<const uint4*>(a.src + static_cast<size_t>(grow) * a.ld + ks * 16);
        lo = s[0]; hi = s[1];
    }
    // lane row*4 + c: reg 0 = halfs 2c, 2c+1 (word c of lo), reg 1 = halfs 8+2c, 9+2c (word c of hi); tile t's table follows tile t - 1's
    const size_t o = static_cast<size_t>(tile) * (a.K / 16) * 64 + (static_cast<size_t>(ks) * 32 + row * 4) * 2;
    if (a.f16)
    {
        uint4* d = reinterpret_cast<uint4*>(a.f16 + o);
        d[0] = make_uint4(lo.x, hi.x, lo.y, hi.y);
        d[1] = make_uint4(lo.z, hi.z, lo.w, hi.w);
    }
    if (a.bf16)
    {
        uint4* d = reinterpret_cast<uint4*>(a.bf16 + o);
        d[0] = make_uint4(h2_to_bf2(lo.x), h2_to_bf2(hi.x), h2_to_bf2(lo.y), h2_to_bf2(hi.y));
        d[1] = make_uint4(h2_to_bf2(lo.z), h2_to_bf2(hi.z), h2_to_bf2(lo.w), h2_to_bf2(hi.w));
    }
}

inline void launch(const Xfrag& a, cudaStream_t st)
{
    if (a.on) k_xfrag<<<dim3((a.K / 16 * 8 + 255) / 256, g6mx::tiles(a.M)), 256, 0, st>>>(a);
}

// ------------------------------------------------------------------------------------------ K2 + dense GEMVs
enum { INT4 = 0, MXFP8 = 1, BF16W = 2, FP8R = 3, INT8_G16 = 4, INT8_G32 = 5, INT8_G64 = 6, INT8_G128 = 7 };

inline bool is_int8_codec(int c) { return c >= INT8_G16 && c <= INT8_G128; }
inline int int8_grp_of_bytes(long long gr) { return gr == 288 ? 1 : gr == 544 ? 2 : gr == 1056 ? 4 : gr == 2080 ? 8 : 0; }
inline int int8_codec_of(int grp)
{
    return grp == 1 ? INT8_G16 : grp == 2 ? INT8_G32 : grp == 4 ? INT8_G64 : grp == 8 ? INT8_G128 : -1;
}
inline int int8_codec_of(const Tensor& t)
{
    if (!t.p || t.nd != 3) return -1;
    return int8_codec_of(int8_grp_of_bytes(t.shape[2]));
}
inline int codec_gr(int c)
{
    if (c == INT4) return 288;
    if (c == MXFP8) return 528;
    if (c == INT8_G16) return Int8v<1>::GR;
    if (c == INT8_G32) return Int8v<2>::GR;
    if (c == INT8_G64) return Int8v<4>::GR;
    if (c == INT8_G128) return Int8v<8>::GR;
    return 512;
}
inline int codec_gk(int c)
{
    if (c == BF16W || c == INT8_G16) return 16;
    if (c == INT8_G64) return 64;
    if (c == INT8_G128) return 128;
    return 32;
}

struct Gv
{
    int on = 0;
    int codec = 0;
    const uint8_t* w = nullptr;       // records [O/16][NG][GR]
    const float* rscale = nullptr;    // [O] fp32 row scales for codec FP8R
    const u32* xfrag = nullptr;       // [K/16][32][2], BF16 fragments for codec BF16W
    int K = 0, O = 0, tpc = 1, ks = 1, M = 0;
    void* y = nullptr;                // [8][ld] of odt
    int ld = 0, odt = gv::O_F16;
#ifdef DEC_SLOT
    dslot::Slot slot;                 // send != nullptr: BF16 output into the send slot instead of y (gv_gemv_slot)
#endif
};

// largest tiles-per-CTA <= tpc whose CTA (tpc x ks warps) fits the kernel's register budget; the output tiles of a CTA are
// independent, so fewer per CTA (more CTAs) gives the same bits. NT = 1 kernels always fit (the M <= 8 launch is today's).
template <class K> inline int gv_fit_tpc(K* kern, int tpc, int ks)
{
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(kern)) != cudaSuccess) return tpc;
    const int t = fa.maxThreadsPerBlock / (ks * 32);
    return t < 1 ? 1 : (t < tpc ? t : tpc);
}
inline void launch(const Gv& g, cudaStream_t st)
{
    if (!g.on) return;
    const int ot = g.O / 16;
    g6mx::nt_dispatch(g6mx::tiles(g.M), [&](auto N) {
        constexpr int NTv = decltype(N)::value;     // row tiles of 8: M <= 8 launches the NT = 1 kernel
        auto go = [&](auto* kern, auto&&... tail) {
            const int tpc = NTv == 1 ? g.tpc : gv_fit_tpc(kern, g.tpc, g.ks);
            kern<<<(ot + tpc - 1) / tpc, tpc * g.ks * 32, 0, st>>>(g.w, g.xfrag, g.K, ot, tpc, g.ks, g.M, tail...);
        };
        const bool b512 = g.ks <= 16;      // NT > 1: the 512-thread kernels (more registers) when one tile's ks warps fit
#ifdef DEC_SLOT
        if (g.slot.send)
        {
            if (g.codec == INT4)
            {
                if constexpr (NTv == 1) go(gv_gemv_slot<Int4v, 1>, g.ld, g.slot);
                else if (b512)
                {
                    if constexpr (NTv >= 3)
                    {
                        if (g.ks == 16 && ot >= 64)
                        {
                            const size_t dyn = static_cast<size_t>(NTv + 1) * 8 * 32 * sizeof(float4);
                            cudaFuncAttributes fa{};
                            if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gv_gemv_slot_lb256_k16<Int4v, NTv>)) == cudaSuccess
                                && dyn <= static_cast<size_t>(fa.maxDynamicSharedSizeBytes))
                            {
                                gv_gemv_slot_lb256_k16<Int4v, NTv><<<ot, 256, dyn, st>>>(g.w, g.xfrag, g.K, ot, g.M, g.ld, g.slot);
                                return;
                            }
                        }
                    }
                    go(gv_gemv_slot_lb512<Int4v, NTv>, g.ld, g.slot);
                }
                else go(gv_gemv_slot_lb<Int4v, NTv>, g.ld, g.slot);
            }
            else if (g.codec == BF16W) { if constexpr (NTv == 1) go(gv_gemv_slot<Bf16w, 1>, g.ld, g.slot); else if (b512) go(gv_gemv_slot_lb512<Bf16w, NTv>, g.ld, g.slot); else go(gv_gemv_slot_lb<Bf16w, NTv>, g.ld, g.slot); }
            else if (is_int8_codec(g.codec)) { const int grp = 1 << (g.codec - INT8_G16); if constexpr (NTv == 1) go(gv_gemv_slot_i8<1>, g.ld, g.slot, grp); else if (b512) go(gv_gemv_slot_i8_lb512<NTv>, g.ld, g.slot, grp); else go(gv_gemv_slot_i8_lb<NTv>, g.ld, g.slot, grp); }
            else { if constexpr (NTv == 1) go(gv_gemv_slot<Mxfp8, 1>, g.ld, g.slot); else if (b512) go(gv_gemv_slot_lb512<Mxfp8, NTv>, g.ld, g.slot); else go(gv_gemv_slot_lb<Mxfp8, NTv>, g.ld, g.slot); }
            return;
        }
#endif
        auto try_k32 = [&](auto* kern) -> bool {
            if (g.ks != 32 || g.tpc != 1) return false;
            const size_t dyn = static_cast<size_t>(NTv + 1) * 16 * 32 * sizeof(float4);
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(kern)) != cudaSuccess) return false;
            if (dyn > static_cast<size_t>(fa.maxDynamicSharedSizeBytes)) return false;
            kern<<<ot, 512, dyn, st>>>(g.w, g.xfrag, g.K, ot, g.M, g.y, g.ld, g.odt, g.rscale);
            return true;
        };
        auto try_k16_256 = [&](auto* kern) -> bool {
            if (g.ks != 16 || ot < 64) return false;
            const size_t dyn = static_cast<size_t>(NTv + 1) * 8 * 32 * sizeof(float4);
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(kern)) != cudaSuccess) return false;
            if (dyn > static_cast<size_t>(fa.maxDynamicSharedSizeBytes)) return false;
            kern<<<ot, 256, dyn, st>>>(g.w, g.xfrag, g.K, ot, g.M, g.y, g.ld, g.odt, g.rscale);
            return true;
        };
        if (g.codec == INT4) { if constexpr (NTv == 1) go(gv_gemv<Int4v, 1>, g.y, g.ld, g.odt, g.rscale); else if (b512) { if constexpr (NTv >= 3) { if (try_k16_256(gv_gemv_lb256_k16<Int4v, NTv>)) return; } go(gv_gemv_lb512<Int4v, NTv>, g.y, g.ld, g.odt, g.rscale); } else { if constexpr (NTv >= 3) { if (try_k32(gv_gemv_lb512_k32<Int4v, NTv>)) return; } go(gv_gemv_lb<Int4v, NTv>, g.y, g.ld, g.odt, g.rscale); } }
        else if (g.codec == MXFP8) { if constexpr (NTv == 1) go(gv_gemv<Mxfp8, 1>, g.y, g.ld, g.odt, g.rscale); else if (b512) go(gv_gemv_lb512<Mxfp8, NTv>, g.y, g.ld, g.odt, g.rscale); else { if constexpr (NTv >= 2) { if (try_k32(gv_gemv_lb512_k32<Mxfp8, NTv>)) return; } go(gv_gemv_lb<Mxfp8, NTv>, g.y, g.ld, g.odt, g.rscale); } }
        else if (g.codec == FP8R) { if constexpr (NTv == 1) go(gv_gemv<Fp8r, 1>, g.y, g.ld, g.odt, g.rscale); else if (b512) go(gv_gemv_lb512<Fp8r, NTv>, g.y, g.ld, g.odt, g.rscale); else { if constexpr (NTv >= 2) { if (try_k32(gv_gemv_lb512_k32<Fp8r, NTv>)) return; } go(gv_gemv_lb<Fp8r, NTv>, g.y, g.ld, g.odt, g.rscale); } }
        else if (is_int8_codec(g.codec)) { const int grp = 1 << (g.codec - INT8_G16); if constexpr (NTv == 1) go(gv_gemv_i8<1>, g.y, g.ld, g.odt, grp); else if (b512) go(gv_gemv_i8_lb512<NTv>, g.y, g.ld, g.odt, grp); else go(gv_gemv_i8_lb<NTv>, g.y, g.ld, g.odt, grp); }
        else { if constexpr (NTv == 1) go(gv_gemv<Bf16w, 1>, g.y, g.ld, g.odt, g.rscale); else if (b512) go(gv_gemv_lb512<Bf16w, NTv>, g.y, g.ld, g.odt, g.rscale); else { if constexpr (NTv >= 4) { if (try_k32(gv_gemv_lb512_k32<Bf16w, NTv>)) return; } go(gv_gemv_lb<Bf16w, NTv>, g.y, g.ld, g.odt, g.rscale); } }
    });
}

// the GEMVs gs as one gv_multi launch; out.n = 0 (launch them one by one) above 8 rows, where the 1024-thread bound's
// 64 registers slow the multi-tile kernels, or when one does not fit a 1024-thread CTA or writes a send slot
inline void make_gv_multi(std::initializer_list<const Gv*> gs, int M, GvMulti& out)
{
    out = GvMulti();
    if (M > 8) return;
    for (const Gv* g : gs)
    {
        if (!g->on) continue;
#ifdef DEC_SLOT
        if (g->slot.send) { out = GvMulti(); return; }
#endif
        if (g->tpc * g->ks > 32 || out.n == GvMulti::MAXP) { out = GvMulti(); return; }
        const int ot = g->O / 16;
        out.p[out.n++] = GvPart{g->w, g->xfrag, g->y, g->codec, g->K, ot, g->tpc, g->ks, g->ld, g->odt, out.ctas};
        out.ctas += (ot + g->tpc - 1) / g->tpc;
    }
    out.M = M;
}
static_assert(INT4 == 0 && MXFP8 == 1 && BF16W == 2 && INT8_G16 == 4 && INT8_G32 == 5 && INT8_G64 == 6 && INT8_G128 == 7,
              "gv_multi dispatches on these codec numbers");
inline void launch(const GvMulti& a, cudaStream_t st) { gv_multi<<<a.ctas, 1024, 0, st>>>(a); }

// tpc (output tiles per CTA) and ks (k parts per tile, one warp each): best split per shape on the GB10
// (time is flat in M). ks is halved until it divides the tensor's group count.
inline const char* make_gv(const Tensor& t, int codec, int tpc, int ks, int M, const u32* xfrag, void* y, int odt, Gv& g,
                           const float* rscale = nullptr)
{
    g = Gv();
    if (!t.p) return nullptr;
    const int GR = codec_gr(codec), gk = codec_gk(codec);
    if (t.nd != 3 || t.shape[2] != GR) return "GEMV tensor is not a [O/16][NG][GR] record of its codec";
    if (codec == FP8R && !rscale) return "FP8R GEMV requires row scales";
    const int ng = static_cast<int>(t.shape[1]);
    while (ks > 1 && ng % ks) ks >>= 1;
    while (tpc * ks > 32) tpc >>= 1;
    g.on = 1; g.codec = codec;
    g.w = static_cast<const uint8_t*>(t.p);
    g.rscale = rscale;
    g.xfrag = xfrag;
    g.K = ng * gk; g.O = static_cast<int>(t.shape[0]) * 16;
    g.tpc = tpc; g.ks = ks; g.M = M;
    g.y = y; g.ld = g.O; g.odt = odt;
    return nullptr;
}

// GR8_QA_SPLIT (rank.cuh qs_narrow): g limited to its output tiles t0 .. t0 + nt - 1 (16 outputs each), written at their
// columns of the same y rows (ld unchanged). An output tile's arithmetic depends only on the tile, K and ks (warp w of
// a tile always takes the same k range, the k parts are summed in the same order, gv_gemv_body), so the narrowed GEMV
// writes the bits the full one writes for those columns, at any tpc. nt = 0: the GEMV is off on this rank.
inline void narrow(Gv& g, int t0, int nt, int tpc)
{
    if (!g.on) return;
    if (nt <= 0) { g.on = 0; return; }
    const int GR = codec_gr(g.codec), gk = codec_gk(g.codec);
    const int esz = g.odt == gv::O_F32 ? 4 : 2;
    g.w += static_cast<size_t>(t0) * (g.K / gk) * GR;
    g.y = static_cast<char*>(g.y) + static_cast<size_t>(t0) * 16 * esz;
    g.O = nt * 16;
    if (tpc > 0 && tpc < g.tpc) g.tpc = tpc;
}

// Pre-sharded variant of narrow(): g.w already holds only this rank's tiles t0 .. t0 + nt - 1 (g.O == nt * 16),
// while the destination buffer has full row stride full_O; advance g.y to column t0 * 16 and restore g.ld = full_O.
inline void narrow_sharded(Gv& g, int full_O, int t0, int nt, int tpc)
{
    if (!g.on) return;
    if (nt <= 0) { g.on = 0; return; }
    const int esz = g.odt == gv::O_F32 ? 4 : 2;
    g.ld = full_O;
    g.y = static_cast<char*>(g.y) + static_cast<size_t>(t0) * 16 * esz;
    g.O = nt * 16;
    if (tpc > 0 && tpc < g.tpc) g.tpc = tpc;
}

// ------------------------------------------------------------------------------------------ K1
struct K1
{
    int on = 0, dense = 0;
    K1Args a;
    int g1 = 0, b1 = 0, g2 = 0, b2 = 0, g3 = 0, b3 = 0;
    size_t sm1 = 0, sm2 = 0;
    int fuse = 0, gf = 0;             // fuse (1 | 2): one persistent fc1+fc2 launch (k1_tr3_fused, gf CTAs of 512) instead of fc1, fc2
    int fuse_w4 = 0;                  // GR8_TR3_WIDE4 per-M fused kernel (1..6); 0 = stock launch_k1_fused
    size_t smf = 0;
    int e4 = 0;                       // exlr8-e4m3 layer: the E4 instantiations of fc1, fc2, fused (chosen once, in make_k1)
    int cb = TR3_MCG;                 // its codebook (LayerTensors::cb): the CB instantiations (E4 only)
    int k2 = 0;                       // layer with 2-bit units (LayerTensors::k2): the K2 instantiations
    int sh = 0;                       // trellis shared expert (LayerTensors::sh_trellis): the SH instantiations (E4 only)
};

// f(E4, K2, SH, CB) as std::integral_constant values for the layer's K1 instantiation. SH implies E4. A codebook other
// than mcg comes with SH only: the new codebooks exist in exlr8 v2 releases, whose layers carry the trellis shared
// expert, and the int4 / MXFP8 shared-expert path then stays out of their kernels (make_k1 refuses the rest).
template <class F> inline void k1_pick(int e4, int k2, int sh, int cb, F&& f)
{
    using std::integral_constant;
    auto k2s = [&](auto E4, auto SH, auto CB) {
        if (k2) f(E4, integral_constant<bool, true>(), SH, CB);
        else f(E4, integral_constant<bool, false>(), SH, CB);
    };
    if (sh) tr3_cb_dispatch(cb, [&](auto CB) { k2s(integral_constant<bool, true>(), integral_constant<bool, true>(), CB); });
    else if (e4) k2s(integral_constant<bool, true>(), integral_constant<bool, false>(), integral_constant<int, TR3_MCG>());
    else k2s(integral_constant<bool, false>(), integral_constant<bool, false>(), integral_constant<int, TR3_MCG>());
}
template <class F> inline void k1_pick(const K1& k, F&& f) { k1_pick(k.e4, k.k2, k.sh, k.cb, f); }
// every instantiation k1_pick can choose
template <class F> inline void k1_each(F&& f)
{
    for (int e4 = 0; e4 < 2; ++e4)
        for (int k2 = 0; k2 < 2; ++k2)
            for (int sh = 0; sh <= e4; ++sh)
                for (int cb = 0; cb < (sh ? TR3_NCB : 1); ++cb)
                    if (tr3_cb_built(cb)) k1_pick(e4, k2, sh, cb, f);
}
#define K1_V(x) decltype(x)::value
template <bool E4, bool K2, bool SH, int CB> inline const void* k1_fn_fc1() { return reinterpret_cast<const void*>(k1_tr3_fc1<E4, K2, SH, CB>); }
template <bool E4, bool K2, bool SH, int CB> inline const void* k1_fn_fc2() { return reinterpret_cast<const void*>(k1_tr3_fc2<E4, K2, SH, CB>); }
template <bool E4, bool K2, bool SH, int CB> inline const void* k1_fn_fused()
{
    if constexpr (SH) return reinterpret_cast<const void*>(k1_tr3_fused_sh<E4, K2, CB>);
    else return reinterpret_cast<const void*>(k1_tr3_fused<E4, K2, false, CB>);
}

inline void launch_k1_fc1(const K1& k, cudaStream_t st)
{
    if (!k.on) return;
    if (k.a.s_i8_fc1) { k1_dense_i8_fc1<<<k.g1, k.b1, k.sm1, st>>>(k.a); return; }
    k1_pick(k, [&](auto E4, auto K2, auto SH, auto CB) {
        if constexpr (g6mx::NT > 1)
        {
            if (k.a.M > 8) { k1_tr3_fc1_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)><<<k.g1, k.b1, k.sm1, st>>>(k.a); return; }
        }
        k1_tr3_fc1<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)><<<k.g1, k.b1, k.sm1, st>>>(k.a);
    });
}
inline void launch_k1_fc2(const K1& k, cudaStream_t st)
{
    if (!k.on) return;
    if (k.a.s_i8_fc2) { k1_dense_i8_fc2<<<k.g2, k.b2, k.sm2, st>>>(k.a); return; }
    k1_pick(k, [&](auto E4, auto K2, auto SH, auto CB) {
        if constexpr (g6mx::NT > 1)
        {
            if (k.a.M > 8)
            {
                if (k.a.M <= 16) k1_tr3_fc2_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB), 512, 1><<<k.g2, k.b2, k.sm2, st>>>(k.a);
                else k1_tr3_fc2_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB), 512, 2><<<k.g2, k.b2, k.sm2, st>>>(k.a);
                return;
            }
        }
        k1_tr3_fc2<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)><<<k.g2, k.b2, k.sm2, st>>>(k.a);
    });
}
inline void launch_k1_fused(const K1& k, cudaStream_t st)
{
    if (!k.on) return;
    if (k.a.s_i8_fc1)
    {
        k1_dense_i8_fc1<<<k.g1, k.b1, k.sm1, st>>>(k.a);
        k1_dense_i8_fc2<<<k.g2, k.b2, k.sm2, st>>>(k.a);
        return;
    }
    if (k.fuse_w4)
    {
        tr3_cb_dispatch(k.cb, [&](auto CB) {
            constexpr int C = K1_V(CB);
            switch (k.fuse_w4)
            {
                case 1: k1_tr3_fused256_c3<true, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
                case 2: k1_tr3_fused256_c3<false, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
                case 3: k1_tr3_fused256_c2<false, true, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
                case 4: k1_tr3_fused256_c2<true, true, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
                case 5: k1_tr3_fused512_w4<C><<<k.gf, 512, k.smf, st>>>(k.a); break;
                case 6: k1_tr3_fused256_c2<false, false, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
                case 7: k1_tr3_fused256_c2<true, false, C><<<k.gf, 256, k.smf, st>>>(k.a); break;
            }
        });
        return;
    }
    k1_pick(k, [&](auto E4, auto K2, auto SH, auto CB) {
        if constexpr (K1_V(SH)) k1_tr3_fused_sh<true, K1_V(K2), K1_V(CB)><<<k.gf, 512, k.smf, st>>>(k.a);
        else k1_tr3_fused<K1_V(E4), K1_V(K2), false, K1_V(CB)><<<k.gf, 512, k.smf, st>>>(k.a);
    });
}
inline void launch_k1_fin(const K1& k, cudaStream_t st)
{
    if (!k.on || k.dense) return;
    if (k.sh) k1_tr3_fin<true><<<k.g3, k.b3, 0, st>>>(k.a);
    else k1_tr3_fin<<<k.g3, k.b3, 0, st>>>(k.a);
}
inline void launch_k1(const K1& k, cudaStream_t st)
{
    if (k.fuse) launch_k1_fused(k, st);
    else
    {
        launch_k1_fc1(k, st);
        launch_k1_fc2(k, st);
    }
    launch_k1_fin(k, st);
}
// GR8_ROUTE_OVL (rank.cuh launch_mlp_block): on trellis-shared layers with separate fc1 / fc2 launches the shared expert
// runs on a forked stream from before the router GEMV, which fills 8 of the 48 SMs, and the single-CTA plan kernel
// (k1.cuh k1_tr3_fc1_ovl / _fc2_ovl; same bytes out). mode 1: shared fc1 + fc2 on the fork, joined before the finalize;
// mode 2: shared fc1 only, joined before the whole (default) fc2 launch. Inside a capture the fork and the join are
// graph edges.
struct K1Ovl
{
    int mode = 0;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
};
inline bool k1_ovl_on(const K1& k, const K1Ovl& o) { return o.mode && o.side && k.on && k.sh && !k.fuse && !k.dense; }
// on st after the K1 input (x2, its fragment tables) is written, before the router GEMV
inline void k1_ovl_fork(const K1& k, const K1Ovl& o, cudaStream_t st)
{
    const int nsh = g6mx::tiles(k.a.M), g1 = nsh * k.a.B * 2 * k.a.KS1, g2 = nsh * k.a.B * k.a.NS2;
    cudaEventRecord(o.fork, st);
    cudaStreamWaitEvent(o.side, o.fork, 0);
    k1_pick(k, [&](auto, auto K2, auto, auto CB) {
        if constexpr (g6mx::NT > 1)
        {
            if (k.a.M > 8)
            {
                const int nsh_l = (nsh + 3) >> 2;
                const int g1_l = nsh_l * k.a.B * 2 * k.a.KS1, g2_l = nsh_l * k.a.B * k.a.NS2;
                if (k.b1 <= 256) k1_tr3_fc1_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 256, 2><<<g1_l, k.b1, k.sm1, o.side>>>(k.a);
                else k1_tr3_fc1_ovl_nt<true, K1_V(K2), 1, K1_V(CB)><<<g1_l, k.b1, k.sm1, o.side>>>(k.a);
                if (o.mode == 1)
                {
                    const bool use_fc2_256 = (k.a.M <= 16) || (!K1_V(K2) && k.a.M >= 27);
                    if (use_fc2_256) k1_tr3_fc2_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 256, 2><<<g2_l, 256, static_cast<size_t>(g6mx::tiles(k.a.M) < 4 ? g6mx::tiles(k.a.M) : 4) * 2048, o.side>>>(k.a);
                    else k1_tr3_fc2_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 512, 1><<<g2_l, k.b2, k.sm2, o.side>>>(k.a);
                }
                return;
            }
        }
        if (k.b1 <= 256) k1_tr3_fc1_ovl<true, K1_V(K2), 1, K1_V(CB), 256, 2><<<g1, k.b1, k.sm1, o.side>>>(k.a);
        else k1_tr3_fc1_ovl<true, K1_V(K2), 1, K1_V(CB)><<<g1, k.b1, k.sm1, o.side>>>(k.a);
        if (o.mode == 1)
        {
            if constexpr (!K1_V(K2))
            {
                if (k.a.M >= 2 && k.a.M <= 5)
                {
                    K1Args a2 = k.a;
                    if (a2.M <= 3 && a2.NS2 == 8) a2.NS2 = 2;
                    k1_tr3_fc2_ovl<true, false, 1, K1_V(CB), 256, 4><<<nsh * a2.B * a2.NS2, 256, 2048, o.side>>>(a2);
                    return;
                }
            }
            k1_tr3_fc2_ovl<true, K1_V(K2), 1, K1_V(CB)><<<g2, k.b2, k.sm2, o.side>>>(k.a);
        }
    });
    cudaEventRecord(o.join, o.side);
}
// on st after the plan kernel, in place of launch_k1: the routed fc1 (and fc2), the join, the finalize
inline void launch_k1_ovl(const K1& k, const K1Ovl& o, cudaStream_t st)
{
    const int g1 = k.a.n_slots * k.a.B * 2 * k.a.KS1, g2 = k.a.n_slots * k.a.B * k.a.NS2;
    k1_pick(k, [&](auto, auto K2, auto, auto CB) {
        if constexpr (g6mx::NT > 1)
        {
            if (k.a.M > 8)
            {
                if (k.b1 <= 256)
                {
                    if constexpr (!K1_V(K2)) k1_tr3_fc1_ovl_nt_gs<true, false, K1_V(CB), 256, 3><<<(g1 < 384 ? g1 : 384), k.b1, k.sm1, st>>>(k.a);
                    else k1_tr3_fc1_ovl_nt_gs<true, true, K1_V(CB), 256, 2><<<(g1 < 384 ? g1 : 384), k.b1, k.sm1, st>>>(k.a);
                }
                else k1_tr3_fc1_ovl_nt<true, K1_V(K2), 2, K1_V(CB)><<<g1, k.b1, k.sm1, st>>>(k.a);
                if (o.mode == 1)
                {
                    const bool use_fc2_256 = (k.a.M <= 16) || (!K1_V(K2) && k.a.M >= 27);
                    if (use_fc2_256) k1_tr3_fc2_ovl_nt_gs<true, K1_V(K2), K1_V(CB), 256, 2><<<(g2 < 384 ? g2 : 384), 256, static_cast<size_t>(g6mx::tiles(k.a.M) < 4 ? g6mx::tiles(k.a.M) : 4) * 2048, st>>>(k.a);
                    else k1_tr3_fc2_ovl_nt_gs<true, K1_V(K2), K1_V(CB), 512, 1><<<(g2 < 384 ? g2 : 384), k.b2, k.sm2, st>>>(k.a);
                }
                return;
            }
        }
        if (k.b1 <= 256)
        {
            if (k.a.M <= 3) k1_tr3_fc1_ovl_gs<true, K1_V(K2), K1_V(CB), 256, 2><<<(g1 < 192 ? g1 : 192), k.b1, k.sm1, st>>>(k.a);
            else k1_tr3_fc1_ovl<true, K1_V(K2), 2, K1_V(CB), 256, 2><<<g1, k.b1, k.sm1, st>>>(k.a);
        }
        else k1_tr3_fc1_ovl<true, K1_V(K2), 2, K1_V(CB)><<<g1, k.b1, k.sm1, st>>>(k.a);
        if (o.mode == 1)
        {
            if constexpr (!K1_V(K2))
            {
                if (k.a.M >= 2 && k.a.M <= 5)
                {
                    K1Args a2 = k.a;
                    if (a2.M <= 3 && a2.NS2 == 8) a2.NS2 = 2;
                    k1_tr3_fc2_ovl<true, false, 2, K1_V(CB), 256, 4><<<a2.n_slots * a2.B * a2.NS2, 256, 2048, st>>>(a2);
                    return;
                }
            }
            k1_tr3_fc2_ovl<true, K1_V(K2), 2, K1_V(CB)><<<g2, k.b2, k.sm2, st>>>(k.a);
        }
    });
    if (o.mode == 1) cudaStreamWaitEvent(st, o.join, 0);
    else
    {
        cudaStreamWaitEvent(st, o.join, 0);
        launch_k1_fc2(k, st);
    }
    launch_k1_fin(k, st);
}
// persistent grid of the fused launch: min(items, resident CTAs of the device at its smem size)
inline int k1_fused_grid(int items, size_t smem, int e4 = 0, int k2 = 0, int sh = 0, int cb = TR3_MCG)
{
    int dev = 0, nsm = 0, nb = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    // the attribute is per function (process-wide): set the maximum as init() does, never a layer's own smem, or a later
    // make_layer with a smaller split lowers it below an earlier layer's launch size (invalid argument at launch)
    if (smem > static_cast<size_t>(KSH) * 256) return 0;
    const void* fn = nullptr;
    k1_pick(e4, k2, sh, cb, [&](auto E4, auto K2, auto SH, auto CB) { fn = k1_fn_fused<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)>(); });
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, KSH * 256) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 512, smem) != cudaSuccess || nb < 1) return 0;
    const int g = nsm * nb;
    return items < g ? items : g;
}
inline int k1_fused_w4_grid(int fuse_w4, int items, size_t smem, int cb)
{
    int dev = 0, nsm = 0, nb = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    if (smem > static_cast<size_t>(KSH) * 256) return 0;
    const void* fn = nullptr;
    const int nth = (fuse_w4 == 5) ? 512 : 256;
    tr3_cb_dispatch(cb, [&](auto CB) {
        constexpr int C = K1_V(CB);
        switch (fuse_w4)
        {
            case 1: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c3<true, C>); break;
            case 2: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c3<false, C>); break;
            case 3: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c2<false, true, C>); break;
            case 4: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c2<true, true, C>); break;
            case 5: fn = reinterpret_cast<const void*>(k1_tr3_fused512_w4<C>); break;
            case 6: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c2<false, false, C>); break;
            case 7: fn = reinterpret_cast<const void*>(k1_tr3_fused256_c2<true, false, C>); break;
        }
    });
    if (!fn) return 0;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, KSH * 256) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, nth, smem) != cudaSuccess || nb < 1) return 0;
    const int g = nsm * nb;
    return items < g ? items : g;
}

// fc1 k-splits per CTA grid, fc1 warp groups, fc2 n-splits, shared-expert fc1 k parts and fc2 out splits.
// Best of the GB10 tune at M = 1, 3, 5 (engine/results/item1-tune.jsonl, the buckets of run_m1.split_for);
// M = 2 uses the M = 3 split, M = 4 and M >= 6 the M = 5 split (not tuned separately).
#ifndef TR3_W2SPLIT
#define TR3_W2SPLIT 0
#endif
struct K1Split { int KS1, WG, NS2, s_ks, s_ns2; };
// The settings make_k1 binds the K1 split and launch form with. k1_vars() holds the environment's; k1_split_test
// passes its own.
struct K1Vars
{
    std::optional<std::string> split;                 // GR8_K1_SPLIT: a KS1,WG,NS2 triple or a table (k1_split_env)
    std::optional<std::vector<int64_t>> m1, m2, m4;   // GR8_K1_SPLIT_M1 / _M2 / _M4: KS1,WG,NS2 at 1, 2-3, 4+ rows
    bool w2all = false;                               // GR8_TR3_W2ALL
    bool policy = true;                               // GR8_K1_FUSE_POLICY
    int64_t tlbw_kb = 0;                              // GR8_K1_TLBW
};
inline const K1Vars& k1_vars()
{
    static const K1Vars v{knob::k1_split(), knob::k1_split_m1(), knob::k1_split_m2(), knob::k1_split_m4(),
                          knob::tr3_w2all(), knob::k1_fuse_policy(), knob::k1_tlbw()};
    return v;
}
// W1b (TR3_XCOMP builds): NS2 = 2 at 2-3 rows only for layers with 2-bit routed units (k2); every other layer, and
// every layer of a default build, keeps the release split (NS2 = 8). TP3-specific tuning (window1 microbench, K2).
inline K1Split k1_split(int M, int k2 = 0, const K1Vars& v = k1_vars())
{
    K1Split s = M == 1 ? K1Split{4, 1, 2, 8, 24} : M <= 3 ? K1Split{1, 2, TR3_XCOMP && k2 ? 2 : 8, 8, 16} : K1Split{4, 2, 2, 8, 24};
#if TR3_W2SPLIT
    // Window2 winner (single-GB10 harness, K2 layers): 256-thread fc1 CTAs with the same k ranges (KS1 x2, WG 1) at M > 1.
    // Baked, no env (harness K1_KW). NS2 = 2 at M 2..3 is the W1b rule above (k2 layers). Non-k2 layers keep release.
    if (k2 && M > 1 && s.WG == 2) { s.KS1 *= 2; s.WG = 1; }
#endif
    // GR8_TR3_W2ALL=1: the same window2 rule on every MoE layer, not only k2 layers (A/B, default 0 = the rule above).
    // Same k ranges and partial order, so the same bits; only the CTA shape changes (S2 c4 runs class 3, s2_batch.h).
    if (v.w2all && M > 1 && s.WG == 2) { s.KS1 *= 2; s.WG = 1; }
    // a per-M list sets its leading fields, as many as it has
    if (const auto& m = M == 1 ? v.m1 : M <= 3 ? v.m2 : v.m4)
    {
        int* f[] = {&s.KS1, &s.WG, &s.NS2};
        for (size_t i = 0; i < m->size() && i < 3; ++i) *f[i] = static_cast<int>((*m)[i]);
    }
    else if (v.split && !strpbrk(v.split->c_str(), ":="))   // "KS1,WG,NS2"; a table: k1_split_env
        sscanf(v.split->c_str(), "%d,%d,%d", &s.KS1, &s.WG, &s.NS2);
    return s;
}
// The fused path's 512-thread CTAs: the fc1 split (KS1, WG) becomes (KS1*WG/2, 2), which keeps every k range only
// where KS1 x WG is 2 or more. KS1 x WG = 1 (e.g. GR8_K1_SPLIT_M1=1,1,2) would give KS1 = 0: no fc1 items, wrong output.
inline const char* k1_fuse_split(K1Split& s)
{
    if (s.KS1 * s.WG < 2) return "GR8_K1_SPLIT: KS1 x WG must be 2 or more with fused fc1 / fc2 (GR8_FUSE=1|2); set GR8_FUSE=0";
    s.KS1 = s.KS1 * s.WG / 2;
    s.WG = 2;
    return nullptr;
}
constexpr K1Split K1_DENSE_SPLIT = {4, 2, 1, 8, 24};   // dense layers 0..2: only WG, s_ks, s_ns2 matter. Not tuned.

// GR8_K1_SPLIT (A/B, exact): per step row count M, the fc1 CTA shape KS1 x WG and / or the routed fc2 n-split NS2 of
// the trellis-shared MoE layers, "M:KS1xWG/NS2" entries, M a row count or a range a-b, either part optional:
// "3:2x1,1:/4,4-32:/4" = fc1 2x1 at 3 rows and ns2=4 at 1 and 4+ rows. Same bytes at any entry:
// an fc1 shape is taken only where KS1 * WG equals the split's (partial p = h * WG + q covers the same k range and fc2
// sums the same partials in the same order, tr3.cuh); a z tile is one warp's sum over its block's 8 k-tiles at any NS2
// (tr3_fc2_body). KS1, WG and NS2 are powers of two: the K1 kernels split a unit index with shifts by __ffs(KS1),
// __ffs(WG) and __ffs(NS2) (k1.cuh, tr3.cuh), so NS2 = 3 / 6 / 12 / 24 / 48, which divide 384, would pick wrong units.
// M is the step's rows, also for an S2 batched step (its class keeps the partial count). The value is the table form
// only (with ':' or '='); k1_split reads the "KS1,WG,NS2" triple form of the same variable and skips a table (#155).
// A table and a GR8_K1_SPLIT_M1 / _M2 / _M4 triple together are refused: the table's fc1 entries are checked against
// the split k1_split returns, which those triples change. Read once per process from vars (the first call's), or from
// set at each call that passes it (k1_split_test passes its own tables).
struct K1SplitEnv
{
    signed char ks1[G6_MX + 1] = {}, wg[G6_MX + 1] = {}, ns2[G6_MX + 1] = {};
    const char* err = nullptr;
};
inline const K1SplitEnv& k1_split_env(const char* set = nullptr, const K1Vars& vars = k1_vars())
{
    static K1SplitEnv t;
    static bool done = false;
    if (done && !set) return t;
    done = true;
    t = K1SplitEnv();
    const char* v = set ? set : vars.split ? vars.split->c_str() : nullptr;
    if (v && !strpbrk(v, ":=")) v = nullptr;    // the "KS1,WG,NS2" triple form: k1_split's, not a table
    // a number: at least one digit, no sign, consumed; false if there is none
    auto num = [](const char*& q, long& x) {
        if (*q < '0' || *q > '9') return false;
        char* e;
        x = strtol(q, &e, 10);
        q = e;
        return x < 1000000;
    };
    auto pow2 = [](long x) { return x >= 1 && (x & (x - 1)) == 0; };
    for (const char* p = v; p && *p;)
    {
        const char* q = p;
        long a = 0, b = 0, ks = 0, wg = 0, ns = 0;
        bool has_ks = false, has_ns = false;
        if (!num(q, a) || (b = a, *q == '-' && (++q, !num(q, b))) || (*q != ':' && *q != '=') || a < 1 || b < a || b > G6_MX)
        { t.err = "GR8_K1_SPLIT: entries are M:KS1xWG/NS2 or a-b:..., M in 1..G6_MX"; break; }
        ++q;
        if (*q != '/')
        {
            has_ks = true;
            if (!num(q, ks) || *q++ != 'x' || !num(q, wg)) { t.err = "GR8_K1_SPLIT: fc1 shape is KS1xWG (two numbers)"; break; }
        }
        if (*q == '/')
        {
            ++q;
            has_ns = true;
            if (!num(q, ns)) { t.err = "GR8_K1_SPLIT: /NS2 needs a number"; break; }
        }
        if (*q && *q != ',') { t.err = "GR8_K1_SPLIT: entries are separated by ','"; break; }
        if (has_ks && (!pow2(ks) || ks > 16 || KSH % ks || (wg != 1 && wg != 2 && wg != 4) || (KSH / ks) % (8 * wg)))
        { t.err = "GR8_K1_SPLIT: KS1 must be 1, 2, 4, 8 or 16 and divide KSH into a multiple of 8 x WG k16 steps, WG 1, 2 or 4"; break; }
        if (has_ns && (!pow2(ns) || ns > 48 || KSH % ns)) { t.err = "GR8_K1_SPLIT: NS2 must be a power of two that divides KSH (1..32)"; break; }
        if (!has_ks && !has_ns) { t.err = "GR8_K1_SPLIT: an entry sets KS1xWG, /NS2 or both"; break; }
        for (long m = a; m <= b; ++m)
        {
            if (has_ks) { t.ks1[m] = static_cast<signed char>(ks); t.wg[m] = static_cast<signed char>(wg); }
            if (has_ns) t.ns2[m] = static_cast<signed char>(ns);
        }
        p = *q ? q + 1 : q;
        if (!*p && *q) { t.err = "GR8_K1_SPLIT: a trailing ','"; break; }
    }
    if (!t.err && v && *v && (vars.m1 || vars.m2 || vars.m4))
        t.err = "GR8_K1_SPLIT: a table with a GR8_K1_SPLIT_M1 / _M2 / _M4 triple; set one of them";
    if (v && *v && !set) fprintf(stderr, "# GR8_K1_SPLIT=%s%s%s\n", v, t.err ? ": " : "", t.err ? t.err : "");
    return t;
}

// Can the TR3 K1 kernels run split s (after the fused remap)? They split unit indices with shifts by __ffs(KS1),
// __ffs(WG), __ffs(NS2) (k1.cuh, tr3.cuh: powers of two only), keep KS1 x WG fc1 partials per (block, matrix) in gpart
// (GPMAX), give each warp group whole groups of 8 k16 steps (the prologue's 128-column blocks, the wide loads), run
// 256 x WG threads per fc1 CTA (WG <= 4), and the fused form runs 512-thread CTAs (WG = 2). Every K1 split of a TR3
// layer passes here at bind, whatever set it (release, GR8_K1_SPLIT triple, GR8_K1_SPLIT_M*, table, GR8_FUSE remap):
// before #136 the kernels divided, so a triple such as 3,1,2 ran; since then it would read the wrong units.
inline const char* k1_split_check(const K1Split& s, int fuse)
{
    auto pow2 = [](int x) { return x >= 1 && (x & (x - 1)) == 0; };
    if (!pow2(s.KS1) || !pow2(s.WG) || !pow2(s.NS2)) return "K1 split: KS1, WG and NS2 must be powers of two (GR8_K1_SPLIT*)";
    if (s.WG > 4 || s.KS1 * s.WG > GPMAX) return "K1 split: WG <= 4 and KS1 x WG <= 16 (GR8_K1_SPLIT*)";
    if (KSH % s.KS1 || (KSH / s.KS1) % (8 * s.WG)) return "K1 split: KS1 x WG must split KSH into groups of 8 k16 steps (GR8_K1_SPLIT*)";
    if (KSH % s.NS2 || s.NS2 > 48) return "K1 split: NS2 must divide KSH (GR8_K1_SPLIT*)";
    if (fuse && s.WG != 2) return "K1 split: the fused form runs WG = 2";
    return nullptr;
}
// The K1 split of a TR3 MoE layer bound at M rows (split_m: the S2 row class, 0 = M): the release split (k1_split, with
// its environment triples), the GR8_K1_SPLIT table (trellis-shared layers, sh), the fused remap (fuse 1 / 2), checked.
// An fc1 table entry whose KS1 x WG is not the split's fails the bind at split_m 0; under an S2 class (split_m) whose
// partial count differs from the M-row step's, the class's shape stays (exact either way). make_k1 and k1_split_test.
inline const char* k1_bind_split(int M, int split_m, int k2, bool sh, int fuse, K1Split& s, const K1Vars& v = k1_vars())
{
    s = k1_split(split_m ? split_m : M, k2, v);
    if (sh)
    {
        const K1SplitEnv& o = k1_split_env(nullptr, v);
        if (o.err) return o.err;
        if (o.ks1[M] && o.ks1[M] * o.wg[M] == s.KS1 * s.WG) { s.KS1 = o.ks1[M]; s.WG = o.wg[M]; }
        else if (o.ks1[M] && !split_m) return "GR8_K1_SPLIT: an fc1 entry's KS1 x WG is not the row count's own (it would change the sums)";
        if (o.ns2[M]) s.NS2 = o.ns2[M];
    }
    if (fuse)                                              // 512-thread CTAs; same k ranges, same partial order (k1.cuh)
        if (const char* e = k1_fuse_split(s)) return e;
    // fuse = 2: where fc1 sums 2 k partials (M = 2, 3) split it in 4 (KS1 = 2). Half the fc1 shared memory per CTA;
    // NOT the bytes of fuse = 0 / 1 there: the fp32 fc1 sums are grouped differently.
    if (fuse == 2 && s.KS1 == 1) s.KS1 = 2;
    return k1_split_check(s, fuse);
}

// The route plan of the call (glue::RoutePlan or any struct with the same members), device memory.
struct PlanPtrs
{
    const int* n_slots = nullptr;
    const int* slot_expert = nullptr;
    const int* slot_mask = nullptr;
    const float* slot_w = nullptr;
    const int* slot_tok = nullptr;
    const int* tok_slot = nullptr;
    const int* tok_col = nullptr;
    const float* tok_w = nullptr;
};
template <class P> inline PlanPtrs plan_ptrs(const P* p)
{
    PlanPtrs q;
    q.n_slots = &p->n_slots; q.slot_expert = p->slot_expert; q.slot_mask = p->slot_mask;
    q.slot_w = &p->slot_w[0][0]; q.slot_tok = &p->slot_tok[0][0]; q.tok_slot = &p->tok_slot[0][0]; q.tok_col = &p->tok_col[0][0]; q.tok_w = &p->tok_w[0][0];
    return q;
}

// x2 = mlp_norm output fp16 [8][6144], xf_x2 = its fp16 fragment table, out = [8][6144] (BF16 bits if out_bf16).
inline const char* make_k1(const LayerTensors& T, int M, const Scratch& sc, const __half* x2, const u32* xf_x2,
                           const PlanPtrs& plan, void* out, int out_bf16, K1& k, Tensor* sh_out, int fuse = 0, int split_m = 0,
                           const K1Vars& v = k1_vars())
{
    k = K1();
    const bool moe = T.t[T_TR3_TAB].p != nullptr;
    const bool sh = moe && T.sh_trellis;                                 // shared expert = trellis row 256
    const bool mx = moe && !sh && !T.t[T_S_FC1].p && T.t[T_S_GATE_MX].p; // shared expert in MXFP8 records (draft layer)
    const bool di8 = !moe && !T.t[T_D_FC1].p && T.t[T_D_GATE_I8].p;      // dense MLP in native exlr8 int8 gG records
    static const Tensor none;
    const Tensor& f1 = sh ? none : T.t[di8 ? T_D_GATE_I8 : mx ? T_S_GATE_MX : moe ? T_S_FC1 : T_D_FC1];
    const Tensor& f2 = sh ? none : T.t[di8 ? T_D_DOWN_I8 : mx ? T_S_DOWN_MX : moe ? T_S_FC2 : T_D_FC2];
    const Tensor& fu = T.t[di8 ? T_D_UP_I8 : T_S_UP_MX];
    if (sh) { if (sh_out) sh_out[0] = sh_out[1] = sh_out[2] = none; }
    else if (!f1.p || !f2.p || ((mx || di8) && !fu.p))
        return di8 ? "dense MLP with dense.gate.i8.gv but without dense.up.i8.gv / dense.down.i8.gv"
             : mx ? "MoE layer with shared.gate.mx.gv but without shared.up.mx.gv / shared.down.mx.gv"
             : moe ? "MoE layer with neither shared.gptq.fc1/fc2 nor shared.gate/up/down.mx.gv" : "layer has neither tr3.table nor dense MLP records";
    if (!sh && sh_out) { sh_out[0] = f1; sh_out[1] = fu; sh_out[2] = f2; }
    const int s_nch = sh ? 0 : static_cast<int>(f1.shape[0]);
    int s_i8_fc1 = 0, s_i8_fc2 = 0;
    if (sh) {}
    else if (di8)
    {
        s_i8_fc1 = int8_grp_of_bytes(f1.shape[2]);
        const int grp_u = int8_grp_of_bytes(fu.shape[2]);
        s_i8_fc2 = int8_grp_of_bytes(f2.shape[2]);
        if (!s_i8_fc1 || s_i8_fc1 != grp_u || !s_i8_fc2 || f1.nd != 3 || fu.nd != 3 || f2.nd != 3 ||
            f1.shape[1] != KSH / s_i8_fc1 || fu.shape[0] != s_nch || fu.shape[1] != KSH / s_i8_fc1 ||
            f2.shape[0] != KSH || (s_nch % s_i8_fc2) != 0 || f2.shape[1] != s_nch / s_i8_fc2 || s_nch * 16 > SACTW)
            return "dense int8 gG MLP records do not match gate, up [I/16][HID/G][GR] + down [HID/16][I/G][GR]";
    }
    else if (mx)
    {
        if (f1.nd != 3 || f1.shape[1] != HID / 32 || f1.shape[2] != 528 || fu.nd != 3 || fu.shape[0] != s_nch || fu.shape[1] != HID / 32 ||
            fu.shape[2] != 528 || f2.nd != 3 || f2.shape[0] != KSH || f2.shape[1] * 2 != s_nch || f2.shape[2] != 528 || s_nch * 16 > SACTW)
            return "shared MXFP8 records are not gate, up [I/16][192][528] + down [384][I/32][528] with I <= SACTW";
    }
    else if (f1.nd != 3 || f1.shape[1] != HID / 32 || f1.shape[2] != 576 || f2.nd != 3 || f2.shape[0] != KSH || f2.shape[1] * 2 != s_nch ||
             f2.shape[2] != 288 || s_nch * 16 > SACTW)
        return "shared / dense MLP records are not [I/16][192][576] + [384][I/32][288] with I <= SACTW";
    if (M < 1 || M > G6_MX) return "M must be 1..G6_MX (8, or 32 under DEC_S2)";
    // split_m (S2 design 2.1): the split of a split_m-row step (a session's row class) at any M
    K1Split s = K1_DENSE_SPLIT;
    // exlr8 v2 layers (2-bit units or the trellis shared expert) choose fused or separate fc1 / fc2 launches from a
    // table timed on GB10 (TP4 rank 0, MoE step, GR8_FUSE=1 only). Separate wins at 2 rows for every layer (3-7.5%), and
    // at 3+ rows when 2-bit units are at least half the bytes (5-11%). Fused wins at 1 row (1-3%) and for mostly 3/4-bit
    // layers at 5-8 rows (3-5%). TR3 and v1 layers keep GR8_FUSE as given. GR8_K1_FUSE_POLICY=0: A/B runs only.
    const int rows = split_m ? split_m : M;
    // Apply fuse policy before fuse_w4 so M >= 2 with trellis shared expert keeps fuse = 0,
    // preserving GR8_ROUTE_OVL=1 (shared-expert side stream) and separate fc1/fc2 launches.
    if (v.policy && fuse == 1 && moe && (T.k2 || T.sh_trellis) && (rows == 2 || (rows >= 3 && T.k2 && T.k2_pct >= 50))) fuse = 0;
    // 16+ rows in the step (S2 batches; split_m keeps rows at the session's class): separate launches, 2-3.5% faster at
    // 24-32 rows (row_budget_test --time-v2, GB10 2200 MHz: M=24 1551 vs 1577 us, M=32 1752 vs 1812 us)
    if (v.policy && fuse == 1 && moe && T.sh_trellis && M >= 2) fuse = 0;
    // GR8_TR3_WIDE4=1 per-M fused dispatch (bit-exact KS1*WG partial count; works with GR8_TR3_W2ALL=1
    // because fuse_w4 already runs WG=1 with identical KS1*WG partial counts to w2all).
    int fuse_w4 = 0;
    if (fuse == 1 && moe && sh && T.e4m3 && !T.k2 && T.fc1_wide4 == 1 && T.fc2_wide4 == 1 &&
        (!T.k3 || (T.fc1_wide && T.fc2_wide)) && !v.split && !v.m1 && !v.m2 && !v.m4)
    {
        if constexpr (g6nr::EB == 4)
        {
            const int ks1 = (rows == 1) ? 4 : (rows <= 3) ? 2 : 8;
            const int s_ns2 = (rows >= 2 && rows <= 3) ? 16 : 24;
            const int ns2 = (!T.k3 && M <= 3) ? 4 : 2;
            if (!T.k3)
            {
                if (M == 1) { fuse_w4 = 1; s = K1Split{ks1, 1, 4, 8, 24}; }
                else if (M == 2) { fuse_w4 = 2; s = K1Split{ks1, 1, 4, 8, s_ns2}; }
                else if (M <= 8) { fuse_w4 = 3; s = K1Split{ks1, 1, ns2, 8, s_ns2}; }
                else { fuse_w4 = 6; s = K1Split{ks1, 1, 2, 8, s_ns2}; }
            }
            else
            {
                if (M <= 8) { fuse_w4 = 4; s = K1Split{ks1, 1, 2, 8, s_ns2}; }
                else { fuse_w4 = 7; s = K1Split{ks1, 1, 2, 8, s_ns2}; }
            }
        }
        else if constexpr (g6nr::EB == 3)
        {
            if (!T.k3 && (!split_m || split_m == M) && !v.w2all)
            {
                if (M == 4 || M == 8) { fuse_w4 = 5; s = K1Split{4, 2, 2, 8, 24}; }
                else if (M == 16) { fuse_w4 = 6; s = K1Split{8, 1, 2, 8, 24}; }
            }
        }
    }
    if (!fuse_w4)
    {
        if (moe)
        {
            if (const char* e = k1_bind_split(M, split_m, T.k2, sh, fuse, s, v)) return e;
        }
        else if (di8) fuse = 0;
        else if (fuse)                                         // dense layers: the fused remap of K1_DENSE_SPLIT (4 x 2)
            if (const char* e = k1_fuse_split(s)) return e;
    }
    // the shared / dense fc2 gives each of its s_ns2 CTAs KSH / s_ns2 n-tiles: a remainder would stay unwritten
    // (KSH 256 with s_ns2 24 leaves columns 3840..4095)
    if (!sh && (s.s_ns2 < 1 || KSH % s.s_ns2)) return "K1 split: s_ns2 must divide KSH (shared / dense MLP fc2)";
    const int w1 = 8 * s.WG;

    K1Args& a = k.a;
    memset(&a, 0, sizeof a);
    a.x = x2; a.xfrag = xf_x2;
    a.ctl = sc.ctl; a.n_plans = 1; a.M = M;
    a.B = g6nr::EB; a.KS1 = s.KS1; a.WG = s.WG; a.NS2 = s.NS2;
    // GR8_K1_TLBW = granule in KB, a power of 2 (A/B, no output change): fc1 prefetches the routed slots' weight
    // translations into L2 at that granule (k1.cuh k1_tlbw); 64 / 2048 = the GPU's big / huge page. 0 = off.
    // A value that is not a power of two fails the bind.
    if (v.tlbw_kb & (v.tlbw_kb - 1)) return "GR8_K1_TLBW must be a power of 2 KB (1 .. 1048576)";
    if (moe && v.tlbw_kb) a.tlbw = 10 + __builtin_ctzl(static_cast<unsigned long>(v.tlbw_kb));
    if (di8) { while (s.s_ks > 1 && (KSH / s_i8_fc1) % s.s_ks) s.s_ks >>= 1; }
    a.s_fc1 = static_cast<const uint8_t*>(f1.p); a.s_fc2 = static_cast<const uint8_t*>(f2.p);
    a.s_up = (mx || di8) ? static_cast<const uint8_t*>(fu.p) : nullptr; a.s_mx = mx;
    a.s_i8_fc1 = s_i8_fc1; a.s_i8_fc2 = s_i8_fc2;
    a.s_nch = s_nch; a.s_ks = s.s_ks; a.s_cw = w1 / s.s_ks; a.s_ns2 = s.s_ns2;
    a.gpart = sc.gpart; a.z = sc.z; a.act = sc.act; a.ypart = sc.ypart; a.fctl = sc.fctl;
    a.smax = sc.smax; a.ysh = sc.ysh;
    if (M > sc.rows) return "M exceeds the row limit the scratch block was laid out for";
    a.out = static_cast<__half*>(out); a.out_bf16 = out_bf16;
    if (moe)
    {
        const Tensor &tab = T.t[T_TR3_TAB], &v1 = T.t[T_TR3_V1], &v2 = T.t[T_TR3_V2], &v3 = T.t[T_TR3_V3];
        const Tensor &sg = T.t[T_TR3_SG], &v1b = T.t[T_TR3_V1B], &v3b = T.t[T_TR3_V3B];
        const bool bsf = v1b.p != nullptr;           // block-scale hidden-side vectors (exlr8 v2 with the trellis shared expert)
        if ((!T.ptab && (!T.t[T_TR3_FC1].p || !T.t[T_TR3_FC2].p)) || !v2.p || (bsf ? !sg.p || !v3b.p : !v1.p || !v3.p))
            return "MoE layer without tr3.fc1/fc2/v2 and v1/v3 (or sg/v1b/v3b)";
        const long long rows = v2.shape[0];
        if (tab.nd != 2 || tab.shape[1] != 6 || v2.nd != 3 || v2.shape[1] != 3 || v2.shape[2] != 128 ||
            (bsf ? sg.nd != 2 || sg.shape[0] != 2 || sg.shape[1] != HID || v1b.nd != 3 || v1b.shape[0] != rows || v1b.shape[1] != 2 ||
                       v1b.shape[2] != HID / 128 || v3b.nd != 2 || v3b.shape[0] != rows || v3b.shape[1] != HID / 128
                 : v1.nd != 3 || v1.shape[1] != 2 || v1.shape[2] != HID || v3.nd != 2 || v3.shape[1] != HID || v1.shape[0] != rows ||
                       v3.shape[0] != rows))
            return "tr3 table / v1 / v2 / v3 (or sg / v1b / v3b) shapes do not match the pack layout";
        for (int i = T_TR3_FC1; i <= T_TR3_V3; ++i)
            if (T.t[i].p && T.t[i].fmt != tab.fmt) return "tr3.* tensors of one layer carry different expert formats";
        if (bsf != sh) return "block-scale hidden-side vectors (tr3.sg / v1b / v3b) go with the trellis shared expert, and only with it";
        const Tensor& km = T.t[T_TR3_KMIX];
        if (km.p && (km.nd != 1 || km.shape[0] != tab.shape[0])) return "tr3.kmix is not one entry per tr3.table row";
        k.e4 = T.e4m3;
        k.cb = T.cb;
        if (!tr3_cb_built(k.cb)) return "the layer's codebook is not in this build (G6_TR3_CBS)";
        if (k.cb != TR3_MCG && !sh) return "codebooks other than mcg run on exlr8 v2 layers with the trellis shared expert only";
        k.k2 = sh ? (T.k2 || T.k3) : T.k2;
        k.sh = sh;
        if (sh && !k.e4) return "trellis shared expert in a layer that is not exlr8-e4m3";
        if (sh && T.t[T_TR3_TAB].shape[0] != geom::NEXP + 1) return "trellis shared expert without tr3.table row NEXP";
        a.sh_e = geom::NEXP;
        if (!plan.n_slots || !plan.slot_expert || !plan.slot_mask || !plan.slot_w || !plan.slot_tok || !plan.tok_slot || !plan.tok_col || !plan.tok_w) return "MoE layer needs the route plan";
        a.n_slots = M * 8;
        // routed slots, then the trellis shared expert's (one per 8 rows): scratch_smax leaves room for both
        if (a.n_slots + (sh ? g6mx::tiles(M) : 0) > sc.smax) return "the scratch block has too few K1 slots for M rows";
        a.n_slots_dev = plan.n_slots;
        a.slot_expert = plan.slot_expert; a.slot_mask = plan.slot_mask; a.slot_w = plan.slot_w; a.slot_tok = plan.slot_tok;
        a.tok_slot = plan.tok_slot; a.tok_col = plan.tok_col; a.tok_w = plan.tok_w;
        a.t_tab = static_cast<const long long*>(tab.p);
        a.t_kmix = static_cast<const long long*>(km.p);
        a.t_sg = static_cast<const __half*>(sg.p); a.t_v1b = static_cast<const __half*>(v1b.p); a.t_v3b = static_cast<const __half*>(v3b.p);
        a.t_fc1 = static_cast<const uint8_t*>(T.t[T_TR3_FC1].p); a.t_fc2 = static_cast<const uint8_t*>(T.t[T_TR3_FC2].p);
        a.t_wide = T.fc1_wide; a.t_wide2 = T.fc2_wide;
        a.t_ptab = T.ptab;
        a.t_wide4 = T.fc1_wide4; a.t_wide42 = T.fc2_wide4;
        a.t_v1 = static_cast<const __half*>(v1.p); a.t_v2 = static_cast<const __half*>(v2.p); a.t_v3 = static_cast<const __half*>(v3.p);
    }
    else
    {
        a.n_slots = 0;
        a.n_slots_dev = sc.ctl + 3;       // a zero; never read (no routed CTAs)
        a.s_direct = 1;
        k.dense = 1;
    }
    const int sh1 = sh ? 0 : (s_nch + a.s_cw - 1) / a.s_cw;
    const int nsh = sh ? g6mx::tiles(M) : 0;        // trellis shared-expert slots (k1.cuh k1_nsh)
    k.g1 = (a.n_slots + nsh) * a.B * 2 * a.KS1 + sh1; k.b1 = 256 * s.WG;
    // TR3_XCOMP (W1b): compact x table only for separate fc1 launches at M <= 3 (the step M, not split_m: an S2
    // step of 8 rows in the 2-3 row class has KS1 = 1 and 8 * (384 * 16 + 8) * 2 = 98432 B > the KSH * 256 = 98304 B
    // attribute -> invalid argument at launch, the bin-w1 crash). The fused kernels keep the fragment table.
    // M <= 3 is one row tile, and column c of a slot is token c there (glue.cuh RoutePlan), so the table's rows are columns.
    a.xc = (TR3_XCOMP && !fuse && M <= 3) ? 1 : 0;
    const int nt_max = (moe && M > 8) ? (g6mx::tiles(M) < 4 ? g6mx::tiles(M) : 4) : 1;
    const int ksu = KSH / a.KS1, ksteps = ksu / a.WG;
    const int csteps = (a.WG == 4) ? 8 : (a.WG == 2 ? (ksteps < 24 ? ksteps : 24) : (ksteps < 48 ? ksteps : 48));
    const size_t sm1_nt = nt_max > 1 ? static_cast<size_t>(nt_max) * a.WG * csteps * 256 : 0;
    const size_t sm2_nt = nt_max > 1 ? static_cast<size_t>(nt_max) * 2048 + 4096 : 6144;
    k.sm1 = a.xc ? static_cast<size_t>(M) * (KSH / a.KS1 * 16 + 8) * 2 : static_cast<size_t>(KSH / a.KS1) * 256;
    if (k.sm1 < sm1_nt) k.sm1 = sm1_nt;
    if (k.sm1 < static_cast<size_t>(w1) * 1024 * g6mx::tiles(M)) k.sm1 = static_cast<size_t>(w1) * 1024 * g6mx::tiles(M);   // fc1 k-part sums, one 1 KB slab per warp and row tile
    k.g2 = (a.n_slots + nsh) * a.B * a.NS2 + (sh ? 0 : a.s_ns2); k.b2 = 512;
    // shared fc2: B tables of s_ntp row tiles in smem per pass over the weight stream (1 at M <= 8: sm2 as before)
    const int s_tab = (s_nch < 8 ? 8 : s_nch) * 256, ntot = g6mx::tiles(M);
    const int fit = KSH * 256 / s_tab;
    a.s_ntp = ntot < fit ? ntot : (fit < 1 ? 1 : fit);
    k.sm2 = static_cast<size_t>(s_tab) * a.s_ntp;
    if (k.sm2 < sm2_nt) k.sm2 = sm2_nt;
    k.g3 = M * geom::HB; k.b3 = sh ? 288 : 256;            // SH: 8 routed warps + warp 8 for the trellis shared expert
    if (fuse_w4)
    {
        const bool use_xc = (M <= 8);
        size_t sm1_w4 = use_xc ? static_cast<size_t>(M) * (static_cast<size_t>(KSH / a.KS1) * 16 + 8) * 2
                               : static_cast<size_t>(KSH / a.KS1) * 256;
        if (sm1_w4 < sm1_nt) sm1_w4 = sm1_nt;
        k.fuse = fuse;
        k.fuse_w4 = fuse_w4;
        k.smf = sm1_w4 > sm2_nt ? sm1_w4 : sm2_nt;
        k.gf = k1_fused_w4_grid(fuse_w4, k.g1 + k.g2, k.smf, k.cb);
        if (!k.gf) return "fused K1 wide4 launch: no resident CTA at its shared memory size";
    }
    else if (fuse)
    {
        k.fuse = fuse;
        k.smf = k.sm1 > k.sm2 ? k.sm1 : k.sm2;
        k.gf = k1_fused_grid(k.g1 + k.g2, k.smf, k.e4, k.k2, k.sh, k.cb);
        if (!k.gf) return "fused K1 launch: no resident CTA at its shared memory size";
    }
    k.on = 1;
    return nullptr;
}

// ------------------------------------------------------------------------------------------ fabric partial
// Device staging [M][6144] BF16 -> fabric send slot (pinned host memory) with 16-byte stores from one CTA:
// the producers (K1 finalize, dense fc2, o_proj) store 2 or 8 bytes per thread from thousands of threads, which is
// the access pattern measured as slow on pinned memory. Point io.attn_part / io.mlp_part at
// Scratch::part[0] / part[1] and copy with this; or point them at the send slot and skip it. grid 1 (M <= 8) or 16 CTAs, block 128.
struct Put { const uint4* src; uint4* dst; int n16; };      // n16 = M * 6144 * 2 / 16
__global__ void __launch_bounds__(128) k_put_partial(Put a)
{
    for (int i = blockIdx.x * 128 + threadIdx.x; i < a.n16; i += gridDim.x * 128) a.dst[i] = a.src[i];
}
inline void put_partial(const uint16_t* staging, void* send_slot, int M, cudaStream_t st)
{
    const Put a = {reinterpret_cast<const uint4*>(staging), static_cast<uint4*>(send_slot), M * (HID * 2 / 16)};
    k_put_partial<<<M <= 8 ? 1 : 16, 128, 0, st>>>(a);
}

// ------------------------------------------------------------------------------------------ one layer of one rank
struct Io                             // step buffers of one rank; device memory (attn_part / mlp_part: see put_partial)
{
    const __half* x = nullptr;        // in  [8][6144] attn_norm output
    __half* q_a = nullptr;            // out [8][2048]
    const __half* q_a_n = nullptr;    // in  [8][2048] q_a_norm output
    __half* kv_a = nullptr;           // out [8][576]
    __half* q_b = nullptr;            // out [8][H*256]
    __half* idx_q = nullptr;          // out [8][4096]   idx.wq_b   (indexer layers)
    __half* idx_k = nullptr;          // out [8][128]    idx.wk
    __half* idx_w = nullptr;          // out [8][32]     idx.weights_proj
    const __half* attn = nullptr;     // in  [M][H*256] attention output, contiguous rows
    void* attn_part = nullptr;        // out [8][6144] BF16   o_proj partial
    const __half* x2 = nullptr;       // in  [8][6144] mlp_norm output
    float* logits = nullptr;          // out [8][256] fp32 router logits (MoE layers)
    PlanPtrs plan;                    // in  route plan written by glue::k_router_plan (MoE layers)
    void* mlp_part = nullptr;         // out [8][6144] BF16   MLP partial
};

struct Layer
{
    int M = 0, moe = 0, indexer = 0, heads = 0;
    int w8 = 0;                       // bit 0: q_a, bit 1: o_proj, bit 2: shared expert run from MXFP8 records (draft layer: 7)
    Xfrag xf_x, xf_qa, xf_attn, xf_x2;
    Gv q_a, kv_a, q_b, idx_q, idx_k, idx_w, o_proj, router;
#if G6_MODEL_FLASH
    Gv idx_g;                         // Flash DSA: x @ index_kpool_compress_gate^T (runtime/flash_dsa.cuh)
#endif
    GvMulti x_in;                     // q_a, kv_a, idx_k, idx_w as one launch (n = 0: one launch each)
    GvMulti x_rest;                   // GR8_QA_SPLIT=2 only: kv_a, idx_k, idx_w (full) as one launch after the q_a slice
    K1 k1;
    Tensor sh[3];                     // the K1's shared / dense MLP records (fc1 or gate, up, fc2 or down), for warm_mlp
    const void* shw = nullptr;        // trellis shared expert: its fc1 tiles (tr3.table row 256) and their bytes,
    size_t shw_bytes = 0;             // for warm_mlp in place of sh[]
    const uint8_t* shw_piece[g6nr::EB] = {};   // the same through a piece table (LayerTensors::ptab): row 256's fc1 slabs,
    size_t shw_piece_bytes[g6nr::EB] = {};     // one per block (shw is null then)
    int shw_pieces = 0;
    // dense trellis matrices (dtr.cuh). make_layer binds them where the layer has them, and leaves q_b, o_proj and the
    // dense MLP's K1 off there. launch_q_b / launch_o_proj / launch_mlp run whichever is on.
    dtr::Gemv q_b_t, o_proj_t, glu_t, down_t;
};

// The host copies of row NEXP's fc1 slabs (Layer::shw_piece, for warm_mlp and l2pf::plan_layer), read back from the
// layer's piece table (LayerTensors::ptab). make_layer calls it once; call it again after a ptab::set on row NEXP, or
// warm_mlp and l2pf keep warming the old slabs. Synchronous (one D2H copy of 2 x EB pointers).
inline const char* refresh_shared_pieces(const LayerTensors& T, Layer& L)
{
    if (!T.ptab || !T.sh_trellis) { L.shw_pieces = 0; return nullptr; }
    const int nb = static_cast<int>(T.sh_tr[3]);
    if (nb < 0 || nb > g6nr::EB) return "refresh_shared_pieces: row NEXP has more blocks than EB";
    const uint8_t* ent[2 * g6nr::EB];
    if (nb && cudaMemcpy(ent, T.ptab + static_cast<size_t>(geom::NEXP) * g6nr::EB * 2, sizeof(void*) * 2 * nb, cudaMemcpyDeviceToHost) != cudaSuccess)
        return "refresh_shared_pieces: cannot read the piece table";
    L.shw_pieces = nb;
    for (int b = 0; b < nb; ++b)
    {
        L.shw_piece[b] = ent[2 * b];
        L.shw_piece_bytes[b] = tr3_piece_fc1_bytes(T.sh_kmix, T.sh_tr, b);
    }
    return nullptr;
}

inline void launch_q_b(const Layer& L, cudaStream_t st) { launch(L.q_b, st); dtr::launch(L.q_b_t, st); }
inline void launch_o_proj(const Layer& L, cudaStream_t st) { launch(L.o_proj, st); dtr::launch(L.o_proj_t, st); }
// ovl: GR8_ROUTE_OVL, k1_ovl_fork ran before the router (k1_ovl_on): launch_k1_ovl in place of launch_k1
inline void launch_mlp(const Layer& L, cudaStream_t st, const K1Ovl* ovl = nullptr)
{
    if (ovl) launch_k1_ovl(L.k1, *ovl, st);
    else launch_k1(L.k1, st);
    dtr::launch(L.glu_t, st);
    dtr::launch(L.down_t, st);
}
#ifdef DEC_SLOT
// the send slots of the layer's two partials: attention (o_proj) and MLP (K1 finalize / dense fc2 / trellis down)
inline void set_slots(Layer& L, const dslot::Slot& attn, const dslot::Slot& mlp)
{
    L.o_proj.slot = attn; L.o_proj_t.a.slot = attn;
    L.k1.a.slot = mlp; L.down_t.a.slot = mlp;
}
#endif

// ---------------------------------------------------------------------------------------------- L2 warm-up
// launch_warm (common.cuh) on a binding's weights: loads only, results dropped, no output changes. Launched on the
// step's stream just before a k_wait_peers, the read runs while the rank waits for its peers (DRAM idle), and the
// kernel after the wait finds the bytes in the GB10 L2 (24 MB; re-reads run about 385 GB/s against about 190 from
// DRAM). Sizing: a warm-up that is longer than the wait it hides in runs serially and costs
// its DRAM time, so each set is kept near one wait (about 30 us = 6 MB per the window 3 profile). On a side stream
// (event fork before the wait, join after the add+norm) the serial risk is gone and the sets may grow.
// Untested on a GB10: measure per shape with `m1 gv ... warm=0|1|2` (slot_win3.sh section 3) before wiring.
inline size_t rec_bytes(const Tensor& t)
{
    if (!t.p) return 0;
    size_t b = 1;
    for (int i = 0; i < t.nd; ++i) b *= static_cast<size_t>(t.shape[i]);
    return b;
}
inline size_t gv_bytes(const Gv& g)
{
    const int GR = codec_gr(g.codec), gk = codec_gk(g.codec);
    return g.on ? static_cast<size_t>(g.O / 16) * (g.K / gk) * GR : 0;
}
inline void warm(const Gv& g, cudaStream_t st) { if (g.on) launch_warm(g.w, gv_bytes(g), st); }
// before the wait for the attention partials (collective 2i): this layer's router (3.15 MB) and shared / dense fc1
// (2.4 MB int4; gate + up 3.0 MB MXFP8). The routed experts are unknown until the router ran, so they cannot be warmed.
inline void warm_mlp(const Layer& L, cudaStream_t st)
{
    warm(L.router, st);
    launch_warm(L.sh[0].p, rec_bytes(L.sh[0]), st);
    launch_warm(L.sh[1].p, rec_bytes(L.sh[1]), st);
    launch_warm(L.shw, L.shw_bytes, st);
    for (int b = 0; b < L.shw_pieces; ++b) launch_warm(L.shw_piece[b], L.shw_piece_bytes[b], st);
}
// before the wait for the MLP partials (collective 2i+1): the NEXT layer's q_a (7.1 MB). kv_a and q_b (9.6 MB more)
// only on a side stream or after the GB10 numbers say the wait is long enough.
inline void warm_proj(const Layer& next, cudaStream_t st, int more = 0)
{
    warm(next.q_a, st);
    if (more) { warm(next.kv_a, st); warm(next.q_b, st); }
}

// fuse = 1: the routed and shared fc1 + fc2 as one persistent launch (K1::fuse, k1_tr3_fused); same bytes out.
// fuse = 2: the same launch with the 4-partial fc1 split at M = 2, 3 (other bytes there, see make_k1).
// split_m: as make_k1 (0 = the split of M rows)
inline const char* make_layer(const LayerTensors& T, int M, const Scratch& sc, const Io& io, Layer& L, int fuse = 0, int split_m = 0)
{
    L = Layer();
    if (M < 1 || M > G6_MX) return "M must be 1..G6_MX (8, or 32 under DEC_S2)";
    L.M = M;
    L.moe = T.t[T_TR3_TAB].p != nullptr;
    L.indexer = T.t[T_IDX_WQ_B].p != nullptr || T.t[T_IDX_WQ_B_I8].p != nullptr;
    const char* e = nullptr;
    // GR8_DTR (default 1): the dense trellis matrices of the exlr8 release form (dtr.cuh) where the layer has them;
    // 0 binds the int4 / MXFP8 records instead (a layer must then have them). The int4 record wins over MXFP8 when a
    // layer has both. MXFP8 q_a / o_proj splits: five splits each swept on the GB10 at M = 1, 3
    // (measured on one GB10); all within 3% (best time) and no split wins at both M, so these stay.
    const bool dtr_on = knob::dtr();
    if (dtr_on && T.mats_err) return T.mats_err;
    const dtr::LayerMats& D = T.mats;
    const bool tq = dtr_on && D.q_b.w, to = dtr_on && D.o_proj.w, tm = dtr_on && D.gate.w;
    const int qa_i8 = int8_codec_of(T.t[T_Q_A_I8]), kva_i8 = int8_codec_of(T.t[T_KV_A_I8]);
    const int qb_i8 = !tq ? int8_codec_of(T.t[T_Q_B_I8]) : -1, op_i8 = !to ? int8_codec_of(T.t[T_O_PROJ_I8]) : -1;
    const int iq_i8 = int8_codec_of(T.t[T_IDX_WQ_B_I8]);
    const bool qmx = qa_i8 < 0 && !T.t[T_Q_A].p && T.t[T_Q_A_MX].p, omx = op_i8 < 0 && !T.t[T_O_PROJ].p && T.t[T_O_PROJ_MX].p;
    const bool qi4 = !tq && qb_i8 < 0 && T.t[T_Q_B_I4].p;
    //                 tensor             codec  tpc ks      fragments   output       dtype
    if (qa_i8 >= 0) e = make_gv(T.t[T_Q_A_I8], qa_i8, 2, 16, M, sc.xf_x,    io.q_a,       gv::O_F16,  L.q_a);
    else if (qmx)   e = make_gv(T.t[T_Q_A_MX], MXFP8, 2, 16, M, sc.xf_x,    io.q_a,       gv::O_F16,  L.q_a);
    else            e = make_gv(T.t[T_Q_A],    INT4,  4,  8, M, sc.xf_x,    io.q_a,       gv::O_F16,  L.q_a);
    if (e) return e;
    if (kva_i8 >= 0) e = make_gv(T.t[T_KV_A_I8], kva_i8, 2, 16, M, sc.xf_x, io.kv_a,      gv::O_F16,  L.kv_a);
    else             e = make_gv(T.t[T_KV_A],    MXFP8,  2, 16, M, sc.xf_x, io.kv_a,      gv::O_F16,  L.kv_a);
    if (e) return e;
    if (qb_i8 >= 0)     e = make_gv(T.t[T_Q_B_I8], qb_i8, 1, 16, M, sc.xf_qa, io.q_b,     gv::O_F16,  L.q_b);
    else if (qi4)       e = make_gv(T.t[T_Q_B_I4], INT4,  2,  8, M, sc.xf_qa, io.q_b,     gv::O_F16,  L.q_b);
    else if (!tq)       e = make_gv(T.t[T_Q_B],    MXFP8, 1, 16, M, sc.xf_qa, io.q_b,     gv::O_F16,  L.q_b);
    if (e) return e;
    if (iq_i8 >= 0)     e = make_gv(T.t[T_IDX_WQ_B_I8], iq_i8, 1, 32, M, sc.xf_qa, io.idx_q, gv::O_F16, L.idx_q);
    else                e = make_gv(T.t[T_IDX_WQ_B],    MXFP8, 1, 32, M, sc.xf_qa, io.idx_q, gv::O_F16, L.idx_q);
    if (e) return e;
    if ((e = make_gv(T.t[T_IDX_WK],    BF16W, 1,  32, M, sc.xb_x,    io.idx_k,     gv::O_F16,  L.idx_k))) return e;
    if ((e = make_gv(T.t[T_IDX_WPROJ], BF16W, 1,  32, M, sc.xb_x,    io.idx_w,     gv::O_F16,  L.idx_w))) return e;
    if (to) {}
    else if (op_i8 >= 0) e = make_gv(T.t[T_O_PROJ_I8], op_i8, 2, 8, M, sc.xf_attn, io.attn_part, gv::O_BF16, L.o_proj);
    else if (omx)        e = make_gv(T.t[T_O_PROJ_MX], MXFP8, 2, 8, M, sc.xf_attn, io.attn_part, gv::O_BF16, L.o_proj);
    else                 e = make_gv(T.t[T_O_PROJ],    INT4,  2, 8, M, sc.xf_attn, io.attn_part, gv::O_BF16, L.o_proj);
    if (e) return e;
    // GR8_ROUTER_TPC=1: the router's 16 output tiles one per CTA (16 CTAs of 512 threads, not 8 of 1024); same tiles,
    // k parts and reduction order, so the same bits
    const int rtpc = static_cast<int>(knob::router_tpc());
    if ((e = make_gv(T.t[T_ROUTER],    BF16W, rtpc, 16, M, sc.xb_x2,  io.logits,    gv::O_F32,  L.router))) return e;
    if (!L.q_a.on || !L.kv_a.on || !(L.q_b.on || tq) || !(L.o_proj.on || to))
        return "layer without q_a / kv_a / q_b / o_proj records";
    if (L.moe != L.router.on) return "router.w.gv and tr3.table must come together";
#if DEC_I4PAIR
    if ((L.q_a.codec == INT4 && L.q_a.ks != T.i4pair_ks[0]) || (L.o_proj.on && L.o_proj.codec == INT4 && L.o_proj.ks != T.i4pair_ks[1]) ||
        (L.q_b.on && L.q_b.codec == INT4 && L.q_b.ks != T.i4pair_ks[2]))
        return "DEC_I4PAIR: int4 q_a / o_proj / q_b not repacked (bind::i4pair) for the launch's k-part count";
#endif
    const int qbK = tq ? D.q_b.K : L.q_b.K, qbO = tq ? D.q_b.N : L.q_b.O, opK = to ? D.o_proj.K : L.o_proj.K, opO = to ? D.o_proj.N : L.o_proj.O;
    if (L.q_a.K != HID || L.kv_a.K != HID || (L.q_a.O != qbK && !(qmx && L.q_a.O > 0 && L.q_a.O < qbK)) || opO != HID || opK != qbO || qbO % 256)
        return "attention projection shapes do not chain (q_a -> q_b, q_b width = o_proj K)";
    L.heads = qbO / 256;
    if (tq && (e = dtr::make_out(D.q_b, M, io.q_a_n, qbK, nullptr, io.q_b, qbO, dtr::O_F16, sc.dt, 0, 0, 1, L.q_b_t))) return e;
    if (to && (e = dtr::make_out(D.o_proj, M, io.attn, opK, nullptr, io.attn_part, HID, dtr::O_BF16, sc.dt, 64, 0, 1, L.o_proj_t)))
        return e;
    if (knob::gv_multi()) make_gv_multi({&L.q_a, &L.kv_a, &L.idx_k, &L.idx_w}, M, L.x_in);

    L.xf_x.on = 1;    L.xf_x.src = io.x;        L.xf_x.ld = HID;          L.xf_x.K = HID;          L.xf_x.f16 = sc.xf_x;
    L.xf_x.bf16 = L.indexer ? sc.xb_x : nullptr;
    // the fragment tables of q_a_norm (q_b, idx_q) and of the attention output (o_proj): a trellis matrix rotates its
    // input itself
    L.xf_qa.on = L.q_b.on || L.idx_q.on; L.xf_qa.src = io.q_a_n; L.xf_qa.ld = qbK; L.xf_qa.K = qbK; L.xf_qa.f16 = sc.xf_qa;
    L.xf_attn.on = L.o_proj.on; L.xf_attn.src = io.attn; L.xf_attn.ld = opK; L.xf_attn.K = opK; L.xf_attn.f16 = sc.xf_attn;
    L.xf_x2.on = 1;   L.xf_x2.src = io.x2;      L.xf_x2.ld = HID;         L.xf_x2.K = HID;         L.xf_x2.f16 = sc.xf_x2;
    L.xf_x2.bf16 = L.moe ? sc.xb_x2 : nullptr;
    L.xf_x.M = L.xf_qa.M = L.xf_attn.M = L.xf_x2.M = M;

    if (tm)
    {
        if (L.moe) return "dense trellis MLP tensors in a MoE layer";
        if (D.gate.N > g6nr::DENSE_CH || D.gate.N % 128) return "dense trellis MLP width is not 128-blocks within DENSE_CH";
        if ((e = dtr::make_glu(D.gate, D.up, D.down, M, io.x2, HID, sc.dxd, sc.dt, 128, 0, 1, L.glu_t))) return e;
        if ((e = dtr::make_out(D.down, M, nullptr, 0, sc.dxd, io.mlp_part, HID, dtr::O_BF16, sc.dt, 192, 0, 1, L.down_t))) return e;
        L.xf_x2.on = 0;
    }
    else if ((e = make_k1(T, M, sc, io.x2, sc.xf_x2, io.plan, io.mlp_part, 1, L.k1, L.sh, fuse, split_m))) return e;
    L.w8 = (qmx ? 1 : 0) | (omx ? 2 : 0) | (L.k1.a.s_mx ? 4 : 0);
    if (L.k1.sh)                      // row 256's fc1 bytes: 2 matrices per block at each unit's width
    {
        if (T.ptab)                   // through the piece table: the row's fc1 slabs, read back from the device table
        {
            if (const char* pe = refresh_shared_pieces(T, L)) return pe;
        }
        else
        {
            size_t o0 = 0, o1 = 0;
            sh_unit_off(T, 0, o0);
            sh_unit_off(T, 2 * static_cast<int>(T.sh_tr[3]), o1);
            L.shw = static_cast<const uint8_t*>(T.t[T_TR3_FC1].p) + o0;
            L.shw_bytes = o1 - o0;
        }
    }
    return nullptr;
}

// ------------------------------------------------------------------------------------------ head + MTP projection
struct HeadTensors
{
    Tensor lm_head;                   // G.lm_head.mx.gv or G.lm_head.i8.gv  this rank's vocab rows
    Tensor lm_head_i8;                // G.lm_head.i8.gv   [vn/16][K/G][GR]  native exlr8 int8 gG lm_head
    Tensor lm_head_scale;             // G.lm_head.scale   [vn] fp32          (Flash FP8-row head)
    Tensor eh;                        // L078.eh.mx.gv or L078.eh.i8.gv      MTP eh_proj, O = 6144, K = 12288 (p = nullptr: no MTP)
    Tensor eh_i8;                     // L078.eh.i8.gv     [384][2*HID/G][GR]
};
template <class F> inline HeadTensors head_tensors(F find)
{
    HeadTensors T;
    T.lm_head = find("G.lm_head.mx.gv");
    T.lm_head_i8 = find("G.lm_head.i8.gv");
    T.eh = find(G6_MTP_L ".eh.mx.gv");
    T.eh_i8 = find(G6_MTP_L ".eh.i8.gv");
    return T;
}

// Vocab slice of rank r: 154880 rows = 1210 tiles of 128 in rank order, not rotated, the larger slices first
// (g6nr.h): TP6 [202,202,202,202,201,201] tiles, TP4 [303,303,302,302]. Returns false if r is not 0..NR-1.
inline bool vocab_slice(int rank, int& vlo, int& vn)
{
    if (rank < 0 || rank >= g6nr::NR) return false;
    vlo = g6nr::start(g6nr::VTILES, rank) * 128;
    vn = g6nr::width(g6nr::VTILES, rank) * 128;
    return true;
}

struct HeadIo                         // device memory
{
    const __half* h = nullptr;        // in  [8][6144]  lm_head input (final_norm output; MTP: shared_head_norm output)
    float* logits = nullptr;          // out [8][vn] fp32, vn = this rank's slice width (at most 25856 at TP6, 38784 at TP4)
    const __half* eh_in = nullptr;    // in  [8][12288] eh_proj input row (the two normed halves, concatenated by the caller)
    __half* eh = nullptr;             // out [8][6144]
};

struct Head
{
    int M = 0, vlo = 0, vn = 0;       // first global vocab id and width of this rank's slice
    Xfrag xf_h, xf_eh;
    Gv lm_head, eh;                   // lm_head: y = logits [8][vn] fp32, ld = vn.  eh.on == 0 without L078.eh
};

// A second lm_head input (MTP draft logits) is a second Head from make_head with its own HeadIo::h / logits; both may
// use the same scratch (one fragment table per input, written right before its GEMV on the same stream).
inline const char* make_head(const HeadTensors& T, int rank, int M, const Scratch& sc, const HeadIo& io, Head& H)
{
    H = Head();
    if (M < 1 || M > G6_MX) return "M must be 1..G6_MX (8, or 32 under DEC_S2)";
    if (!vocab_slice(rank, H.vlo, H.vn)) return "rank must be 0..NR-1";
    H.M = M;
    const char* e = nullptr;
    const int lm_i8 = int8_codec_of(T.lm_head_i8), eh_i8 = int8_codec_of(T.eh_i8);
    // best split on the GB10 (engine/results/item2-gv.jsonl): lm_head_rank tpc 1 ks 32, mtp_eh tpc 2 ks 16
    if (lm_i8 >= 0) e = make_gv(T.lm_head_i8, lm_i8, 1, 32, M, sc.xf_head, io.logits, gv::O_F32, H.lm_head);
    else            e = make_gv(T.lm_head,    MXFP8, 1, 32, M, sc.xf_head, io.logits, gv::O_F32, H.lm_head);
    if (e) return e;
    if (eh_i8 >= 0) e = make_gv(T.eh_i8, eh_i8, 2, 16, M, sc.xf_eh, io.eh, gv::O_F16, H.eh);
    else            e = make_gv(T.eh,    MXFP8, 2, 16, M, sc.xf_eh, io.eh, gv::O_F16, H.eh);
    if (e) return e;
    if (!H.lm_head.on) return "no G.lm_head.mx.gv or G.lm_head.i8.gv";
    if (H.lm_head.K != HID || H.lm_head.O != H.vn) return "G.lm_head is not this rank's vocab slice";
    if (H.eh.on && (H.eh.K != 2 * HID || H.eh.O <= 0 || H.eh.O > HID)) return "L078.eh is not [<=6144][12288]";
    H.xf_h.on = 1;  H.xf_h.src = io.h;      H.xf_h.ld = HID;      H.xf_h.K = HID;      H.xf_h.f16 = sc.xf_head;  H.xf_h.M = M;
    H.xf_eh.on = H.eh.on;
    H.xf_eh.src = io.eh_in; H.xf_eh.ld = 2 * HID; H.xf_eh.K = 2 * HID; H.xf_eh.f16 = sc.xf_eh; H.xf_eh.M = M;
    return nullptr;
}

// the four slice members of glue::HeadArgs (or any struct with the same members)
template <class A> inline void head_args(const Head& H, A& a)
{
    a.logits = static_cast<const float*>(H.lm_head.y);
    a.ldl = H.lm_head.ld; a.vlo = H.vlo; a.vn = H.vn;
}

// once per process, before the first launch or graph capture
inline cudaError_t init()
{
    // fc2 too: above 8 rows the shared fc2's s_ntp B tables exceed 48 KB
    cudaError_t err = cudaSuccess;
    auto set = [&](const void* f) {
        const cudaError_t e = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, KSH * 256);
        if (err == cudaSuccess) err = e;
    };
    set(reinterpret_cast<const void*>(k1_dense_i8_fc1));
    set(reinterpret_cast<const void*>(k1_dense_i8_fc2));
    k1_each([&](auto E4, auto K2, auto SH, auto CB) {
        set(k1_fn_fc1<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)>());
        set(k1_fn_fused<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)>());
        set(k1_fn_fc2<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)>());
        if constexpr (g6mx::NT > 1)
        {
            set(reinterpret_cast<const void*>(k1_tr3_fc1_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB)>));
            set(reinterpret_cast<const void*>(k1_tr3_fc2_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB), 512, 1>));
            set(reinterpret_cast<const void*>(k1_tr3_fc2_nt<K1_V(E4), K1_V(K2), K1_V(SH), K1_V(CB), 512, 2>));
        }
        if constexpr (K1_V(SH))                                         // GR8_ROUTE_OVL (k1_ovl_fork / launch_k1_ovl)
        {
            set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl<true, K1_V(K2), 1, K1_V(CB), 256, 2>));
            set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl<true, K1_V(K2), 2, K1_V(CB), 256, 2>));
            set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_gs<true, K1_V(K2), K1_V(CB), 256, 2>));
            set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl<true, K1_V(K2), 1, K1_V(CB)>));
            set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl<true, K1_V(K2), 2, K1_V(CB)>));
            set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl<true, K1_V(K2), 1, K1_V(CB)>));
            set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl<true, K1_V(K2), 2, K1_V(CB)>));
            if constexpr (!K1_V(K2))
            {
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl<true, false, 1, K1_V(CB), 256, 4>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl<true, false, 2, K1_V(CB), 256, 4>));
            }
            if constexpr (g6mx::NT > 1)
            {
                set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 256, 2>));
                set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt<true, K1_V(K2), 2, K1_V(CB), 256, 2>));
                set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt_gs<true, K1_V(K2), K1_V(CB), 256, 2>));
                if constexpr (!K1_V(K2))
                    set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt_gs<true, false, K1_V(CB), 256, 3>));
                set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt<true, K1_V(K2), 1, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fc1_ovl_nt<true, K1_V(K2), 2, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 256, 2>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt_gs<true, K1_V(K2), K1_V(CB), 256, 2>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 512, 1>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt<true, K1_V(K2), 2, K1_V(CB), 512, 1>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt_gs<true, K1_V(K2), K1_V(CB), 512, 1>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt<true, K1_V(K2), 1, K1_V(CB), 512, 2>));
                set(reinterpret_cast<const void*>(k1_tr3_fc2_ovl_nt<true, K1_V(K2), 2, K1_V(CB), 512, 2>));
            }
            if constexpr (!K1_V(K2))                                    // GR8_TR3_WIDE4 fused kernels
            {
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c3<true, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c3<false, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c2<false, true, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c2<true, true, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused512_w4<K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c2<false, false, K1_V(CB)>));
                set(reinterpret_cast<const void*>(k1_tr3_fused256_c2<true, false, K1_V(CB)>));
            }
        }
    });
    int max_smem = 48 * 1024, dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess)
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    for (int nt = 2; nt <= g6mx::NT; ++nt)
    {
        const size_t dyn32 = static_cast<size_t>(nt + 1) * 16 * 32 * sizeof(float4);
        const size_t dyn16 = static_cast<size_t>(nt + 1) * 8 * 32 * sizeof(float4);
        g6mx::nt_dispatch(nt, [&](auto N) {
            constexpr int NTv = decltype(N)::value;
            auto set_dyn = [&](const void* f, size_t d) {
                if (d > static_cast<size_t>(max_smem)) return;
                const cudaError_t e = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(d));
                if (err == cudaSuccess) err = e;
            };
            if constexpr (NTv >= 2)
            {
                set_dyn(reinterpret_cast<const void*>(gv_gemv_lb512_k32<Mxfp8, NTv>), dyn32);
                set_dyn(reinterpret_cast<const void*>(gv_gemv_lb512_k32<Fp8r, NTv>), dyn32);
            }
            if constexpr (NTv >= 3)
            {
                set_dyn(reinterpret_cast<const void*>(gv_gemv_lb512_k32<Int4v, NTv>), dyn32);
                set_dyn(reinterpret_cast<const void*>(gv_gemv_lb256_k16<Int4v, NTv>), dyn16);
#ifdef DEC_SLOT
                set_dyn(reinterpret_cast<const void*>(gv_gemv_slot_lb256_k16<Int4v, NTv>), dyn16);
#endif
            }
            if constexpr (NTv >= 4) set_dyn(reinterpret_cast<const void*>(gv_gemv_lb512_k32<Bf16w, NTv>), dyn32);
        });
    }
    if (err != cudaSuccess) return err;
    return dtr::init();
}

}   // namespace bind
