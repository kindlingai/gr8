// Inkling-2-Small trunk attention: the shapes, weights and state of one layer on one rank. Plain C++ (no CUDA); the
// kernels are in ink2_attn.cuh.
//
// A rank owns nh_q query heads q0 .. q0 + nh_q and the nh_kv K / V heads kv0 .. kv0 + nh_kv they read (query head h
// reads K / V head h / gqa). Every tensor below is the rank's slice, row major, BF16 cells:
//   wq, gate   [nh_q * hd][H]        rows of the rank's query heads
//   wr         [nh_q * rel_dim][H]
//   sink       [nh_q][H]
//   wk, wv     [nh_kv * hd][H]       rows of the rank's K / V heads
//   wo         [H][nh_q * hd]        the rank's columns, repacked
//   q_clip     [nh_q][hd]            rel_clip [nh_q][rel_dim]            rel_proj [rel_dim][rel_win]
//   local layer:   k_sconv, v_sconv [nh_kv * hd][4]
//   global layer:  k_static, v_static [4][nh_kv * hd] (the rank's columns, repacked), k_wproj, v_wproj [nh_kv * 4][H]
//
// State of one layer (nk = nh_kv * hd), all BF16:
//   hist_k, hist_v   [slots][3][nk]             the K / V convolution inputs, entry position % 3
//   local layer:   ring  [slots][2][window][nk] K (0) and V (1) after the head norms, entry position % window
//   global layer:  pages [pages][2][64][nk]     K and V of 64 positions; page_table [slots][max_pps] = the page of
//                                               positions 64 i .. 64 i + 63 of a slot
#pragma once
#include <cstddef>
#include <cstdint>

namespace ink2
{
constexpr int KV_PAGE_TOKENS = 64;    // positions per K / V page of a global layer
constexpr int ATTN_SPAN = 256;        // keys one CTA of the attention core scores; more keys split over CTAs
constexpr int ATTN_MAX_HD = 128, ATTN_MAX_REL = 16;

// Global KV page quantization formats (GR8_INK2_KV_FMT=bf16|fp8|int4|int4a):
//   0 = BF16:       [2][64][nk] uint16_t                                       (262,144 B/page, 32.77 KiB/tok)
//   1 = FP8 E4M3:   [2][64][nk] u8 + [2][64][nh_kv] f16 scales                 (133,120 B/page, 16.25 KiB/tok, 524K+)
//   2 = INT4 G32:   [2][64][nk/2] u8 + [2][64][nk/32] f16 scales (sym [-7..7]) ( 73,728 B/page,  9.00 GiB @ 1M!)
//   3 = INT4A G32:  [2][64][nk/2] u8 + [2][64][nk/32] f16x2 {sc,min}           ( 81,920 B/page, 10.00 GiB @ 1M!)
enum KvFmt : int
{
    KV_BF16  = 0,
    KV_FP8   = 1,
    KV_INT4  = 2,
    KV_INT4A = 3,
};

#ifdef __CUDACC__
#define INK2_ATTN_HD __host__ __device__
#else
#define INK2_ATTN_HD
#endif

INK2_ATTN_HD inline bool kv_fmt_hd_ok(int kv_fmt, int hd)
{
    if (kv_fmt == KV_INT4 || kv_fmt == KV_INT4A) return hd >= 32 && (hd % 32) == 0;
    return hd >= 16 && (hd % 16) == 0;
}

// Page byte size for a global layer. Precondition: kv_fmt_hd_ok(kv_fmt, hd) and nk % hd == 0.
INK2_ATTN_HD inline std::size_t kv_page_bytes(int kv_fmt, int nk, int hd)
{
    const std::size_t t = static_cast<std::size_t>(KV_PAGE_TOKENS);
    const std::size_t n = static_cast<std::size_t>(nk);
    if (kv_fmt == KV_FP8)
    {
        const std::size_t nh = n / static_cast<std::size_t>(hd > 0 ? hd : 128);
        return 2 * t * n + 2 * t * nh * 2;
    }
    if (kv_fmt == KV_INT4)  return 2 * t * (n / 2) + 2 * t * (n / 32) * 2;
    if (kv_fmt == KV_INT4A) return 2 * t * (n / 2) + 2 * t * (n / 32) * 4;
    return 2 * t * n * 2;
}

// Keys a query at position p reads: lo .. p.
INK2_ATTN_HD inline int attn_lo(bool global, int window, int p) { return global || p < window ? 0 : p - (window - 1); }
// CTAs (spans of `span` keys) of a query at position p.
INK2_ATTN_HD inline int attn_splits(bool global, int window, int p, int span = ATTN_SPAN)
{
    return (p - attn_lo(global, window, p) + span) / span;
}
// Effective split-K span for global attention: below 64K, cap spans >= 1536 at 1024 for higher CTA occupancy.
// Used identically by both attn_forward launch geometry and CUDA graph cache keying.
INK2_ATTN_HD inline int attn_effective_glob_span(int span, int max_pos)
{
    return (span >= 1536 && max_pos < 65536) ? 1024 : span;
}
// Effective split-K span for local attention.
INK2_ATTN_HD inline int attn_effective_local_span(int window, bool single_split)
{
    return single_split ? window : ATTN_SPAN;
}
#undef INK2_ATTN_HD

struct AttnGeom
{
    int H = 0;
    int hd = 0;                // head_dim: a multiple of 16, <= 128
    int rel_dim = 0;           // <= 16
    int rel_win = 0;           // relative-position logits for distances 0 .. rel_win - 1
    int gqa = 0;               // query heads per K / V head
    int nh_q = 0, q0 = 0;      // the rank's query heads
    int nh_kv = 0, kv0 = 0;    // the rank's K / V heads
    int window = 0;            // local layer: q_pos - k_pos < window
    int log_scale_base = 0;    // global layer: tau(pos) = 1 + 0.1 ln(max(1, (pos + 1) / base))
    bool global = false;
};

struct AttnWeights
{
    const uint16_t *wq = nullptr, *wr = nullptr, *gate = nullptr, *sink = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const uint16_t *q_clip = nullptr, *rel_clip = nullptr, *rel_proj = nullptr;
    const uint16_t *k_sconv = nullptr, *v_sconv = nullptr;                                                   // local
    const uint16_t *k_static = nullptr, *v_static = nullptr, *k_wproj = nullptr, *v_wproj = nullptr;         // global
};

struct AttnState
{
    uint16_t *hist_k = nullptr, *hist_v = nullptr;
    uint16_t* ring = nullptr;             // local
    uint16_t* pages = nullptr;            // global (BF16 when kv_fmt==0, packed bytes when kv_fmt>0)
    const int* page_table = nullptr;
    int max_pps = 0;                      // pages per slot in page_table
    int kv_fmt = KV_BF16;                 // global KV page format (0=bf16, 1=fp8, 2=int4, 3=int4a)
};
}   // namespace ink2
