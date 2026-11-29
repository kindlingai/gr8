// Host test of the Inkling-2-Small KvStateDesc (s2/kv_state_desc.h ink2_kv_state): the planes and extents of a rank
// with the model's layer pattern (every sixth layer full attention), and a round trip of a slot's pages and state
// blocks through the host pack / unpack into another slot.
#include "s2/kv_state_desc.h"
#include "../attn/ink2_attn.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace g6s2;

#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

namespace {
constexpr uint32_t SLOTS = 3, CAP = 512, MAX_PAGES = CAP / 64, NK = 2 * 128, H = 4608, WINDOW = 1024, LAYERS = 48;
constexpr uint32_t MTP_LAYERS = 5, MTP_WINDOW = 1024, NTAPS = 8;

struct Buffers {
    std::vector<std::vector<uint8_t>> mem;
    std::vector<Ink2KvLayer> layers;
    uint8_t* make(size_t n, uint32_t salt) {
        mem.emplace_back(n);
        uint32_t x = salt * 2654435761u + 1;
        for (auto& b : mem.back()) { x = x * 1664525u + 1013904223u; b = uint8_t(x >> 24); }
        return mem.back().data();
    }
    Buffers() {
        const size_t page = size_t(2) * 64 * NK * 2;
        for (uint32_t l = 0; l < LAYERS; ++l) {
            Ink2KvLayer y;
            y.global = l % 6 == 5;
            if (y.global) {
                y.pages = make(size_t(SLOTS) * MAX_PAGES * page, l * 8 + 1);
                y.staging = make(size_t(SLOTS) * page, l * 8 + 2);
            } else y.ring = make(size_t(SLOTS) * 2 * WINDOW * NK * 2, l * 8 + 3);
            y.hist_k = make(size_t(SLOTS) * 3 * NK * 2, l * 8 + 4);
            y.hist_v = make(size_t(SLOTS) * 3 * NK * 2, l * 8 + 5);
            y.hist_a = make(size_t(SLOTS) * 3 * H * 2, l * 8 + 6);
            y.hist_m = make(size_t(SLOTS) * 3 * H * 2, l * 8 + 7);
            layers.push_back(y);
        }
    }
    // the drafter: layer 2 full attention, the others sliding-window; the taps of a slot's last row
    std::vector<Ink2KvLayer> mtp;
    uint8_t* taps = nullptr;
    void add_mtp(uint32_t nk) {
        const size_t page = size_t(2) * 64 * nk * 2;
        for (uint32_t l = 0; l < MTP_LAYERS; ++l) {
            Ink2KvLayer y;
            y.global = l == 2;
            if (y.global) {
                y.pages = make(size_t(SLOTS) * MAX_PAGES * page, 1000 + l * 8 + 1);
                y.staging = make(size_t(SLOTS) * page, 1000 + l * 8 + 2);
            } else y.ring = make(size_t(SLOTS) * 2 * MTP_WINDOW * nk * 2, 1000 + l * 8 + 3);
            mtp.push_back(y);
        }
        taps = make(size_t(SLOTS) * NTAPS * H * 2, 2000);
    }
};

bool same_slot(const KvStateDesc& d, uint32_t a, uint32_t b, uint32_t pages) {
    for (const auto& p : d.page_planes)
        if (std::memcmp(p.base + a * p.slot_stride, p.base + b * p.slot_stride, size_t(pages) * p.page_bytes())) return false;
    for (const auto& t : d.tail_extents)
        if (std::memcmp(t.base + a * t.slot_stride, t.base + b * t.slot_stride, size_t(t.bytes))) return false;
    return true;
}
}   // namespace

int main() {
    Buffers b;
    const KvStateDesc d = ink2_kv_state(b.layers, SLOTS, MAX_PAGES, NK, H, WINDOW);
    // 8 full-attention layers: a page row is K and V of one token
    CHECK(d.page_planes.size() == 8);
    for (const auto& p : d.page_planes) CHECK(p.rows_per_page == 64 && p.token_ratio == 1 && p.row_bytes == 2 * NK * 2);
    CHECK(d.page_block_bytes() == size_t(8) * 64 * 2 * NK * 2);
    // 40 rings, 192 convolution histories, 8 staging pages
    CHECK(d.tail_extents.size() == 40 + 192 + 8);
    const size_t tail = size_t(40) * 2 * WINDOW * NK * 2 + size_t(96) * 3 * NK * 2 + size_t(96) * 3 * H * 2 + size_t(8) * 2 * 64 * NK * 2;
    CHECK(d.tail_bytes() == tail);
    CHECK(!d.allow_partial_pages && d.partial_page_bytes(37) == 0 && d.state_payload_bytes(37) == tail);
    CHECK(d.state_blocks() == (tail + d.state_payload_cap_per_block() - 1) / d.state_payload_cap_per_block());

    // slot 0 -> slot 2: the pages below pos and the state blocks
    const uint32_t pos = 389, pages = pos / 64;
    CHECK(!same_slot(d, 0, 2, pages));
    std::vector<uint8_t> block(d.slot_bytes());
    for (uint32_t p = 0; p < pages; ++p) {
        d.pack_page_host(pack_page_handle(0, p, MAX_PAGES), block.data());
        d.unpack_page_host(pack_page_handle(2, p, MAX_PAGES), block.data());
    }
    for (uint32_t sub = 0; sub < d.state_blocks(); ++sub) {
        d.pack_state_block_host(pack_state_handle(0, pos), sub, block.data());
        d.unpack_state_block_host(pack_state_handle(2, pos), sub, block.data());
    }
    CHECK(same_slot(d, 0, 2, pages));
    CHECK(!same_slot(d, 0, 1, pages));

    // a damaged block is refused
    d.pack_state_block_host(pack_state_handle(0, pos), 0, block.data());
    block[sizeof(KvStateHeader32) + 5] ^= 0x40;
    bool refused = false;
    try { d.unpack_state_block_host(pack_state_handle(1, pos), 0, block.data()); } catch (const std::exception&) { refused = true; }
    CHECK(refused);

    // another geometry is another format
    Buffers b2;
    CHECK(ink2_kv_state(b2.layers, SLOTS, MAX_PAGES, NK, H, WINDOW).format_hash() == d.format_hash());
    // TP=4 uneven KV heads (rank 2/3 nk=128 vs rank 0/1 max_nk=256): slot_bytes and state_blocks match rank 0/1
    const KvStateDesc d_small = ink2_kv_state(b2.layers, SLOTS, MAX_PAGES, NK / 2, H, WINDOW, NK);
    CHECK(d_small.slot_bytes() == d.slot_bytes() && d_small.state_blocks() == d.state_blocks());
    b2.layers.pop_back();
    CHECK(ink2_kv_state(b2.layers, SLOTS, MAX_PAGES, NK, H, WINDOW).format_hash() != d.format_hash());

    // with the drafter: one more page plane, 4 rings, a staging page and the taps; no histories
    Buffers bm;
    bm.add_mtp(NK);
    const KvStateDesc dm = ink2_kv_state(bm.layers, SLOTS, MAX_PAGES, NK, H, WINDOW, 0, bm.mtp, MTP_WINDOW, bm.taps, NTAPS);
    CHECK(dm.page_planes.size() == 9 && dm.tail_extents.size() == d.tail_extents.size() + 4 + 1 + 1);
    CHECK(dm.page_block_bytes() == size_t(9) * 64 * 2 * NK * 2);
    const size_t mtail = tail + size_t(4) * 2 * MTP_WINDOW * NK * 2 + size_t(2) * 64 * NK * 2 + size_t(NTAPS) * H * 2;
    CHECK(dm.tail_bytes() == mtail && dm.state_payload_bytes(37) == mtail);
    CHECK(dm.tail_extents.back().base == bm.taps && dm.tail_extents.back().bytes == uint64_t(NTAPS) * H * 2);
    CHECK(dm.format_hash() != d.format_hash());
    CHECK(!same_slot(dm, 0, 2, pages));
    std::vector<uint8_t> mblock(dm.slot_bytes());
    for (uint32_t p = 0; p < pages; ++p) {
        dm.pack_page_host(pack_page_handle(0, p, MAX_PAGES), mblock.data());
        dm.unpack_page_host(pack_page_handle(2, p, MAX_PAGES), mblock.data());
    }
    for (uint32_t sub = 0; sub < dm.state_blocks(); ++sub) {
        dm.pack_state_block_host(pack_state_handle(0, pos), sub, mblock.data());
        dm.unpack_state_block_host(pack_state_handle(2, pos), sub, mblock.data());
    }
    CHECK(same_slot(dm, 0, 2, pages) && !same_slot(dm, 0, 1, pages));
    // uneven K / V heads with the drafter: the smaller rank's blocks match the larger rank's
    Buffers bs;
    bs.add_mtp(NK / 2);
    const KvStateDesc dm_small = ink2_kv_state(bs.layers, SLOTS, MAX_PAGES, NK / 2, H, WINDOW, NK, bs.mtp, MTP_WINDOW, bs.taps, NTAPS);
    CHECK(dm_small.slot_bytes() == dm.slot_bytes() && dm_small.state_blocks() == dm.state_blocks());

    // Head-dim validation: BF16/FP8 allow multiples of 16 (including miniature hd=16); INT4/INT4A require hd % 32 == 0.
    CHECK(ink2::kv_fmt_hd_ok(ink2::KV_BF16, 16) && ink2::kv_fmt_hd_ok(ink2::KV_FP8, 16));
    CHECK(!ink2::kv_fmt_hd_ok(ink2::KV_INT4, 16) && !ink2::kv_fmt_hd_ok(ink2::KV_INT4A, 16));
    CHECK(ink2::kv_fmt_hd_ok(ink2::KV_INT4, 32) && ink2::kv_fmt_hd_ok(ink2::KV_INT4A, 32));
    CHECK(ink2::kv_fmt_hd_ok(ink2::KV_INT4, 128) && ink2::kv_fmt_hd_ok(ink2::KV_INT4A, 128));
    CHECK(!ink2::kv_fmt_hd_ok(ink2::KV_INT4, 48) && !ink2::kv_fmt_hd_ok(ink2::KV_INT4A, 48));

    // Verify existing FNV-1a payload checksum catches structured BF16 sign flips (+1 -> -1 at two positions).
    {
        std::vector<uint16_t> a(64, 0x3f80u), b2_flip = a;
        b2_flip[3] = b2_flip[19] = 0xbf80u;
        CHECK(kv_fnv1a_bytes(a.data(), 128) != kv_fnv1a_bytes(b2_flip.data(), 128));
    }

    // uneven TP=4 ranks across ALL global KV formats (BF16, FP8, INT4, INT4A), with and without MTP
    for (int fmt : {ink2::KV_BF16, ink2::KV_FP8, ink2::KV_INT4, ink2::KV_INT4A}) {
        constexpr uint32_t HD = 128;
        const uint64_t big_pb = ink2::kv_page_bytes(fmt, int(NK), int(HD));
        const uint64_t sml_pb = ink2::kv_page_bytes(fmt, int(NK / 2), int(HD));
        const KvStateDesc q_big = ink2_kv_state(b.layers, SLOTS, MAX_PAGES, NK, H, WINDOW, NK, {}, 0, nullptr, 0, big_pb, big_pb);
        const KvStateDesc q_sml = ink2_kv_state(bs.layers, SLOTS, MAX_PAGES, NK / 2, H, WINDOW, NK, {}, 0, nullptr, 0, sml_pb, big_pb);
        const KvStateDesc q_sml_auto = ink2_kv_state(bs.layers, SLOTS, MAX_PAGES, NK / 2, H, WINDOW, NK, {}, 0, nullptr, 0, sml_pb);
        CHECK(q_sml.raw_block_bytes() == q_big.raw_block_bytes());
        CHECK(q_sml.slot_bytes() == q_big.slot_bytes());
        CHECK(q_sml.state_blocks() == q_big.state_blocks());
        CHECK(q_sml_auto.slot_bytes() == q_big.slot_bytes() && q_sml_auto.state_blocks() == q_big.state_blocks());

        // With MTP: trunk uses quantized pages while MTP stays BF16; uneven ranks still match identically.
        const KvStateDesc qm_big = ink2_kv_state(bm.layers, SLOTS, MAX_PAGES, NK, H, WINDOW, NK, bm.mtp, MTP_WINDOW, bm.taps, NTAPS, big_pb, big_pb);
        const KvStateDesc qm_sml = ink2_kv_state(bs.layers, SLOTS, MAX_PAGES, NK / 2, H, WINDOW, NK, bs.mtp, MTP_WINDOW, bs.taps, NTAPS, sml_pb, big_pb);
        CHECK(qm_sml.raw_block_bytes() == qm_big.raw_block_bytes());
        CHECK(qm_sml.slot_bytes() == qm_big.slot_bytes());
        CHECK(qm_sml.state_blocks() == qm_big.state_blocks());
        // Verify MTP page plane retained BF16 row width while trunk global planes used quantized row width
        CHECK(qm_big.page_planes.size() == 9);
        CHECK(qm_big.page_planes[0].page_bytes() == big_pb);
        CHECK(qm_big.page_planes.back().page_bytes() == uint64_t(2) * 64 * NK * 2);
    }

    // StashPool policy + pre-tail checkpoint sharing (longctx new-question hit + short-prompt refusal)
    {
        StashPool stash(2, 64, d.state_blocks(), false);
        stash.set_rules(false, true, 0);
        const uint64_t tier_blocks = uint64_t(d.state_blocks()) * 6 + 64;
        g6kv_tier* tier = nullptr;
        CHECK(g6kv_tier_open("mem:", "ink2-test", d.raw_block_bytes(), tier_blocks, &tier) == 0);
        stash.add_tier(tier_blocks, 2, nullptr, nullptr);
        stash.set_policy(0, 256, 0, d.slot_bytes());
        const g6rt::CacheNamespace ns{};
        auto run_io = [&]() -> size_t {
            const auto io = stash.io();
            std::vector<uint8_t> blk(d.slot_bytes());
            for (const auto& op : io) {
                if (op.kind == 0) {
                    if (op.part == 0) d.pack_page_host(op.page, blk.data());
                    else d.pack_state_block_host(op.page, op.sub, blk.data());
                    CHECK(g6kv_tier_write(tier, op.slot, blk.data()) == 0);
                } else if (op.kind == 2) {
                    CHECK(g6kv_tier_read(tier, op.slot, blk.data()) == 0);
                    if (op.part == 0) d.unpack_page_host(op.page, blk.data());
                    else d.unpack_state_block_host(op.page, op.sub, blk.data());
                }
            }
            stash.io_done();
            return io.size();
        };
        auto mk_pages = [&](uint32_t slot, uint32_t n) {
            std::vector<uint32_t> v(n);
            for (uint32_t i = 0; i < n; ++i) v[i] = pack_page_handle(slot, i, MAX_PAGES);
            return v;
        };
        // Short prompt (< min_rows 256) is refused with zero I/O.
        std::vector<int> pshort(40, 7);
        CHECK(stash.capture(pshort, 39, 39, 39, {}, pack_state_handle(0, 39), 0, ns) == 0);
        CHECK(run_io() == 0);

        // Long prompt (500 tokens): capture pre-tail at 256 (4 pages), then prompt-end at 499 (7 pages, keep_from=true).
        std::vector<int> plong(500);
        for (size_t i = 0; i < plong.size(); ++i) plong[i] = int(1000 + i);
        std::vector<int> ptail(plong.begin(), plong.begin() + 256);
        const uint64_t tid = stash.capture(ptail, 256, 256, 256, mk_pages(0, 4), pack_state_handle(0, 256), 0, ns);
        CHECK(tid != 0);
        CHECK(run_io() == 4u + d.state_blocks());
        // Extending with keep_from=true writes ONLY 3 delta pages + state_blocks (zero duplicate base pages).
        const uint64_t pid = stash.capture(plong, 499, 499, 499, mk_pages(0, 7), pack_state_handle(0, 499),
                                           0, ns, tid, 4, true, 0);
        CHECK(pid != 0 && stash.has(tid));
        CHECK(run_io() == 3u + d.state_blocks());

        // Exact repeat hits prompt-end (499).
        const g6kv_hit h_exact = stash.match(plong, 499, ns);
        CHECK(h_exact.stored == 1 && h_exact.skip == 499 && h_exact.age == pid);

        // New-question prompt diverging near the tail (pos 485) hits pre-tail (256) and restores slot 0 -> slot 1.
        std::vector<int> pnew = plong;
        for (size_t i = 485; i < pnew.size(); ++i) pnew[i] = 900000 + int(i);
        pnew.push_back(999999);
        const g6kv_hit h_tail = stash.match(pnew, int(pnew.size()) - 1, ns);
        CHECK(h_tail.stored == 1 && h_tail.skip == 256 && h_tail.age == tid);
        const auto r = stash.restore(h_tail.tier, h_tail.age, mk_pages(1, 4), pack_state_handle(1, 256));
        CHECK(r.valid == 256 && r.full_pages == 4);
        CHECK(run_io() == 4u + d.state_blocks());
        CHECK(same_slot(d, 0, 1, 4));

        // Restoring tid (valid == pf_end -> restored_end == false), skipping prompt-end capture (< 256 + 256),
        // then retaining a longer answer (512 >= 256 + 256) with keep_from = !restored_end && id != 0 must
        // preserve shared tid intact for subsequent diverging-tail prompts.
        const auto tid_meta = stash.info(tid);
        const bool restored_end = (uint32_t(h_tail.skip) != uint32_t(tid_meta.pf_end));
        CHECK(!restored_end);
        const bool retain_keep_from = !restored_end && (tid != 0);
        CHECK(retain_keep_from);
        std::vector<int> pnew_ans = pnew;
        pnew_ans.resize(512);
        for (size_t i = pnew.size(); i < pnew_ans.size(); ++i) pnew_ans[i] = 700000 + int(i);
        stash.earn(8u - 4u + d.state_blocks());
        const uint64_t rid = stash.capture(pnew_ans, 512, 512, 500, mk_pages(1, 8), pack_state_handle(1, 512),
                                           r.hits + 1, ns, tid, 4, retain_keep_from, 0);
        CHECK(rid != 0 && rid != tid);
        CHECK(run_io() == 4u + d.state_blocks());
        CHECK(stash.has(tid));
        CHECK(stash.info(rid).pf_end == 500);

        // A 3rd prompt sharing the same prefix with a different tail still hits preserved tid at 256.
        std::vector<int> p3 = plong;
        for (size_t i = 400; i < p3.size(); ++i) p3[i] = 800000 + int(i);
        const g6kv_hit h3 = stash.match(p3, int(p3.size()) - 1, ns);
        CHECK(h3.stored == 1 && h3.skip == 256 && h3.age == tid);
        g6kv_tier_free(tier);
    }

    std::printf("ink2_kv_state_test: PASS (%zu page planes, %zu tail extents, %u state blocks of %zu bytes)\n", d.page_planes.size(),
                d.tail_extents.size(), d.state_blocks(), d.slot_bytes());
    return 0;
}
