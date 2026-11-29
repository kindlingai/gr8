#include "ink2_graph_cache.h"
#include "../attn/ink2_attn.h"
#include <cassert>
#include <cstdio>
#include <tuple>
#include <type_traits>
#include <vector>

int main()
{
    using Key = std::tuple<int, int, int, int, int, int>;
    using Cache = ink2rt::GraphLruCache<Key, int>;
    static_assert(!std::is_copy_constructible_v<Cache>, "GraphLruCache must not be copy-constructible");
    static_assert(!std::is_copy_assignable_v<Cache>, "GraphLruCache must not be copy-assignable");
    static_assert(!std::is_move_constructible_v<Cache>, "GraphLruCache must not be move-constructible");
    static_assert(!std::is_move_assignable_v<Cache>, "GraphLruCache must not be move-assignable");
    Cache cache;

    int sync_calls = 0;
    std::vector<int> destroyed;
    auto before_destroy = [&]() { ++sync_calls; };
    auto destroy_fn = [&](int h) { destroyed.push_back(h); };

    // Insert 4 items under cap 4 -> zero evictions, zero syncs
    for (int i = 1; i <= 4; ++i)
    {
        cache.put(Key{i, 1, 1, 256, 0, 1}, i * 10, 4, before_destroy, destroy_fn);
    }
    assert(cache.size() == 4);
    assert(sync_calls == 0);
    assert(destroyed.empty());

    // Touch key 1 and key 2 so LRU order from MRU->LRU becomes: 2, 1, 4, 3
    assert(cache.find_touch(Key{1, 1, 1, 256, 0, 1}) == 10);
    assert(cache.find_touch(Key{2, 1, 1, 256, 0, 1}) == 20);
    assert(cache.find_touch(Key{99, 1, 1, 256, 0, 1}) == 0);

    // Insert key 5 under cap 4 -> evicts LRU key 3 (handle 30)
    cache.put(Key{5, 1, 1, 256, 0, 1}, 50, 4, before_destroy, destroy_fn);
    assert(cache.size() == 4);
    assert(sync_calls == 1);
    assert(destroyed.size() == 1 && destroyed[0] == 30);
    assert(cache.find_touch(Key{3, 1, 1, 256, 0, 1}) == 0);

    // Proactive eviction to half (simulating OOM recovery) -> single sync for 2 destroys (40, then 10)
    const size_t n_ev = cache.evict_to(cache.size() / 2, before_destroy, destroy_fn);
    assert(n_ev == 2);
    assert(cache.size() == 2);
    assert(sync_calls == 2);
    assert(destroyed.size() == 3 && destroyed[1] == 40 && destroyed[2] == 10);
    assert(cache.find_touch(Key{2, 1, 1, 256, 0, 1}) == 20);
    assert(cache.find_touch(Key{5, 1, 1, 256, 0, 1}) == 50);

    // Replace existing key 2 -> destroys old handle 20 and updates in place
    cache.put(Key{2, 1, 1, 256, 0, 1}, 200, 4, before_destroy, destroy_fn);
    assert(cache.size() == 2);
    assert(sync_calls == 3);
    assert(destroyed.size() == 4 && destroyed[3] == 20);
    assert(cache.find_touch(Key{2, 1, 1, 256, 0, 1}) == 200);

    // Unbounded mode (max_entries == 0) grows without eviction
    for (int i = 10; i < 20; ++i)
    {
        cache.put(Key{i, 2, 3, 1024, 1, 1}, i * 10, 0, before_destroy, destroy_fn);
    }
    assert(cache.size() == 12);
    assert(sync_calls == 3);

    // Clear destroys everything in one sync
    const size_t cleared = cache.clear(before_destroy, destroy_fn);
    assert(cleared == 12);
    assert(cache.empty());
    assert(sync_calls == 4);
    assert(destroyed.size() == 16);

    // Clear on empty cache does not call before_destroy
    assert(cache.clear(before_destroy, destroy_fn) == 0);
    assert(sync_calls == 4);

    // Cap == 1 edge case
    cache.put(Key{1, 0, 0, 256, 0, 0}, 111, 1, before_destroy, destroy_fn);
    cache.put(Key{2, 0, 0, 256, 0, 0}, 222, 1, before_destroy, destroy_fn);
    assert(cache.size() == 1);
    assert(cache.find_touch(Key{1, 0, 0, 256, 0, 0}) == 0);
    assert(cache.find_touch(Key{2, 0, 0, 256, 0, 0}) == 222);
    assert(destroyed.back() == 111);

    // Replace existing key while shrinking max_entries: single before_destroy across old + evicted handles
    cache.clear(before_destroy, destroy_fn);
    sync_calls = 0;
    destroyed.clear();
    cache.put(Key{1, 0, 0, 256, 0, 0}, 10, 0, before_destroy, destroy_fn);
    cache.put(Key{2, 0, 0, 256, 0, 0}, 20, 0, before_destroy, destroy_fn);
    cache.put(Key{3, 0, 0, 256, 0, 0}, 30, 0, before_destroy, destroy_fn);   // MRU->LRU: 3, 2, 1
    assert(cache.size() == 3 && sync_calls == 0);
    cache.put(Key{1, 0, 0, 256, 0, 0}, 100, 2, before_destroy, destroy_fn);  // promotes 1, destroys old 10 & LRU 20
    assert(cache.size() == 2);
    assert(sync_calls == 1);
    assert(destroyed.size() == 2 && destroyed[0] == 10 && destroyed[1] == 20);
    assert(cache.find_touch(Key{2, 0, 0, 256, 0, 0}) == 0);
    assert(cache.find_touch(Key{1, 0, 0, 256, 0, 0}) == 100);
    assert(cache.find_touch(Key{3, 0, 0, 256, 0, 0}) == 30);                 // MRU->LRU: 3, 1
    // Same-handle update while shrinking cap to 1: single sync, evicts LRU key 1
    cache.put(Key{3, 0, 0, 256, 0, 0}, 30, 1, before_destroy, destroy_fn);
    assert(cache.size() == 1);
    assert(sync_calls == 2);
    assert(destroyed.size() == 3 && destroyed[2] == 100);
    assert(cache.find_touch(Key{1, 0, 0, 256, 0, 0}) == 0);
    assert(cache.find_touch(Key{3, 0, 0, 256, 0, 0}) == 30);

    // Effective global span & split geometry consistency (shared between graph key and attn_forward launch)
    {
        using FwdKey = std::tuple<int, int, int, int, int, int, int>;
        auto make_key = [](int M, int window, int pos, int glob_span, int head_mode, int dec_grp_rows) -> FwdKey {
            const int eff = ink2::attn_effective_glob_span(glob_span, pos);
            const int sm_loc = ink2::attn_splits(false, window, pos);
            const int sm_glb = ink2::attn_splits(true, window, pos, eff);
            const int loc_flag = (pos < window) ? 1 : 0;
            return FwdKey{M, sm_loc, sm_glb, eff, loc_flag, head_mode, dec_grp_rows};
        };
        // Regression test: cap=524288 -> glob_span=2048; positions 33791 vs 33792 must NOT collide!
        const int eff_33791 = ink2::attn_effective_glob_span(2048, 33791);
        const int eff_33792 = ink2::attn_effective_glob_span(2048, 33792);
        assert(eff_33791 == 1024 && eff_33792 == 1024);
        assert(ink2::attn_splits(true, 1024, 33791, eff_33791) == 33);
        assert(ink2::attn_splits(true, 1024, 33792, eff_33792) == 34);
        assert(make_key(1, 1024, 33791, 2048, 0, 1) != make_key(1, 1024, 33792, 2048, 0, 1));

        // Regression test: 65535 -> 65536 effective span switch (1024 -> 2048)
        assert(ink2::attn_effective_glob_span(2048, 65535) == 1024);
        assert(ink2::attn_effective_glob_span(2048, 65536) == 2048);
        assert(ink2::attn_splits(true, 1024, 65535, 1024) == 64);
        assert(ink2::attn_splits(true, 1024, 65536, 2048) == 33);
        assert(make_key(1, 1024, 65535, 2048, 0, 1) != make_key(1, 1024, 65536, 2048, 0, 1));

        // Same split count (63) at different effective spans (1024 vs 2048) must produce distinct keys!
        assert(ink2::attn_splits(true, 1024, 63488, 1024) == 63);
        assert(ink2::attn_splits(true, 1024, 126976, 2048) == 63);
        assert(make_key(1, 1024, 63488, 2048, 0, 1) != make_key(1, 1024, 126976, 2048, 0, 1));

        // Local effective span & grouped decode row-tile distinction
        assert(ink2::attn_effective_local_span(1024, false) == ink2::ATTN_SPAN);
        assert(ink2::attn_effective_local_span(1024, true) == 1024);
        assert(ink2::attn_splits(false, 1024, 2048, ink2::attn_effective_local_span(1024, false)) == 4);
        assert(ink2::attn_splits(false, 1024, 2048, ink2::attn_effective_local_span(1024, true)) == 1);
        assert(make_key(8, 1024, 2048, 2048, 0, 1) != make_key(8, 1024, 2048, 2048, 0, 4));
    }

    printf("ink2_graph_cache_test: PASS (evictions, cap=1, shrinking-cap replace, non-copy/move + effective span/split geometry verified)\n");
    return 0;
}
