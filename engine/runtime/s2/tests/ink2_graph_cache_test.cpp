#include "ink2_graph_cache.h"
#include <cassert>
#include <cstdio>
#include <tuple>
#include <type_traits>
#include <vector>

int main()
{
    using Key = std::tuple<int, int, int, int, int>;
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
        cache.put(Key{i, 1, 1, 0, 1}, i * 10, 4, before_destroy, destroy_fn);
    }
    assert(cache.size() == 4);
    assert(sync_calls == 0);
    assert(destroyed.empty());

    // Touch key 1 and key 2 so LRU order from MRU->LRU becomes: 2, 1, 4, 3
    assert(cache.find_touch(Key{1, 1, 1, 0, 1}) == 10);
    assert(cache.find_touch(Key{2, 1, 1, 0, 1}) == 20);
    assert(cache.find_touch(Key{99, 1, 1, 0, 1}) == 0);

    // Insert key 5 under cap 4 -> evicts LRU key 3 (handle 30)
    cache.put(Key{5, 1, 1, 0, 1}, 50, 4, before_destroy, destroy_fn);
    assert(cache.size() == 4);
    assert(sync_calls == 1);
    assert(destroyed.size() == 1 && destroyed[0] == 30);
    assert(cache.find_touch(Key{3, 1, 1, 0, 1}) == 0);

    // Proactive eviction to half (simulating OOM recovery) -> single sync for 2 destroys (40, then 10)
    const size_t n_ev = cache.evict_to(cache.size() / 2, before_destroy, destroy_fn);
    assert(n_ev == 2);
    assert(cache.size() == 2);
    assert(sync_calls == 2);
    assert(destroyed.size() == 3 && destroyed[1] == 40 && destroyed[2] == 10);
    assert(cache.find_touch(Key{2, 1, 1, 0, 1}) == 20);
    assert(cache.find_touch(Key{5, 1, 1, 0, 1}) == 50);

    // Replace existing key 2 -> destroys old handle 20 and updates in place
    cache.put(Key{2, 1, 1, 0, 1}, 200, 4, before_destroy, destroy_fn);
    assert(cache.size() == 2);
    assert(sync_calls == 3);
    assert(destroyed.size() == 4 && destroyed[3] == 20);
    assert(cache.find_touch(Key{2, 1, 1, 0, 1}) == 200);

    // Unbounded mode (max_entries == 0) grows without eviction
    for (int i = 10; i < 20; ++i)
    {
        cache.put(Key{i, 2, 3, 1, 1}, i * 10, 0, before_destroy, destroy_fn);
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
    cache.put(Key{1, 0, 0, 0, 0}, 111, 1, before_destroy, destroy_fn);
    cache.put(Key{2, 0, 0, 0, 0}, 222, 1, before_destroy, destroy_fn);
    assert(cache.size() == 1);
    assert(cache.find_touch(Key{1, 0, 0, 0, 0}) == 0);
    assert(cache.find_touch(Key{2, 0, 0, 0, 0}) == 222);
    assert(destroyed.back() == 111);

    // Replace existing key while shrinking max_entries: single before_destroy across old + evicted handles
    cache.clear(before_destroy, destroy_fn);
    sync_calls = 0;
    destroyed.clear();
    cache.put(Key{1, 0, 0, 0, 0}, 10, 0, before_destroy, destroy_fn);
    cache.put(Key{2, 0, 0, 0, 0}, 20, 0, before_destroy, destroy_fn);
    cache.put(Key{3, 0, 0, 0, 0}, 30, 0, before_destroy, destroy_fn);   // MRU->LRU: 3, 2, 1
    assert(cache.size() == 3 && sync_calls == 0);
    cache.put(Key{1, 0, 0, 0, 0}, 100, 2, before_destroy, destroy_fn);  // promotes 1, destroys old 10 & LRU 20
    assert(cache.size() == 2);
    assert(sync_calls == 1);
    assert(destroyed.size() == 2 && destroyed[0] == 10 && destroyed[1] == 20);
    assert(cache.find_touch(Key{2, 0, 0, 0, 0}) == 0);
    assert(cache.find_touch(Key{1, 0, 0, 0, 0}) == 100);
    assert(cache.find_touch(Key{3, 0, 0, 0, 0}) == 30);                 // MRU->LRU: 3, 1
    // Same-handle update while shrinking cap to 1: single sync, evicts LRU key 1
    cache.put(Key{3, 0, 0, 0, 0}, 30, 1, before_destroy, destroy_fn);
    assert(cache.size() == 1);
    assert(sync_calls == 2);
    assert(destroyed.size() == 3 && destroyed[2] == 100);
    assert(cache.find_touch(Key{1, 0, 0, 0, 0}) == 0);
    assert(cache.find_touch(Key{3, 0, 0, 0, 0}) == 30);

    printf("ink2_graph_cache_test: PASS (evictions, cap=1, shrinking-cap replace, non-copy/move verified)\n");
    return 0;
}
