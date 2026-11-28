#pragma once
#include <cstddef>
#include <iterator>
#include <list>
#include <map>
#include <utility>

namespace ink2rt
{
// Bounded LRU cache for instantiated CUDA graph executables (header-only, host-testable).
template <class Key, class Handle>
class GraphLruCache
{
public:
    GraphLruCache() = default;
    GraphLruCache(const GraphLruCache&) = delete;
    GraphLruCache& operator=(const GraphLruCache&) = delete;
    GraphLruCache(GraphLruCache&&) = delete;
    GraphLruCache& operator=(GraphLruCache&&) = delete;

    size_t size() const { return lru_.size(); }
    bool empty() const { return lru_.empty(); }

    // Lookup key; on hit, promote to MRU and return handle. On miss, return Handle{}.
    Handle find_touch(const Key& k)
    {
        auto it = index_.find(k);
        if (it == index_.end()) return Handle{};
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
    }

    // Evict least-recently-used entries until size() <= target.
    // Calls before_destroy() at most once before destroying any handle.
    template <class BeforeDestroy, class DestroyFn>
    size_t evict_to(size_t target, BeforeDestroy&& before_destroy, DestroyFn&& destroy)
    {
        if (lru_.size() <= target) return 0;
        before_destroy();
        size_t evicted = 0;
        while (lru_.size() > target)
        {
            auto last = std::prev(lru_.end());
            Handle h = last->second;
            index_.erase(last->first);
            lru_.erase(last);
            destroy(h);
            ++evicted;
        }
        return evicted;
    }

    // Insert or replace key at MRU, enforcing max_entries (>0) via LRU eviction.
    // Calls before_destroy() at most once across replaced and evicted handles.
    template <class BeforeDestroy, class DestroyFn>
    void put(const Key& k, Handle h, size_t max_entries, BeforeDestroy&& before_destroy, DestroyFn&& destroy)
    {
        auto it = index_.find(k);
        if (it != index_.end())
        {
            Handle old = it->second->second;
            it->second->second = h;
            lru_.splice(lru_.begin(), lru_, it->second);
            const bool drop_old = (old != h);
            const bool trim = (max_entries > 0 && lru_.size() > max_entries);
            if (drop_old || trim)
            {
                before_destroy();
                if (drop_old) destroy(old);
                while (max_entries > 0 && lru_.size() > max_entries)
                {
                    auto last = std::prev(lru_.end());
                    Handle ev = last->second;
                    index_.erase(last->first);
                    lru_.erase(last);
                    destroy(ev);
                }
            }
            return;
        }
        if (max_entries > 0 && lru_.size() >= max_entries)
        {
            evict_to(max_entries - 1, before_destroy, destroy);
        }
        lru_.emplace_front(k, h);
        index_.emplace(k, lru_.begin());
    }

    template <class BeforeDestroy, class DestroyFn>
    size_t clear(BeforeDestroy&& before_destroy, DestroyFn&& destroy)
    {
        return evict_to(0, before_destroy, destroy);
    }

private:
    using List = std::list<std::pair<Key, Handle>>;
    List lru_;
    std::map<Key, typename List::iterator> index_;
};
}   // namespace ink2rt
