// Engram row store (host only, no CUDA): the 256-byte E4M3 rows of this rank's slice of a layer's table, read from NVMe with
// O_DIRECT behind a set-associative row cache. Contract: docs/DEEPSEEK-ENGRAM.md section 3 step 2 and section 4.
//
//   file      PREFIX.engram.L###.w8, u8 [part][256], rank r serves global rows [first, first+valid), file row = id - first.
//   columns   opt-in: ids stay global, files carry disjoint column runs; foreign check uses the same ColShard as device dequant.
//   request   O_DIRECT needs an aligned offset, length and buffer. The store asks statx for the file's dio_offset_align / dio_mem_align,
//             reads the aligned block (default 4096 B = 16 rows) that holds the row and copies the 256 B out of it. A row never
//             straddles a block. Rows of one fetch that share a block share one read; the same row asked twice is read once.
//   cache     16-way (knob) set-associative, true LRU per set, keeps 256-B rows (not blocks). Key = (table, id).
//   threads   a persistent pool of blocking pread() workers (default 32; 64 is fastest for prefill); decode needs about 20 reads a step, a prefill
//             chunk thousands, and the pool is sized for the latter.
//   fetch     one call per (table, step or chunk): ids[n] -> dst[n][256]. Rows this rank does not own are skipped (dst untouched, the
//             caller zeroes or ignores them). dst may be null: the call then only warms the cache (prefetch).
// A fetch is serialized by a mutex; reads run on the pool, or one raw io_uring driven by the fetch thread.
// The serialized lane owns the ring, shared by exact fetch and cache warm; no extra I/O threads.
//   keepalive opt-in (StoreOpts::keepalive_ms > 0, O_DIRECT table 0 only): while fetches are active (one in the last 250 ms), a thread
//             reads 4 blocks of table 0 when no fetch has read the drive for keepalive_ms, so the drive does not idle-sleep between
//             decode steps. It reads into its own buffer (the cache and results do not change), never takes the fetch mutex, sleeps
//             with no I/O when fetches stop, and on a failed read logs once and stops itself (fetches are not affected).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "hash.h"
#include "col_shard.h"
#include "uring_reader.h"

namespace ds41 { namespace engram {

// Rows [row0, row0 + rows) of a table at byte `off` of the file `path`: one run of the release's split files.
struct TableRun
{
    std::string path;
    int64_t row0 = 0, rows = 0;
    uint64_t off = 0;
};

struct TableFile
{
    std::string path;       // a file of rows [first, first + valid) from byte 0, when `runs` is empty
    int64_t first = 0;      // first global row this rank serves
    int64_t valid = 0;      // rows it serves (the file may hold more: pad rows up to `part`)
    std::vector<TableRun> runs;   // ascending, consecutive within each owned range
    ColShard columns{};            // disabled: contiguous; enabled: only these column ranges
};

struct StoreOpts
{
    size_t cache_bytes = 4ull << 30;   // GR8_DS_ENGRAM_CACHE_MIB
    int ways = 16;                     // GR8_DS_ENGRAM_WAYS, 1..16
    int io_threads = 32;               // GR8_DS_ENGRAM_IO_THREADS (64 is fastest for prefill)
    int io_uring = 128;                  // GR8_DS_ENGRAM_IO_URING: 0 = pread pool; positive = queue depth
    int io_uring_pad = kUringPadAuto;    // GR8_URING_PAD: -1 = auto boot probe, 0/1 = off, 2..64 = pad modulus
    size_t block = 4096;                 // smallest read; raised to the file's dio_offset_align if that is larger
    bool direct = true;                // false: buffered pread (tmpfs, or a filesystem that refuses O_DIRECT)
    int keepalive_ms = 0;              // GR8_DS_ENGRAM_KEEPALIVE_MS (boot default 15); 0 = no keepalive thread
};

struct FetchStats
{
    uint32_t req = 0, foreign = 0, hits = 0;   // requests, rows owned by another rank (skipped), rows served from the cache
    uint32_t miss_req = 0, miss_uniq = 0;      // requests that missed, distinct rows among them
    uint32_t blocks = 0;                       // reads issued
    uint64_t bytes = 0;                        // bytes read from the file
    double lookup_us = 0, io_us = 0, total_us = 0;
    int err = 0;                               // errno of the first failed read (0 = none)
    void add(const FetchStats& o)
    {
        req += o.req; foreign += o.foreign; hits += o.hits; miss_req += o.miss_req; miss_uniq += o.miss_uniq; blocks += o.blocks;
        bytes += o.bytes; lookup_us += o.lookup_us; io_us += o.io_us; total_us += o.total_us;
        if (!err) err = o.err;
    }
};

inline uint32_t row_tag(int table, uint32_t id) { return ((uint32_t)table << 30) | (id + 1); }   // 0 = empty slot; ids < 2^30 - 1

// Set-associative cache of 256-B rows, true LRU per set (order word: nibble p = the way at recency p, 0 = most recent).
class RowCache
{
public:
    ~RowCache() { if (slots_) munmap(slots_, (size_t)nsets_ * ways_ * kRowBytes); }
    bool init(size_t bytes, int ways, std::string* err)
    {
        if (ways < 1 || ways > 16) { *err = "cache ways must be 1..16"; return false; }
        const size_t nslots = bytes / kRowBytes;
        nsets_ = nslots / (size_t)ways;
        if (!nsets_) { *err = "cache smaller than one set"; return false; }
        ways_ = ways;
        void* m = mmap(nullptr, nsets_ * ways_ * kRowBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) { *err = std::string("cache mmap: ") + strerror(errno); nsets_ = 0; return false; }
        slots_ = (uint8_t*)m;
        tags_.assign(nsets_ * ways_, 0);
        uint64_t o = 0;
        for (int p = 0; p < 16; ++p) o |= (uint64_t)p << (4 * p);
        order_.assign(nsets_, o);
        return true;
    }
    size_t sets() const { return nsets_; }
    int ways() const { return ways_; }
    size_t rows() const { return nsets_ * (size_t)ways_; }
    // the cached row (and mark it most recent), or null
    const uint8_t* find(uint32_t tag)
    {
        const size_t s = set_of(tag);
        const uint32_t* t = &tags_[s * ways_];
        for (int w = 0; w < ways_; ++w)
            if (t[w] == tag) { touch(s, w); return slots_ + (s * ways_ + w) * kRowBytes; }
        return nullptr;
    }
    // put a row that is not in the cache: an empty way, else the least recent one
    void insert(uint32_t tag, const uint8_t* row)
    {
        const size_t s = set_of(tag);
        uint32_t* t = &tags_[s * ways_];
        int v = -1;
        for (int w = 0; w < ways_; ++w) if (t[w] == 0) { v = w; break; }
        if (v < 0) v = (int)((order_[s] >> (4 * (ways_ - 1))) & 15);
        t[v] = tag;
        memcpy(slots_ + (s * ways_ + v) * kRowBytes, row, kRowBytes);
        touch(s, v);
    }
private:
    size_t set_of(uint32_t tag) const { return (size_t)((((uint64_t)tag * 0x9E3779B97F4A7C15ull) >> 32) * nsets_ >> 32); }
    void touch(size_t s, int w)
    {
        const uint64_t o = order_[s];
        int p = 0;
        while (((o >> (4 * p)) & 15) != (uint64_t)w) ++p;
        const uint64_t low = p ? (o & ((1ull << (4 * p)) - 1)) : 0;
        const uint64_t high = p >= 15 ? 0 : ((o >> (4 * (p + 1))) << (4 * (p + 1)));
        order_[s] = high | (low << 4) | (uint64_t)w;
    }
    uint8_t* slots_ = nullptr;
    size_t nsets_ = 0;
    int ways_ = 0;
    std::vector<uint32_t> tags_;
    std::vector<uint64_t> order_;
};

// Persistent pool of blocking readers. Each worker owns one aligned buffer of `bufsz` bytes.
class IoPool
{
public:
    ~IoPool()
    {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    bool start(int n, size_t bufsz, size_t align)
    {
        n_ = n;
        for (int i = 0; i < n; ++i) th_.emplace_back([this, bufsz, align] { loop(bufsz, align); });
        return true;
    }
    // run fn(i, buf) for i in [0, n) on the pool and wait
    void run(int n, const std::function<void(int, uint8_t*)>& fn)
    {
        if (n <= 0) return;
        {
            std::lock_guard<std::mutex> g(mu_);
            fn_ = &fn;
            remaining_ = n;
            for (int i = 0; i < n; ++i) q_.push_back(i);
        }
        const int wake = std::min(n, n_);
        for (int i = 0; i < wake; ++i) cv_.notify_one();
        std::unique_lock<std::mutex> g(mu_);
        done_.wait(g, [this] { return remaining_ == 0; });
    }
private:
    void loop(size_t bufsz, size_t align)
    {
        void* raw = nullptr;
        if (posix_memalign(&raw, align, bufsz) != 0) raw = nullptr;
        uint8_t* buf = (uint8_t*)raw;
        for (;;)
        {
            int i;
            const std::function<void(int, uint8_t*)>* fn;
            {
                std::unique_lock<std::mutex> g(mu_);
                cv_.wait(g, [this] { return stop_ || !q_.empty(); });
                if (q_.empty()) break;   // stop_ and drained
                i = q_.front();
                q_.pop_front();
                fn = fn_;
            }
            (*fn)(i, buf);
            {
                std::lock_guard<std::mutex> g(mu_);
                if (--remaining_ == 0) done_.notify_all();
            }
        }
        free(buf);
    }
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::deque<int> q_;
    const std::function<void(int, uint8_t*)>* fn_ = nullptr;
    int remaining_ = 0, n_ = 0;
    bool stop_ = false;
};

class RowStore
{
public:
    ~RowStore()
    {
        stop_keepalive();   // before the readers and the descriptors go
        uring_.reset();
        pool_.reset();   // join the workers before the descriptors go
        for (auto& t : tab_) for (auto& r : t.runs) if (r.fd >= 0) close(r.fd);
    }

    bool open(const std::vector<TableFile>& files, const StoreOpts& o, std::string* err)
    {
        stop_keepalive();
        opts_ = o;
        size_t align = 4096;
        block_ = o.block;
        for (const TableFile& f : files)
        {
            Tab t;
            t.first = f.first;
            t.valid = f.valid;
            t.columns = f.columns;
            if (f.first < 0 || f.valid < 0 || (f.columns.enabled ? f.columns.rows != f.valid : f.first + f.valid >= (1ll << 30) - 1)) { *err = f.path + ": row range outside the 30-bit tag space"; return false; }
            std::vector<TableRun> runs = f.runs;
            if (runs.empty() && !f.columns.enabled) runs.push_back({f.path, f.first, f.valid, 0});
            int64_t next = f.columns.enabled ? 0 : f.first;
            for (const TableRun& tr : runs)
            {
                if (f.columns.enabled ? !f.columns.run(tr.row0, tr.rows, next) : (tr.row0 != next || tr.rows < 0)) { *err = tr.path + ": runs are not consecutive from the first row"; return false; }
                next += tr.rows;
                Run r;
                r.row0 = tr.row0; r.rows = tr.rows; r.off = tr.off;
                r.fd = ::open(tr.path.c_str(), O_RDONLY | O_CLOEXEC | (o.direct ? O_DIRECT : 0));
                if (r.fd < 0 && o.direct && errno == EINVAL)
                {
                    r.fd = ::open(tr.path.c_str(), O_RDONLY | O_CLOEXEC);   // the filesystem refuses O_DIRECT: buffered, said in the stats
                    t.direct = false;
                }
                else t.direct = t.direct && o.direct;
                if (r.fd < 0) { *err = tr.path + ": open: " + strerror(errno); return false; }
                struct stat st;
                if (fstat(r.fd, &st) != 0) { *err = tr.path + ": fstat: " + strerror(errno); return false; }
                if ((uint64_t)st.st_size < tr.off + (uint64_t)tr.rows * kRowBytes) { *err = tr.path + ": file holds fewer bytes than its rows * 256"; return false; }
                if (tr.off % kRowBytes) { *err = tr.path + ": a run's offset is not a multiple of 256"; return false; }
                if (t.direct)
                {
#ifdef STATX_DIOALIGN
                    struct statx sx;
                    if (statx(r.fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) && sx.stx_dio_offset_align)
                    {
                        block_ = std::max<size_t>(block_, sx.stx_dio_offset_align);
                        align = std::max<size_t>(align, std::max<size_t>(sx.stx_dio_mem_align, sx.stx_dio_offset_align));
                    }
#endif
                }
                t.runs.push_back(r);
            }
            if (next != (f.columns.enabled ? f.valid : f.first + f.valid)) { *err = f.path + ": runs do not cover the valid rows"; return false; }
            tab_.push_back(t);
        }
        size_t b = 256;
        while (b < block_) b <<= 1;   // power of two, multiple of 256: a row never straddles a block
        block_ = b;
        align = std::max(align, block_);
        if (!cache_.init(o.cache_bytes, o.ways, err)) return false;
        pad_probe_ = {};
        if (o.io_uring > 0)
        {
            bool all_direct = !tab_.empty();
            for (const auto& t : tab_) all_direct = all_direct && t.direct;
            const unsigned explicit_pad = (all_direct && o.io_uring_pad > 1) ? (unsigned)o.io_uring_pad : 0u;
            uring_.reset(new UringReader());
            const int e = uring_->start((unsigned)o.io_uring, block_, align, explicit_pad);
            if (e)
            {
                uring_.reset();
                static std::once_flag unavailable;
                std::call_once(unavailable, [e] {
                    fprintf(stderr, "# ds41 engram io_uring unavailable errno=%d, using pread pool\n", e);
                });
            }
            else if (all_direct && o.io_uring_pad == kUringPadAuto)
            {
                const Run* best = nullptr;
                uint64_t best_bytes = 0;
                for (const auto& t : tab_)
                    for (const auto& r : t.runs)
                    {
                        const uint64_t bytes = r.rows > 0 ? (uint64_t)r.rows * kRowBytes : 0;
                        if (r.fd >= 0 && bytes > best_bytes) { best = &r; best_bytes = bytes; }
                    }
                if (best) uring_->probe_pad_mod(best->fd, best->off, best_bytes, &pad_probe_);
                if (const int b = uring_->broken())
                {
                    // The probe's fatal enter retired the ring: fall back to the pread pool, never keep a dead reader.
                    uring_.reset();
                    pad_probe_ = {};
                    fprintf(stderr, "# ds41 engram io_uring failed during pad probe errno=%d, using pread pool\n", b);
                }
            }
        }
        if (!uring_)
        {
            pool_.reset(new IoPool());
            pool_->start(std::max(1, o.io_threads), block_, align);
        }
        static std::once_flag reader;
        std::call_once(reader, [&] {
            if (uring_)
            {
                if (pad_probe_.ran)
                    fprintf(stderr, "# ds41 engram reader=uring qd=%d pad=%u (auto: n1=%.1fus n8=%.1fus probe=%.2fms)\n",
                            o.io_uring, uring_->pad_mod(), pad_probe_.n1_us, pad_probe_.n8_us, pad_probe_.probe_ms);
                else
                    fprintf(stderr, "# ds41 engram reader=uring qd=%d pad=%u\n", o.io_uring, uring_->pad_mod());
            }
            else fprintf(stderr, "# ds41 engram reader=pread threads=%d\n", std::max(1, o.io_threads));
        });
        start_keepalive(o.keepalive_ms, align);
        return true;
    }

    bool using_uring() const { return bool(uring_); }
    unsigned uring_pad() const { return uring_ ? uring_->pad_mod() : 0u; }
    const PadProbeResult& pad_probe() const { return pad_probe_; }
    size_t block() const { return block_; }
    bool direct(int table) const { return tab_[table].direct; }
    const RowCache& cache() const { return cache_; }
    const FetchStats& totals() const { return total_; }
    uint64_t fetches() const { return nfetch_; }

    struct KeepaliveStats { uint64_t ticks = 0, reads = 0, errors = 0, max_us = 0; };
    KeepaliveStats keepalive_stats() const
    {
        KeepaliveStats k;
        k.ticks = ka_ticks_.load(std::memory_order_relaxed);
        k.reads = ka_reads_.load(std::memory_order_relaxed);
        k.errors = ka_errors_.load(std::memory_order_relaxed);
        k.max_us = ka_max_us_.load(std::memory_order_relaxed);
        return k;
    }
    bool keepalive_running() const { return ka_th_.joinable(); }
    uint64_t keepalive_blocks() const { return ka_total_blocks_; }

    // ids[n] -> dst[n][256] (null: warm the cache only). Returns 0, or the errno of a failed read (stats->err).
    int fetch(int table, const uint32_t* ids, size_t n, uint8_t* dst, FetchStats* stats = nullptr)
    {
        ka_note_fetch();
        std::lock_guard<std::mutex> lk(mu_);
        FetchStats st;
        const auto t0 = Clock::now();
        const Tab& T = tab_[table];
        st.req = (uint32_t)n;

        struct Miss { uint32_t id, req; };
        std::vector<Miss> miss;
        for (size_t i = 0; i < n; ++i)
        {
            const int64_t id = ids[i];
            if (T.columns.enabled ? T.columns.at((uint32_t)id) < 0 : (id < T.first || id >= T.first + T.valid)) { ++st.foreign; continue; }
            const uint8_t* row = cache_.find(row_tag(table, (uint32_t)id));
            if (row)
            {
                ++st.hits;
                if (dst) memcpy(dst + i * kRowBytes, row, kRowBytes);
            }
            else miss.push_back({(uint32_t)id, (uint32_t)i});
        }
        st.miss_req = (uint32_t)miss.size();
        const auto t1 = Clock::now();

        if (!miss.empty())
        {
            std::sort(miss.begin(), miss.end(), [](const Miss& a, const Miss& b) { return a.id != b.id ? a.id < b.id : a.req < b.req; });
            // distinct rows (uniq) and, per row, its range in `miss`
            std::vector<uint32_t> uid, ubeg;
            for (size_t k = 0; k < miss.size(); ++k)
                if (k == 0 || miss[k].id != miss[k - 1].id) { uid.push_back(miss[k].id); ubeg.push_back((uint32_t)k); }
            ubeg.push_back((uint32_t)miss.size());
            const size_t nu = uid.size();
            st.miss_uniq = (uint32_t)nu;
            std::vector<uint8_t> urow(nu * kRowBytes);
            // reads: consecutive distinct rows in the same block of the same run share one
            struct Task { uint64_t off; uint32_t u0, u1; int run; };
            std::vector<Task> tasks;
            std::vector<uint64_t> uoff(nu);   // each row's byte offset in its run's file
            int ri = 0;
            for (size_t u = 0; u < nu; ++u)
            {
                while (uid[u] >= T.runs[ri].row0 + T.runs[ri].rows) ++ri;   // ids ascend; foreign check admitted only rows in the validated runs
                const Run& R = T.runs[ri];
                uoff[u] = R.off + (uint64_t)(uid[u] - R.row0) * kRowBytes;
                const uint64_t blk = uoff[u] & ~(uint64_t)(block_ - 1);
                if (tasks.empty() || tasks.back().off != blk || tasks.back().run != ri) tasks.push_back({blk, (uint32_t)u, (uint32_t)u + 1, ri});
                else tasks.back().u1 = (uint32_t)u + 1;
            }
            st.blocks = (uint32_t)tasks.size();
            std::atomic<int> err{0};
            std::atomic<uint64_t> bytes{0};
            const size_t blk_sz = block_;
            if (uring_)
            {
                const int rc = uring_->run(tasks.size(), [&](size_t ti, io_uring_sqe& e) {
                    e.fd = T.runs[tasks[ti].run].fd;
                    e.off = tasks[ti].off;
                }, [&](size_t ti, const uint8_t* buf, int r) {
                    const Task& k = tasks[ti];
                    if (r < 0) { int z = 0; err.compare_exchange_strong(z, -r); return; }
                    bytes += (uint64_t)r;
                    for (uint32_t u = k.u0; u < k.u1; ++u)
                    {
                        const uint64_t in = uoff[u] - k.off;
                        if ((uint64_t)r < in + kRowBytes) { int z = 0; err.compare_exchange_strong(z, EIO); return; }
                        memcpy(&urow[(size_t)u * kRowBytes], buf + in, kRowBytes);
                    }
                });
                if (rc) { int z = 0; err.compare_exchange_strong(z, rc); }
            }
            else pool_->run((int)tasks.size(), [&](int ti, uint8_t* buf)
            {
                const Task& k = tasks[ti];
                ssize_t r;
                do r = pread(T.runs[k.run].fd, buf, blk_sz, (off_t)k.off); while (r < 0 && errno == EINTR);
                if (r < 0) { int z = 0; err.compare_exchange_strong(z, errno); return; }
                bytes += (uint64_t)r;
                for (uint32_t u = k.u0; u < k.u1; ++u)
                {
                    const uint64_t in = uoff[u] - k.off;
                    if ((uint64_t)r < in + kRowBytes) { int z = 0; err.compare_exchange_strong(z, EIO); return; }   // short read inside the row
                    memcpy(&urow[(size_t)u * kRowBytes], buf + in, kRowBytes);
                }
            });
            st.bytes = bytes.load();
            st.err = err.load();
            if (!st.err)
                for (size_t u = 0; u < nu; ++u)
                {
                    const uint8_t* row = &urow[u * kRowBytes];
                    if (dst) for (uint32_t k = ubeg[u]; k < ubeg[u + 1]; ++k) memcpy(dst + (size_t)miss[k].req * kRowBytes, row, kRowBytes);
                    cache_.insert(row_tag(table, uid[u]), row);
                }
        }
        const auto t2 = Clock::now();
        st.lookup_us = us(t0, t1);
        st.io_us = us(t1, t2);
        st.total_us = us(t0, t2);
        total_.add(st);
        ++nfetch_;
        {
            const int64_t t2n = ns_of(t2);
            if (st.blocks > 0) ka_last_io_ns_.store(t2n, std::memory_order_release);
            ka_mark_fetch(t2n);   // fetch end: wakes a thread that parked during a fetch longer than the active window
        }
        if (stats) *stats = st;
        return st.err;
    }

    static std::string line(const FetchStats& s)
    {
        char b[256];
        snprintf(b, sizeof b, "engram fetch: req %u foreign %u hit %u miss %u (uniq %u) reads %u %.1f KiB; lookup %.0f us, io %.0f us, total %.0f us%s",
                 s.req, s.foreign, s.hits, s.miss_req, s.miss_uniq, s.blocks, s.bytes / 1024.0, s.lookup_us, s.io_us, s.total_us, s.err ? " ERROR" : "");
        return b;
    }

private:
    using Clock = std::chrono::steady_clock;
    static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
    static int64_t ns_of(Clock::time_point t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); }
    static int64_t now_ns() { return ns_of(Clock::now()); }

    // ---- keepalive
    static constexpr int64_t kActiveWindowNs = 250000000;   // fetches in the last 250 ms = active
    static constexpr int kKeepaliveReads = 4;               // blocks per tick
    static constexpr uint64_t kKeepaliveStride = 131071;    // block stride between reads (prime): spread, no sequential read-ahead
    struct KaRun { int fd; uint64_t base_off, nblocks; };

    // Called at fetch start AND at fetch end: mark activity at t and wake the keepalive thread when it may be parked (the previous
    // mark is older than the active window). The end call matters: a fetch longer than the window lets the thread park while it
    // runs, and the next fetches (short gaps) would then never see an idle edge. The thread checks its park condition under ka_mu_
    // and this notify takes ka_mu_ after the store, so the wake cannot be lost.
    void ka_mark_fetch(int64_t t)
    {
        const int64_t prev = ka_last_fetch_ns_.exchange(t, std::memory_order_acq_rel);
        if (ka_th_.joinable() && t - prev > kActiveWindowNs)
        {
            std::lock_guard<std::mutex> g(ka_mu_);   // the idle -> active edge only; never held across I/O
            ka_cv_.notify_one();
        }
    }
    void ka_note_fetch()
    {
        if (!ka_th_.joinable()) return;
        ka_mark_fetch(now_ns());
    }
    void start_keepalive(int ms, size_t align)
    {
        ka_runs_.clear();
        ka_total_blocks_ = 0;
        if (ms <= 0 || tab_.empty() || !tab_[0].direct) return;
        for (const Run& r : tab_[0].runs)
        {
            const uint64_t end = r.off + (uint64_t)r.rows * kRowBytes;
            if (r.fd < 0 || (uint64_t)r.rows * kRowBytes < block_) continue;
            const uint64_t base = (r.off + block_ - 1) & ~(uint64_t)(block_ - 1);
            if (base >= end) continue;
            const uint64_t nb = (end - base) / block_;   // whole aligned blocks inside [off, end): never past the run or EOF
            if (nb < 1) continue;
            ka_runs_.push_back({r.fd, base, nb});
            ka_total_blocks_ += nb;
        }
        if (!ka_total_blocks_) return;
        void* raw = nullptr;
        if (posix_memalign(&raw, std::max(align, block_), block_) != 0) { ka_runs_.clear(); ka_total_blocks_ = 0; return; }
        ka_buf_ = (uint8_t*)raw;
        ka_stop_ = false;
        ka_last_fetch_ns_.store(now_ns() - 2 * kActiveWindowNs, std::memory_order_release);   // idle until the first fetch
        ka_last_io_ns_.store(0, std::memory_order_release);
        ka_th_ = std::thread([this, ms] { ka_loop((int64_t)ms * 1000000); });
    }
    void stop_keepalive()
    {
        if (ka_th_.joinable())
        {
            {
                std::lock_guard<std::mutex> g(ka_mu_);
                ka_stop_ = true;
            }
            ka_cv_.notify_all();
            ka_th_.join();
        }
        free(ka_buf_);
        ka_buf_ = nullptr;
        ka_runs_.clear();
        ka_total_blocks_ = 0;
    }
    // block index i of the eligible runs -> (fd, byte offset)
    void ka_block(uint64_t i, int* fd, uint64_t* off) const
    {
        for (const KaRun& r : ka_runs_)
        {
            if (i < r.nblocks) { *fd = r.fd; *off = r.base_off + i * block_; return; }
            i -= r.nblocks;
        }
        *fd = ka_runs_.back().fd;
        *off = ka_runs_.back().base_off;
    }
    void ka_loop(int64_t interval_ns)
    {
        uint64_t cursor = 0;
        std::unique_lock<std::mutex> g(ka_mu_);
        for (;;)
        {
            if (ka_stop_) return;
            const int64_t t = now_ns();
            const int64_t since_fetch = t - ka_last_fetch_ns_.load(std::memory_order_acquire);
            if (since_fetch > kActiveWindowNs)
            {   // idle: park until a fetch starts (ka_note_fetch) or stop; no CPU, no I/O
                ka_cv_.wait(g, [&] { return ka_stop_ || now_ns() - ka_last_fetch_ns_.load(std::memory_order_acquire) <= kActiveWindowNs; });
                continue;
            }
            const int64_t since_io = t - ka_last_io_ns_.load(std::memory_order_acquire);
            if (since_io < interval_ns)
            {
                const int64_t wait = std::min(interval_ns - since_io, kActiveWindowNs - since_fetch + 1);
                ka_cv_.wait_for(g, std::chrono::nanoseconds(std::max<int64_t>(wait, 100000)));
                continue;
            }
            g.unlock();   // the reads run without any lock
            int64_t max_ns = 0;
            for (int k = 0; k < kKeepaliveReads; ++k)
            {
                cursor = (cursor + kKeepaliveStride) % ka_total_blocks_;
                int fd;
                uint64_t off;
                ka_block(cursor, &fd, &off);
                const int64_t a = now_ns();
                ssize_t r;
                do r = pread(fd, ka_buf_, block_, (off_t)off); while (r < 0 && errno == EINTR);
                const int e = r < 0 ? errno : 0;
                max_ns = std::max(max_ns, now_ns() - a);
                if (r < (ssize_t)block_)
                {   // fail-safe: stop the keepalive only; fetch() and its error state are untouched
                    ka_errors_.fetch_add(1, std::memory_order_relaxed);
                    fprintf(stderr, "# ds41 engram keepalive stopped after pread rc=%lld errno=%d\n", (long long)r, e);
                    return;
                }
                ka_reads_.fetch_add(1, std::memory_order_relaxed);
            }
            ka_last_io_ns_.store(now_ns(), std::memory_order_release);
            ka_ticks_.fetch_add(1, std::memory_order_relaxed);
            const uint64_t mu = (uint64_t)(max_ns / 1000);
            if (mu > ka_max_us_.load(std::memory_order_relaxed)) ka_max_us_.store(mu, std::memory_order_relaxed);   // the only writer
            g.lock();
        }
    }
    struct Run
    {
        int fd = -1;
        int64_t row0 = 0, rows = 0;
        uint64_t off = 0;
    };
    struct Tab
    {
        std::vector<Run> runs;
        int64_t first = 0, valid = 0;
        ColShard columns{};
        bool direct = true;
    };
    StoreOpts opts_;
    size_t block_ = 4096;
    std::vector<Tab> tab_;
    RowCache cache_;
    std::unique_ptr<IoPool> pool_;
    std::unique_ptr<UringReader> uring_;
    PadProbeResult pad_probe_{};
    std::mutex mu_;
    FetchStats total_;
    uint64_t nfetch_ = 0;
    // keepalive (its own mutex, for the cv only; RowStore::mu_ is never taken by the keepalive thread)
    std::vector<KaRun> ka_runs_;
    uint64_t ka_total_blocks_ = 0;
    uint8_t* ka_buf_ = nullptr;
    std::thread ka_th_;
    std::mutex ka_mu_;
    std::condition_variable ka_cv_;
    bool ka_stop_ = false;
    std::atomic<int64_t> ka_last_fetch_ns_{0}, ka_last_io_ns_{0};
    std::atomic<uint64_t> ka_ticks_{0}, ka_reads_{0}, ka_errors_{0}, ka_max_us_{0};
};

}}  // namespace ds41::engram
