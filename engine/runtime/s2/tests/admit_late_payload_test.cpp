// An ADMIT's request bytes that reach a worker slowly (a ~770K-token prompt is ~3.6 MB, three peers on a 100 Mb/s
// control link: ~0.9 s) while a session decodes. The head anchors a notice NOTICE_MAX boundaries ahead (control.rs
// event), so a notice queued behind the bytes must not let the head stop at the target while a worker, which does not
// hold it yet, departs it: that worker's next step waits forever for rank 0 (ERR_QS) and the notice, when it lands,
// is refused as a late event notice.
// Here: cmd.0 decodes on two ranks whose steps are coupled as one TP collective each (a rank's k-th prefill quantum or
// step returns once every rank entered its k-th), and a relay on the head-to-worker link holds cmd.1's REQUEST frame
// and every frame after it. It releases them on state, never on time: once the head has stopped at the event boundary
// while the worker launched a step past it (the failure), or once the worker has run 8 * NOTICE_MAX steps since the
// hold (the bytes took longer than a notice's lookahead). Asserted: the first never happens, no rank fails, and both
// ranks bind cmd.1 at the same step count. The coupled wait gives up after 5 s only so a failure ends the test.
// Real Service, Driver, scheduler, pool and event gate on two ranks over socket pairs; the rest of the native layer is a
// stand-in with no GPU. A prefill quantum and a step each sleep 1 ms to stand for a real step's milliseconds: unpaced,
// a step here takes microseconds, and NOTICE_MAX boundaries can pass before even a small notice with no frame held
// reaches the worker, which then refuses it as late on any build. Build and run: see scripts/host_tests.sh.
#include "s2/service.h"
#include <arpa/inet.h>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace g6s2;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

constexpr uint32_t PROMPT = 40;
constexpr uint64_t HELD_REQUEST = 2;   // cmd.1's
constexpr long RELEASE_STEPS = 8 * long(NOTICE_MAX);   // a boundary is one or two steps here

static std::string req_bytes(int i, int n_gen) {
    std::string prompt;
    for (uint32_t t = 0; t < PROMPT; ++t) prompt += (t ? "," : "") + std::to_string(100 + 7 * i + t);
    return "n_gen " + std::to_string(n_gen) + " temp 0 seed 1 min 0 stop -\n" + prompt + "\n";
}

// what the ranks have done, which the coupled steps and the relay wait on
struct Shared {
    std::mutex mu;
    std::condition_variable cv;
    long entered[2] = {0, 0};   // prefill quanta + steps each rank has started
    long fences[2] = {0, 0};    // event boundaries each rank has stopped at
    bool stop = false;
};

struct Rank {
    unsigned r;
    Shared& sh;
    std::vector<long> bind_at;   // entered[r] at each grant's bind, in grant order (under sh.mu)
    RunPool pool{1024, 1024, 64 * 1024};
    // one TP collective: this rank's k-th step returns once the other rank entered its k-th
    void step() {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::unique_lock<std::mutex> l(sh.mu);
        const long k = ++sh.entered[r];
        sh.cv.notify_all();
        if (!sh.cv.wait_for(l, std::chrono::seconds(5), [&] { return sh.entered[1 - r] >= k || sh.stop; }))
            throw std::runtime_error("gather timeout peer " + std::to_string(1 - r));
    }
    NativeHooks hooks() {
        NativeHooks h;
        h.pool.pool = &pool;
        h.bind = [this](const Grant&) { std::lock_guard<std::mutex> l(sh.mu); bind_at.push_back(sh.entered[r]); };
        h.retire = [](const Slot&) {};
        h.fence = [this] { std::lock_guard<std::mutex> l(sh.mu); ++sh.fences[r]; sh.cv.notify_all(); };
        h.dispatch.bucket = [](bool, int) { return 0; };
        h.dispatch.mode = [](int, int) {};
        h.dispatch.launch = [this](const Launch& l) { step(); return std::vector<int>(size_t(l.step.M()), 7); };
        h.dispatch.prefill = [this](const Slot&, const Payload&, uint32_t, uint32_t) { step(); };
        return h;
    }
};

static bool read_n(int fd, uint8_t* p, size_t n) {
    while (n) {
        const ssize_t k = ::read(fd, p, n);
        if (k <= 0) return false;
        p += k; n -= size_t(k);
    }
    return true;
}
static bool write_n(int fd, const uint8_t* p, size_t n) {
    while (n) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k; n -= size_t(k);
    }
    return true;
}
static uint64_t word(const std::vector<uint8_t>& b, size_t i) {
    uint64_t x = 0;
    for (size_t k = 0; k < 8; ++k) x = x << 8 | b[i * 8 + k];
    return x;
}

static std::string dir() {
    char t[] = "/tmp/admit_late_payload_XXXXXX";
    require(::mkdtemp(t) != nullptr, "mkdtemp");
    return t;
}

int main() {
    ::setenv("GR8_S2_ADMIT_HOLD", "0", 1);
    ::setenv("GR8_S2_EVENTLOG", "1", 1);
    Config cfg;
    cfg.pool_rows = 64 * 1024; cfg.max_rows = 16; cfg.max_sessions = 2; cfg.mtp = 1;
    cfg.prefill_rows = 64; cfg.two_lanes = false;
    // head <-> relay <-> worker
    int hs[2], ws[2];
    require(!::socketpair(AF_UNIX, SOCK_STREAM, 0, hs) && !::socketpair(AF_UNIX, SOCK_STREAM, 0, ws), "socketpair");
    ControlLinks head_links, worker_links;
    head_links.links.push_back(std::make_unique<ControlIO>(hs[0]));
    worker_links.links.push_back(std::make_unique<ControlIO>(ws[1]));
    for (auto* l : {&head_links, &worker_links}) l->links[0]->timeout_seconds(20);
    BootstrapConfig b0, b1;
    b0.scheduler = b1.scheduler = cfg;
    b0.ranks = b1.ranks = 2; b0.rank = 0; b1.rank = 1;
    b0.head_ip = b1.head_ip = "127.0.0.1"; b0.port = b1.port = 1;
    b0.runtime_signature = b1.runtime_signature = "admit_late_payload_test";
    b0.directory = dir(); b1.directory = dir();
    // cmd.0 decodes past the whole hold; cmd.1 is the late one
    const std::string req[2] = {req_bytes(0, 1000), req_bytes(1, 64)};
    for (int i = 0; i < 2; ++i) atomic_file(b0.directory + "/req." + std::to_string(i + 1), req[i]);
    auto admit = [&](int i) {
        atomic_file(b0.directory + "/cmd." + std::to_string(i),
                    "ADMIT 1 " + std::to_string(i + 1) + " " + std::to_string(payload_hash(req[i])) + "\n");
    };
    Shared sh;
    Rank r[2] = {{0, sh, {}}, {1, sh, {}}};
    bool held = false, parked_ahead = false;
    // worker to head: as it comes
    std::thread up([&] {
        uint8_t b[4096];
        for (ssize_t k; (k = ::read(ws[0], b, sizeof b)) > 0;)
            if (!write_n(hs[1], b, size_t(k))) break;
    });
    // head to worker: frame by frame; cmd.1's REQUEST and everything after it wait for the release
    std::thread down([&] {
        for (;;) {
            uint8_t len[4];
            if (!read_n(hs[1], len, 4)) break;
            uint32_t n; std::memcpy(&n, len, 4); n = ntohl(n);
            std::vector<uint8_t> body(n);
            if (!read_n(hs[1], body.data(), n)) break;
            if (!held && n >= 32 && word(body, 1) == uint64_t(Tag::Request) && word(body, 3) == HELD_REQUEST) {
                held = true;
                std::unique_lock<std::mutex> l(sh.mu);
                const long from = sh.entered[1], fenced = sh.fences[0];
                sh.cv.wait(l, [&] {
                    parked_ahead = sh.fences[0] > fenced && sh.entered[1] > sh.entered[0];
                    return parked_ahead || sh.entered[1] - from >= RELEASE_STEPS || sh.stop;
                });
                std::printf("relay: held request %llu from worker step %ld to %ld (head %ld): %s\n",
                            (unsigned long long)HELD_REQUEST, from, sh.entered[1], sh.entered[0],
                            parked_ahead ? "the head stopped at the event boundary and the worker departed it"
                                         : "released after the worker's steps");
            }
            if (!write_n(ws[0], len, 4) || !write_n(ws[0], body.data(), n)) break;
        }
    });
    admit(0);
    std::exception_ptr err[2];
    Service s0(b0, head_links, r[0].hooks(), 1), s1(b1, worker_links, r[1].hooks(), 1);
    s0.quit_linger_ms = s1.quit_linger_ms = 300;
    std::thread t0([&] { try { s0.run(); } catch (...) { err[0] = std::current_exception(); } });
    std::thread t1([&] { try { s1.run(); } catch (...) { err[1] = std::current_exception(); } });
    // cmd.1 once cmd.0 decodes on both ranks
    {
        std::unique_lock<std::mutex> l(sh.mu);
        sh.cv.wait_for(l, std::chrono::seconds(20), [&] { return sh.entered[0] >= 4 && sh.entered[1] >= 4; });
    }
    admit(1);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    // both requests ended (the head's resp.<id>), so the engine is idle before the quit
    auto done = [&] {
        for (int i = 1; i <= 2; ++i) {
            std::ifstream f(b0.directory + "/resp." + std::to_string(i));
            std::stringstream s; s << f.rdbuf();
            if (s.str().find("\nend ") == std::string::npos) return false;
        }
        return true;
    };
    while (!done() && std::chrono::steady_clock::now() < end && !err[0] && !err[1])
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    atomic_file(b0.directory + "/quit", "");
    t0.join(); t1.join();
    { std::lock_guard<std::mutex> l(sh.mu); sh.stop = true; sh.cv.notify_all(); }
    ::shutdown(hs[1], SHUT_RDWR); ::shutdown(ws[0], SHUT_RDWR);
    up.join(); down.join();
    for (int i = 0; i < 2; ++i)
        if (err[i]) try { std::rethrow_exception(err[i]); } catch (const std::exception& e) {
            std::fprintf(stderr, "rank %d: %s\n", i, e.what()); ++fails;
        }
    for (int i = 0; i < 2; ++i) {
        std::printf("rank %d: %zu grants, step count at each bind:", i, r[i].bind_at.size());
        for (long s : r[i].bind_at) std::printf(" %ld", s);
        std::printf("\n");
        CHECK(r[i].bind_at.size() == 2);
    }
    CHECK(done());
    CHECK(held);
    CHECK(!parked_ahead);
    CHECK(r[0].bind_at == r[1].bind_at);
    std::printf(fails ? "admit_late_payload_test: %d FAIL\n" : "admit_late_payload_test: PASS\n", fails);
    return fails != 0;
}
