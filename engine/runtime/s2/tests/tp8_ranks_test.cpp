// S2 at TP8 (PR #139's tp8_ranks_test on the Rust control links): the rank-count guards accept 8 ranks / 7 peers, still
// refuse 7 and 9, and an 8-rank boot over loopback passes the bootstrap, the capture barrier and ready.s2 with "8" as the
// rank count. Host only.
// Build: g++ -std=c++17 -O2 -pthread -I engine/runtime engine/runtime/s2/tests/tp8_ranks_test.cpp -o /tmp/tp8_ranks_test \
//          engine/knobs-rs/target/release/libgr8knobs.a engine/target/release/libg6host.a -lpthread -ldl -lm
#include "s2/bootstrap.h"
#include "s2/control_channel.h"
#include "s2/event_gate.h"
#include "s2/ingress.h"
#include <sys/socket.h>
#include <sys/stat.h>
#include <atomic>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g6s2;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
template <class F> static bool rejects(F f) { try { f(); } catch (const std::exception&) { return true; } return false; }

static void guards() {
    Config c;
    CHECK(capability(c, 8).find("G6S2 3 1 8 ") == 0);
    for (unsigned n : {1u, 2u, 3u, 4u, 5u, 6u, 8u}) CHECK(!rejects([&] { capability(c, n); }));
    for (unsigned n : {0u, 7u, 9u, 16u}) CHECK(rejects([&] { capability(c, n); }));
    BootstrapConfig b; b.ranks = 8; b.rank = 7; b.head_ip = "127.0.0.1"; b.port = 1; b.directory = "/x"; b.runtime_signature = "s";
    CHECK(!rejects([&] { b.validate(); }));
    b.rank = 8; CHECK(rejects([&] { b.validate(); }));
    b.rank = 0; b.ranks = 7; CHECK(rejects([&] { b.validate(); }));
    b.ranks = 9; CHECK(rejects([&] { b.validate(); }));
    const Notice n{1, 1, 5, 7, 0, EventKind::Cancel};
    CHECK(!rejects([&] { Agreement a(8, n); }));
    CHECK(rejects([&] { Agreement a(7, n); }));
    CHECK(rejects([&] { Agreement a(9, n); }));
    // Agreement(8): ready only after all 8 ranks ACK with one state hash; a 9th rank id, a duplicate or another hash is refused
    Agreement a(8, n);
    for (unsigned r = 0; r < 8; ++r) { CHECK(!a.ready()); Ack k; k.notice = n; k.rank = r; k.state_hash = 77; a.ack(k); }
    CHECK(a.ready() && a.agreed_hash() == 77);
    Agreement d(8, n);
    Ack k; k.notice = n; k.rank = 3; k.state_hash = 1; d.ack(k);
    CHECK(rejects([&] { d.ack(k); }));
    k.rank = 8; CHECK(rejects([&] { d.ack(k); }));
    k.rank = 4; k.state_hash = 2; CHECK(rejects([&] { d.ack(k); }));
    // LeaderChannel peer count: 7 (TP8) accepted, 6 (TP7) refused
    std::vector<std::unique_ptr<ControlIO>> io; std::vector<ControlIO*> p; std::vector<int> other;
    for (int i = 0; i < 7; ++i) {
        int s[2]; CHECK(!::socketpair(AF_UNIX, SOCK_STREAM, 0, s));
        io.emplace_back(new ControlIO(s[0])); other.push_back(s[1]); p.push_back(io.back().get());
    }
    CHECK(!rejects([&] { LeaderChannel h(1, p); }));
    const std::vector<ControlIO*> six(p.begin(), p.begin() + 6);
    CHECK(rejects([&] { LeaderChannel h(1, six); }));
    for (int fd : other) ::close(fd);
}

static BootstrapConfig config(unsigned rank, uint16_t port, const std::string& dir) {
    BootstrapConfig c; c.rank = rank; c.ranks = 8; c.timeout = 10; c.head_ip = "127.0.0.1"; c.port = port;
    c.directory = dir + "/r" + std::to_string(rank); c.runtime_signature = "tp8-test";
    ::mkdir(c.directory.c_str(), 0700);
    return c;
}

// 8 ranks bootstrap on loopback, pass the capture barrier, and the head publishes ready.s2 with "8" as the rank count
static void bootstrap8(uint16_t port, const std::string& dir) {
    std::vector<std::thread> w; std::atomic<int> bad{0};
    for (unsigned r = 1; r < 8; ++r) w.emplace_back([&, r] {
        try { auto c = config(r, port, dir); auto links = bootstrap(c); CHECK(links.links.size() == 1); capture_barrier(c, links); }
        catch (const std::exception& e) { std::fprintf(stderr, "worker %u: %s\n", r, e.what()); ++bad; }
    });
    try {
        auto c = config(0, port, dir); auto links = bootstrap(c);
        CHECK(links.links.size() == 7);
        capture_barrier(c, links);
        publish_ready(c, links);
        CHECK(read_file(c.directory + "/ready.s2").find("G6S2 3 1 8 ") == 0);
    } catch (const std::exception& e) { std::fprintf(stderr, "head: %s\n", e.what()); ++bad; }
    for (auto& t : w) t.join();
    CHECK(bad == 0);
}

int main() {
    guards();
    char tmpl[] = "/tmp/tp8s2XXXXXX"; const std::string dir = mkdtemp(tmpl);
    bootstrap8(uint16_t(20000 + getpid() % 20000), dir);
    std::printf(fails ? "tp8_ranks_test: %d FAIL\n" : "tp8_ranks_test: PASS\n", fails);
    return fails != 0;
}
