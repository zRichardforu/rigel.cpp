#include "ggml-rigel-budget.h"
#include "memory.h"
#include <atomic>
#include <thread>
#include <vector>
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed: " #x << " at " << __LINE__ << '\n'; return 1; } } while (0)
int main() {
    rigel_budget::ledger l;
    rigel::plan policy; policy.host.effective_limit = 100; policy.device.effective_limit = 200;
    rigel::configure_managed_plan(l, policy, "Vulkan1");
    auto id = l.reserve("host", "anonymous", 100);
    CHECK(!l.commit(id, 101));
    CHECK(l.snapshot("host").reserved == 100);
    bool rejected = false;
    try { l.reserve("host", "unified", 1); } catch (...) { rejected = true; }
    CHECK(rejected);
    CHECK(l.commit(id, 100)); CHECK(!l.cancel(id)); CHECK(!l.commit(id, 100));
    CHECK(l.release(id)); CHECK(!l.release(id)); CHECK(l.snapshot("host").committed == 0);
    for (int i = 0; i < 1000; ++i) { auto n = l.reserve("host", "pinned", 100); CHECK(n != id); CHECK(l.cancel(n)); }
    std::atomic<int> ready{0}, successes{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 32; ++i) {
        threads.emplace_back([&] {
            uint64_t n = 0;
            try { n = l.reserve("host", "unified", 10); successes++; } catch (...) {}
            ready++;
            while (ready.load() != 32) { std::this_thread::yield(); }
            if (n) { l.cancel(n); }
        });
    }
    for (auto & t : threads) { t.join(); }
    CHECK(successes == 10); CHECK(l.snapshot("host").reserved == 0); CHECK(l.snapshot("host").peak == 100);
    try {
        rigel_budget::transaction batch(l);
        auto first = batch.reserve("host", "model", 40);
        CHECK(l.commit(first, 40));
        batch.reserve("host", "graph", 40);
        throw std::runtime_error("mock native allocation failure");
    } catch (const std::runtime_error &) {}
    CHECK(l.snapshot("host").committed == 0); CHECK(l.snapshot("host").reserved == 0);
    l.configure("large", UINT64_MAX);
    id = l.reserve("large", "scratch", UINT64_MAX);
    rejected = false; try { l.reserve("large", "scratch", 1); } catch (...) { rejected = true; }
    CHECK(rejected); CHECK(l.cancel(id));
    std::cout << "ledger boundaries, overflow, identities, cancellation and concurrency passed\n";
}
