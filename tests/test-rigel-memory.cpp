#include "memory.h"

#include <limits>
#include <stdexcept>
#undef NDEBUG
#include <cassert>

template<typename F> static void rejects(F f) {
    bool threw = false;
    try { f(); } catch (const std::exception &) { threw = true; }
    assert(threw);
}

int main() {
    using namespace rigel;
    const auto mib = [](uint64_t n) { return n * 1024 * 1024; };
    for (const char * name : {"discrete-2gb", "discrete-4gb"}) {
        auto policy = get_profile(name);
        auto p = make_plan(policy, {{"weights", DOMAIN_DEVICE, mib(512), 256}, {"host", DOMAIN_HOST, mib(1024), 64}}, 256);
        assert(p.cache == (*policy.device.limit - mib(1024)));
        policy.device.available = mib(1400);
        assert(make_plan(policy, {{"weights", DOMAIN_DEVICE, mib(512), 256}}).cache == mib(376));
        policy.device.limit = mib(1200);
        assert(make_plan(policy, {{"weights", DOMAIN_DEVICE, mib(512), 256}}).cache == mib(176));
    }
    for (const char * name : {"apple-8gb", "apple-16gb", "apple-24gb"}) {
        auto policy = get_profile(name);
        const auto p = make_plan(policy, {{"host", DOMAIN_HOST, mib(1024), 64}, {"device", DOMAIN_DEVICE, mib(1024), 64}});
        assert(p.unified.reserved == policy.unified.reserve + mib(2048));
        assert(p.cache == *policy.unified.limit - p.unified.reserved);
        assert(!p.host.effective_limit && !p.device.effective_limit);
        policy.device.limit = 0;
        rejects([&] { make_plan(policy, {}); });
    }
    auto cpu = get_profile("cpu-only");
    assert(!make_plan(cpu, {{"weights", DOMAIN_HOST, 0, 1}}).cache);
    cpu.host.limit = mib(4096);
    assert(make_plan(cpu, {{"weights", DOMAIN_HOST, 1, 256}}, 512).cache == mib(2048) - 512);
    assert(make_plan(cpu, {{"pinned", DOMAIN_HOST_PINNED, 64, 64}, {"mapped", DOMAIN_FILE_MAPPED, 64, 64}}).host.reserved == mib(2048) + 128);
    rejects([&] { make_plan(cpu, {{"weights", DOMAIN_DEVICE, 1, 1}}); });
    auto policy = get_profile("discrete-4gb");
    assert(!make_plan(policy, {}).cache);
    assert(!make_plan(policy, {{"kv", DOMAIN_DEVICE, {}, 1}}).cache);
    rejects([&] { make_plan(policy, {{"weights", DOMAIN_DEVICE, mib(4096), 1}}); });
    rejects([&] { make_plan(policy, {{"shared", DOMAIN_UNIFIED, 1, 1}}); });
    rejects([&] { make_plan(policy, {{"bad", DOMAIN_DEVICE, 1, 3}}); });
    rejects([&] { make_plan(policy, {}, 0); });
    policy.device.limit = 0;
    rejects([&] { make_plan(policy, {}); });
    profile zero;
    zero.type = TOPOLOGY_HOST_ONLY;
    zero.host.limit = 0;
    assert(make_plan(zero, {{"empty", DOMAIN_HOST, 0, 1}}).cache == 0);
    const auto max = std::numeric_limits<uint64_t>::max();
    assert(align_up(max - 255, 256) == max - 255);
    rejects([&] { align_up(max, 256); });
    rejects([&] { checked_add(max, 1); });
    rejects([&] { make_plan(cpu, {{"overflow", DOMAIN_HOST, max, 1}}); });
    for (const char * value : {"-1", "+1", "1.0", "", "18446744073709551615", "184467440737095516160"}) {
        rejects([&] { parse_mib(value); });
    }
    assert(parse_mib("0") == 0);
    rejects([] { get_profile("typo"); });
    rejects([] { make_plan(profile{}, {}); });
    policy = get_profile("discrete-4gb");
    policy.type = TOPOLOGY_HYBRID;
    assert(!make_plan(policy, {{"weights", DOMAIN_DEVICE, 0, 1}}).cache);
    return 0;
}
