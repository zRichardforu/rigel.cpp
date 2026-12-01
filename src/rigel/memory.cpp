#include "memory.h"
#include "../../ggml/src/ggml-rigel-budget.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rigel {

void configure_managed_plan(rigel_budget::ledger & ledger, const plan & policy, const std::string & device_pool) {
    auto host = policy.host.effective_limit;
    if (policy.unified.effective_limit) {
        if (host && host != policy.unified.effective_limit) {
            throw std::invalid_argument("host and unified refer to one physical pool; specify one equal limit");
        }
        host = policy.unified.effective_limit;
    }
    if (!host) { throw std::invalid_argument("managed host limit is unknown"); }
    if (policy.device.effective_limit && (device_pool.empty() || device_pool == "host")) {
        throw std::invalid_argument("discrete device needs an independent pool identity");
    }
    ledger.configure("host", *host);
    if (policy.device.effective_limit) { ledger.configure(device_pool, *policy.device.effective_limit); }
}

uint64_t checked_add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        throw std::overflow_error("memory byte count overflow");
    }
    return a + b;
}

uint64_t align_up(uint64_t size, uint64_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("alignment must be a nonzero power of two");
    }
    const uint64_t remainder = size % alignment;
    return remainder ? checked_add(size, alignment - remainder) : size;
}

uint64_t parse_mib(const std::string & value) {
    uint64_t result = 0;
    if (value.empty()) {
        throw std::invalid_argument("empty MiB value");
    }
    for (char c : value) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument("MiB value must be an unsigned integer");
        }
        const uint64_t digit = uint64_t(c - '0');
        if (result > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
            throw std::overflow_error("MiB value overflow");
        }
        result = result * 10 + digit;
    }
    if (result > std::numeric_limits<uint64_t>::max() / (1024 * 1024)) {
        throw std::overflow_error("MiB to bytes overflow");
    }
    return result * (1024 * 1024);
}

profile get_profile(const std::string & name) {
    profile p;
    p.name = name;
    if (name == "discrete-2gb" || name == "discrete-4gb") {
        p.type = TOPOLOGY_DISCRETE;
        p.device.limit = parse_mib(name == "discrete-2gb" ? "2048" : "4096");
        p.device.reserve = parse_mib("512");
        p.host.limit = parse_mib("12288");
    } else if (name == "apple-8gb" || name == "apple-16gb" || name == "apple-24gb") {
        p.type = TOPOLOGY_UNIFIED;
        p.unified.limit = parse_mib(name == "apple-8gb" ? "8192" : name == "apple-16gb" ? "16384" : "24576");
        p.unified.reserve = parse_mib(name == "apple-8gb" ? "2048" : "4096");
    } else if (name == "cpu-only") {
        p.type = TOPOLOGY_HOST_ONLY;
        p.host.reserve = parse_mib("2048");
    } else {
        throw std::invalid_argument("unknown Rigel profile: " + name);
    }
    return p;
}

static pool_plan init_pool(const budget & b) {
    pool_plan p;
    p.effective_limit = b.limit;
    if (b.available) {
        p.effective_limit = p.effective_limit ? std::min(*p.effective_limit, *b.available) : b.available;
    }
    p.reserved = b.reserve;
    return p;
}

static void finish_pool(pool_plan & pool) {
    if (pool.effective_limit) {
        if (pool.reserved > *pool.effective_limit) {
            throw std::invalid_argument("reservations exceed memory limit; reduce placement/cache or supply a larger verified budget");
        }
        pool.remaining = *pool.effective_limit - pool.reserved;
    }
}

plan make_plan(const profile & policy, const std::vector<reservation> & required, uint64_t cache_alignment) {
    align_up(0, cache_alignment);
    if (policy.type == TOPOLOGY_UNKNOWN) {
        throw std::invalid_argument("select a topology policy before planning");
    }
    if (policy.type == TOPOLOGY_UNIFIED && (policy.host.limit || policy.device.limit || policy.host.available || policy.device.available || policy.host.reserve || policy.device.reserve)) {
        throw std::invalid_argument("unified topology uses one physical budget; host/device budgets conflict");
    }
    if (policy.type != TOPOLOGY_UNIFIED && (policy.unified.limit || policy.unified.available || policy.unified.reserve)) {
        throw std::invalid_argument("unified budget conflicts with selected topology");
    }
    if (policy.type == TOPOLOGY_HOST_ONLY && (policy.device.limit || policy.device.available || policy.device.reserve)) {
        throw std::invalid_argument("device budget conflicts with host-only topology");
    }
    plan p;
    p.host = init_pool(policy.host);
    p.device = init_pool(policy.device);
    p.unified = init_pool(policy.unified);
    bool complete = !required.empty();
    for (const auto & r : required) {
        const bool host = r.memory == DOMAIN_HOST || r.memory == DOMAIN_HOST_PINNED || r.memory == DOMAIN_FILE_MAPPED;
        if (!host && r.memory != DOMAIN_DEVICE && r.memory != DOMAIN_UNIFIED) {
            throw std::invalid_argument("unknown memory domain");
        }
        if (policy.type == TOPOLOGY_HOST_ONLY && !host) {
            throw std::invalid_argument("host-only policy cannot reserve GPU memory");
        }
        if (policy.type != TOPOLOGY_UNIFIED && r.memory == DOMAIN_UNIFIED) {
            throw std::invalid_argument("shared allocation requires unified topology");
        }
        align_up(0, r.alignment);
        if (!r.size) {
            complete = false;
            p.reasons.push_back("unknown reservation: " + r.name);
            continue;
        }
        pool_plan & pool = policy.type == TOPOLOGY_UNIFIED ? p.unified : host ? p.host : p.device;
        pool.reserved = checked_add(pool.reserved, align_up(*r.size, r.alignment));
    }
    finish_pool(p.host);
    finish_pool(p.device);
    finish_pool(p.unified);
    if (!complete) {
        p.reasons.push_back("mandatory allocations incomplete; cache recommendation unknown");
    } else if (policy.type == TOPOLOGY_HYBRID) {
        p.reasons.push_back("hybrid shared-heap mapping unavailable; cache recommendation unknown");
    } else {
        const bytes remaining = policy.type == TOPOLOGY_UNIFIED ? p.unified.remaining : policy.type == TOPOLOGY_HOST_ONLY ? p.host.remaining : p.device.remaining;
        if (remaining) {
            p.cache = *remaining - *remaining % cache_alignment;
        } else {
            p.reasons.push_back("available memory and explicit limit unknown");
        }
    }
    return p;
}

const char * topology_name(topology type) {
    switch (type) {
        case TOPOLOGY_DISCRETE: return "discrete";
        case TOPOLOGY_UNIFIED: return "unified";
        case TOPOLOGY_HYBRID: return "hybrid";
        case TOPOLOGY_HOST_ONLY: return "host_only";
        default: return "unknown";
    }
}

}
