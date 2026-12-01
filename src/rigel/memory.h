#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rigel_budget { class ledger; }

namespace rigel {

enum topology { TOPOLOGY_UNKNOWN, TOPOLOGY_DISCRETE, TOPOLOGY_UNIFIED, TOPOLOGY_HYBRID, TOPOLOGY_HOST_ONLY };
enum domain { DOMAIN_HOST, DOMAIN_DEVICE, DOMAIN_UNIFIED, DOMAIN_HOST_PINNED, DOMAIN_FILE_MAPPED };

using bytes = std::optional<uint64_t>;

struct budget {
    bytes limit;
    bytes available;
    uint64_t reserve = 0;
};

struct profile {
    std::string name;
    int version = 1;
    topology type = TOPOLOGY_UNKNOWN;
    budget host;
    budget device;
    budget unified;
};

struct reservation {
    std::string name;
    domain memory;
    bytes size;
    uint64_t alignment = 1;
};

struct pool_plan {
    bytes effective_limit;
    uint64_t reserved = 0;
    bytes remaining;
};

struct plan {
    pool_plan host;
    pool_plan device;
    pool_plan unified;
    bytes cache;
    std::vector<std::string> reasons;
};

struct device_info {
    std::string name;
    std::string backend;
    std::string description;
    topology type;
    bytes total;
    bytes available;
    uint64_t alignment;
    bytes max_allocation;
    bool async;
    bool host_buffer;
    bool buffer_from_host_ptr;
    bool events;
    std::string vulkan_heaps_json;
    std::string available_source;
};

void configure_managed_plan(rigel_budget::ledger & ledger, const plan & plan, const std::string & device_pool);

uint64_t checked_add(uint64_t a, uint64_t b);
uint64_t align_up(uint64_t size, uint64_t alignment);
uint64_t parse_mib(const std::string & value);
profile get_profile(const std::string & name);
plan make_plan(const profile & policy, const std::vector<reservation> & required, uint64_t cache_alignment = 1);
std::vector<device_info> probe_devices();
const char * topology_name(topology type);

}
