#include "arg.h"
#include "common.h"
#include "json.h"
#include "memory.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

static common_json json_bytes(rigel::bytes value) {
    return value ? common_json(*value) : common_json(nullptr);
}

static common_json json_pool(const rigel::pool_plan & p, const rigel::budget & b) {
    return common_json{{"limit_bytes", json_bytes(b.limit)}, {"available_bytes", json_bytes(b.available)},
        {"effective_limit_bytes", json_bytes(p.effective_limit)}, {"reserved_bytes", p.reserved},
        {"remaining_bytes", json_bytes(p.remaining)}};
}

static uint64_t json_unsigned(const common_json & value) {
    const auto text = value.dump();
    if (!value.is_number_integer() || text.empty() || text[0] == '-') {
        throw std::invalid_argument("byte counts and alignment must be unsigned integers");
    }
    return value.get<uint64_t>();
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_RIGEL_INSPECT)) {
        return 1;
    }
    try {
        ggml_backend_load_all();
        const auto devices = rigel::probe_devices();
        common_json out{{"schema_version", 1}, {"advisory", true}, {"fit_guaranteed", false},
            {"devices", common_json::array()}, {"plan", nullptr}, {"model_metadata", nullptr}};
        for (const auto & d : devices) {
            out["devices"].push_back(common_json{{"name", d.name}, {"backend", d.backend}, {"description", d.description},
                {"topology", rigel::topology_name(d.type)}, {"total_bytes", json_bytes(d.total)},
                {"available_bytes", json_bytes(d.available)}, {"source", "ggml_backend_dev_get_props"}, {"available_source", d.available_source},
                {"alignment_bytes", d.alignment}, {"max_allocation_bytes", json_bytes(d.max_allocation)},
                {"async", d.async}, {"host_buffer", d.host_buffer}, {"buffer_from_host_ptr", d.buffer_from_host_ptr},
                {"events", d.events}, {"vulkan_memory", d.vulkan_heaps_json.empty() ? common_json(nullptr) : common_json::parse(d.vulkan_heaps_json)}});
        }
        if (params.rigel_profile.empty()) {
            if (!params.rigel_plan.empty() || !params.rigel_host_mib.empty() || !params.rigel_vram_mib.empty() || !params.rigel_unified_mib.empty()) {
                throw std::invalid_argument("memory planning requires --rigel-profile");
            }
        } else {
            auto policy = rigel::get_profile(params.rigel_profile);
            if (!params.rigel_host_mib.empty()) { policy.host.limit = rigel::parse_mib(params.rigel_host_mib); }
            if (!params.rigel_vram_mib.empty()) { policy.device.limit = rigel::parse_mib(params.rigel_vram_mib); }
            if (!params.rigel_unified_mib.empty()) { policy.unified.limit = rigel::parse_mib(params.rigel_unified_mib); }
            for (const auto & d : devices) {
                if (d.type == rigel::TOPOLOGY_HOST_ONLY) {
                    if (policy.type == rigel::TOPOLOGY_UNIFIED) { policy.unified.available = d.available; }
                    else { policy.host.available = d.available; }
                    break;
                }
            }
            // Do not combine devices that may share physical memory.
            size_t gpu_count = 0;
            for (const auto & d : devices) {
                if (d.type == rigel::TOPOLOGY_DISCRETE || d.type == rigel::TOPOLOGY_UNIFIED) { ++gpu_count; }
            }
            if (gpu_count == 1) {
                for (const auto & d : devices) {
                    if (policy.type == rigel::TOPOLOGY_DISCRETE && d.type == rigel::TOPOLOGY_DISCRETE) {
                        policy.device.available = d.available;
                    }
                    if (policy.type == rigel::TOPOLOGY_UNIFIED && d.type == rigel::TOPOLOGY_UNIFIED && d.available) {
                        policy.unified.available = policy.unified.available ? std::min(*policy.unified.available, *d.available) : d.available;
                    }
                }
            }
            std::vector<rigel::reservation> required;
            if (!params.rigel_plan.empty()) {
                std::ifstream file(params.rigel_plan);
                if (!file) { throw std::invalid_argument("cannot open allocation estimates"); }
                std::string text;
                char c;
                while (file.get(c)) {
                    if (text.size() >= 1024 * 1024) { throw std::invalid_argument("allocation estimates exceed 1 MiB"); }
                    text += c;
                }
                const auto input = common_json::parse(text);
                if (input.at("schema_version").get<int>() != 1) { throw std::invalid_argument("unsupported plan schema"); }
                for (const char * role : {"metadata", "weights", "state", "kv", "compute", "staging"}) {
                    const auto & item = input.at(role);
                    for (const auto & allocation : item) {
                        const std::string domain = allocation.at("domain").get<std::string>();
                        const rigel::domain memory = domain == "host" ? rigel::DOMAIN_HOST : domain == "host_pinned" ? rigel::DOMAIN_HOST_PINNED : domain == "file_mapped" ? rigel::DOMAIN_FILE_MAPPED : domain == "device" ? rigel::DOMAIN_DEVICE : domain == "unified" ? rigel::DOMAIN_UNIFIED : throw std::invalid_argument("invalid allocation domain");
                        rigel::bytes size;
                        if (!allocation.at("bytes").is_null()) {
                            size = json_unsigned(allocation.at("bytes"));
                        }
                        const auto & alignment = allocation.at("alignment");
                        required.push_back({role, memory, size, json_unsigned(alignment)});
                    }
                    if (item.empty() || !item.is_array()) { throw std::invalid_argument("each allocation role needs a nonempty array (use zero for absent state)"); }
                }
            }
            const auto p = rigel::make_plan(policy, required, 1024 * 1024);
            out["plan"] = common_json{{"profile", policy.name}, {"profile_version", policy.version},
                {"topology", rigel::topology_name(policy.type)}, {"host", json_pool(p.host, policy.host)},
                {"device", json_pool(p.device, policy.device)}, {"unified", json_pool(p.unified, policy.unified)},
                {"cache_upper_bound_bytes", json_bytes(p.cache)}, {"reasons", p.reasons},
                {"limit_source", "explicit CLI override, else profile v1; GGML clamps host and a unique matching GPU when known"},
                {"reservation_source", params.rigel_plan.empty() ? "unknown" : "caller estimates"}};
        }
        std::cout << out.dump(2) << '\n';
    } catch (const std::exception & e) {
        std::cerr << "rigel-inspect: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
