#include "memory.h"
#include "ggml-backend.h"

#include <limits>
#include <fstream>
#include <sstream>

namespace rigel {

std::vector<device_info> probe_devices() {
    std::vector<device_info> result;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        const std::string backend = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        topology type = TOPOLOGY_UNKNOWN;
        if (props.type == GGML_BACKEND_DEVICE_TYPE_CPU) {
            type = TOPOLOGY_HOST_ONLY;
        } else if (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            type = TOPOLOGY_UNIFIED;
        } else if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU && backend != "Metal") {
            type = TOPOLOGY_DISCRETE;
        }
        bytes total;
        bytes available;
        std::string available_source = "ggml_backend_dev_get_props";
        if (props.memory_total != 0 && props.memory_free <= props.memory_total) {
            total = props.memory_total;
            available = props.memory_free;
        }
#if defined(__linux__)
        if (type == TOPOLOGY_HOST_ONLY) {
            available.reset();
            available_source = "unknown";
            std::ifstream file("/proc/meminfo");
            for (std::string line; std::getline(file, line);) {
                std::istringstream input(line);
                std::string key, unit;
                uint64_t kib;
                if (input >> key >> kib >> unit && unit == "kB" && kib <= std::numeric_limits<uint64_t>::max()/1024) {
                    if (key == "MemTotal:") { total = kib*1024; }
                    if (key == "MemAvailable:") { available = kib*1024; available_source = "/proc/meminfo:MemAvailable"; }
                }
            }
            if (available && total && *available > *total) { available.reset(); available_source = "unknown"; }
        }
#elif !defined(_WIN32)
        // The upstream CPU query reports total memory as free on POSIX.
        if (type == TOPOLOGY_HOST_ONLY) {
            available.reset();
            available_source = "unknown";
        }
#endif
        auto buft = ggml_backend_dev_buffer_type(dev);
        const size_t max_size = ggml_backend_buft_get_max_size(buft);
        const bytes max_allocation = max_size == std::numeric_limits<size_t>::max() ? bytes{} : bytes{max_size};
        std::string heaps;
        if (backend == "Vulkan") {
            using query_t = const char * (*)(ggml_backend_dev_t);
            const auto query = reinterpret_cast<query_t>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "rigel_vk_memory_heaps_json"));
            if (query) { heaps = query(dev); }
        }
        result.push_back({props.name, backend, props.description, type, total, available,
                ggml_backend_buft_get_alignment(buft), max_allocation,
                props.caps.async, props.caps.host_buffer, props.caps.buffer_from_host_ptr, props.caps.events, heaps, available_source});
    }
    return result;
}

}
