#include "memory.h"
#include "ggml-backend.h"

#include <limits>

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
        if (props.memory_total != 0 && props.memory_free <= props.memory_total) {
            total = props.memory_total;
            available = props.memory_free;
        }
#ifndef _WIN32
        // The upstream CPU query reports total memory as free on POSIX.
        if (type == TOPOLOGY_HOST_ONLY) {
            available.reset();
        }
#endif
        auto buft = ggml_backend_dev_buffer_type(dev);
        const size_t max_size = ggml_backend_buft_get_max_size(buft);
        const bytes max_allocation = max_size == std::numeric_limits<size_t>::max() ? bytes{} : bytes{max_size};
        result.push_back({props.name, backend, props.description, type, total, available,
                ggml_backend_buft_get_alignment(buft), max_allocation,
                props.caps.async, props.caps.host_buffer, props.caps.buffer_from_host_ptr, props.caps.events});
    }
    return result;
}

}
