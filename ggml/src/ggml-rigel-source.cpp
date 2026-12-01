#include "ggml-rigel-source.h"
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
namespace {
std::mutex mutex;
std::map<const void *, std::weak_ptr<rigel_source::source>> sources;
std::atomic<size_t> count{0};
struct live_operation {
    std::shared_ptr<rigel_source::source> source;
    std::unique_ptr<rigel_source::operation> operation;
};
}
void rigel_source::register_source(const void * address, const std::shared_ptr<source> & owner) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!address || !owner || sources.count(address)) { throw std::runtime_error("duplicate or invalid expert source"); }
    sources.emplace(address, owner); count.store(sources.size());
}
void rigel_source::unregister_source(const void * address, const source * owner) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = sources.find(address);
    if (it != sources.end()) {
        auto value = it->second.lock();
        if (!value || value.get() == owner) { sources.erase(it); }
    }
    count.store(sources.size());
}
bool ggml_rigel_expert_active(void) { return count.load() != 0; }
int ggml_rigel_expert_prepare(const ggml_tensor * weight, const ggml_tensor * ids, ggml_rigel_expert_op ** result) {
    *result = nullptr;
    if (!count.load()) { return 0; }
    try {
        std::shared_ptr<rigel_source::source> owner;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = sources.find(weight->data);
            if (it == sources.end()) { return 0; }
            owner = it->second.lock();
        }
        if (!owner) { throw std::runtime_error("expired expert source"); }
        auto live = std::make_unique<live_operation>();
        live->source = std::move(owner);
        live->operation = live->source->acquire(weight, ids);
        if (!live->operation) { throw std::runtime_error("missing expert operation"); }
        *result = &live->operation->tensors;
        (*result)->owner = live.release();
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "rigel_expert_source: %s\n", e.what()); return -1;
    } catch (...) {
        std::fprintf(stderr, "rigel_expert_source: unknown acquisition failure\n"); return -1;
    }
}
void ggml_rigel_expert_release(ggml_rigel_expert_op * op) {
    if (op) { delete static_cast<live_operation *>(op->owner); }
}

#include <vector>
#include <climits>
bool rigel_source::is_managed(const ggml_tensor * tensor) {
    if (!count.load() || !tensor) { return false; }
    std::lock_guard<std::mutex> lock(mutex);
    return sources.count(tensor->data) != 0;
}
bool rigel_source::copy_expert_list(ggml_backend_t backend, const ggml_tensor * weight, ggml_tensor * destination,
                                    const int32_t * selected, const int32_t * slots, size_t n) {
    if (!is_managed(weight)) { return false; }
    if (!n) { return true; }
    if (!backend || !destination || !selected || !slots || n > INT32_MAX ||
        weight->type != destination->type || weight->nb[2] != destination->nb[2] ||
        weight->ne[0] != destination->ne[0] || weight->ne[1] != destination->ne[1] || destination->ne[3] != 1 ||
        n > SIZE_MAX / sizeof(int32_t)) { throw std::invalid_argument("invalid source-backed expert transfer"); }
    for (size_t i = 0; i < n; ++i) {
        if (selected[i] < 0 || selected[i] >= weight->ne[2] || slots[i] < 0 || slots[i] >= destination->ne[2]) {
            throw std::invalid_argument("expert transfer index outside bank");
        }
    }
    ggml_tensor ids{};
    ids.type = GGML_TYPE_I32;
    ids.ne[0] = n; ids.ne[1] = ids.ne[2] = ids.ne[3] = 1;
    ids.nb[0] = sizeof(int32_t); ids.nb[1] = ids.nb[2] = ids.nb[3] = n * sizeof(int32_t);
    ids.data = const_cast<int32_t *>(selected);
    ggml_set_name(&ids, "rigel-upload");
    ggml_rigel_expert_op * raw = nullptr;
    if (ggml_rigel_expert_prepare(weight, &ids, &raw) != 1) { throw std::runtime_error("expert transfer source acquisition failed"); }
    std::unique_ptr<ggml_rigel_expert_op, decltype(&ggml_rigel_expert_release)> lease(raw, ggml_rigel_expert_release);
    const uint64_t stride = weight->nb[2];
    if (!stride || uint64_t(destination->ne[2]) > SIZE_MAX / stride) { throw std::overflow_error("expert transfer byte overflow"); }
    try {
        for (size_t i = 0; i < n; ++i) {
            size_t source_slot = 0;
            while (source_slot < lease->n_experts && lease->original_ids[source_slot] != selected[i]) { ++source_slot; }
            if (source_slot == lease->n_experts) { throw std::runtime_error("missing expert in upload lease"); }
            const size_t offset = size_t(slots[i]) * stride;
            if (offset > ggml_nbytes(destination) || stride > ggml_nbytes(destination) - offset) { throw std::invalid_argument("expert transfer exceeds destination"); }
            ggml_backend_tensor_set_async(backend, destination, static_cast<const char *>(lease->weight.data) + source_slot * stride, offset, stride);
        }
        ggml_backend_synchronize(backend);
    } catch (...) {
        ggml_backend_synchronize(backend);
        throw;
    }
    return true;
}
bool rigel_source::copy_experts(ggml_backend_t backend, const ggml_tensor * weight, ggml_tensor * destination,
                                int64_t first, int64_t n, int64_t destination_first) {
    if (!is_managed(weight)) { return false; }
    if (!destination || first < 0 || n <= 0 || first > weight->ne[2] || n > weight->ne[2] - first ||
        destination_first < 0 || destination_first > destination->ne[2] || n > destination->ne[2] - destination_first ||
        weight->ne[2] > INT32_MAX || destination->ne[2] > INT32_MAX || uint64_t(n) > SIZE_MAX / sizeof(int32_t)) {
        throw std::invalid_argument("invalid source-backed expert range");
    }
    std::vector<int32_t> selected(n), slots(n);
    for (int64_t i = 0; i < n; ++i) { selected[i] = first + i; slots[i] = destination_first + i; }
    return copy_expert_list(backend, weight, destination, selected.data(), slots.data(), n);
}
