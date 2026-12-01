#include "expert-source.h"
#include "ggml-rigel-budget.h"
#include "memory.h"
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

namespace rigel {
bool expert_source_requested() {
    const char * mode = std::getenv("GGML_RIGEL_EXPERT_SOURCE");
    return mode && *mode && std::string(mode) != "off";
}
namespace {
struct compact_operation : rigel_source::operation {
    rigel_budget::charge charge;
    rigel_budget::charge metadata_charge;
    std::unique_ptr<unsigned char[]> packed;
    std::vector<int32_t> remapped, originals;
    std::vector<expert_key> keys;
    std::vector<expert_handle> leases;
    std::function<void()> complete;
    ~compact_operation() override { if (complete) { complete(); } }
};
}
model_expert_source::model_expert_source(const std::string & filename, uint64_t size) : path(filename), file_size(size) {
    mode = std::getenv("GGML_RIGEL_EXPERT_SOURCE");
    if (mode != "read" && mode != "mmap") { throw std::invalid_argument("expert source must be read or mmap"); }
    if (!rigel_budget::enforced()) { throw std::invalid_argument("expert source requires enforced managed budgets"); }
    const char * hash = std::getenv("GGML_RIGEL_EXPERT_MODEL_SHA256");
    identity = hash ? hash : "";
    if (identity.size() != 64 || identity.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw std::invalid_argument("expert source requires operator-verified GGML_RIGEL_EXPERT_MODEL_SHA256");
    }
    const char * cap = std::getenv("GGML_RIGEL_EXPERT_CACHE_MIB");
    const uint64_t budget = parse_mib(cap ? cap : "256");
    compact_limit = budget;
    ledger = std::shared_ptr<rigel_budget::ledger>(&rigel_budget::runtime(), [](rigel_budget::ledger *) {});
    if (mode == "read") {
        auto read = file_expert_reader(path);
        cache.reset(new host_expert_cache(budget, ledger, [this, read](const expert_key & key, void * dst, const std::atomic<bool> & cancelled) {
            auto start = std::chrono::steady_clock::now();
            read(key, dst, cancelled);
            read_bytes += key.length;
            const auto end = std::chrono::steady_clock::now();
            read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            if (trace) {
                std::lock_guard<std::mutex> lock(trace_mutex);
                const auto a = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
                const auto b = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
                if (trace_bytes > 64 * 1024 * 1024 - 256) { throw std::runtime_error("expert trace exceeds limit"); }
                const int written = fprintf(trace, "@read %lld %lld %llu\n", (long long)a, (long long)b, (unsigned long long)key.length);
                if (written < 0) { throw std::runtime_error("expert read trace failed"); }
                trace_bytes += written;
            }
        }));
    }
    if (const char * value = std::getenv("GGML_RIGEL_EXPERT_WORKERS")) {
        const uint64_t worker_bytes = parse_mib(value);
        const uint64_t count = worker_bytes / (1024 * 1024);
        if (count > 8) { throw std::invalid_argument("expert worker count exceeds 8"); }
        if (count) {
            if (!cache) { throw std::invalid_argument("expert workers require positioned reads"); }
            const char * credit = std::getenv("GGML_RIGEL_EXPERT_INFLIGHT_MIB");
            loader.reset(new expert_demand_loader(count, count * 2, parse_mib(credit ? credit : "64"),
                                                  [this](const expert_key & key) { return cache->acquire(key); }));
        }
    }
    if (const char * filename = std::getenv("GGML_RIGEL_EXPERT_TRACE")) {
        trace = fopen(filename, "wx");
        if (!trace) { throw std::runtime_error("cannot create new expert source trace"); }
    }
}
void model_expert_source::cancel() { stop.store(true); if (cache) { cache->cancel(); } if (loader) { loader->shutdown(); } }
model_expert_source::~model_expert_source() {
    cancel();
    if (trace) { fclose(trace); }
    for (const auto & b : banks) { rigel_source::unregister_source(b.first, this); }
    if (cache) { cache->cancel(); }
    std::fprintf(stderr, "rigel_expert_source_summary mode=%s banks=%zu operations=%llu requested_bytes=%llu read_bytes=%llu read_ns=%llu hits=%llu misses=%llu\n",
                 mode.c_str(), banks.size(), (unsigned long long)operations.load(), (unsigned long long)requested_bytes.load(),
                 (unsigned long long)read_bytes.load(), (unsigned long long)read_ns.load(),
                 (unsigned long long)(cache ? cache->hits : 0), (unsigned long long)(cache ? cache->misses : 0));
}
void model_expert_source::add(const gguf_context * meta, ggml_tensor * tensor) {
    int layer = -1; sscanf(tensor->name, "blk.%d.", &layer);
    const auto index = gguf_find_tensor(meta, tensor->name);
    auto key = locate_expert(meta, index, 0, file_size, identity, path, layer);
    std::string stem = tensor->name;
    if (stem.size() < 7 || stem.compare(stem.size() - 7, 7, ".weight")) { throw std::invalid_argument("expert source expects a weight tensor"); }
    stem.resize(stem.size() - strlen("weight"));
    if (gguf_find_tensor(meta, (stem + "scale").c_str()) >= 0 || gguf_find_tensor(meta, (stem + "input_scale").c_str()) >= 0) {
        throw std::invalid_argument("external expert scales require a source association");
    }
    if (!ggml_is_contiguous(tensor) || tensor->nb[2] != key.length || ggml_needs_scale(tensor->type)) {
        throw std::invalid_argument("unsupported expert source bank or external scales");
    }
    if (!banks.emplace(tensor->data, bank{key, *tensor}).second) { throw std::invalid_argument("duplicate expert bank identity"); }
    try { rigel_source::register_source(tensor->data, shared_from_this()); }
    catch (...) { banks.erase(tensor->data); throw; }
}
std::unique_ptr<rigel_source::operation> model_expert_source::acquire(const ggml_tensor * weight, const ggml_tensor * ids) {
    if (stop.load()) { throw std::runtime_error("expert source cancelled"); }
    const auto it = banks.find(weight->data);
    if (it == banks.end() || weight->type != it->second.tensor.type || !ggml_are_same_shape(weight, &it->second.tensor) || memcmp(weight->nb, it->second.tensor.nb, sizeof(weight->nb)) ||
        weight->ne[2] > INT32_MAX ||
        ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] <= 0 || ids->ne[1] <= 0 ||
        uint64_t(ids->ne[0]) > SIZE_MAX / sizeof(int32_t) / uint64_t(ids->ne[1])) {
        throw std::invalid_argument("unsupported expert operation geometry");
    }
    size_t extent = sizeof(int32_t);
    for (int d = 0; d < 2; ++d) {
        if (uint64_t(ids->ne[d] - 1) > (SIZE_MAX - extent) / std::max<size_t>(1, ids->nb[d])) {
            throw std::overflow_error("expert ID stride overflow");
        }
        extent += (ids->ne[d] - 1) * ids->nb[d];
    }
    const auto & b = it->second;
    const size_t count = size_t(ids->ne[0]) * size_t(ids->ne[1]);
    if (count > compact_limit / sizeof(int32_t)) { throw std::runtime_error("expert IDs exceed compact budget"); }
    auto op = std::make_unique<compact_operation>();
    if (uint64_t(weight->ne[2]) > compact_limit / sizeof(int32_t)) { throw std::runtime_error("expert index exceeds compact budget"); }
    rigel_budget::charge index_charge;
    index_charge.reserve("host", "expert_index", weight->ne[2] * sizeof(int32_t));
    std::vector<int32_t> slots(weight->ne[2], -1);
    index_charge.commit(slots.capacity() * sizeof(int32_t));
    const size_t max_selected = std::min<size_t>(count, weight->ne[2]);
    op->metadata_charge.reserve("host", "expert_original_ids", max_selected * sizeof(int32_t));
    auto & originals = op->originals;
    originals.reserve(max_selected);
    op->metadata_charge.commit(originals.capacity() * sizeof(int32_t));
    for (int64_t token = 0; token < ids->ne[1]; ++token) {
        for (int64_t selected = 0; selected < ids->ne[0]; ++selected) {
            int32_t id;
            memcpy(&id, static_cast<const char *>(ids->data) + token * ids->nb[1] + selected * ids->nb[0], sizeof(id));
            if (id < -1 || id >= weight->ne[2]) { throw std::invalid_argument("selected expert outside bank"); }
            if (id >= 0 && slots[id] == -1) { slots[id] = originals.size(); originals.push_back(id); }
        }
    }
    if (trace) {
        std::lock_guard<std::mutex> lock(trace_mutex);
        std::string row = std::to_string(b.base.layer) + " " + b.base.tensor + " " + std::to_string(b.base.length);
        for (int32_t id : originals) { row += " " + std::to_string(id); }
        row += "\n";
        constexpr uint64_t limit = 64 * 1024 * 1024;
        if (row.size() <= limit - trace_bytes) {
            if (fwrite(row.data(), 1, row.size(), trace) != row.size()) { throw std::runtime_error("expert trace write failed"); }
            trace_bytes += row.size();
        } else { throw std::runtime_error("expert trace exceeds 64 MiB limit"); }
    }
    const uint64_t n = originals.empty() ? 1 : originals.size();
    if (n > (compact_limit - count * sizeof(int32_t)) / b.base.length) { throw std::runtime_error("compact expert budget exhausted"); }
    const uint64_t packed_size = n * b.base.length;
    op->charge.reserve("host", "expert_compact", checked_add(packed_size, count * sizeof(int32_t)));
    op->packed.reset(new unsigned char[packed_size]);
    op->remapped.resize(count);
    op->charge.commit(packed_size + count * sizeof(int32_t));
    std::vector<std::future<expert_handle>> pending;
    if (loader) {
        for (int32_t id : originals) {
            auto key = b.base; key.expert = id; key.offset = checked_add(key.offset, key.length * key.expert);
            validate_expert_range(key, file_size);
            pending.push_back(loader->submit(key));
        }
    }
    for (size_t slot = 0; slot < originals.size(); ++slot) {
        if (stop.load()) { throw std::runtime_error("expert source cancelled"); }
        auto key = b.base;
        key.expert = originals[slot];
        key.offset = checked_add(key.offset, key.length * key.expert);
        validate_expert_range(key, file_size);
        op->keys.push_back(key);
        requested_bytes += key.length;
        if (cache) {
            auto handle = loader ? pending[slot].get() : cache->acquire(key);
            memcpy(op->packed.get() + slot * key.length, handle->data.get(), key.length);
            op->leases.push_back(std::move(handle));
        } else {
            memcpy(op->packed.get() + slot * key.length, static_cast<const unsigned char *>(b.tensor.data) + key.expert * key.length, key.length);
        }
    }
    size_t cursor = 0;
    for (int64_t token = 0; token < ids->ne[1]; ++token) {
        for (int64_t selected = 0; selected < ids->ne[0]; ++selected) {
            int32_t id;
            memcpy(&id, static_cast<const char *>(ids->data) + token * ids->nb[1] + selected * ids->nb[0], sizeof(id));
            op->remapped[cursor++] = id == -1 ? -1 : slots[id];
        }
    }
    op->tensors.original_ids = originals.data();
    op->tensors.n_experts = originals.size();
    op->tensors.weight = *weight;
    op->tensors.weight.data = op->packed.get();
    op->tensors.weight.ne[2] = n;
    op->tensors.weight.nb[3] = packed_size;
    op->tensors.weight.buffer = nullptr;
    op->tensors.ids = *ids;
    op->tensors.ids.data = op->remapped.data();
    op->tensors.ids.nb[0] = sizeof(int32_t);
    op->tensors.ids.nb[1] = ids->ne[0] * sizeof(int32_t);
    op->tensors.ids.nb[2] = count * sizeof(int32_t);
    op->tensors.ids.nb[3] = count * sizeof(int32_t);
    op->tensors.ids.buffer = nullptr;
    if (trace) {
        const auto ready = std::chrono::steady_clock::now();
        const bool upload = std::string(ids->name) == "rigel-upload";
        op->complete = [this, ready, upload] {
            std::lock_guard<std::mutex> lock(trace_mutex);
            const auto a = std::chrono::duration_cast<std::chrono::nanoseconds>(ready.time_since_epoch()).count();
            const auto b = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (trace_bytes <= 64 * 1024 * 1024 - 256) {
                const int written = fprintf(trace, "@lease %s %lld %lld\n", upload ? "upload" : "cpu", (long long)a, (long long)b);
                if (written > 0) { trace_bytes += written; }
            }
        };
    }
    ++operations;
    return op;
}
}
