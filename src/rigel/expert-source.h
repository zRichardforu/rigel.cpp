#pragma once
#include "expert-storage.h"
#include "expert-loading.h"
#include "ggml-rigel-source.h"
#include <cstdio>
namespace rigel {
class model_expert_source : public rigel_source::source, public std::enable_shared_from_this<model_expert_source> {
    struct bank { expert_key base; ggml_tensor tensor; };
    std::map<const void *, bank> banks;
    std::string mode, path, identity;
    uint64_t file_size, compact_limit;
    std::shared_ptr<rigel_budget::ledger> ledger;
    std::unique_ptr<host_expert_cache> cache;
    std::unique_ptr<expert_demand_loader> loader;
    std::mutex trace_mutex;
    FILE * trace = nullptr;
    uint64_t trace_bytes = 0;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> operations{0}, requested_bytes{0}, read_bytes{0}, read_ns{0};
public:
    model_expert_source(const std::string & path, uint64_t file_size);
    ~model_expert_source();
    void cancel();
    void add(const gguf_context * meta, ggml_tensor * tensor);
    std::unique_ptr<rigel_source::operation> acquire(const ggml_tensor * weight, const ggml_tensor * ids) override;
};
bool expert_source_requested();
}
