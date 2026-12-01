#pragma once
#include "gguf.h"
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <string>

namespace rigel_budget { class ledger; }
namespace rigel {
struct expert_key {
    std::string model, shard, tensor;
    int32_t layer = -1;
    uint32_t expert = 0;
    ggml_type type = GGML_TYPE_F32;
    uint64_t offset = 0, length = 0;
    bool operator<(const expert_key & other) const;
};
expert_key locate_expert(const gguf_context * metadata, int64_t tensor, uint32_t expert,
                        uint64_t file_size, const std::string & model, const std::string & shard, int32_t layer);
void validate_expert_range(const expert_key & key, uint64_t file_size);
using expert_reader = std::function<void(const expert_key &, void *, const std::atomic<bool> &)>;
expert_reader file_expert_reader(const std::string & path);
// The owner must keep the original mapping alive for all reads.
expert_reader mapped_expert_reader(std::shared_ptr<const void> owner, const void * data, uint64_t size);

struct expert_data {
    std::unique_ptr<unsigned char[]> data;
    size_t size = 0;
    std::shared_ptr<rigel_budget::ledger> ledger;
    uint64_t charge = 0;
    ~expert_data();
};
using expert_handle = std::shared_ptr<const expert_data>;
class host_expert_cache {
    struct entry {
        std::shared_ptr<expert_data> value;
        bool loading = true;
        std::exception_ptr failure;
        uint64_t age = 0;
        std::condition_variable ready;
    };
    std::mutex mutex;
    std::map<expert_key, std::shared_ptr<entry>> entries;
    std::shared_ptr<rigel_budget::ledger> ledger;
    expert_reader reader;
    std::function<std::unique_ptr<unsigned char[]>(size_t)> allocate;
    uint64_t budget, used = 0, clock = 0;
    std::atomic<bool> cancelled{false};
public:
    uint64_t hits = 0, misses = 0; // Read only after callers join.
    host_expert_cache(uint64_t budget, std::shared_ptr<rigel_budget::ledger> ledger, expert_reader reader,
                      std::function<std::unique_ptr<unsigned char[]>(size_t)> allocate = {});
    expert_handle acquire(const expert_key & key);
    void cancel();
};
}
