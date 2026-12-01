#pragma once
#include "expert-storage.h"
#include <deque>
#include <future>
#include <thread>
#include <vector>
namespace rigel {
class expert_demand_loader {
    struct request { expert_key key; std::promise<expert_handle> result; };
    std::mutex mutex, shutdown_mutex;
    std::condition_variable ready, capacity;
    std::deque<std::unique_ptr<request>> queue;
    std::vector<std::thread> workers;
    std::function<expert_handle(const expert_key &)> acquire;
    size_t queue_limit;
    uint64_t byte_limit, bytes = 0;
    bool stopped = false;
    void run();
public:
    expert_demand_loader(size_t count, size_t queue_limit, uint64_t byte_limit, std::function<expert_handle(const expert_key &)> acquire);
    ~expert_demand_loader();
    std::future<expert_handle> submit(const expert_key & key);
    void shutdown();
};
}
