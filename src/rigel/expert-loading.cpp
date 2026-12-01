#include "expert-loading.h"
#include <stdexcept>
namespace rigel {
expert_demand_loader::expert_demand_loader(size_t count, size_t limit, uint64_t max_bytes,
                                         std::function<expert_handle(const expert_key &)> read)
    : acquire(std::move(read)), queue_limit(limit), byte_limit(max_bytes) {
    if (!count || count > 8 || !limit || limit > 64 || !max_bytes || !acquire) { throw std::invalid_argument("invalid demand loader limits"); }
    try { for (size_t i = 0; i < count; ++i) { workers.emplace_back([this] { run(); }); } }
    catch (...) { shutdown(); throw; }
}
expert_demand_loader::~expert_demand_loader() { shutdown(); }
std::future<expert_handle> expert_demand_loader::submit(const expert_key & key) {
    if (!key.length || key.length > byte_limit) { throw std::runtime_error("expert exceeds demand in-flight byte limit"); }
    auto item = std::make_unique<request>(); item->key = key;
    auto result = item->result.get_future();
    std::unique_lock<std::mutex> lock(mutex);
    capacity.wait(lock, [&] { return stopped || (queue.size() < queue_limit && key.length <= byte_limit - bytes); });
    if (stopped) { throw std::runtime_error("demand loader stopped"); }
    queue.push_back(std::move(item)); bytes += key.length;
    ready.notify_one();
    return result;
}
void expert_demand_loader::run() {
    for (;;) {
        std::unique_ptr<request> item;
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return stopped || !queue.empty(); });
            if (queue.empty()) { return; }
            item = std::move(queue.front()); queue.pop_front(); capacity.notify_all();
        }
        try { item->result.set_value(acquire(item->key)); }
        catch (...) { item->result.set_exception(std::current_exception()); }
        {
            std::lock_guard<std::mutex> lock(mutex);
            bytes -= item->key.length;
            capacity.notify_all();
        }
    }
}
void expert_demand_loader::shutdown() {
    std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex);
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopped = true;
        for (auto & item : queue) {
            item->result.set_exception(std::make_exception_ptr(std::runtime_error("demand read cancelled")));
            bytes -= item->key.length;
        }
        queue.clear(); ready.notify_all(); capacity.notify_all();
    }
    for (auto & worker : workers) { if (worker.joinable()) { worker.join(); } }
    workers.clear();
}
}
