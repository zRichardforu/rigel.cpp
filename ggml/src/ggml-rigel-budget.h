#pragma once
#include "ggml.h"
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <stdexcept>
#include <memory>
#include <vector>
#include <algorithm>

namespace rigel_budget {
struct usage { uint64_t limit = 0, committed = 0, reserved = 0, peak = 0; };
class ledger {
    struct entry { std::string pool, category; uint64_t bytes; bool committed; };
    std::mutex mutex;
    std::map<std::string, usage> pools;
    std::map<uint64_t, entry> entries;
    uint64_t next = 1;
public:
    void configure(const std::string & pool, uint64_t limit);
    uint64_t reserve(const std::string & pool, const std::string & category, uint64_t bytes);
    bool commit(uint64_t id, uint64_t actual);
    bool cancel(uint64_t id);
    bool release(uint64_t id);
    usage snapshot(const std::string & pool);
    std::map<std::string, usage> snapshots() { std::lock_guard<std::mutex> lock(mutex); return pools; }
};
inline void ledger::configure(const std::string & pool, uint64_t limit) {
    std::lock_guard<std::mutex> lock(mutex);
    auto & p = pools[pool];
    if (p.committed || p.reserved) { throw std::runtime_error("Rigel cannot reconfigure a live pool"); }
    p = {limit, 0, 0, 0};
}
inline uint64_t ledger::reserve(const std::string & pool, const std::string & category, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = pools.find(pool);
    if (it == pools.end()) { throw std::runtime_error("Rigel missing explicit budget for " + pool); }
    auto & p = it->second;
    uint64_t available = p.limit - p.committed - p.reserved;
    if (bytes > available || next == UINT64_MAX) {
        throw std::runtime_error("Rigel budget rejection: domain=" + pool + " category=" + category +
            " requested=" + std::to_string(bytes) + " available=" + std::to_string(available) +
            " committed=" + std::to_string(p.committed) + " reserved=" + std::to_string(p.reserved) +
            "; reduce GPU layers, context/batch or expert cache, or explicitly increase the managed budget");
    }
    uint64_t id = next;
    entries.emplace(id, entry{pool, category, bytes, false});
    ++next;
    p.reserved += bytes;
    p.peak = std::max(p.peak, p.committed + p.reserved);
    return id;
}
inline bool ledger::commit(uint64_t id, uint64_t actual) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = entries.find(id);
    if (it == entries.end() || it->second.committed || actual > it->second.bytes) { return false; }
    auto & e = it->second; auto & p = pools.at(e.pool);
    p.reserved -= e.bytes; p.committed += actual; e.bytes = actual; e.committed = true;
    return true;
}
inline bool ledger::cancel(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = entries.find(id);
    if (it == entries.end() || it->second.committed) { return false; }
    pools.at(it->second.pool).reserved -= it->second.bytes; entries.erase(it); return true;
}
inline bool ledger::release(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = entries.find(id);
    if (it == entries.end() || !it->second.committed) { return false; }
    pools.at(it->second.pool).committed -= it->second.bytes; entries.erase(it); return true;
}
inline usage ledger::snapshot(const std::string & pool) {
    std::lock_guard<std::mutex> lock(mutex);
    return pools.at(pool);
}

class transaction {
    ledger & owner;
    std::vector<uint64_t> ids;
public:
    explicit transaction(ledger & value) : owner(value) {}
    transaction(const transaction &) = delete;
    transaction & operator=(const transaction &) = delete;
    ~transaction() { for (auto id : ids) { if (!owner.cancel(id)) { owner.release(id); } } }
    uint64_t reserve(const std::string & pool, const std::string & category, uint64_t bytes) {
        uint64_t id = owner.reserve(pool, category, bytes);
        try { ids.push_back(id); } catch (...) { owner.cancel(id); throw; }
        return id;
    }
    std::vector<uint64_t> detach() { std::vector<uint64_t> result; result.swap(ids); return result; }
};

GGML_API ledger & runtime();
GGML_API bool active();
GGML_API bool enforced();
GGML_API void event(const char * action, uint64_t id, const std::string & pool, const std::string & category, uint64_t bytes);
class charge {
    uint64_t id = 0;
    bool committed = false;
    std::string pool, category;
public:
    charge() = default;
    charge(const charge &) = delete;
    charge & operator=(const charge &) = delete;
    ~charge() { reset(); }
    void reserve(const std::string & p, const std::string & c, uint64_t bytes) {
        if (id) { throw std::logic_error("Rigel charge already owns a reservation"); }
        if (!active()) { return; }
        pool = p; category = c;
        id = runtime().reserve(p, c, bytes);
        event("reserve", id, p, c, bytes);
    }
    void commit(uint64_t bytes) {
        if (!id) { return; }
        if (!runtime().commit(id, bytes)) { throw std::runtime_error("Rigel commit exceeds reservation"); }
        committed = true;
        event("commit", id, pool, category, bytes);
    }
    uint64_t detach() { uint64_t result = id; id = 0; committed = false; return result; }
    void reset() {
        if (id) {
            if (committed) { runtime().release(id); } else { runtime().cancel(id); }
            event(committed ? "release" : "cancel", id, pool, category, 0);
            id = 0;
            committed = false;
        }
    }
};
}
