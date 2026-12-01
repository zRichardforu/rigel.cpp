#include "ggml-rigel-budget.h"
#include <cstdlib>
#include <cstdio>
#include <limits>

namespace rigel_budget {
static uint64_t mib(const char * name) {
    const char * text = std::getenv(name);
    if (!text || !*text) { throw std::runtime_error(std::string("Rigel requires ") + name); }
    uint64_t n = 0;
    for (const char * c = text; *c; ++c) {
        if (*c < '0' || *c > '9' || n > (UINT64_MAX/1048576 - (*c-'0'))/10) {
            throw std::runtime_error(std::string("Rigel invalid MiB budget: ") + name);
        }
        n = n*10 + (*c-'0');
    }
    return n*1048576;
}
bool enforced() {
    const char * mode = std::getenv("GGML_RIGEL_MEMORY_MODE");
    if (!mode || std::string(mode) == "off") { return false; }
    if (std::string(mode) != "enforced") { throw std::runtime_error("Rigel runtime mode must be off or enforced"); }
    return true;
}
bool active() {
    const char * counters = std::getenv("GGML_RIGEL_MEMORY_COUNTERS");
    return enforced() || (counters && std::string(counters) == "1");
}
static void summary() {
    for (const auto & item : runtime().snapshots()) {
        const auto & p = item.second;
        if (!p.peak) { continue; }
        std::fprintf(stderr, "rigel_budget_summary pool=%s committed=%llu reserved=%llu peak=%llu limit=%llu\n",
            item.first.c_str(), (unsigned long long)p.committed, (unsigned long long)p.reserved,
            (unsigned long long)p.peak, (unsigned long long)p.limit);
    }
}
ledger & runtime() {
    static ledger * value = [] {
        auto result = std::make_unique<ledger>();
        result->configure("host", enforced() ? mib("GGML_RIGEL_HOST_MIB") : UINT64_MAX);
        for (int i = 0; i < 16; ++i) {
            std::string name = "GGML_RIGEL_VULKAN" + std::to_string(i) + "_MIB";
            if (!enforced() || std::getenv(name.c_str())) { result->configure("Vulkan" + std::to_string(i), enforced() ? mib(name.c_str()) : UINT64_MAX); }
        }
        std::atexit(summary);
        return result.release();
    }();
    return *value;
}
void event(const char * action, uint64_t id, const std::string & pool, const std::string & category, uint64_t bytes) {
    const char * log = std::getenv("GGML_RIGEL_MEMORY_LOG");
    if (!log || std::string(log) != "1") { return; }
    auto p = runtime().snapshot(pool);
    std::fprintf(stderr, "rigel_budget action=%s id=%llu pool=%s category=%s bytes=%llu committed=%llu reserved=%llu peak=%llu limit=%llu\n",
        action, (unsigned long long) id, pool.c_str(), category.c_str(), (unsigned long long) bytes,
        (unsigned long long) p.committed, (unsigned long long) p.reserved, (unsigned long long) p.peak, (unsigned long long) p.limit);
}
}
