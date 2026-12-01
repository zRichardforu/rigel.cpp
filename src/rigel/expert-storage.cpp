#include "expert-storage.h"
#include "memory.h"
#include "ggml-rigel-budget.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#ifndef _WIN32
#include <unistd.h>
#include <sys/stat.h>
#endif

namespace rigel {
bool expert_key::operator<(const expert_key & b) const {
    return std::tie(model, shard, tensor, layer, expert, type, offset, length) <
           std::tie(b.model, b.shard, b.tensor, b.layer, b.expert, b.type, b.offset, b.length);
}
void validate_expert_range(const expert_key & key, uint64_t size) {
    if (!key.length || key.offset > size || key.length > size - key.offset || key.length > SIZE_MAX) {
        throw std::invalid_argument("expert range outside file");
    }
}
expert_key locate_expert(const gguf_context * ctx, int64_t tensor, uint32_t expert, uint64_t size,
                        const std::string & model, const std::string & shard, int32_t layer) {
    if (!ctx || tensor < 0 || tensor >= gguf_get_n_tensors(ctx) || model.empty() || shard.empty()) {
        throw std::invalid_argument("invalid expert identity");
    }
    const auto * ne = gguf_get_tensor_ne(ctx, tensor);
    const auto type = gguf_get_tensor_type(ctx, tensor);
    if (ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] != 1 || expert >= uint64_t(ne[2]) || ne[0] % ggml_blck_size(type)) {
        throw std::invalid_argument("unsupported packed expert geometry");
    }
    if (uint64_t(ne[0] / ggml_blck_size(type)) > SIZE_MAX / ggml_type_size(type)) {
        throw std::overflow_error("expert row overflow");
    }
    const uint64_t row = ggml_row_size(type, ne[0]);
    if (uint64_t(ne[1]) > UINT64_MAX / row) { throw std::overflow_error("expert slice overflow"); }
    const uint64_t length = row * ne[1];
    if (uint64_t(ne[2]) > UINT64_MAX / length || length * ne[2] != gguf_get_tensor_size(ctx, tensor)) {
        throw std::invalid_argument("non-contiguous expert bank");
    }
    const uint64_t base = checked_add(gguf_get_data_offset(ctx), gguf_get_tensor_offset(ctx, tensor));
    if (base % gguf_get_alignment(ctx)) { throw std::invalid_argument("unaligned GGUF tensor"); }
    expert_key key{model, shard, gguf_get_tensor_name(ctx, tensor), layer, expert, type,
                   checked_add(base, length * expert), length};
    validate_expert_range(expert_key{model, shard, key.tensor, layer, 0, type, base, length * uint64_t(ne[2])}, size);
    validate_expert_range(key, size);
    return key;
}
expert_reader file_expert_reader(const std::string & path) {
    struct file {
        FILE * stream;
        std::mutex mutex;
        explicit file(const std::string & path) : stream(fopen(path.c_str(), "rb")) {
            if (!stream) { throw std::runtime_error("cannot open expert shard: " + path); }
        }
        ~file() { fclose(stream); }
    };
    auto f = std::make_shared<file>(path);
    return [f](const expert_key & key, void * dst, const std::atomic<bool> & stop) {
#ifndef _WIN32
        struct stat st;
        if (fstat(fileno(f->stream), &st) || st.st_size < 0) { throw std::runtime_error("cannot stat expert shard"); }
        validate_expert_range(key, st.st_size);
        if (key.offset > uint64_t(std::numeric_limits<off_t>::max()) || key.length > uint64_t(std::numeric_limits<off_t>::max()) - key.offset) {
            throw std::overflow_error("expert offset exceeds positioned read range");
        }
#else
        std::lock_guard<std::mutex> lock(f->mutex);
        if (_fseeki64(f->stream, 0, SEEK_END)) { throw std::runtime_error("cannot seek expert shard"); }
        const auto size = _ftelli64(f->stream);
        if (size < 0) { throw std::runtime_error("cannot stat expert shard"); }
        validate_expert_range(key, size);
        if (_fseeki64(f->stream, key.offset, SEEK_SET)) { throw std::runtime_error("cannot seek expert slice"); }
#endif
        size_t done = 0;
        while (done < key.length) {
            if (stop.load()) { throw std::runtime_error("expert read cancelled"); }
            const size_t count = std::min<uint64_t>(key.length - done, 1024 * 1024);
#ifndef _WIN32
            const auto n = pread(fileno(f->stream), static_cast<unsigned char *>(dst) + done, count, key.offset + done);
            if (n < 0 && errno == EINTR) { continue; }
            if (n < 0) { throw std::runtime_error("expert positioned read failed"); }
#else
            const auto n = fread(static_cast<unsigned char *>(dst) + done, 1, count, f->stream);
            if (!n && ferror(f->stream)) { throw std::runtime_error("expert read failed"); }
#endif
            if (!n) { throw std::runtime_error("unexpected EOF in expert slice"); }
            done += n;
        }
    };
}
expert_reader mapped_expert_reader(std::shared_ptr<const void> owner, const void * data, uint64_t size) {
    if (!owner || !data || size > SIZE_MAX) { throw std::invalid_argument("invalid expert mapping"); }
    return [owner, data, size](const expert_key & key, void * dst, const std::atomic<bool> & stop) {
        validate_expert_range(key, size);
        if (stop.load()) { throw std::runtime_error("expert read cancelled"); }
        memcpy(dst, static_cast<const unsigned char *>(data) + key.offset, key.length);
    };
}
expert_data::~expert_data() { data.reset(); if (charge) { ledger->release(charge); } }
host_expert_cache::host_expert_cache(uint64_t cap, std::shared_ptr<rigel_budget::ledger> pool, expert_reader read,
                                     std::function<std::unique_ptr<unsigned char[]>(size_t)> alloc)
    : ledger(std::move(pool)), reader(std::move(read)), allocate(std::move(alloc)), budget(cap) {
    if (!ledger || !reader) { throw std::invalid_argument("missing expert cache dependency"); }
}
void host_expert_cache::cancel() {
    std::lock_guard<std::mutex> lock(mutex);
    cancelled.store(true);
    for (auto & item : entries) { item.second->ready.notify_all(); }
}
expert_handle host_expert_cache::acquire(const expert_key & key) {
    if (!key.length || key.length > SIZE_MAX) { throw std::invalid_argument("invalid expert length"); }
    std::unique_lock<std::mutex> lock(mutex);
    if (cancelled.load()) { throw std::runtime_error("expert cache cancelled"); }
    auto it = entries.find(key);
    if (it != entries.end()) {
        auto item = it->second;
        ++hits;
        item->ready.wait(lock, [&] { return !item->loading || cancelled.load(); });
        if (cancelled.load()) { throw std::runtime_error("expert cache cancelled"); }
        if (item->failure) { std::rethrow_exception(item->failure); }
        item->age = ++clock;
        return item->value;
    }
    ++misses;
    if (key.length > budget) { throw std::runtime_error("expert exceeds cache budget"); }
    while (key.length > budget - used) {
        auto victim = entries.end();
        for (auto i = entries.begin(); i != entries.end(); ++i) {
            if (!i->second->loading && i->second.use_count() == 1 && i->second->value.use_count() == 1 &&
                (victim == entries.end() || i->second->age < victim->second->age)) { victim = i; }
        }
        if (victim == entries.end()) { throw std::runtime_error("expert cache exhausted by live entries"); }
        used -= victim->second->value->size;
        entries.erase(victim);
    }
    auto item = std::make_shared<entry>();
    entries.emplace(key, item);
    used += key.length;
    lock.unlock();
    try {
        auto value = std::make_shared<expert_data>();
        value->ledger = ledger;
        const auto ticket = ledger->reserve("host", "expert_storage", key.length);
        try {
            value->data = allocate ? allocate(key.length) : std::unique_ptr<unsigned char[]>(new unsigned char[key.length]);
            if (!value->data) { throw std::bad_alloc(); }
            value->size = key.length;
            if (!ledger->commit(ticket, key.length)) { throw std::runtime_error("expert reservation commit failed"); }
            value->charge = ticket;
        } catch (...) { ledger->cancel(ticket); throw; }
        reader(key, value->data.get(), cancelled);
        lock.lock();
        if (cancelled.load()) { throw std::runtime_error("expert cache cancelled"); }
        item->value = std::move(value);
        item->loading = false;
        item->age = ++clock;
        item->ready.notify_all();
        return item->value;
    } catch (...) {
        if (!lock.owns_lock()) { lock.lock(); }
        item->failure = std::current_exception();
        item->loading = false;
        entries.erase(key);
        used -= key.length;
        item->ready.notify_all();
        throw;
    }
}
}
