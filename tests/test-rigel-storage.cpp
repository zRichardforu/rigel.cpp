#include "expert-storage.h"
#include "expert-source.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "expert-loading.h"
#include <cstdlib>
#include "ggml-rigel-budget.h"
#undef NDEBUG
#include <cassert>
#include <cstring>
#include <future>
#include <vector>
#include <iostream>
#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#endif

using namespace rigel;
template<class F> void rejects(F f) { bool failed = false; try { f(); } catch (const std::exception &) { failed = true; } assert(failed); }

#if defined(GGML_USE_CPU) && !defined(_WIN32)
static void test_compact_execution() {
    setenv("GGML_RIGEL_VULKAN1_MIB", "64", 1);
    setenv("GGML_RIGEL_MEMORY_MODE", "enforced", 1);
    setenv("GGML_RIGEL_HOST_MIB", "16", 1);
    setenv("GGML_RIGEL_EXPERT_MODEL_SHA256", std::string(64, '0').c_str(), 1);
    setenv("GGML_RIGEL_EXPERT_CACHE_MIB", "1", 1);
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_M}) {
        char path[] = "/tmp/rigel-compact-XXXXXX";
        int fd = mkstemp(path); assert(fd >= 0); close(fd);
        auto ctx = ggml_init({2 * 1024 * 1024, nullptr, false}); assert(ctx);
        auto weight = ggml_new_tensor_3d(ctx, type, 256, 4, 8);
        ggml_set_name(weight, "blk.0.ffn_up_exps.weight");
        std::vector<float> floating(256 * 4 * 8), importance(256, 1);
        for (size_t i = 0; i < floating.size(); ++i) { floating[i] = float(int(i % 37) - 18) / 37; }
        if (type == GGML_TYPE_F32) { memcpy(weight->data, floating.data(), floating.size() * sizeof(float)); }
        else { ggml_quantize_chunk(type, floating.data(), weight->data, 0, 32, 256, importance.data()); }
        auto meta = gguf_init_empty(); gguf_add_tensor(meta, weight);
        assert(gguf_write_to_file(meta, path, false)); gguf_free(meta);
        meta = gguf_init_from_file(path, {true, nullptr}); assert(meta);
        FILE * file = fopen(path, "rb"); assert(file); fseek(file, 0, SEEK_END); auto size = ftell(file); fclose(file);
        auto input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, 2);
        for (int i = 0; i < 1024; ++i) { static_cast<float *>(input->data)[i] = float(i % 11 - 5) / 11; }
        auto ids_base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
        auto ids = ggml_view_2d(ctx, ids_base, 2, 2, 3 * sizeof(int32_t), sizeof(int32_t));
        auto put_ids = [&](const int32_t * values) {
            for (int i = 0; i < 4; ++i) { memcpy(static_cast<char *>(ids->data) + (i / 2) * ids->nb[1] + (i % 2) * ids->nb[0], values + i, sizeof(int32_t)); }
        };
        int32_t selections[] = {7, 7, 2, -1}; put_ids(selections);
        auto output = ggml_mul_mat_id(ctx, weight, input, ids);
        auto graph = ggml_new_graph(ctx); ggml_build_forward_expand(graph, output);
        auto compute = [&] {
            auto plan = ggml_graph_plan(graph, 4, nullptr);
            std::vector<uint8_t> work(plan.work_size); plan.work_data = work.data();
            return ggml_graph_compute(graph, &plan);
        };
        assert(compute() == GGML_STATUS_SUCCESS);
        std::vector<unsigned char> expected(ggml_nbytes(output)); memcpy(expected.data(), output->data, expected.size());
        struct transfer_state {
            const void * pending = nullptr;
            ggml_tensor * destination = nullptr;
            size_t offset = 0, bytes = 0;
            bool fail = false, consumed = false, drop = false;
            std::shared_ptr<model_expert_source> * caller = nullptr;
            std::weak_ptr<model_expert_source> owner;
        } transfer;
        ggml_backend mock{};
        mock.context = &transfer;
        mock.iface.set_tensor_async = [](ggml_backend_t backend, ggml_tensor * target, const void * data, size_t offset, size_t bytes) {
            auto & st = *static_cast<transfer_state *>(backend->context);
            if (st.fail) { throw std::runtime_error("injected upload failure"); }
            if (st.drop) { st.caller->reset(); }
            st.pending = data; st.destination = target; st.offset = offset; st.bytes = bytes;
        };
        mock.iface.synchronize = [](ggml_backend_t backend) {
            auto & st = *static_cast<transfer_state *>(backend->context);
            if (st.pending) {
                assert(!st.owner.expired());
                memcpy(static_cast<char *>(st.destination->data) + st.offset, st.pending, st.bytes);
                st.pending = nullptr; st.consumed = true;
            }
        };
        auto target = ggml_new_tensor_3d(ctx, type, 256, 4, 8);
        for (const char * mode : {"mmap", "read"}) {
            setenv("GGML_RIGEL_EXPERT_SOURCE", mode, 1);
            auto source = std::make_shared<model_expert_source>(path, size); source->add(meta, weight);
            transfer.owner = source; transfer.fail = false; transfer.consumed = false;
            assert(rigel_source::copy_experts(&mock, weight, target, 7, 1, 0));
            assert(transfer.consumed && !memcmp(target->data, static_cast<char *>(weight->data) + 7 * weight->nb[2], weight->nb[2]));
            assert(rigel_source::copy_experts(&mock, weight, target, 2, 1, 0));
            assert(!memcmp(target->data, static_cast<char *>(weight->data) + 2 * weight->nb[2], weight->nb[2]));
            transfer.fail = true;
            rejects([&] { rigel_source::copy_experts(&mock, weight, target, 2, 1, 0); });
            transfer.fail = false;
            ggml_rigel_expert_op * materialized = nullptr;
            assert(ggml_rigel_expert_prepare(weight, ids, &materialized) == 1);
            assert(materialized->weight.ne[2] == 2);
            auto remapped = static_cast<const int32_t *>(materialized->ids.data);
            assert(remapped[0] == 0 && remapped[1] == 0 && remapped[2] == 1 && remapped[3] == -1);
            ggml_rigel_expert_release(materialized);
            assert(compute() == GGML_STATUS_SUCCESS);
            assert(!memcmp(expected.data(), output->data, expected.size()));
            int32_t masks[] = {-1, -1, -1, -1}; put_ids(masks);
            assert(compute() == GGML_STATUS_SUCCESS);
            for (int64_t i = 0; i < ggml_nelements(output); ++i) { assert(static_cast<float *>(output->data)[i] == 0); }
            put_ids(selections);
            rejects([&] { source->add(meta, weight); });
            int32_t invalid = 8; memcpy(ids->data, &invalid, sizeof(invalid));
            assert(compute() == GGML_STATUS_FAILED);
            put_ids(selections);
            if (std::string(mode) == "read") {
                fd = open(path, O_WRONLY); assert(fd >= 0); assert(ftruncate(fd, 0) == 0); close(fd);
                int32_t partial[] = {7, 5, 7, -1}; put_ids(partial);
                assert(compute() == GGML_STATUS_FAILED);
                put_ids(selections);
            }
            assert(ggml_rigel_expert_prepare(weight, ids, &materialized) == 1);
            assert(materialized->n_experts == 2 && materialized->original_ids[0] == 7 && materialized->original_ids[1] == 2);
            source->cancel();
            assert(compute() == GGML_STATUS_FAILED);
            source.reset();
            assert(ggml_rigel_expert_active());
            ggml_rigel_expert_release(materialized);
            assert(!ggml_rigel_expert_active());
            assert(rigel_budget::runtime().snapshot("host").committed == 0);
        }
        setenv("GGML_RIGEL_EXPERT_SOURCE", "mmap", 1);
        auto last_owner = std::make_shared<model_expert_source>(path, size); last_owner->add(meta, weight);
        transfer.owner = last_owner; transfer.caller = &last_owner; transfer.drop = true; transfer.consumed = false;
        assert(rigel_source::copy_experts(&mock, weight, target, 7, 1, 0));
        assert(transfer.consumed && transfer.owner.expired() && !rigel_source::is_managed(weight));
        gguf_free(meta); ggml_free(ctx); unlink(path);
    }
}
#endif

static void test_demand_loader() {
    auto pool = std::make_shared<rigel_budget::ledger>(); pool->configure("host", 64);
    expert_key key{"model", "shard", "bank", 0, 0, GGML_TYPE_F32, 0, 32};
    host_expert_cache cache(64, pool, [](const expert_key &, void * data, const std::atomic<bool> &) { memset(data, 9, 32); });
    expert_demand_loader loader(2, 2, 64, [&](const expert_key & k) { return cache.acquire(k); });
    auto a = loader.submit(key), b = loader.submit(key);
    auto h = a.get(), h2 = b.get(); assert(h == h2 && h->data[0] == 9);
    auto huge = key; huge.length = 65; rejects([&] { loader.submit(huge); });
    loader.shutdown(); rejects([&] { loader.submit(key); });
    expert_demand_loader failing(1, 1, 32, [](const expert_key &) -> expert_handle { throw std::runtime_error("injected read failure"); });
    auto failed = failing.submit(key); rejects([&] { failed.get(); }); failing.shutdown();
    std::promise<void> entered, resume;
    auto gate = resume.get_future().share();
    expert_demand_loader cancellation(1, 2, 96, [&](const expert_key & k) {
        entered.set_value(); gate.wait(); return cache.acquire(k);
    });
    auto active = cancellation.submit(key); entered.get_future().wait();
    auto queued = cancellation.submit(key);
    auto shutdown = std::async(std::launch::async, [&] { cancellation.shutdown(); });
    rejects([&] { queued.get(); });
    resume.set_value(); assert(active.get()->data[0] == 9); shutdown.get();
}
int main() {
    test_demand_loader();
#if defined(GGML_USE_CPU) && !defined(_WIN32)
    test_compact_execution();
#endif
    auto pool = std::make_shared<rigel_budget::ledger>();
    pool->configure("host", 64);
    expert_key key{"sha256:test", "shard", "bank", 0, 0, GGML_TYPE_Q4_K, 0, 32};
    rejects([&] { validate_expert_range(key, 31); });
    auto overflow = key; overflow.offset = UINT64_MAX;
    rejects([&] { validate_expert_range(overflow, UINT64_MAX); });
    {
        std::promise<void> entered, resume;
        auto gate = resume.get_future().share();
        std::atomic<int> reads{0};
        host_expert_cache cache(32, pool, [&](const expert_key &, void * dst, const std::atomic<bool> &) {
            ++reads; entered.set_value(); gate.wait(); memset(dst, 42, 32);
        });
        auto a = std::async(std::launch::async, [&] { return cache.acquire(key); });
        entered.get_future().wait();
        auto b = std::async(std::launch::async, [&] { return cache.acquire(key); });
        resume.set_value();
        auto h = a.get(), h2 = b.get();
        assert(h == h2 && reads == 1 && h->data[0] == 42);
        auto second = key; second.expert = 1;
        rejects([&] { cache.acquire(second); });
        h.reset(); h2.reset();
        cache.cancel(); rejects([&] { cache.acquire(key); });
    }
    assert(pool->snapshot("host").committed == 0);
    {
        int reads = 0;
        host_expert_cache cache(32, pool, [&](const expert_key &, void * dst, const std::atomic<bool> &) {
            if (++reads == 1) { throw std::runtime_error("injected read failure"); }
            memset(dst, 7, 32);
        });
        rejects([&] { cache.acquire(key); });
        assert(pool->snapshot("host").committed == 0 && pool->snapshot("host").reserved == 0);
        auto h = cache.acquire(key); assert(h->data[0] == 7); h.reset();
        auto second = key; second.expert = 1;
        assert(cache.acquire(second)->data[0] == 7);
        assert(pool->snapshot("host").committed == 32);
    }
    {
        host_expert_cache cache(32, pool, [](const expert_key &, void *, const std::atomic<bool> &) {},
            [](size_t) -> std::unique_ptr<unsigned char[]> { throw std::bad_alloc(); });
        rejects([&] { cache.acquire(key); });
        assert(pool->snapshot("host").reserved == 0 && pool->snapshot("host").committed == 0);
    }
    {
        std::promise<void> entered, resume;
        auto gate = resume.get_future().share();
        host_expert_cache cache(32, pool, [&](const expert_key &, void *, const std::atomic<bool> &) {
            entered.set_value(); gate.wait();
        });
        auto a = std::async(std::launch::async, [&] { rejects([&] { cache.acquire(key); }); });
        entered.get_future().wait();
        cache.cancel(); resume.set_value(); a.get();
        assert(pool->snapshot("host").committed == 0 && pool->snapshot("host").reserved == 0);
    }
#ifndef _WIN32
    {
        char path[] = "/tmp/rigel-storage-XXXXXX";
        int fd = mkstemp(path); assert(fd >= 0);
        unsigned char bytes[32]; memset(bytes, 19, sizeof(bytes));
        assert(write(fd, bytes, sizeof(bytes)) == sizeof(bytes));
        auto read = file_expert_reader(path);
        std::atomic<bool> stop{false};
        unsigned char result[32]; read(key, result, stop);
        assert(!memcmp(bytes, result, 32));
        stop.store(true); rejects([&] { read(key, result, stop); }); stop.store(false);
        assert(ftruncate(fd, 16) == 0);
        rejects([&] { read(key, result, stop); });
        close(fd); unlink(path);
        rejects([&] { file_expert_reader(path); });
    }
#endif
    pool->configure("host", 16);
    { host_expert_cache cache(32, pool, [](const expert_key &, void *, const std::atomic<bool> &) {});
      rejects([&] { cache.acquire(key); }); }
    assert(pool->snapshot("host").reserved == 0);
    {
        expert_handle live;
        auto retained_pool = std::make_shared<rigel_budget::ledger>(); retained_pool->configure("host", 32);
        {
            host_expert_cache cache(32, retained_pool, [](const expert_key &, void * dst, const std::atomic<bool> &) { memset(dst, 1, 32); });
            live = cache.acquire(key);
        }
        assert(retained_pool->snapshot("host").committed == 32);
        live.reset(); assert(retained_pool->snapshot("host").committed == 0);
    }
    {
        auto bytes = std::make_shared<std::vector<unsigned char>>(64, 13);
        auto read = mapped_expert_reader(bytes, bytes->data(), bytes->size());
        std::atomic<bool> stop{false};
        unsigned char result[32]; read(key, result, stop); assert(result[31] == 13);
        auto invalid = key; invalid.offset = 33;
        rejects([&] { read(invalid, result, stop); });
        stop.store(true); rejects([&] { read(key, result, stop); });
    }
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_BF16}) {
        auto ctx = ggml_init({4096, nullptr, true});
        auto bank = ggml_new_tensor_3d(ctx, type, 256, 2, 3);
        ggml_set_name(bank, "blk.2.ffn_up_exps.weight");
        auto meta = gguf_init_empty();
        gguf_set_val_u32(meta, "general.alignment", 64);
        gguf_add_tensor(meta, bank);
        const uint64_t base = gguf_get_data_offset(meta);
        const uint64_t size = base + ggml_nbytes(bank);
        auto slice = locate_expert(meta, 0, 2, size, "hash", "shard", 2);
        assert(slice.length == ggml_nbytes(bank) / 3 && slice.offset == base + 2 * slice.length);
        rejects([&] { locate_expert(meta, 0, 3, size, "hash", "shard", 2); });
        rejects([&] { locate_expert(meta, 0, 0, size - 1, "hash", "shard", 2); });
        gguf_free(meta); ggml_free(ctx);
    }
    std::cout << "storage/cache tests passed\n";
}
