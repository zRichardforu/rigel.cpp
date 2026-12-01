#include "expert-storage.h"
#include "ggml-rigel-budget.h"
#ifdef GGML_USE_CPU
#include "ggml-cpu.h"
#endif
#include "nlohmann/json.hpp"
#include <cstring>
#include <cstdio>
#include <vector>
#include <iostream>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef GGML_USE_CPU
static std::vector<float> expert_output(ggml_type type, int64_t columns, int64_t rows, const void * packed) {
    auto ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init({2 * 1024 * 1024, nullptr, true}), ggml_free);
    if (!ctx) { throw std::bad_alloc(); }
    auto weight = ggml_new_tensor_2d(ctx.get(), type, columns, rows);
    weight->data = const_cast<void *>(packed);
    auto input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, columns, 1);
    std::vector<float> activation(columns);
    for (int64_t i = 0; i < columns; ++i) { activation[i] = float(i % 17 - 8) / 17; }
    input->data = activation.data();
    auto output = ggml_mul_mat(ctx.get(), weight, input);
    std::vector<float> result(rows);
    output->data = result.data();
    auto graph = ggml_new_graph(ctx.get()); ggml_build_forward_expand(graph, output);
    auto plan = ggml_graph_plan(graph, 4, nullptr);
    std::vector<uint8_t> work(plan.work_size); plan.work_data = work.data();
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) { throw std::runtime_error("CPU expert replay failed"); }
    return result;
}
#endif

int main(int argc, char ** argv) {
    if (argc != 3) { std::cerr << "usage: rigel-storage-replay MODEL SHA256\n"; return 1; }
    try {
#ifndef _WIN32
        const int fd = open(argv[1], O_RDONLY);
        if (fd < 0) { throw std::runtime_error("cannot open model"); }
        struct stat st;
        if (fstat(fd, &st) || st.st_size <= 0 || uint64_t(st.st_size) > SIZE_MAX) { close(fd); throw std::runtime_error("invalid model size"); }
        void * ptr = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) { throw std::runtime_error("cannot map model"); }
        auto mapping = std::shared_ptr<const void>(ptr, [size = st.st_size](const void * p) { munmap(const_cast<void *>(p), size); });
        auto meta = std::unique_ptr<gguf_context, decltype(&gguf_free)>(gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
        if (!meta) { throw std::runtime_error("GGUF parse failed"); }
        auto ledger = std::make_shared<rigel_budget::ledger>(); ledger->configure("host", 16 * 1024 * 1024);
        uint64_t slices = 0, bytes = 0, peak = 0, outputs = 0;
        {
            rigel::host_expert_cache cache(8 * 1024 * 1024, ledger, rigel::file_expert_reader(argv[1]));
            auto reference = rigel::mapped_expert_reader(mapping, ptr, st.st_size);
            std::atomic<bool> stop{false};
            for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
                const std::string name = gguf_get_tensor_name(meta.get(), i);
                if (name.find("_exps.weight") == std::string::npos) { continue; }
                int layer = -1; sscanf(name.c_str(), "blk.%d.", &layer);
                const auto * ne = gguf_get_tensor_ne(meta.get(), i);
                for (uint32_t id : {uint32_t(0), uint32_t(ne[2] / 2), uint32_t(ne[2] - 1)}) {
                    auto key = rigel::locate_expert(meta.get(), i, id, st.st_size, argv[2], argv[1], layer);
                    auto handle = cache.acquire(key);
                    std::vector<unsigned char> expected(key.length);
                    reference(key, expected.data(), stop);
                    if (memcmp(expected.data(), handle->data.get(), key.length)) { throw std::runtime_error("packed slice mismatch"); }
#ifdef GGML_USE_CPU
                    auto resident_output = expert_output(key.type, ne[0], ne[1], static_cast<const unsigned char *>(ptr) + key.offset);
                    auto stored_output = expert_output(key.type, ne[0], ne[1], handle->data.get());
                    if (memcmp(resident_output.data(), stored_output.data(), resident_output.size() * sizeof(float))) {
                        throw std::runtime_error("same-backend CPU output mismatch");
                    }
                    ++outputs;
#endif
                    if (cache.acquire(key) != handle) { throw std::runtime_error("repeat acquisition mismatch"); }
                    ++slices; bytes += key.length;
                }
            }
            peak = ledger->snapshot("host").peak;
            std::cout << nlohmann::json{{"mode", "diagnostic packed-byte replay; no model execution"}, {"slices", slices}, {"same_backend_cpu_outputs", outputs},
                {"bytes_compared", bytes}, {"hits", cache.hits}, {"misses", cache.misses}, {"cache_budget", 8 * 1024 * 1024},
                {"managed_peak", peak}}.dump(2) << '\n';
        }
        if (ledger->snapshot("host").committed || ledger->snapshot("host").reserved) { throw std::runtime_error("cache charge leak"); }
#else
        throw std::runtime_error("mapping replay tool requires POSIX; storage/cache library supports Windows");
#endif
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
