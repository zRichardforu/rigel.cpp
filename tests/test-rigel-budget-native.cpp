#include "ggml-rigel-budget.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <iostream>
#include <cstring>
#include "ggml-alloc.h"
int main(int argc, char ** argv) {
    ggml_backend_buffer_type_t type = ggml_backend_cpu_buffer_type();
    if (argc > 1) {
        ggml_backend_load_all();
        auto * dev = ggml_backend_dev_by_name(argv[1]);
        if (!dev) { return 2; }
        type = ggml_backend_dev_buffer_type(dev);
    }
    {
        rigel_budget::charge ticket;
        ticket.reserve("host", "transfer-test", 1);
        ticket.commit(1);
        auto id = ticket.detach();
        ticket.reserve("host", "cancel-after-transfer", 2);
        ticket.reset();
        if (!rigel_budget::runtime().release(id) || rigel_budget::runtime().snapshot("host").reserved) { return 8; }
    }
    const auto initial_host = rigel_budget::runtime().snapshot("host").committed;
    for (int i = 0; i < 10; ++i) {
        auto * buffer = ggml_backend_buft_alloc_buffer(type, 4096);
        if (!buffer) { return 3; }
        if (argc == 1) {
            auto before = rigel_budget::runtime().snapshot("host").committed;
            auto * alias = ggml_backend_cpu_buffer_from_ptr(ggml_backend_buffer_get_base(buffer), 4096);
            ggml_backend_buffer_free(alias);
            if (rigel_budget::runtime().snapshot("host").committed != before) { return 6; }
        }
        ggml_backend_buffer_free(buffer);
    }
    if (argc == 1) {
        auto * reg = ggml_backend_cpu_reg();
        auto extras = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        if (extras) {
            auto types = extras(ggml_backend_reg_dev_get(reg, 0));
            for (size_t i = 0; types && types[i]; ++i) {
                if (std::strcmp(ggml_backend_buft_name(types[i]), "CPU_REPACK") != 0) { continue; }
                auto before = rigel_budget::runtime().snapshot("host").committed;
                auto * repack = ggml_backend_buft_alloc_buffer(types[i], 4096);
                if (!repack || rigel_budget::runtime().snapshot("host").committed != before + 4096) { return 9; }
                ggml_backend_buffer_free(repack);
                if (rigel_budget::runtime().snapshot("host").committed != before) { return 10; }
                std::cout << "CPU_REPACK backing charged once and released\n";
            }
        }
        if (rigel_budget::runtime().snapshot("host").limit == 1048576) {
            auto * backend = ggml_backend_cpu_init();
            auto * context = ggml_init({2*1024*1024, nullptr, true});
            auto * weights = ggml_new_tensor_2d(context, GGML_TYPE_Q4_K, 256, 1);
            auto * input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 256, 800);
            auto * output = ggml_mul_mat(context, weights, input);
            auto * graph = ggml_new_graph_custom(context, 16, false);
            ggml_build_forward_expand(graph, output);
            auto * data = ggml_backend_alloc_ctx_tensors(context, backend);
            if (!data) { return 11; }
            ggml_backend_buffer_clear(data, 0);
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_ALLOC_FAILED) { return 12; }
            auto * plan = ggml_backend_graph_plan_create(backend, graph);
            if (plan) { ggml_backend_graph_plan_free(backend, plan); return 14; }
            ggml_backend_buffer_free(data);
            ggml_backend_free(backend);
            ggml_free(context);
            if (rigel_budget::runtime().snapshot("host").reserved) { return 13; }
            std::cout << "CPU workspace budget rejection unwound correctly\n";
        }
    }
    auto * rejected = ggml_backend_buft_alloc_buffer(type, 64*1024*1024);
    if (rejected) { ggml_backend_buffer_free(rejected); return 4; }
    if (rigel_budget::runtime().snapshot("host").committed != initial_host) { return 7; }
    if (rigel_budget::runtime().snapshot("host").reserved) { return 5; }
    std::cout << "repeated native allocation/free and controlled rejection passed\n";
}
