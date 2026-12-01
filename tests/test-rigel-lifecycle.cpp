#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rigel-budget.h"
#include <vector>
#include <iostream>
int main(int argc, char ** argv) {
    if (argc < 3) { return 2; }
    uint64_t cache_mib = 64;
    if (argc > 4) {
        try { cache_mib = std::stoull(argv[4]); } catch (...) { return 2; }
        if (cache_mib > 4096) { return 2; }
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto * device = ggml_backend_dev_by_name(argv[2]);
    if (!device) { return 3; }
    ggml_backend_dev_t devices[] = {device, nullptr};
    llama_model_tensor_buft_override overrides[] = {{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    for (int iteration = 0; iteration < 3; ++iteration) {
        auto mp = llama_model_default_params();
        mp.devices = devices;
        if (argc > 3) { mp.tensor_buft_overrides = overrides; }
        mp.n_gpu_layers = std::string(argv[2]) == "CPU" ? 0 : 99;
        auto * model = llama_model_load_from_file(argv[1], mp);
        if (!model) { return 4; }
        for (int j = 0; j < 2; ++j) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 256; cp.n_batch = 32; cp.n_ubatch = 32;
            if (argc > 3) { cp.n_ctx = 2048; cp.n_batch = 512; cp.n_ubatch = 128; cp.moe_cache_size = cache_mib*1024*1024; cp.moe_cache_cpu_share = .95f; }
            cp.n_threads = 4; cp.n_threads_batch = 4;
            auto * ctx = llama_init_from_model(model, cp);
            if (!ctx) { llama_model_free(model); return 5; }
            llama_token token = llama_vocab_bos(llama_model_get_vocab(model));
            if (token < 0) { token = 1; }
            std::vector<llama_token> tokens(argc > 3 ? 143 : 1, token);
            auto batch = llama_batch_get_one(tokens.data(), tokens.size());
            if (llama_decode(ctx, batch)) { return 6; }
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
            if (llama_state_seq_get_data(ctx, state.data(), state.size(), 0) != state.size()) { return 7; }
            llama_free(ctx);
        }
        llama_model_free(model);
        auto before = rigel_budget::runtime().snapshots();
        auto * reg = ggml_backend_dev_backend_reg(device);
        auto trim = reinterpret_cast<void (*)(int)>(ggml_backend_reg_get_proc_address(reg, "rigel_vk_trim_staging"));
        if (trim) { trim(std::string(argv[2]) == "Vulkan1" ? 1 : 0); }
        for (const auto & item : rigel_budget::runtime().snapshots()) {
            std::cout << "iteration=" << iteration << " pool=" << item.first << " before_trim=" << before[item.first].committed << " committed=" << item.second.committed << " reserved=" << item.second.reserved << '\n';
            if (item.second.committed || item.second.reserved) { return 8; }
        }
    }
    llama_backend_free();

}
