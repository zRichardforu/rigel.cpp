#include "debug.h"
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"
#include "json.h"
#include <cstring>

#include <cstdlib>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>

struct rigel_moe_trace {
    std::ofstream output;
    bool failed = false;
    std::filesystem::path directory;
    std::optional<std::regex> filter;
    std::ofstream manifest;
    size_t event = 0;
    size_t captured_bytes = 0;
    int64_t token_position = -1;
    size_t input_offset = 0;
    size_t input_count = 0;
};

static common_json rigel_tensor_metadata(const ggml_tensor * t) {
    if (!t) { return nullptr; }
    return {{"name", t->name}, {"type", ggml_type_name(t->type)}, {"op", ggml_op_name(t->op)},
        {"shape", common_json::array({t->ne[0], t->ne[1], t->ne[2], t->ne[3]})}, {"strides", common_json::array({t->nb[0], t->nb[1], t->nb[2], t->nb[3]})},
        {"buffer", t->buffer ? ggml_backend_buffer_name(t->buffer) : "none"},
        {"view_of", t->view_src ? t->view_src->name : ""}};
}

static void rigel_dump_tensor(rigel_moe_trace & trace, const ggml_tensor * t, size_t event, const std::string & role) {
    if (!t || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32)) { return; }
    constexpr size_t cap = 16*1024*1024;
    size_t elements = 1, last = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0 || (uint64_t) t->ne[d] > (cap/4)/elements) { throw std::runtime_error("trace tensor too large"); }
        elements *= t->ne[d];
        const uint64_t count = t->ne[d] - 1;
        if (count && t->nb[d] > (cap - 4 - last)/count) { throw std::runtime_error("trace extent too large"); }
        last += count*t->nb[d];
    }
    if (last + 4 > 512*1024*1024 - trace.captured_bytes) { throw std::runtime_error("tensor trace byte limit exceeded"); }
    trace.captured_bytes += last + 4;
    std::vector<uint8_t> data(last + 4);
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    const std::string file = std::to_string(event) + "-" + role + ".bin";
    std::ofstream output(trace.directory / file, std::ios::binary);
    output.write((const char *) data.data(), data.size());
    output.close();
    if (!output) { throw std::runtime_error("cannot write tensor trace"); }
    auto row = rigel_tensor_metadata(t);
    row["event"] = event;
    row["role"] = role;
    row["file"] = file;
    row["token_position"] = trace.token_position;
    row["input_offset"] = trace.input_offset;
    row["input_count"] = trace.input_count;
    row["sources_are_post_operation"] = true;
    row["same_buffer_and_address_as_source"] = common_json::array();
    for (const auto * src : t->src) {
        if (src) { row["same_buffer_and_address_as_source"].push_back(src->buffer == t->buffer && src->data == t->data); }
    }
    row["sources"] = common_json::array();
    for (const auto * src : t->src) { if (src) { row["sources"].push_back(rigel_tensor_metadata(src)); } }
    trace.manifest << row.dump() << '\n';
    trace.manifest.flush();
    if (!trace.manifest) { throw std::runtime_error("cannot write tensor manifest"); }
}


static bool rigel_moe_trace_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    static const std::regex canonical_topk("ffn_moe_topk-[0-9]+");
    auto & trace = *static_cast<rigel_moe_trace *>(user_data);
    const bool selected = trace.output.is_open() && tensor->type == GGML_TYPE_I32 && std::regex_match(tensor->name, canonical_topk);
    const bool dump = trace.filter && std::regex_match(tensor->name, *trace.filter);
    if (ask) { return selected || dump; }
    if (dump) {
        try {
            const size_t event = trace.event++;
            rigel_dump_tensor(trace, tensor, event, "output");
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                for (int i = 1; i < 5; ++i) { rigel_dump_tensor(trace, tensor->src[i], event, "src" + std::to_string(i)); }
            } else if (tensor->op == GGML_OP_ADD || tensor->op == GGML_OP_MUL) {
                for (int i = 0; i < 2; ++i) { rigel_dump_tensor(trace, tensor->src[i], event, "src" + std::to_string(i)); }
            }
        } catch (const std::exception & e) { LOG_ERR("%s\n", e.what()); trace.failed = true; return false; }
    }
    if (!selected) { return true; }
    constexpr size_t max_trace_bytes = 4*1024*1024;
    size_t elements = 1;
    size_t last = 0;
    for (int d = 0; d < 4; ++d) {
        if (tensor->ne[d] <= 0 || (uint64_t) tensor->ne[d] > (max_trace_bytes/sizeof(int32_t))/elements) {
            trace.failed = true; return false;
        }
        elements *= tensor->ne[d];
        const uint64_t count = tensor->ne[d] - 1;
        if (count && tensor->nb[d] > (max_trace_bytes - sizeof(int32_t) - last)/count) { trace.failed = true; return false; }
        last += count*tensor->nb[d];
    }
    const size_t size = last + sizeof(int32_t);
    std::vector<uint8_t> data(size);
    ggml_backend_tensor_get(tensor, data.data(), 0, size);
    trace.output << "{\"tensor\":\"" << tensor->name << "\",\"shape\":[";
    for (int d = 0; d < 4; ++d) { trace.output << (d ? "," : "") << tensor->ne[d]; }
    trace.output << "],\"token_position\":" << trace.token_position << ",\"input_offset\":" << trace.input_offset << ",\"input_count\":" << trace.input_count << ",\"ids\":[";
    bool first = true;
    for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                    int32_t id;
                    const size_t offset = i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
                    if (size < sizeof(id) || offset > size - sizeof(id)) { trace.failed = true; return false; }
                    std::memcpy(&id, data.data() + offset, sizeof(id));
                    trace.output << (first ? "" : ",") << id;
                    first = false;
                }
            }
        }
    }
    trace.output << "]}\n";
    trace.output.flush();
    trace.failed |= !trace.output.good();
    return !trace.failed;
}

static void print_usage(int /*argc*/, char ** argv) {
    const std::string usage_template = R"(
        example usage:

          Print tensors:

          {prog} -m model.gguf -p "Hello my name is" --verbose

          The tensors to be printed can be filtered with --tensor-filter option.

          Save logits/embeddings:

          {prog} -m model.gguf -p "Hello my name is" --save-logits

          Add --embedding to save embeddings)" "\n";

    // Fix the source code indentation above that is introduced by the raw string literal.
    std::string usage = std::regex_replace(usage_template, std::regex("\\n {8}"), "\n");
    usage = std::regex_replace(usage, std::regex("\\{prog\\}"), argv[0]);
    LOG("%s\n", usage.c_str());
}

static bool has_pooling(llama_context * ctx) {
    switch (llama_pooling_type(ctx)) {
        case LLAMA_POOLING_TYPE_NONE:
        case LLAMA_POOLING_TYPE_UNSPECIFIED:
            return false;
        default:
            return true;
    }
}

struct output_data {
    float *                  data_ptr    = nullptr;
    int                      data_size   = 0;
    std::string              type_suffix;
    std::vector<float>       embd_norm;
    std::string              prompt;
    std::vector<llama_token> tokens;

    output_data(llama_context * ctx, const llama_model * model, const common_params & params) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);

        tokens = common_tokenize(ctx, params.prompt, add_bos);
        prompt = params.prompt;

        if (params.embedding) {
            const int n_embd       = llama_model_n_embd_out(model);
            const bool pooling     = has_pooling(ctx);
            const int n_embd_count = pooling ? 1 : tokens.size();
            const int n_floats     = n_embd * n_embd_count;

            float * embd_raw = pooling ? llama_get_embeddings_seq(ctx, 0) : llama_get_embeddings(ctx);
            if (embd_raw == nullptr) {
                throw std::runtime_error("failed to get embeddings from the model");
            }

            LOG_DBG("pooling_enabled: %s\n", pooling ? "true" : "false");
            LOG_DBG("n_embd: %d\n", n_embd);
            LOG_DBG("n_floats: %d\n", n_floats);
            LOG_DBG("n_embd_count: %d\n", n_embd_count);

            data_ptr    = embd_raw;
            data_size   = n_floats;
            type_suffix = "-embeddings";

            if (params.embd_normalize >= 0) {
                embd_norm.resize(n_floats);
                for (int i = 0; i < n_embd_count; i++) {
                    common_embd_normalize(embd_raw+i*n_embd, embd_norm.data()+i*n_embd, n_embd, params.embd_normalize);
                }
                data_ptr = embd_norm.data();
            }
        } else {
            const float * logits = llama_get_logits_ith(ctx, tokens.size() - 1);
            const int n_logits = llama_vocab_n_tokens(vocab);

            data_ptr = const_cast<float*>(logits);
            data_size = n_logits;
            type_suffix = "";
        }
    }
};

static void save_output_data(const output_data & output, const std::string & model_name, const std::string & output_dir) {
    std::filesystem::create_directory(output_dir);
    auto base_path = std::filesystem::path{output_dir} / ("llamacpp-" + model_name + output.type_suffix);

    // Save logits/embeddings to binary file.
    {
        std::filesystem::path filepath{base_path.string() + ".bin"};
        std::ofstream file{filepath, std::ios::binary};
        if (!file) {
            throw std::runtime_error("failed to open binary output file: " + filepath.string());
        }
        file.write(reinterpret_cast<const char*>(output.data_ptr), output.data_size * sizeof(float));
        LOG("Data saved to %s\n", filepath.c_str());
    }

    // Save logits/embeddings to text file.
    {
        std::filesystem::path filepath{base_path.string() + ".txt"};
        std::ofstream file{filepath};
        if (!file) {
            throw std::runtime_error("failed to open text output file: " + filepath.string());
        }
        for (int i = 0; i < output.data_size; i++) {
            file << i << ": " << output.data_ptr[i] << '\n';
        }
        LOG("Data saved to %s\n", filepath.c_str());
    }

    // Save prompt and tokens to text file.
    {
        std::filesystem::path filepath{base_path.string() + "-prompt.txt"};
        std::ofstream file{filepath};
        if (!file) {
            throw std::runtime_error("failed to open prompt output file: " + filepath.string());
        }

        file << "prompt: " << output.prompt << '\n';
        file << "n_tokens: " << output.tokens.size() << '\n';

        file << "token ids: ";
        for (size_t i = 0; i < output.tokens.size(); i++) {
            file << output.tokens[i];
            if (i + 1 < output.tokens.size()) {
                file << ", ";
            }
        }
        file << '\n';
        LOG("Prompt saved to %s\n", filepath.c_str());
    }

    // Save token ids to binary file.
    {
        std::filesystem::path filepath{base_path.string() + "-tokens.bin"};
        std::ofstream file{filepath, std::ios::binary};
        if (!file) {
            throw std::runtime_error("failed to open tokens binary file: " + filepath.string());
        }
        file.write(reinterpret_cast<const char*>(output.tokens.data()), output.tokens.size() * sizeof(llama_token));
        LOG("Tokens saved to %s\n", filepath.c_str());
    }

}

static void print_tokenized_prompt(llama_context * ctx, const std::vector<llama_token> & tokens, const std::string & prompt) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    LOG("Model add_bos: %s\n", llama_vocab_get_add_bos(vocab) ? "true" : "false");
    LOG("Input prompt: \"%s\"\n", prompt.c_str());
    LOG("Token ids (%zu):\n", tokens.size());

    for (auto id : tokens) {
        std::string piece(128, '\0');
        int n = llama_token_to_piece(vocab, id, piece.data(), piece.size(), 0, true);
        if (n < 0) {
            LOG_ERR("failed to convert token %d to piece\n", id);
            continue;
        }
        piece.resize(n);
        LOG("%s(%d) ", piece.c_str(), id);
    }
    LOG("\n");
}

static bool rigel_run_sequence(llama_context * ctx, const common_params & params, rigel_moe_trace & trace, const char * path) {
    try {
        const char * prefix = std::getenv("RIGEL_DEBUG_PREFILL_TOKENS");
        if (!prefix) { throw std::runtime_error("sequence requires explicit prefill length"); }
        size_t parsed = 0;
        const int prefill = std::stoi(prefix, &parsed);
        if (prefix[parsed] != 0) { throw std::runtime_error("invalid prefill length"); }
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        const auto tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab));
        if (prefill < 1 || tokens.size() > 256 || (size_t) prefill > tokens.size() || tokens.size() > llama_n_ctx(ctx)) {
            throw std::runtime_error("invalid numerical sequence length");
        }
        if (!std::filesystem::create_directory(path)) { throw std::runtime_error("sequence directory already exists"); }
        std::ofstream manifest(std::filesystem::path(path) / "sequence.jsonl");
        size_t offset = 0;
        while (offset < tokens.size()) {
            const size_t count = offset == 0 ? prefill : 1;
            trace.token_position = offset + count - 1;
            trace.input_offset = offset;
            trace.input_count = count;
            auto batch = common_batch_get_one(ctx, tokens.data() + offset, count);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) || trace.failed) { throw std::runtime_error("numerical sequence decode failed"); }
            const size_t n_vocab = llama_vocab_n_tokens(vocab);
            const float * logits = llama_get_logits_ith(ctx, count - 1);
            if (!logits) { throw std::runtime_error("missing sequence logits"); }
            const std::string file = "logits-" + std::to_string(trace.token_position) + ".bin";
            std::ofstream output(std::filesystem::path(path) / file, std::ios::binary);
            output.write((const char *) logits, n_vocab*sizeof(float));
            output.close();
            if (!output) { throw std::runtime_error("cannot write sequence logits"); }
            manifest << common_json{{"token_position", trace.token_position}, {"input_offset", offset}, {"input_count", count},
                {"tokens", tokens}, {"vocab_size", n_vocab}, {"file", file}}.dump() << '\n';
            manifest.flush();
            if (!manifest) { throw std::runtime_error("cannot write sequence manifest"); }
            offset += count;
        }
        return true;
    } catch (const std::exception & e) { LOG_ERR("%s\n", e.what()); return false; }
}

static bool run(llama_context * ctx, const common_params & params, rigel_moe_trace & trace) {
    if (const char * path = std::getenv("RIGEL_DEBUG_SEQUENCE_DIR")) { return rigel_run_sequence(ctx, params, trace, path); }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, add_bos);

    if (tokens.empty()) {
        LOG_ERR("%s : there are not input tokens to process - (try to provide a prompt with '-p')\n", __func__);
        return false;
    }

    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s : failed to eval\n", __func__);
        return false;
    }

    print_tokenized_prompt(ctx, tokens, params.prompt);

    if (params.save_logits) {
        try {
            output_data output {ctx, model, params};
            std::filesystem::path model_path{params.model.path};
            std::string model_name{model_path.stem().string()};
            save_output_data(output, model_name, params.logits_output_dir);
        } catch (const std::exception & e) {
            LOG_ERR("%s : error saving logits: %s\n", __func__, e.what());
        }
    }

    return true;
}

int main(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_DEBUG, print_usage)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    rigel_moe_trace moe_trace;
    const char * trace_path = std::getenv("RIGEL_DEBUG_MOE_TRACE");
    if (trace_path) {
        if (std::filesystem::exists(trace_path)) { LOG_ERR("trace file already exists\n"); return 1; }
        moe_trace.output.open(trace_path);
        if (!moe_trace.output) { LOG_ERR("cannot open trace file\n"); return 1; }
        params.cb_eval = rigel_moe_trace_callback;
        params.cb_eval_user_data = &moe_trace;
    }
    const char * tensor_dir = std::getenv("RIGEL_DEBUG_TENSOR_DIR");
    if (tensor_dir) {
        try {
            const char * filter = std::getenv("RIGEL_DEBUG_TENSOR_FILTER");
            if (!filter || strlen(filter) > 1024) { throw std::runtime_error("tensor trace requires a bounded explicit filter"); }
            moe_trace.filter.emplace(filter);
            if (!std::filesystem::create_directory(tensor_dir)) { throw std::runtime_error("tensor directory already exists"); }
            moe_trace.directory = tensor_dir;
            moe_trace.manifest.open(moe_trace.directory / "tensors.jsonl");
            if (!moe_trace.manifest) { throw std::runtime_error("cannot write tensor manifest"); }
            params.cb_eval = rigel_moe_trace_callback;
            params.cb_eval_user_data = &moe_trace;
        } catch (const std::exception & e) { LOG_ERR("%s\n", e.what()); return 1; }
    }
    std::optional<common_debug_cb_user_data> cb_data;
    if (!params.save_logits && !trace_path && !tensor_dir) {
        cb_data.emplace(params, params.tensor_filter);
    }

    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s : failed to init\n", __func__);
        return 1;
    }

    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
        LOG_INF("\n");
    }

    if (!run(ctx, params, moe_trace) || moe_trace.failed) {
        return 1;
    }

    LOG("\n");
    llama_perf_context_print(ctx);

    llama_backend_free();

    return 0;
}
