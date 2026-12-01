#pragma once
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_rigel_expert_op {
    struct ggml_tensor weight;
    struct ggml_tensor ids;
    const int32_t * original_ids;
    size_t n_experts;
    void * owner;
};
// 0: ordinary source, 1: materialized source, -1: failed acquisition.
GGML_API bool ggml_rigel_expert_active(void);
GGML_API int ggml_rigel_expert_prepare(const struct ggml_tensor * weight, const struct ggml_tensor * ids, struct ggml_rigel_expert_op ** result);
GGML_API void ggml_rigel_expert_release(struct ggml_rigel_expert_op * op);
#ifdef __cplusplus
}
#include <memory>
namespace rigel_source {
struct operation {
    ggml_rigel_expert_op tensors{};
    virtual ~operation() = default;
};
struct source {
    virtual ~source() = default;
    virtual std::unique_ptr<operation> acquire(const ggml_tensor * weight, const ggml_tensor * ids) = 0;
};
GGML_API void register_source(const void * address, const std::shared_ptr<source> & owner);
GGML_API void unregister_source(const void * address, const source * owner);
}
#endif
#ifdef __cplusplus
#include "ggml-backend.h"
namespace rigel_source {
GGML_API bool is_managed(const ggml_tensor * tensor);
GGML_API bool copy_experts(ggml_backend_t backend, const ggml_tensor * weight, ggml_tensor * destination,
                           int64_t first, int64_t count, int64_t destination_first);
}
#endif
#ifdef __cplusplus
namespace rigel_source {
GGML_API bool copy_expert_list(ggml_backend_t backend, const ggml_tensor * weight, ggml_tensor * destination,
                               const int32_t * selected, const int32_t * slots, size_t n);
}
#endif
