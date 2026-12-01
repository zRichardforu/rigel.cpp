# Pinned upstream audit

The starting source revision is `f6d944f6d5d3fd08e21414811d592a68d1f2c558` (2026-11-29, `mtmd: fix qwen3omni deepstack allow audio and video (#33041)`). The local branch is `rigel-development`; origin points to `https://github.com/ggml-org/llama.cpp.git`. This is the user's local starting point for a fork, not an existing Rigel implementation. No upstream update, commit, or publication was performed. The supplied root specification and prompt were untracked and preserved.

This pins an inspected revision, not a claim that the latest remote revision is stable. CPU validation and its limits are recorded in VALIDATION.md. A pristine source snapshot can be obtained with `git archive f6d944f6d5d3fd08e21414811d592a68d1f2c558`; benchmark reports must identify both the binary and source used.

Native Ubuntu follow-up built and tested this exact pin with Vulkan and compared it with Rigel. [P0C.md](P0C.md) and [VALIDATION.md](VALIDATION.md) record the migration repair, independent GPU runs and an upstream limitation observed with the local scaled-expert Gemma: CPU repacking can disable cache eligibility, and Vulkan rejects source-weight scales even after repacking is disabled. Unscaled IQ kernel availability does not establish support for scaled expert graphs. The upstream pin was not updated. The later opt-in Rigel scaled-operation prototype is documented in [VULKAN_SCALED_OPS.md](VULKAN_SCALED_OPS.md); it remains disabled by default because the full-model numerical gate is open.

| Area | Actual source and seam | P0 decision |
| --- | --- | --- |
| MoE residency | `src/llama-moe-cache.{h,cpp}`, `llama_moe_cache::build_lookup`, `build_experts`, `copy`, `memory_breakdown` | Reuse; no replacement cache |
| Graph | `src/llama-graph.cpp`, `llm_graph_context::build_moe_ffn` | Preserve routing, scales, selected experts and arithmetic |
| Context | `src/llama-context.cpp`, `sched_copy_experts`, `ggml_backend_sched_set_copy_callback`, graph reservation and synchronization | Allocation and copy lifecycle stays upstream |
| Loading | `src/llama-model-loader.cpp`, `load_all_data`; `src/llama-model.cpp`; `src/llama-mmap.cpp` | Preserve sharded GGUF, actual tensor types, load modes and ownership |
| Scheduler/buffers | `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-alloc.c` | Reuse device props, alignment, max buffer size, supports_op and supports_buft |
| Existing fit | `common/fit.cpp`, `common_get_device_memory_data_impl`, `common_fit_params`; `tools/fit-params` | Existing no-allocation model/context estimates remain available; no second model estimator |
| Arguments | `common/arg.{h,cpp}`, `common/common.h` | Reuse parser; Rigel options scoped to inspector |
| Inference tools | `tools/cli`, `tools/server`, `tools/llama-bench` | Keep native tools and server API |
| Quantization | `src/llama-quant.cpp`, `ggml/src/ggml-quants.c`, backend supports_op | Native mixed GGUF inherited; no format or weight changes |
| Tests | `tests/CMakeLists.txt`, `tests/test-arg-parser.cpp` | CTest, C++ assertions, optional Python standard library integration tests |

`docs/moe-cache.md` and `scripts/moe-cache-tune.py` exist. The cache accepts `--moe-cache-mib` and `--moe-cache-cpu-share` through common arguments; experts can remain on the CPU with `--cpu-moe`. The tuner collects real server runs and routing traces, then predicts alternatives by replay. Predictions must remain separate from measurements. Host load mode and pinned memory affect CPU-share tuning.

`llama-bench` at this revision has its own parser, does not expose the MoE cache arguments, and sets context to `n_prompt + n_gen + n_depth`. Its input tokens come from `std::rand`, not a text prompt or a sampled completion. Its seed and context cannot be represented as the fixed-text server workload. The harness therefore provides separate synthetic bench and server modes.

Hardware query findings:

- Vulkan `ggml_backend_vk_get_device_memory` uses memory heaps and `VK_EXT_memory_budget` when supported, clamps budget to heap size, subtracts heap usage, and otherwise returns heap capacity as free. Generic GGML does not expose extension availability, heap identities or native max allocation in these props. Reported free is an estimate, not guaranteed allocatable bytes.
- CUDA/HIP use the existing device memory query. Integrated devices can be identified through GGML's IGPU classification. Kernel support still depends on the operation, tensor type and buffer.
- Metal's native device code queries `hasUnifiedMemory`, `recommendedMaxWorkingSetSize`, and `currentAllocatedSize`. Generic device type is GPU even for UMA and does not expose `hasUnifiedMemory`. Inspector reports Metal topology unknown instead of treating its working-set recommendation as independent VRAM. Apple profiles are explicitly selected policies, not detection results.
- CPU memory props use GlobalMemoryStatusEx on Windows. POSIX CPU code reports physical total as free, so Rigel suppresses that free value. Linux MemAvailable, cgroup constraints, macOS pressure and physical shared-heap identities are not exposed by the implemented probe. They remain unknown; this diagnostic cannot enforce a physical envelope.

No external implementation was copied. Betelgeuse code/history was not audited or used; its historical speculative warm throughput is not baseline evidence for this implementation.

Duplicate-work audit: GitHub CLI is unavailable in this environment, so the prescribed gh queries could not run. A web search found [upstream issue 22592](https://github.com/ggml-org/llama.cpp/issues/22592), which discusses authoritative fit failures and UMA accounting. This local advisory tool does not attempt to solve that upstream fit contract. Open-PR coverage is not established; repeat the prescribed gh checks before proposing upstream work. No upstream contribution is being prepared here.
