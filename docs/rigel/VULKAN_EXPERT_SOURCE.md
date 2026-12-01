# Experimental Vulkan expert sources

P3c extends the existing P3b source into the native Vulkan/CPU split. It is opt-in. Standard mmap inference and its cache remain the default. Qwen3.6 Q4_K_M and the existing IQ1_M fixture pass matched-placement model checks; this does not certify every model, backend or external-scale format.

## Ownership and transfers

`llama_moe_cache::copy` preserves its original GPU slot plan, CPU share, selected IDs and contribution merging. For source-managed banks it collects only cache fills and passes their original IDs and destination slots to `rigel_source::copy_expert_list`. An empty fill set returns without acquiring the host source. A valid GPU cache hit therefore does not cause a host read or compact materialization. The intrusive diagnostic audit is an exception: explicitly requested readback audits also acquire reference bytes.

A GPU miss uses the same model-owned `model_expert_source` and `host_expert_cache` as a CPU-assigned expert. A present host entry is pinned and copied; an absent entry is read through the positioned reader. CPU kernels keep their existing compact-bank lease and native MUL_MAT_ID. There is one host source cache per loaded model, shared by its contexts, rather than a second upload cache. Two contexts have independent GPU cache plans and ordinary context state.

The upload helper validates tensor geometry, original IDs, destination slots and byte ranges. It acquires a compact lease, submits native `ggml_backend_tensor_set_async` copies and calls `ggml_backend_synchronize` for that backend before releasing the lease. The exception path also synchronizes before unwinding ownership. This conservative completion fence can wait for preceding work on the backend; it is not an added Vulkan device-wide `waitIdle`.

The existing Vulkan implementation can copy ordinary host allocations into its staging buffer and synchronize internally. Other paths defer copies through backend input-copy processing. Submission alone is not treated as completion in either case. The compact source owner and pinned cache handles remain live until verified backend completion. Mock tests defer consumption until synchronize, remove the caller's last owner during submission, replace slots and inject submission failure. These tests do not certify recovery from native device loss or a driver abort.

## Scheduler fallback audit

The selected-expert scheduler callback retains device-to-device copies for already resident experts. Remaining original expert ranges use the source transfer helper. Source-managed ranges do not use the CUDA-specific extra mapped padding bytes. Large-prefill and disabled-cache cases retain their ordinary scheduler placement, which can choose CPU execution rather than a GPU upload.

If a managed bank reaches the ordinary whole-bank scheduler transfer after the selected-expert callback declines it, the scheduler throws an actionable unsupported-transfer error. It does not silently read the original mapped bank. Context error handling synchronizes pending work and requires reloading the failed context, so a partially updated slot plan is not reused. CPU source failure/allocation failure also poisons source execution in that context. User-requested abort is distinct.

The original mapped virtual bank addresses remain valid identities and metadata references. They are not passed as materialized source data to the storage-backed CPU kernel or upload helper. Read mode does not allocate full anonymous routed banks. Mandatory weights, shared experts, attention, recurrent state, embeddings and output weights keep their existing loading paths. Arbitrary concurrent model destruction while contexts are using it remains outside the ordinary llama lifetime contract.

## Supported controls and limits

Use `GGML_RIGEL_EXPERT_SOURCE=read` or `mmap`, plus `GGML_RIGEL_EXPERT_HYBRID=1`. Supply the verified model SHA256 and enforced host/device budgets. Hybrid sources currently require one Vulkan device, monolithic mmap-backed GGUF, fit off, no mlock and no full-bank tensor validation. Separate expert scale tensors and unsupported source geometry reject explicitly. Do not enable the scaled Vulkan prototype. Sharded source execution and other GPU backends remain gates.

See [P3C.md](P3C.md) for exact server commands, numerical results and controlled measurements. [EXPERT_SOURCE_LEASES.md](EXPERT_SOURCE_LEASES.md) describes the preserved CPU contract; its P3b-only GPU limitations are superseded by this document.
