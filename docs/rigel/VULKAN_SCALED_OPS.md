# Experimental Vulkan weight-scale support

The pinned upstream rejects any matrix operation with a source-0 scale in Vulkan `supports_op`. The Rigel prototype is explicitly enabled with `GGML_VK_RIGEL_SCALED_MATMUL=1`; the default continues to reject these operations and use upstream fallback. It adds an in-place F32 output-scale pass after the existing matrix kernel, not a replacement matrix kernel. It does not modify weights, quantization, router code or top-k. The full-model numerical gate is OPEN: cached Gemma logits differ and an observed router trace contains one changed selected-expert set. This prototype is not an accepted inference optimization.

## Actual operation contract

At upstream `f6d944f6d5d3fd08e21414811d592a68d1f2c558`, `ggml_mul_mat_ext` accepts weight scales that are scalar or a vector of output channels. `ggml_mul_mat_id_ext` accepts scalar, per-expert vector, or `[output_channel, expert]` scales. Scales are F32 and can be strided views. They are not arbitrary factors along the reduction dimension.

These are additional GGML scale operands, distinct from scale values already encoded inside native quantization blocks. Existing IQ1/IQ2 Vulkan kernels consume their packed block scales without this prototype. The CPU dense helper contains more general broadcast indexing internally, but the pinned public operation constructor restricts weight-scale shapes as stated above; the prototype does not widen that contract.

For dense output `D[o,t,b0,b1]`, the CPU computes its existing matrix reduction and then multiplies by the scalar or output-channel scale. For indexed output `D[o,slot,token]`, let `e = ids[slot,token]`. Its scale is respectively `S[0]`, `S[e]`, or `S[o,e]`. Negative IDs skip the slot; no scale row may be read for them. Repeated IDs reuse the same expert scale. Non-contiguous IDs and scale views must use their actual byte strides.

This ordering is defined by the CPU implementation in `ggml-cpu.c::ggml_compute_forward_mul_mat_scale` and `ggml_compute_forward_mul_mat_id_scale`. The prototype follows that ordering directly. It does not assume post-scaling is valid for arbitrary per-input-channel or block scales: those remain outside the accepted contract. Reduction-dependent factors would require different semantics.

CUDA has post-output dense/indexed scaling helpers and special fused/folded paths for some formats. Metal dispatches `ggml_metal_op_mul_mat_scale` after its matrix operation and indexes expert/channel scales through IDs. These are source audits, not CUDA/Metal hardware runs. Vulkan's original matrix shaders do not consume source-0 scale tensors, so merely removing the guard would produce unscaled results.

## Chosen prototype

A graph decomposition could use multiplication for scalar/dense-channel factors and gather expert factors through IDs. It would need extra graph nodes, gathered temporaries and careful treatment of negative IDs, strides, scheduler placement and scale lifetimes. Mutating cgraphs inside the backend is avoided. The existing combined GGML operation already expresses the right semantics.

A small backend post-pass follows Metal's approach: reuse the packed-weight matrix/vector/indexed kernels, synchronize their output, then multiply that output in place. It adds one dispatch and synchronization per scaled matrix operation, with no full-model conversion or gathered scale buffer. The new shader is independent of the packed weight representation because it only reads the F32 matrix result, F32 scales and optional I32 IDs. Fused quantized shader epilogues may reduce overhead later, but are not needed for the correctness prototype.

Implementation:

| File | Change |
| --- | --- |
| `ggml-vulkan.cpp` | Opt-in support checks, descriptor offsets/strides, dispatch and explicit matrix-to-scale barrier. |
| `rigel_mul_mat_scale.comp` | F32 in-place scalar/channel/expert multiplication; negative IDs do not read scale memory. |
| Vulkan pipeline/type/push-constant generation | One small additional pipeline using the existing shader generator. |
| `tests/test-backend-ops.cpp` | Deterministic reference cases in the established operation test framework. |

Scaled matrix fusions are rejected so a bias, activation or later multiply cannot execute before the weight scale. Existing unscaled fusions remain available. The scaled prototype accepts only F32, Q4_0, Q2_K, Q4_K, IQ1_S, IQ1_M, IQ2_XXS and IQ4_NL weights, subject to the original matrix checks. Activation-scale operands, non-F32 scale/output, non-contiguous outputs, unsupported scale shapes, non-integral element strides, oversized 32-bit indexing ranges and workgroup-grid overflows remain unsupported. ID elements must be contiguous within a row; row strides and view offsets are supported. Descriptor-relative offsets support strided/misaligned scale and ID views without rewriting tensors. The additional pipeline is created only when the experiment is enabled and its workgroup fits the device limits.

The shader workgroup width is a dispatch tile size, not an assumption about subgroup/warp width. No matrix cores or native BF16/FP4 are assumed.

## Numerical checks

Deterministic cases were created and run before the prototype. The initial CPU reference passed 180/180; unchanged Vulkan reported those scaled cases unsupported. The final grid removes duplicated scalar cases and adds down-projection cases, giving 170 distinct cases. CPU, Vulkan1 and Vulkan0 each passed 170/170 at the existing matrix NMSE tolerance `5e-4`, without weakening assertions. They cover F32, Q4_K, Q4_0, Q2_K, IQ1_S, IQ1_M, IQ2_XXS, IQ4_NL, per-tensor/per-expert/per-channel scales, signed/zero scales, batches 1/4/17, odd output dimension 33, repeated/skipped IDs, IDs with offsets/row strides, and strided scale views including a NaN sentinel before skipped scale rows. The added non-broadcast expert cases exercise the down-projection geometry that blocked Gemma caching. Existing unscaled IQ1/IQ2 checks also passed on each GPU with 376 supported cases and 10 explicitly unsupported layouts.

```sh
build-vulkan/bin/test-backend-ops test -b CPU -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
```

Full-model comparisons use the existing `llama-debug --save-logits` output and an opt-in `RIGEL_DEBUG_MOE_TRACE=NEW_FILE` diagnostic in that example to capture every selected expert ID, including strided top-k tensors. It refuses an existing trace path and fails on trace I/O or size errors. The default debug example and production server behavior are unchanged. These diagnostics are separate from timing benchmarks because callbacks force observation/synchronization. See VALIDATION.md for measured logits/trace results and any remaining numerical gaps.

With callbacks disabled, Rigel-off logits match pristine bit-for-bit. Enabled cached Gemma has maximum absolute logit error 2.969421625 and relative squared L2 error 0.00176019462, with the same final argmax. Under matching observation callbacks, scaled uncached and Rigel-off logits/IDs match each other, but the cached path changes seven ordered IDs among 472; one layer changes the selected set. Callback-enabled and callback-free executions themselves differ, so neither trace nor generated text certifies the unobserved path. The initial broad trace also included view aliases; canonical `ffn_moe_topk-N` events were compared separately, and the diagnostic now selects only canonical tensors.

These findings do not justify raising a tolerance or declaring router preservation. Per-operation `5e-4` is not a full-model error budget. Further work needs controlled intermediate tensors, identical graph observation/fusion conditions and localization of the first cached-versus-uncached divergence before this flag can become a production feature. No router override, discarded scale or relaxed cache validation was introduced.

## Cache and performance gate

The previously tested Gemma contains per-expert down-projection scales. It needs both ordinary host expert buffers (`--no-repack`) and scaled indexed operation support before `build_lookup` can use cached expert banks. Allocation alone remains insufficient: the harness requires native cache access statistics. A too-small group remains an explicit warning and may stay uncached.

The operator-approved Huihui Qwen IQ1_M model has no separate scale tensors; upstream caching can therefore be tested independently of this prototype. Its results cannot establish a scaled-Gemma speedup. Compare identical model, prompt, context, cache/CPU-share, repacking, thread, sampling and Flash Attention settings. Keep failed cache runs failed, retain CPU-expert controls, and distinguish a compatibility improvement from a demonstrated throughput optimization. No adaptive scheduler, router change or new precision representation is implemented.

The matched Gemma timing experiment observed medians of 13.9002 pristine uncached, 13.7327 Rigel-off uncached, 13.8675 scaled uncached and 15.2365 scaled cached tokens/s. Cache allocation was 493.75 MiB with 57,927 hits and 67,539 misses. These timings remain experimental because the numerical gate is open; they do not demonstrate an accepted acceleration. See VALIDATION.md for all samples, measured prefill/TTFT, memory and exact cache payload counters.


## P1b follow-up

[NUMERICAL_DIVERGENCE.md](NUMERICAL_DIVERGENCE.md) localizes the first difference to native unscaled IQ1_S gate/up arithmetic at layer 1, reproduced by an uncached GPU-resident control. Audited packed weights, scale identities, partitions and pre-merge arithmetic passed the sampled checks. Multi-step logits and selected sets still differ; this does not close the full-model gate or justify a model-path fix. The prototype remains disabled by default, with no accepted acceleration. [P1B.md](P1B.md) records the implementation and [VALIDATION.md](VALIDATION.md) the tests.
