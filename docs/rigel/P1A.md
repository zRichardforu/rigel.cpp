# P1a: experimental scaled operations and remaining gates

P1a contains an opt-in Vulkan scaled-matrix compatibility prototype, Linux telemetry and a benchmark watchdog. It does not contain adaptive dispatch, paging, a replacement allocator or a new cache policy. The source baseline remains `f6d944f6d5d3fd08e21414811d592a68d1f2c558`; P0a/P0b planning and legacy inference paths are preserved.

## Evidence and decision

The local scaled-expert Gemma cannot use the pinned Vulkan cache: CPU_REPACK can prevent host eligibility, and the backend rejects scaled matrix operations even with repacking off. Deterministic CPU-reference tests establish that a post-matrix scale pass matches the existing operation contract for supported scalar/channel/expert layouts. This is the smallest current prototype that addresses that concrete blocker without changing weights or routing. It is disabled by default and must earn any acceleration claim through matched full-model measurements.

The implementation decision and unsupported layouts are documented in [VULKAN_SCALED_OPS.md](VULKAN_SCALED_OPS.md). Physical-memory counters, sampling limitations, safety thresholds and the proposed reservation interface are documented in [MEMORY_TELEMETRY.md](MEMORY_TELEMETRY.md). Actual commands/results, including failures, live in [VALIDATION.md](VALIDATION.md).

## Operator-approved target

The operator requested the Huihui abliterated variant. Downloaded distribution: `mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-i1-GGUF`, revision `860d616938187b0a7fb2dfcb24d07911b6364904`, file `Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ1_M.gguf`. Expected and verified size: 8,239,209,632 bytes; SHA256: `3d2cc8cd3027d32e29125b0fcfa679db6c728ffdc86f45bfbd4367d077152955`. It is a third-party quantization of Huihui's abliterated model, not the unmodified Qwen or the earlier proposed bartowski file. [Distribution](https://huggingface.co/mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-i1-GGUF) and [Huihui source model](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated).

Metadata inspection reports GGUF v3, architecture `qwen35moe`, 40 layers, 256 experts, 8 selected experts, and one monolithic file with no split metadata or separate scale tensors. Its 733 tensors are F32 (301), IQ1_M (375), Q2_K (6), Q4_K (40), IQ2_XXS (10) and Q5_K (1). Routed expert payload is 7,134,511,104 bytes: 80 IQ1_M tensors shaped `[2048,512,256]`, 37 IQ1_M down tensors `[512,2048,256]`, and three Q2_K down tensors of that shape. Total tensor payload is 8,228,219,392 bytes, excluding metadata/padding. Kernel compatibility is established by execution, not these filenames or nominal quantization labels.

Only the authorized IQ1_M file was downloaded. No source-model conversion, patching, MTP/draft model, imatrix generation or hidden requantization was used. Model-specific numerical/quality claims do not transfer between the Huihui and unmodified Qwen variants.

The absence of separate scales does not mean quantized blocks have no scale fields: native block scales remain part of the original packed formats. No additional source-0 F32 scale tensors were found in this target, unlike the Gemma expert graph.

## Incremental benchmark plan

Use the fixed P0c prompt, context 2048, one slot, 128 generated tokens, greedy seed 1234, batch 512/microbatch 128, repeated first/warm semantics and explicit device selection. Start with CPU and Vulkan1 CPU-expert controls, then a small upstream cache. Expand CPU share/cache size, thread count and Flash Attention only when observations justify it. Conventional offloading is tested with a conservative explicit layer count rather than trying to place an 8 GiB model in 4 GiB VRAM. Vulkan0 runs independently and shares the host physical budget.

For Gemma, compare pristine uncached, Rigel uncached with the prototype disabled, Rigel uncached with it enabled, and enabled Rigel with positively verified cache accesses. Keep repacking off for the matched host-expert series; retain the prior repack-on failures separately. Cache sizes/shares are explicit measured configurations, never silently adjusted profiles. Direct streaming TTFT, prefill/decode, observed memory/faults/I/O and cache counters are recorded without replacing missing metrics with zeros.

## Acceptance and remaining work

Verified functionality includes deterministic operation checks on both GPUs, optional native heap/lifetime observations and Linux parsing/supervision. The scaled path passes 170 operation cases on CPU and each GPU, but its full-model gate remains OPEN. Callback-free cached Gemma differs from pristine by maximum absolute logit error 2.969421625 and relative squared L2 error 0.00176019462. Matching observed traces include one changed selected-expert set. Rigel-off callback-free logits match pristine exactly. No acceptance threshold was relaxed and no full-model numerical equivalence or Rigel acceleration is claimed.

The initial optimization slice stops at this blocker with the prototype disabled by default. Next isolate the first divergent cached intermediate using matching observation/fusion conditions, then expand model-level correctness tests before changing kernels or cache policy. Operation-test success and positive cache accesses establish useful experimental coverage, but cannot replace this gate. Full Windows/Metal/CUDA/HIP hardware validation and sharded inference integration remain unrun.

The approved target baseline is established: pristine CPU t4/t6 reached 16.7073/18.5511 tokens/s; Vulkan1 upstream cache 1024 MiB/share 0.95 reached 22.0832 (FA off) and 22.5891 (FA on); independent Vulkan0 CPU-expert execution reached 17.0070. These are three-warm-request medians at context 2048 and 128 generated tokens, without OOM or observed process swap. The selected FA-off Rigel control reached 22.5312 with the scale prototype disabled. Cache/thread/FA choices are existing upstream settings, not a new Rigel optimization. Physical enforcement and the remaining P0c integration gates are still incomplete.

Strict physical reservation/enforcement remains a proposal. The watchdog cannot prevent every allocation overshoot or guarantee the physical-memory envelope. A proposed GGML reservation observer must cover mandatory weights, KV/recurrent state, graph buffers, cache banks, pinned/staging memory, scratch/dequantization and non-GGML host allocations, with checked arithmetic and failure rollback. It must reuse existing allocators and buffer lifetimes.

Future heterogeneous research may assign resident tensors/hot experts to the dGPU, selected supported operations to the iGPU, misses/fallback to CPU, packed weights to RAM and cold storage to NVMe. RAM and NVMe are memory/storage domains, not compute backends. Before any adaptive scheduler, measure transfer cost, shared-memory bandwidth contention, support coverage, synchronization and power. No such scheduler is implemented in P1a.


## P1b follow-up

[NUMERICAL_DIVERGENCE.md](NUMERICAL_DIVERGENCE.md) localizes the first difference to native unscaled IQ1_S gate/up arithmetic at layer 1, reproduced by an uncached GPU-resident control. Audited packed weights, scale identities, partitions and pre-merge arithmetic passed the sampled checks. Multi-step logits and selected sets still differ; this does not close the full-model gate or justify a model-path fix. The prototype remains disabled by default, with no accepted acceleration. [P1B.md](P1B.md) records the implementation and [VALIDATION.md](VALIDATION.md) the tests.
