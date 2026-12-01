# Numerical divergence investigation

The full-model gate remains FAILED. No model-path correction or accepted speedup is claimed. P1b localizes the first observed error to native unscaled IQ1_S CPU/GPU arithmetic, before the additional down scale. It does not establish that every later difference is harmless cross-backend variation.

## Controlled conditions

Pinned upstream f6d944f6d5d3fd08e21414811d592a68d1f2c558; original Rigel working tree preserved. Gemma SHA256 a4a31d88dba51a76c3b611b98fb4cd7600883d313f153f9938e7bf71119111ff, 8,290,267,008 bytes. Every matrix uses fresh processes/state, identical tokenization (checked token manifests), context 2048, batch 512/microbatch 128, threads 4, mmap, no repacking, FA off, no warmup and Vulkan1 only. CPU-all is a separate diagnostic. A is pristine uncached; B Rigel-off uncached; C enabled uncached; D/E/F enabled cache 512 MiB with CPU share 0/0.5/0.95.

The same diagnostic source was compiled against each tree's own headers/libraries. This is essential: Rigel common_params has additional leading fields and cannot safely use pristine common-library ABI with Rigel headers. The pristine inference libraries/source were not modified. Initial A-F used the original binaries. Build commands for the external pristine diagnostic driver and linked-library fingerprints remain in the artifact directory. Callback-free, fusion-disabled and observer-enabled matrices are separate experiments.

## Initial callback-free reproduction

Prompt A (tokens 2,236776), one two-token prefill, native default fusion: A/B/C exactly equal. D maximum absolute logit error 2.716019154, relative squared L2 0.007307471929; E 2.969421625 / 0.001760194620; F 2.075838447 / 0.003296613042. CPU-all 5.966900349 / 0.021426984440. Top-10 overlaps were D 8, E 9, F 9, CPU 7; all these runs retained the same final argmax. Matching argmax was insufficient.

## First divergent intermediate

Targeted fusion-disabled observations of layer zero match exactly through router, expert outputs and residual. Layer zero is uncached because its differently sized group exceeds the requested cache geometry.

At the first eligible layer, layer 1, input ffn_norm_2, router logits and original selected IDs still match exactly. The first differing tensor is ffn_moe_gate_up-1, MUL_MAT_ID, IQ1_S weights [2816,1408,128], F32 output [1408,8,2]. At absolute token position 0 (BOS), selected ordinal 0, channel 0, original expert 122 maps to cache slot 13: CPU -0.31475875 versus GPU -0.2999558. Maximum over the gate/up tensor is 0.04013863951; relative squared L2 0.0001059063598. There is no additional source-0 scale on this operation.

An independent uncached control placed only layer 1 gate/up and down expert weights on Vulkan1 using the existing tensor override before the CPU-expert override. That resident control and the cached path match bit-for-bit at gate/up, down (including the additional scale), combined MoE and layer residual. This reproduces the original error without cache remapping and rules out a wrong down-scale index as its origin at this layer.

Source inspection: CPU IQ1_S uses ggml_vec_dot_iq1_s_q8_K; native Vulkan's integer-dot indexed path can quantize activations to Q8_1. These are different arithmetic paths, not a new Rigel requantization of weights. Disabling MMVQ in the resident diagnostic produced a larger gate/up difference (max 2.612214565, relative squared L2 0.119510341); this alternative path is not a correction or accepted accuracy mode. Further kernel precision/reference calibration is required before classifying the full drift as acceptable.

At layer 8/token 1, a targeted router probe confirms the downstream threshold crossing: uncached logit(48)-logit(15) = +0.000424742699, cached = -0.000133752823. Maximum router-logit perturbation is 0.003531694412. In both runs actual selected sets exactly equal top-8 computed from their respective logits. The selection difference follows changed upstream values; no router override or fixed routing was used.

## Identity, lifetime and contribution audit

LLAMA_RIGEL_CACHE_AUDIT_LAYER=N is an intrusive, default-off readback diagnostic. It synchronizes, checks live LRU ownership, exclusive CPU/GPU assignments, packed weights byte-for-byte, banked scales byte-for-byte and zero-slot contents. It records original IDs, slots, CPU partitions and layer clocks. It changes no eviction policy or model math. Original scales are already required contiguous by upstream cache construction; unsupported layouts were not broadened.

Layer-17 teacher-forced audit, prompt The sum of two and three is five., prefix 3 then seven single-token decodes: E checked 154 expert weight slices and 77 scale slices across eight plans, with 27 fills/reused slots, 50 cached contributions and 27 CPU miss contributions. F checked 154/77 slices with four fills/reused slots, 14 cached and 63 CPU contributions. All checks passed. Earlier D audits checked 154/77 slices with 54 fills/reused slots and 77 GPU contributions. Counts describe distinct expert plan contributions, not kernel dispatches.

The pre-merge captures independently verify 160 matrix-ID partition entries per E/F run (320 total), including actual operation IDs versus original-ID-to-slot records. Saved GPU+CPU contributions sum exactly to the merged tensor; merged outputs times the original routing weights exactly equal weighted outputs; sequential aggregation exactly equals the combined MoE output, at all eight steps. This validates these sampled partitions, not all possible graphs.

Post-operation input dumps can alias an in-place output. The first offline attempt to recompute merges from such inputs was invalid and is retained as cache-audit-summary.json. Audit-only contribution names now permit snapshots before merging; metadata explicitly labels post-operation sources and equal buffer/address aliases. The corrected contribution-analysis.json uses those earlier snapshots and requires positive ID comparisons. View aliases are not extra router events.

Eighteen deterministic backend cases cover F32, IQ1_M and IQ4_NL, deliberately distinct original-expert/per-channel scales, slot IDs different from original IDs, replacement-state bank layouts, all-hit/all-miss/mixed masks, negative IDs and routing weights. Analytical one-hot references independently check the final sums at the existing matrix tolerance 5e-4; no tolerance was relaxed. These are bank-state tests, not a duplicate LRU implementation. Real replacement and repeated hits are exercised by the readback audits above.

## Teacher-forced results

Prompts: P0 A lighthouse guides ships. (6 tokens, four output steps); P1 The sum of two and three is five. (10 tokens, eight output steps). Prefix 3, followed by each remaining fixed token. Tables report maxima across steps (absolute and relative maxima need not occur at the same step), matching argmax steps and minimum top-10 set overlap against A. Every per-step vector/metric remains in report.json. Relative squared L2 uses float64 sum(error squared)/sum(reference squared).

### teacher-default

| Prompt | Case | Max absolute error | Max relative squared L2 | Argmax matches | Minimum top-10 overlap |
| --- | --- | --- | --- | --- | --- |
| 0 | A | 0 | 0 | 4/4 | 10 |
| 0 | B | 0 | 0 | 4/4 | 10 |
| 0 | C | 0 | 0 | 4/4 | 10 |
| 0 | D | 8.69675064 | 0.064963359 | 4/4 | 7 |
| 0 | E | 7.99423075 | 0.0675290078 | 4/4 | 8 |
| 0 | F | 8.63652992 | 0.0627768662 | 4/4 | 8 |
| 0 | CPU | 11.3159921 | 0.165567101 | 4/4 | 6 |
| 1 | A | 0 | 0 | 8/8 | 10 |
| 1 | B | 0 | 0 | 8/8 | 10 |
| 1 | C | 0 | 0 | 8/8 | 10 |
| 1 | D | 15.2304697 | 0.290312818 | 4/8 | 5 |
| 1 | E | 12.3404236 | 0.122645418 | 3/8 | 2 |
| 1 | F | 9.43132818 | 0.0670951996 | 2/8 | 5 |
| 1 | CPU | 15.1309456 | 0.101522192 | 2/8 | 0 |

### teacher-fusion-off

| Prompt | Case | Max absolute error | Max relative squared L2 | Argmax matches | Minimum top-10 overlap |
| --- | --- | --- | --- | --- | --- |
| 0 | A | 0 | 0 | 4/4 | 10 |
| 0 | B | 0 | 0 | 4/4 | 10 |
| 0 | C | 0 | 0 | 4/4 | 10 |
| 0 | D | 10.9723873 | 0.0726033832 | 4/4 | 6 |
| 0 | E | 7.91716981 | 0.0602571285 | 4/4 | 7 |
| 0 | F | 10.3686295 | 0.0575439549 | 4/4 | 7 |
| 0 | CPU | 8.917068 | 0.0656491053 | 4/4 | 7 |
| 1 | A | 0 | 0 | 8/8 | 10 |
| 1 | B | 0 | 0 | 8/8 | 10 |
| 1 | C | 0 | 0 | 8/8 | 10 |
| 1 | D | 12.8139662 | 0.110377853 | 3/8 | 2 |
| 1 | E | 13.049494 | 0.146912444 | 4/8 | 3 |
| 1 | F | 12.9956849 | 0.0904335755 | 4/8 | 2 |
| 1 | CPU | 15.0782592 | 0.180306192 | 3/8 | 0 |

### teacher-routers

| Prompt | Case | Max absolute error | Max relative squared L2 | Argmax matches | Minimum top-10 overlap |
| --- | --- | --- | --- | --- | --- |
| 0 | A | 0 | 0 | 4/4 | 10 |
| 0 | B | 0 | 0 | 4/4 | 10 |
| 0 | C | 0 | 0 | 4/4 | 10 |
| 0 | D | 10.9723873 | 0.0726033832 | 4/4 | 6 |
| 0 | E | 7.91716981 | 0.0602571285 | 4/4 | 7 |
| 0 | F | 10.3686295 | 0.0575439549 | 4/4 | 7 |
| 0 | CPU | 8.917068 | 0.0656491053 | 4/4 | 7 |
| 1 | A | 0 | 0 | 8/8 | 10 |
| 1 | B | 0 | 0 | 8/8 | 10 |
| 1 | C | 0 | 0 | 8/8 | 10 |
| 1 | D | 12.8139662 | 0.110377853 | 3/8 | 2 |
| 1 | E | 13.049494 | 0.146912444 | 4/8 | 3 |
| 1 | F | 12.9956849 | 0.0904335755 | 4/8 | 2 |
| 1 | CPU | 15.0782592 | 0.180306192 | 3/8 | 0 |

With fusion disabled, router-observed logits happened to match their callback-free counterparts in these runs. This does not make callbacks a transparent oracle generally: default-fusion results differ and prior observer effects remain valid.

| Prompt | Case | Canonical events | Token/layer rows | Ordered ID mismatches | Changed selected sets |
| --- | --- | --- | --- | --- | --- |
| 0 | B | 120 | 178 | 0 | 0 |
| 0 | C | 120 | 178 | 0 | 0 |
| 0 | D | 120 | 178 | 169 | 36 |
| 0 | E | 120 | 178 | 138 | 20 |
| 0 | F | 120 | 178 | 145 | 22 |
| 0 | CPU | 120 | 178 | 389 | 50 |
| 1 | B | 240 | 298 | 0 | 0 |
| 1 | C | 240 | 298 | 0 | 0 |
| 1 | D | 240 | 298 | 536 | 79 |
| 1 | E | 240 | 298 | 620 | 92 |
| 1 | F | 240 | 298 | 531 | 81 |
| 1 | CPU | 240 | 298 | 813 | 124 |

The first changed selected set in these cached comparisons is recorded per token/layer in router-comparison.json. Prefill pruning in the final layer is aligned to the last input token; singleton views are not misassigned to the first token. B/C IDs match A exactly.

## Acceptance decision

Same-backend uncached A/B/C must remain exact in the matched driver; numerical.py fails if B/C violate that regression check. Bank identities/partitions must match original IDs, and contribution checks must use pre-overwrite snapshots. Existing operation tolerances apply only to operation tests. Full-model quality/routing acceptance requires calibrated matched native-backend references and a separately justified model-level criterion; one-layer equality and matching final argmax do not satisfy it.

No cache arithmetic bug was established that justifies changing model execution. No before/after model-path fix is claimed. The source-0 prototype remains disabled by default, and the full-model gate remains failed. Next isolate/calibrate the IQ1_S native CPU/GPU dot paths with captured identical inputs/weights, then assess later scaled/down contributions under matched precision. Do not emulate a fix by disabling experts, overriding routers or raising tolerances.

## P1c update: first operation calibrated, full-model gate unchanged

On 2026-12-01, independent selected-slice Python decoding and FP64 products explained the primary IQ1_S CPU/GPU difference. CPU matches reconstructed Q8_K to max 7.889710272e-7; Vulkan1 matches Q8_1 including its encoded half-sum offset correction to 6.814225344e-7. Vulkan0 independently reproduces that result. The same fresh Vulkan replay equals the prior resident and cache GPU contribution captures exactly. This is positive evidence against a cache-specific arithmetic error at the first-divergence operation.

The fixed-input alternative Vulkan path matches original-F32 FP64 to max 6.212936334e-7. The earlier whole-graph MMVQ-disabled difference did not hold upstream activations constant and does not establish a defect in this operation. No global path disable or backend correction was introduced. Independent references, per-type prefill/decode controls, signed bias, channel rankings and the remaining unexplained Q2_K prefill residual are in BACKEND_PRECISION.md.

Classification for the primary difference: B, activation representation including encoded offset rounding; the much smaller residuals are consistent with C, floating-point reduction. No A defect is established. D remains for uncalibrated paths. These categories do not turn a failed full-model quality gate into a pass. Existing callback-free model differences, routing changes and observer effects remain recorded above. MODEL_QUALITY_PROTOCOL.md registers separate acceptance gates; adequate held-out data and an independently justified model-level budget remain missing. The scaled feature stays default-off. Independent memory-enforcement work can proceed without repeatedly restructuring the cache.
