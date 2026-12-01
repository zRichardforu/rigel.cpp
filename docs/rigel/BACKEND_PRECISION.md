# Backend precision calibration

P1c, 2026-12-01. Pinned upstream: f6d944f6d5d3fd08e21414811d592a68d1f2c558. These are isolated numerical replays, not optimization throughput measurements. No production kernel, router, weight, cache mapping or precision policy was changed.

## Independent reference

scripts/rigel/precision.py reads the original GGUF through a read-only mapping, copies only selected original expert slices into a bounded diagnostic bank, decodes one expert at a time with the existing Python GGUF decoder, and performs float64 matrix products. The native optimized dot kernels are candidates, not the reference. The Python decoder is checked exactly against GGML scalar dequantize_row functions for every selected slice. Six deterministic quantization fixtures additionally check IQ1_S, IQ1_M, IQ2_XXS, IQ4_NL, Q2_K and Q4_K. GGML's scalar encoders generate only synthetic fixtures, never altered model weights.

F32 activation captures and original selected IDs come from targeted P1b/P1c observer runs. Diagnostic bank compaction preserves a recorded original-ID mapping and original packed bytes; it changes no production routing. Negative IDs produce zero reference contributions. Dense IQ2_XXS uses the captured attention kqv_out as its input to the original attn_output weight; its original projection output was not named/captured, so the captured-output comparison is null. Other captured matmul outputs can be compared directly. Source snapshots are post-operation; only non-overwritten matmul inputs are used. Strides are preserved when reading snapshots.

Bounds: 1..32 selected experts, 128 MiB packed bank, 64 MiB input/decoded row and 16 MiB per capture. The whole model is never dequantized. Only unscaled dense MUL_MAT and the tested indexed shapes/per-expert or per-output-channel scales are admitted by the tool; the backend supports_op check remains authoritative. No unsupported layout is enabled in the Vulkan backend. Shared-memory physical capacity and full-model allocation limits remain separate from these diagnostic caps.

Activation references use scalar quantize_row_q8_K_ref and quantize_row_q8_1_ref to obtain encoding semantics, then independently reconstruct values and compute FP64 products. Q8_K uses a float scale, 256 signed bytes and 16-element block sums. Q8_1 uses 32 signed bytes, a half scale and an independently rounded half encoded sum. This is independence of the weight decoder and dot arithmetic, not an independently reimplemented activation encoder. GPU tie cases and all possible encodings are not exhaustively certified.

## First-divergence operation

Original blk.1.ffn_gate_up_exps.weight is IQ1_S, [2816,1408,128]. The primary P1b capture has two tokens, eight selected experts per token and F32 [2816,1,2] activations. Primary decoder maximum difference is exactly zero. Native CPU replay equals its captured CPU output exactly. Native Vulkan1 replay equals both the earlier uncached resident-GPU output and the cache GPU contribution exactly (matched-capture-replay.json). Vulkan0 independently reproduces the same primary native result and reference errors.

IQ1_S's packed lookup grid represents -1/0/1 with an odd local scale and signed 0.125 offset. The GPU integer-dot lookup has a +1 bias. Its shader applies dl*(delta-1) times the encoded activation sum. Consequently dequantized W times reconstructed Q8_1 values alone is not the complete shader equation: add dl*(delta-1)*(encoded_s - d_half*sum(q)) per 32 values. This correction models the existing arithmetic; it does not change model weights or discard offsets. Q4_K similarly subtracts its block minimum times the encoded-sum correction. IQ1_M sums offset contributions from actual integer activation bytes rather than the encoded half sum.

| Primary path / reference | Max absolute error | Relative squared L2 | RMSE | Signed bias | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU / original F32 FP64 | 0.04160921383 | 0.0001018143532 | 0.006466812227 | 0.0001199991641 | 0.999949209 |
| CPU / reconstructed Q8_K FP64 | 7.889710272e-07 | 5.713674162e-15 | 4.846541159e-08 | 4.046839108e-10 | 1 |
| Vulkan1 / original F32 FP64 | 0.01845578283 | 3.149932876e-05 | 0.003596966534 | 0.0002625612054 | 0.9999842502 |
| Vulkan1 / naive Q8_1 reconstruction | 0.0007390488427 | 2.706220124e-08 | 0.0001054288715 | 7.798032847e-05 | 0.9999999865 |
| Vulkan1 / encoded Q8_1 FP64 | 6.814225344e-07 | 6.946697628e-15 | 5.341559701e-08 | -1.363617905e-10 | 1 |
| Vulkan1 alternative / original F32 FP64 | 6.212936334e-07 | 6.79618918e-15 | 5.28346065e-08 | -4.574740263e-10 | 1 |

CPU/GPU difference is therefore explained for this capture by different legitimate activation representations, including encoded offsets. The residual against each matching representation is consistent with finite-precision reduction rather than the original 0.04013863951 CPU/GPU difference. This does not certify full-model quality or every backend operation. Vulkan's original-F32 error is smaller on this capture; it does not establish a general quality advantage over CPU.

The alternative replay sets GGML_VK_DISABLE_MMVQ=1 only in its diagnostic subprocess. Its fixed-input maximum error is 6.212936334e-7 against original F32 FP64. The earlier P1b whole-graph alternative result (gate/up difference 2.612214565) changed upstream activations as well and is not an isolated operation defect. No global MMVQ disable, FP16 conversion or production precision policy was introduced.

## Targeted real-activation coverage

Fresh captures use the same local prompt, 'A lighthouse guides ships safely through the night.', prefill=3 and subsequent single-token teacher forcing, fusion off, repack off, FA off, four threads, Vulkan1 for resident tensors and CPU experts. The following table compares each native replay to the explicitly identified representation. Values are maximum absolute errors, not acceptance thresholds. All six selected-slice Python/scalar-C decoder comparisons are exact. Decode replays exercise strided ID storage; prefill contains repeated and non-contiguous original expert IDs. Synthetic tests deliberately repeat IDs with distinct scales and include masked reference slots.

| Model operation | Tokens | CPU / activation reference | Vulkan1 / activation reference |
| --- | ---: | ---: | ---: |
| Gemma IQ1_S gate/up | 3 | 7.88971027e-07 (q8_K_reconstructed) | 6.81422534e-07 (q8_1_encoded_offset) |
| Gemma IQ1_S gate/up | 1 | 2.30650995e-07 (q8_K_reconstructed) | 1.9233994e-07 (q8_1_encoded_offset) |
| Qwen IQ1_M gate | 3 | 5.06602361e-07 (q8_K_reconstructed) | 4.46173544e-07 (q8_1_reconstructed) |
| Qwen IQ1_M gate | 1 | 1.7633846e-07 (q8_K_reconstructed) | 1.05948857e-07 (q8_1_reconstructed) |
| Gemma IQ2_XXS attention output | 3 | 2.73544326e-06 (q8_K_reconstructed) | 6.46961971e-06 (original_f32_fp64) |
| Gemma IQ2_XXS attention output | 1 | 1.59048562e-06 (q8_K_reconstructed) | 1.61228029e-06 (original_f32_fp64) |
| Gemma IQ4_NL scaled down | 3 | 1.16302994e-05 (q8_1_reconstructed) | 1.51996153e-05 (original_f32_fp64) |
| Gemma IQ4_NL scaled down | 1 | 1.31523571e-07 (q8_1_reconstructed) | 2.03959644e-07 (original_f32_fp64) |
| Qwen Q2_K down | 3 | 1.75816099e-08 (q8_K_reconstructed) | 4.97660249e-05 (q8_1_reconstructed) |
| Qwen Q2_K down | 1 | 1.54112937e-08 (q8_K_reconstructed) | 1.10566328e-08 (original_f32_fp64) |
| Gemma Q4_K attention V | 3 | 3.09360485e-05 (q8_K_reconstructed) | 6.25357206e-05 (q8_1_encoded_offset) |
| Gemma Q4_K attention V | 1 | 1.19183535e-05 (q8_K_reconstructed) | 5.29559838e-06 (q8_1_encoded_offset) |

Q4_K decode's encoded-offset comparison is an offline reference against the saved native replay, not an additional GPU execution. All raw reports also contain errors against original F32, RMSE, signed bias, cosine, relative squared L2 and worst eight output-channel indices by maximum absolute error. Those channel indices identify diagnostics, not model-wide channel quality rankings.

## Classification and limits

- A, verified implementation defect: none established in the replayed operations. No kernel correction or supposed before/after bug test was justified.
- B, activation representation difference: primary IQ1_S CPU Q8_K versus Vulkan Q8_1, IQ1_M Q8_K versus Q8_1, and CPU quantized versus native floating activation paths for the tested IQ2_XXS/scaled IQ4_NL shapes. Encoded Q8_1 sum rounding is material for IQ1_S and Q4_K.
- C, reduction/rounding difference: residuals around 1e-15..1e-14 relative squared L2 against matching representations are consistent with F32 reduction and decoder rounding. This is a scoped diagnosis, not a universal bound or bitwise requirement.
- D, unresolved: Q2_K three-token Vulkan replay differs from reconstructed Q8_1 by max 4.976602486e-5, relative squared L2 2.943223606e-8, RMSE 2.373168156e-6. Single-token Q2_K matches original-F32 FP64 to 1.1057e-8. Prefill kernel/intermediate precision and activation encoding need further isolation; this residual is not labelled harmless or a verified defect. CPU/Vulkan Q8_1 half-way ties, larger prefills, unsupported strided activation/weight layouts, other quantizations and other hardware are not exhaustively covered.

Existing scaled identity/lifetime/partition/contribution tests remain intact. The matched layer-local cache replay adds no observed arithmetic error, but full-model cached execution changes CPU/GPU placement and can alter later routing. Historical full-model gates remain failed. There is no new full-model equivalence or quality claim.

## Precision research, not a production policy

An optional original-activation path or CPU-compatible activation quantization is technically worth studying because fixed-input errors can be separated from routing. Measure memory, dispatch, synchronization and speed at realistic batch sizes before selecting a policy. More accurate accumulation alone cannot recover activation information already quantized away. Matching CPU quantization could improve cross-backend agreement without necessarily improving mathematical-reference error. Router boundary margins are sensitivity diagnostics, not quality guarantees. No policy, global kernel disable or adaptive scheduler is implemented here.

Relevant pinned implementations: gguf-py/gguf/quants.py; ggml/src/ggml-quants.c; ggml/src/ggml-cpu/vec.cpp and quantized dot implementations; ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp, mul_mat_vecq_funcs.glsl and dequant_funcs.glsl. The primary numerical blocker is now calibrated locally; the broader model-quality blocker remains independent.
