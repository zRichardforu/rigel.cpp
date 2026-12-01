# P1c: backend precision calibration

Status, 2026-12-01: bounded investigation completed with a calibrated explanation for the first IQ1_S divergence; full-model quality remains unresolved. The scaled Vulkan prototype remains experimental and disabled by default. No inference optimization or new throughput claim is made. P0a/P0b/P0c/P1a/P1b and upstream f6d944f6d5d3fd08e21414811d592a68d1f2c558 are preserved.

## Implemented

- scripts/rigel/precision.py: independent Python GGUF weight decode, selected-expert FP64 reference, Q8_K/Q8_1 activation reconstruction, explicit IQ1_S/Q4_K encoded offset corrections, bounded native CPU/Vulkan replay, strided ID views, decoder checks and detailed error/channel reports. Fixed IDs and bank compaction are isolated diagnostics only.
- scripts/rigel/numerical.py: stable log-softmax, next-token NLL, perplexity, KL, probability-mass comparisons and logit-error percentiles added to the existing teacher-forced matrix. Initial model state and configuration controls are preserved.
- scripts/rigel/quality.py: paired saved-logit scoring and stable router boundary-margin calculation. No candidate quality-pass flag or production routing hook.
- scripts/rigel/test_precision.py: seven optional isolated-environment test methods, including six decoder fixtures, reference identity/scales/masks, native repeated/strided scaled IDs, stable metrics, teacher-target alignment and router ties. They run explicitly; the default CTest dependency set is unchanged.

Read BACKEND_PRECISION.md for actual per-operation errors and MODEL_QUALITY_PROTOCOL.md for acceptance gates. New documentation also updates VALIDATION.md and NUMERICAL_DIVERGENCE.md. No native implementation or backend guard changed in this phase.

## Findings and scope

The primary CPU IQ1_S operation agrees with reconstructed Q8_K FP64 to maximum 7.889710272e-7. Native Vulkan1 agrees with Q8_1 FP64 including the encoded offset to 6.814225344e-7; independent Vulkan0 gives the same primary result. Without encoded sum rounding, a residual of 0.0007390488427 remains, so reconstructed Q8_1 values alone are insufficient to model this shader. Native Vulkan replay matches captured resident and cache GPU contributions exactly. The alternative matrix path with MMVQ disabled locally agrees with original-F32 FP64 to 6.212936334e-7. None of these comparisons establishes whole-model quality.

Fresh real-activation controls cover IQ1_S, IQ1_M, IQ2_XXS, IQ4_NL, Q2_K and Q4_K at three-token prefill and single-token decode, rather than a blind kernel Cartesian product. Larger prefills remain unrun. Scaled down projection is analysed separately. Q2_K prefill has an unexplained residual against the modelled Q8_1 representation (max 4.976602486e-5); retain classification D. No verified arithmetic defect justified a kernel correction.

The local model checksums are unchanged: Gemma a4a31d88dba51a76c3b611b98fb4cd7600883d313f153f9938e7bf71119111ff; Qwen 3d2cc8cd3027d32e29125b0fcfa679db6c728ffdc86f45bfbd4367d077152955. No weights or evaluation datasets were downloaded. Model files remain standard GGUF, mixed types intact.

## Reproduction

Run from the repository root. Actual commands and captured environments also remain in ignored build-rigel-results/p1c. Use fresh output directories. No global Python changes are required.

```sh
export PATH="$PWD/build-rigel-results/p0c-linux/venv/bin:$PATH"
export GEMMA='/home/richard/Desktop/New Folder/gemma-4-26B-A4B-it-abliterated.i1-IQ1_S.gguf'
export QWEN="$PWD/build-rigel-models/Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ1_M.gguf"
OPENBLAS_NUM_THREADS=1 python scripts/rigel/precision.py --model "$GEMMA" --capture build-rigel-results/p1b/layer1/prompt-0-C/tensors --event 3 --out build-rigel-results/new-iq1-cpu
OPENBLAS_NUM_THREADS=1 python scripts/rigel/precision.py --model "$GEMMA" --capture build-rigel-results/p1b/layer1/prompt-0-C/tensors --event 3 --backend Vulkan1 --out build-rigel-results/new-iq1-vulkan1
# Repeat separately with --backend Vulkan0 and a new directory.
OPENBLAS_NUM_THREADS=1 GGML_VK_DISABLE_MMVQ=1 python scripts/rigel/precision.py --model "$GEMMA" --capture build-rigel-results/p1b/layer1/prompt-0-C/tensors --event 3 --backend Vulkan1 --out build-rigel-results/new-iq1-alternative
OPENBLAS_NUM_THREADS=1 GGML_VK_RIGEL_SCALED_MATMUL=1 python scripts/rigel/precision.py --model "$GEMMA" --capture build-rigel-results/p1c/gemma-capture/tensors --event 5 --backend Vulkan1 --strided --out build-rigel-results/new-down-replay
OPENBLAS_NUM_THREADS=1 python scripts/rigel/precision.py --model "$QWEN" --capture build-rigel-results/p1c/qwen-capture/tensors --event 3 --backend Vulkan1 --strided --out build-rigel-results/new-iq1m-decode
OPENBLAS_NUM_THREADS=1 python scripts/rigel/precision.py --model "$GEMMA" --capture build-rigel-results/p1c/gemma-dense/tensors --event 1 --weight blk.0.attn_output.weight --backend Vulkan1 --out build-rigel-results/new-iq2-dense
OPENBLAS_NUM_THREADS=1 python scripts/rigel/test_precision.py
python tests/test_rigel_tooling.py build-vulkan/bin/rigel-inspect
ctest --test-dir build-vulkan --output-on-failure
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
```

Replay manifests: replay-commands.json (16 expert replays), dense-replay-commands.json (eight dense controls), backend-commands.json (six focused runs), */command.json (fresh activation captures), qwen-regression.json (matched pristine/prototype-off commands). Each capture is instrumented and uses the existing memory safety monitor; these are not benchmark timing runs. The direct replay process owns only the bounded banks and GGML buffers, not a loaded inference model. Reports retain nulls for unavailable captured-output comparisons.

## Actual validation

- Full Vulkan CTest with isolated venv PATH: 78/78 passed, 151.29 s. First full attempt: 76/78, 162.07 s, because system Python lacked torch for test-conversion-fp8 and test-kv-cache-scales. Both logs retained; no test assertion changed.
- CPU-only build focused CTest: 3/3 passed, 1.78 s. Initial sandboxed attempt: 2/3, argument-parser download request blocked; rerun with approved network access passed.
- Scaled operation tests: 170/170 each on CPU, Vulkan1 and Vulkan0. Identity/mask tests: 18/18 each on all three devices. Exact commands are in backend-commands.json; opt-in scale flag applies only to these subprocesses.
- New optional precision tests: 7/7 methods passed; existing Python tooling: 9/9 passed. Type checking of the four diagnostic Python files passed. Python compilation and CRLF-aware semantic whitespace checks passed.
- Fresh Qwen prototype-off/pristine teacher-forced regression: four logit positions exact, maximum absolute error 0, KL 0. Three scored next tokens have identical mean NLL 5.209642197 and diagnostic perplexity 183.0285583. This tiny smoke check is not corpus quality evaluation or a Rigel speedup.
- Historical P1b Gemma prompt-0 C/F logits were rescored to validate metric plumbing: three scored tokens, mean NLL 22.50468120 versus 22.42656410, maximum position KL 0.009259026229. These are exploratory short-prompt scores with differing placement, not held-out acceptance evidence; diagnostic perplexities are correspondingly enormous and not a corpus estimate.

Failed diagnostic development attempts remain recorded: initial correction-array shape error, initial C symbol spelling for Q2_K/Q4_K, and a dense replay command that incorrectly used a projection output as its own input. The corrected tools reject mismatched geometry and retain new output directories. Final successful measurements are separately named; no failed test was hidden.

## Next independent phase

Memory reservation/enforcement can proceed independently while scaled-Gemma quality remains gated. Reuse GGML allocators: interpose reservation/accounting at existing model/backend buffer, KV/recurrent state, graph allocator, expert-bank, staging/pinned and scratch allocation seams, with ownership/lifetime events. Check checked-byte reservations before allocation, roll back failures and release exactly once. Track host anonymous/file residency separately from virtual mappings, discrete device heaps separately from host, and UMA physical capacity once with attribution rather than summing overlapping budgets. Driver budgets are observations, not process ownership. Validate failure, rollback, cancellation and repeated context/cache destruction using small allocations before large-model tests. The advisory planner and watchdog remain advisory/observational; allocator-level enforcement is still unimplemented.

No new GGML allocator, adaptive dispatch, NVMe paging, dynamic quantization or heterogeneous multi-device scheduling was started. Research directions remain in ADAPTIVE_DISPATCH_RESEARCH.md. Quality corpus selection, calibrated model-level loss budgets and unresolved Q2_K prefill arithmetic are explicit remaining work. No commit, push, mass line-ending normalization or unrelated edit was performed.
