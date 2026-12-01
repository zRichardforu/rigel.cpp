# P1b: numerical correctness and cache validation

This operator-defined P1b slice is numerical investigation, not the older roadmap's Metal/portability phase. It preserves P0a/P0b/P0c/P1a and the pinned upstream. The scaled prototype remains default-off and its full-model gate remains failed.

Implemented: reusable scripts/rigel/numerical.py for A-F/CPU fixed-token comparisons; opt-in debug-example teacher-forced prefill/decode and targeted F32/I32 tensor capture; per-layer native cache identity/readback checks; 18 deterministic backend identity/mask tests; a benchmark-monitor exit-race correction with a regression test. No new model format, router, cache policy, scheduler, paging or quantization policy was implemented.

The first observed difference is layer 1's unscaled IQ1_S gate/up, reproduced by uncached native GPU-resident execution. Targeted weight/scale/partition audits and pre-merge arithmetic checks passed, while multi-step logits and selected sets still differ. See NUMERICAL_DIVERGENCE.md for precise scope, metrics and blockers. No safe model-path correction was justified, so no Gemma speed benchmark was run in this phase.

Reproduce from the repository root with the isolated venv active:

```sh
python scripts/rigel/numerical.py --model "$GEMMA" --pristine build-rigel-results/p1b/pristine-debug-driver --rigel build-vulkan/bin/llama-debug --out build-rigel-results/new-numerical --prompt 'A lighthouse guides ships.' --prompt 'The sum of two and three is five.' --prefill 3
```

Repeat in a fresh output directory with --fusion off, and separately with --fusion off --routers. Targeted audit uses --cases C,E,F --audit-layer 17 --fusion off --observe '(ffn_moe_(topk|slots|down|down_merged|weighted|weights_norm|out)|rigel_moe_(gpu|cpu)_contribution)-17'. Do not compare observer timing to callback-free timing.

The external pristine driver uses the same examples/debug/debug.cpp compiled against /tmp/rigel-p0c-upstream-src headers and linked to the pristine libraries. Exact compiler/link commands are retained in build-rigel-results/p1b/pristine-driver-build-commands.json; the pinned source/libraries remain unchanged. Using Rigel common headers with pristine common libraries would violate their ABI.

Debug controls (all explicit): RIGEL_DEBUG_SEQUENCE_DIR, RIGEL_DEBUG_PREFILL_TOKENS, RIGEL_DEBUG_TENSOR_DIR, RIGEL_DEBUG_TENSOR_FILTER and existing RIGEL_DEBUG_MOE_TRACE. Teacher sequences are limited to 256 tokens; captures to 16 MiB per tensor and 512 MiB total. Output directories must be new. Source snapshots are post-operation and may alias overwritten inputs. Cache audit is enabled only through LLAMA_RIGEL_CACHE_AUDIT_LAYER. It synchronizes/readbacks and must stay off in performance runs.

Actual commands, fingerprints, memory samples, raw dumps and comparison scripts remain under ignored build-rigel-results/p1b. VALIDATION.md records the final tests and Qwen regression control. Windows/Metal/CUDA/HIP hardware validation and sharded inference are not certified by this phase.
