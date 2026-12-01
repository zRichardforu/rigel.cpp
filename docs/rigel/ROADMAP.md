# Gates after this implementation

P0a supplies a pinned audit and runnable baseline harness. P0b supplies arithmetic planning, initial policy profiles, generic GGML probes and read-only JSON diagnostics. Neither phase claims an inference speedup or a hard memory envelope. Validation results and environmental limits live in VALIDATION.md.

The measured Navi 24 target baseline and cache/CPU-share trials are recorded in P0C.md. Next resolve the scaled-Gemma numerical blocker and complete allocation coverage before connecting the advisory planner to strict reservations. An exact RX 6550M board and sharded inference remain separate hardware/integration gates.

P0c requires that target run with context 2048, one slot and 128 generated tokens, no OOM, and measured median decode above 1 token/s, or an explicit unmet gate. Strict cache integration must preserve explicitly supplied settings and numerical results.

P0c infrastructure now includes Linux migration repair, an isolated Python test environment, a pristine pinned Vulkan build, independent Vulkan1/Vulkan0 validation, and explicit-device benchmark reports. [P0C.md](P0C.md) records the target configurations and source audit. The authorized Huihui-derived Qwen IQ1_M baseline now exceeds the execution gate with verified upstream cache accesses. Strict physical memory enforcement, sharded-model execution and the scaled-Gemma model-level numerical/cache-equivalence gate remain open. [P1A.md](P1A.md) records the experimental prototype and its blocker. Heterogeneous multi-device scheduling is research only.

P1 dispatch/cache changes require measured improvement against tuned upstream or rejection of the optimization. P1b requires real Metal UMA, CUDA/HIP and platform validation. P2 adds bounded lazy storage paging only after identifying loader/scheduler hooks and testing cancellation, short reads and in-flight buffer lifetimes. P2b quant planning and P3 experimental representations remain unimplemented. Existing native mixed GGUF execution stays upstream throughout.
