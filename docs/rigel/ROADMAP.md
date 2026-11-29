# Gates after this implementation

P0a supplies a pinned audit and runnable baseline harness. P0b supplies arithmetic planning, initial policy profiles, generic GGML probes and read-only JSON diagnostics. Neither phase claims an inference speedup or a hard memory envelope. Validation results and environmental limits live in VALIDATION.md.

The next task is a real RX 6550M Vulkan baseline using the target Qwen GGUF: record tensor types, supported operations, mandatory allocation peaks, and tuned upstream cache/CPU-share measurements. Feed measured reservations into the planner and compare the advisory upper bound with real allocations before enforcing anything.

P0c requires that target run with context 2048, one slot and 128 generated tokens, no OOM, and measured median decode above 1 token/s, or an explicit unmet gate. Strict cache integration must preserve explicitly supplied settings and numerical results.

P1 dispatch/cache changes require measured improvement against tuned upstream or rejection of the optimization. P1b requires real Metal UMA, CUDA/HIP and platform validation. P2 adds bounded lazy storage paging only after identifying loader/scheduler hooks and testing cancellation, short reads and in-flight buffer lifetimes. P2b quant planning and P3 experimental representations remain unimplemented. Existing native mixed GGUF execution stays upstream throughout.
