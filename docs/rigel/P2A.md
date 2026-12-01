# P2a: strict managed allocation budgets

This phase implements opt-in managed accounting, not whole-process physical memory enforcement. Pinned upstream remains f6d944f6d5d3fd08e21414811d592a68d1f2c558. Completed phases and the default-off scaled Vulkan prototype are preserved. No new numerical investigation, weight conversion, router, scheduler, paging, model download, commit or push was performed.

## Implementation

The thread-safe ledger and RAII charges/transactions live below the advisory planner in ggml-base (ggml/src/ggml-rigel-budget.{h,cpp}). This avoids a GGML -> llama dependency cycle. src/rigel/memory.{h,cpp} adds configure_managed_plan to apply an explicit plan to the same ledger. Runtime budgets use explicit GGML_RIGEL_* environment variables, not silently activated profiles. A host/unified conflict is rejected rather than adding the two capacities or silently selecting a larger cap.

CPU default backend malloc payloads, owned Vulkan buffer memory requirements and portable owned Vulkan host payloads reserve before allocation. CPU buffer destruction, Vulkan shared buffer destruction and portable host allocation destruction release their own identity. Vulkan views/imported aliases carry no second physical charge. Actual Vulkan requirements determine charge size, including native alignment. A device-local allocation on the discrete GPU debits its device pool; CPU/UMA/non-local allocations debit host once. A budget rejection does not retry another Vulkan memory type. Native failures unwind reservations. Existing buffer owners and GGML allocators remain in charge.

See MEMORY_ENFORCEMENT.md for runtime/API controls and ALLOCATION_COVERAGE.md for every covered/excluded family. CPU payload accounting does not include malloc metadata/page rounding; mapped GGUF physical residency, specialized CPU repacking, non-buffer arenas, driver internals and external pinning remain outside enforcement. Validation uses --no-repack. No CUDA/HIP/Metal enforcement is certified. Production coverage is deliberately narrower than a physical process envelope.

## Validation commands

Run from the repository root with the existing isolated environment on PATH. Ignored build-rigel-results/p2a retains exact per-run command/environment manifests, raw logs, telemetry and analysis. New directories prevent overwriting earlier measurements.

```sh
export PATH="$PWD/build-rigel-results/p0c-linux/venv/bin:$PATH"
cmake --build build-vulkan -j 3
ctest --test-dir build-vulkan --output-on-failure
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=1024 GGML_RIGEL_VULKAN1_MIB=1 build-vulkan/bin/test-rigel-budget-native Vulkan1
GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=32 GGML_RIGEL_VULKAN1_MIB=128 build-vulkan/bin/test-rigel-budget-native Vulkan0
python build-rigel-results/p2a/run_models.py
python build-rigel-results/p2a/run_timing.py
```

The native tests allocate/free ten small buffers and deliberately reject a 64 MiB request, rather than provoking host/device OOM. Unit tests cover exact cap, one-byte excess, UINT64_MAX overflow, 32 simultaneous requests, identity uniqueness, duplicate release, invalid commit/cancel, cancellation, repeated use and RAII rollback after a mock native failure with both committed and pending tickets. CPU alias wrappers must not add a charge. The existing generic multi-buffer cleanup remains the transaction mechanism for current model allocations; the new accounting transaction helper is available without replacing it.

## Actual small-model and Qwen results

Local small model: /home/richard/Desktop/New Folder/llama3.2-1b-uncensored.gguf. Teacher-forced debug executions preserve prompt/tokens, FA, repack, thread count, context/batch/ubatch and placement for each off/on pair. CPU, Vulkan1 and Vulkan0 each completed; each enforced run's logits matched its off control exactly. CPU host=0 and discrete device=0 predictably rejected initialization with exit 1. Native unit runs independently rejected oversized requests on both GPUs and completed cleanup. The ledger, event logs and the Linux safety monitor are separate evidence sources.

| Teacher-forced run | Managed host peak bytes | Managed Vulkan1 peak bytes | Final committed/reserved |
| --- | ---: | ---: | --- |
| Small CPU | 139061248 | none | 0 / 0 |
| Small Vulkan1 | 5773376 | 1450812544 | 0 / 0 in both pools |
| Small Vulkan0 (UMA) | 1456039104 | none | 0 / 0 |
| Qwen, 3584 MiB device / 11264 MiB host | 6860864 | 2240146960 | 0 / 0 in both pools |
| Qwen, 2048 MiB device, unchanged 1024 MiB cache (rejected) | 1116192 | 2107550208 | 0 / 0 after cleanup |

Qwen's 3584 MiB run matched off logits exactly. It committed/released 19 owned ledger identities, compared with 18 owned Vulkan allocation/destruction event pairs; the additional identity is the CPU buffer. Rejected 2048 MiB initialization requested another 132383760 bytes when only 39933440 remained. No budget expansion or automatic placement change occurred.

Qwen teacher-run observed process RSS/HWM was 8436436992 bytes, with a separately sampled maximum file RSS of 8327213056 bytes. Process swap stayed zero; minimum sampled MemAvailable was 12437159936 bytes; observed deltas were 87324 minor faults, 2 major faults and 79986688 storage-read bytes. These sampled figures overlap managed/native observations. An 8 GiB mmap is not charged as 8 GiB permanently resident RAM, and managed host peak is not total RSS. Other system processes had swap usage; no swap settings or global caches were changed.

## 2048 MiB candidate

The smaller-cache server configuration used Vulkan1, context 2048, batch 512, ubatch 128, four threads, FA on, repack off, CPU-resident experts, CPU miss share 0.95 and explicit cache=256 MiB. It completed under a 2048 MiB device ledger, peak 1405150736 bytes. Native logs report model buffer 883.90 MiB, KV 40.00 MiB, recurrent state 62.81 MiB, expert cache 255.06 MiB and compute buffer 98.00 MiB. These logical component sizes do not independently include all scratch/alignment, and must not replace the ledger peak. This is a conservative software-cap candidate on a physical 4 GiB GPU, not physical 2 GiB hardware validation.

Server SIGTERM shutdown retained one native host backing buffer of 68792320 bytes in both off and on traces (also in the 2048 run). The enforced ledger retained that same charge with zero outstanding reservations. Unlike the debug-driver runs, these traces do not prove complete graceful destruction. This is preserved as a lifecycle limitation, not hidden by reporting zero usage or releasing a still-live owner early. Repeated model/context lifecycle validation in a single long-lived server remains incomplete.

Initial timing runs overlapped CTest and are retained as diagnostic, not controlled overhead estimates: three warm medians off=15.98825883, on=13.35427676, 2048/256-cache=13.91201015 tokens/s. They are not comparable to the prior tuned upstream 22.5891 baseline. Final isolated-run results and final tests are recorded in VALIDATION.md. No acceleration is claimed.

## Modified files and remaining work

Native changes: ggml/src/ggml-rigel-budget.{h,cpp}, ggml/src/CMakeLists.txt, ggml/src/ggml-backend.cpp, ggml/src/ggml-backend-impl.h, ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp, ggml/src/ggml-vulkan/ggml-vulkan-types.h, src/rigel/memory.{h,cpp}. Tests: tests/CMakeLists.txt, tests/test-rigel-budget.cpp, tests/test-rigel-budget-native.cpp. Documentation: P2A.md, MEMORY_ENFORCEMENT.md, ALLOCATION_COVERAGE.md, MEMORY_TELEMETRY.md and VALIDATION.md. Existing migration noise and prior uncommitted changes are preserved.

Remaining gates include complete host allocator/repack coverage, external-import pin accounting, automatic runtime profile plumbing, semantic owner tags, more intrusive native failure injection, repeated contexts/models in one process, server global-buffer shutdown, and portability hardware. The current scoped acceptance is managed CPU/Vulkan buffer limits and tested cleanup; no whole-process, OS residency or other-backend enforcement guarantee is made.

Final serial diagnostics: off/on warm decode medians 15.94511666 / 18.22864113 tokens/s; 2048 MiB candidate 16.41462251 tokens/s. These are measurements, not acceleration evidence; off/on physical read deltas were 318554112 versus 724992 bytes and this short sequential series does not control thermal/OS variation. Full tables (prefill, TTFT, cache traffic, managed/native memory, RSS, faults/swap and failures) are in VALIDATION.md. Final ownership-transfer cancellation regression and both native GPU checks passed after the reviewed 80/80 full suite.

Final rebuilt-binary Qwen off/on teacher-forced control repeated successfully: four positions exact, both exits zero and managed charges released. Final CPU-only focused suite passed 5/5 in 1.10 s; final native-target focused suite passed 5/5 in 3.65 s.
