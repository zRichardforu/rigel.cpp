# Managed memory lifecycle (P2b)

The 68792320-byte Qwen host allocation is device-level synchronous staging for sequence-state serialization, allocated when the server saves a 143-token prompt state. The server prompt cache owns serialized host data, but the retained Vulkan allocation belongs to vk_device_struct::sync_staging, not that prompt-cache list or ggml_backend_vk_context::sync_staging. The latter is already cleared by ggml_vk_cleanup. The device-level buffer grows to the largest transfer and is reused. The global Vulkan instance retains devices; the staging buffer also retains its device owner. This is bounded persistent device cache retention, not evidence of an accumulating per-request leak. It survives ordinary context destruction and SIGTERM server teardown in the pinned code.

P2b adds an experimental backend registry procedure, rigel_vk_trim_staging(int device_index). Its caller must stop ALL submissions and destroy model/contexts before using it. It locks the existing recursive device mutex, waits for device idle and drops the native shared staging owner. Actual buffer destruction frees native memory and then releases the ledger charge. It does not merely erase accounting. No automatic trimming is added to active inference and no global backend ownership is rewritten. This is quiescent staging-cache shutdown, not a promise to unload every Vulkan pipeline/device or driver allocation.

## Controlled evidence

The new manually invoked test-rigel-lifecycle loads a model three times inside one process, creates/destroys two contexts per load, decodes and serializes sequence state, unloads the model, snapshots counters, trims staging and requires zero committed/reserved bytes in every managed pool. Finally it calls llama_backend_free (which frees quantization tables; it is not Vulkan registry unload). Public per-context backend destruction occurs through llama_free. This pinned GGML has no ggml_backend_unload_all API; an initial test build using that name failed and was corrected. No unsupported DLL unload is attempted while native devices exist.

Small-model CPU/Vulkan1/Vulkan0 tests passed. Each Vulkan test retained 32768 host bytes before trim and zero afterward on each of three iterations. The CPU test ended each iteration at zero without trim. Qwen uses existing CPU-expert overrides, 64 MiB cache, CPU miss share 0.95, context 2048 and 143 fixed BOS tokens to exercise expert-bank and sequence-state lifetimes. All three Qwen iterations retained exactly 68792320 host bytes before trim and zero afterward. Device committed usage was zero after context/model destruction; reservations were zero throughout the final checks. Peak Qwen host managed bytes, including newly tracked CPU workspaces, were 78229952. This is six context/cache destructions and three model unloads in one process, not six fresh processes.

```sh
GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_VULKAN1_MIB=2048 build-vulkan/bin/test-rigel-lifecycle '/home/richard/Desktop/New Folder/llama3.2-1b-uncensored.gguf' Vulkan1
GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_VULKAN1_MIB=2048 build-vulkan/bin/test-rigel-lifecycle "$QWEN" Vulkan1 qwen
```

Exact commands, outputs and watchdog samples are in build-rigel-results/p2b/lifecycle-*/result.json and log.txt. The model-dependent executable is built with LLAMA_BUILD_RIGEL; it is deliberately run manually with an existing model path and does not download CTest fixtures.

## Ledger audit

The ledger mutex protects all reservation/commit/cancel/release transitions. Vulkan operations may hold the device mutex before entering the ledger; the ledger never calls back into Vulkan, acquires a device mutex or invokes GGML allocation. Event formatting happens after ledger snapshot locks are released. STL/stdio allocations are outside these selective allocation hooks, so printing cannot recursively charge itself. Device trim follows existing device-mutex ordering and requires quiescence. RAII cancellation, commit shrink/no growth, ownership transfer, duplicate release and transaction rollback tests remain intact.

Configuration remains immutable during runtime use; dynamically changing environment controls with live allocations is unsupported. Ledger metadata and snapshots are ordinary host allocations outside managed accounting. Tests do not establish lock-free or async-signal-safe operation; do not call the ledger or trim from a signal handler. Server SIGTERM traces can legitimately retain the cache until an explicit quiescent trim or process exit. Complete server-object reload/registry unload and every native-driver failure site remain separate gates.
