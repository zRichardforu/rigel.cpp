# Managed memory enforcement

P2a introduces explicit process-wide managed allocation budgets. Default mode is off. Existing rigel-inspect profiles and plan inputs remain advisory; they do not activate runtime limits. An explicit selected plan's effective pool limits can be supplied as the environment budgets below. The configure_managed_plan API in src/rigel/memory.cpp applies explicit planner limits to a ledger, rejects unknown host limits and conflicting host/UMA limits, and requires a distinct discrete-device identity. Runtime CLI activation uses explicit environment limits; automatic profile activation and allocator enforcement on other backends are not implemented.

```sh
GGML_RIGEL_MEMORY_MODE=enforced \
GGML_RIGEL_HOST_MIB=11264 \
GGML_RIGEL_VULKAN1_MIB=3584 \
build-vulkan/bin/llama-cli -m "$QWEN" --device Vulkan1 --split-mode none --no-repack --cpu-moe --moe-cache-mib 1024 --moe-cache-cpu-share 0.95 -fa on --fit off -c 2048 -t 4
```

Set configuration before any backend allocation and retain it throughout the process lifetime. Missing explicit host/device budgets reject covered allocations. Only off and enforced are accepted as runtime mode values; advisory remains the existing inspector workflow. Zero MiB is a valid deliberate rejection budget. Decimal nonnegative MiB parsing is checked against uint64 overflow. Device names refer to actual GGML enumeration, not an assumption that all systems use the same order. No system configuration changes are made.

The shared low-level ledger lives in ggml-base to avoid a dependency cycle from GGML into llama/Rigel. It supports concurrent reserve, commit, cancel, release, unique IDs, category strings and pool snapshots. Admission includes committed plus outstanding reservations; subtraction checks avoid additive overflow. Commit may shrink a reservation but never grow it. Native Vulkan requirements/alignment are queried before reserving; the exact allocationSize is committed. A larger requirement must be reserved before allocation, never accepted retroactively. Exactly-once release and invalid commit/cancel/release attempts return false. RAII charge and transaction objects unwind failed operations. Existing GGML allocators and scheduler still own placement and suballocation.

Events use rigel_budget lines with identity, action, pool, category, bytes, committed, reserved, peak and limit. Peak includes pending reservations. Destruction events report bytes=0 and current counters; identity identifies the original charge. Detailed events are optional diagnostic overhead; P2b separates their control from enforcement and counters. Driver heap telemetry remains distinct. Persistent backend caches can remain live after a model/context is freed; outstanding reservations must be zero, but committed usage need not be zero until physical buffer owners are destroyed.

Rejection reports requested/available bytes, category, domain and current committed/reserved bytes, with suggestions to reduce GPU layers, context/batch or cache, or explicitly increase a budget. A budget rejection does not activate Vulkan's retry into another memory type. Initialization can fail rather than resize placement. Existing upstream allocation/error behavior, including initialization abort paths, still determines how an application reports failure; clean status return is not certified for every allocation caller.

Read ALLOCATION_COVERAGE.md before interpreting a limit. This mode does not enforce whole-process RSS, file residency, pinning of external pages or driver-internal memory. Keep the existing Linux watchdog, host/cgroup reserve and telemetry. A 2048 MiB pool on a 4 GiB GPU is a software experiment, not evidence for a physical 2 GiB card. No adaptive cache resizing, placement redesign, paging or new scheduling is implemented.

## P2b independent controls

- GGML_RIGEL_MEMORY_MODE=enforced activates admission checks and accounting. Default off preserves ordinary allocation behavior.
- GGML_RIGEL_MEMORY_COUNTERS=1 enables the same lightweight ownership counters even with mode off; those pools have UINT64_MAX logical limits and do not enforce user budgets.
- GGML_RIGEL_MEMORY_LOG=1 enables detailed per-allocation events when accounting is active. Default is now no detailed events. Turning events off does not disable accounting or rejection messages.

Accounting modes emit rigel_budget_summary at normal process exit, separately from optional event logs. These snapshots precede some process-global destruction; persistent native staging can remain committed and must not be relabelled leaked/untracked or prematurely released. Fatal aborts are not guaranteed to run exit handlers. Configuration must be set before first managed allocation and remain fixed. Diagnostics use ordinary STL/stdio memory and do not recursively enter GGML allocation hooks.

scripts/rigel/startup.py is an explicit measured-envelope startup selector. --auto-cache selects only among measured cache sizes matching the supplied identity; --cache-mib remains authoritative, even if enforcement will reject it. It does not silently change any other setting. Unknown/mismatched measurements or insufficient reserve fail. Launching requires matching model/executable checksums, frozen arguments and an enforced Vulkan1 budget. The selected cache is an estimate based on prior measurements, while actual reservations remain authoritative. It uses upstream --moe-cache-mib and cache geometry; it does not create a new bank allocator, eviction policy or dispatch algorithm. This first selector does not extrapolate to unmeasured models, shapes or backends.

The startup launcher also verifies linked-library fingerprints and rejects unmatched loader/backend environment or explicit LLAMA_ARG overrides. Additional launch settings require matching recalibration, not silent removal of overrides. Its optional --plan reads the existing rigel-inspect device limit/cache bound; an unknown bound or inconsistent device cap fails. This may select a smaller measured cache because the existing profile reserve is more conservative. The advisory caller estimates remain estimates, and scope does not include physical file residency. The helper is initially local/Vulkan1-specific; portability is not inferred.
