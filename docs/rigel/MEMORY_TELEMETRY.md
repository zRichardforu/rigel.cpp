# Memory telemetry and safety watchdog

The benchmark harness collects Linux counters in `memory.jsonl` and report schema 3. These are observations, not an allocator-enforced memory envelope. No swap, cache, cgroup or system settings are changed. Windows and other platforms retain the benchmark path with unavailable Linux measurements left null; requesting Linux safety thresholds there fails explicitly.

## Sources and meanings

| Measurement | Source | Interpretation |
| --- | --- | --- |
| MemTotal, MemAvailable, system swap | `/proc/meminfo` | System-wide bytes; kB fields are converted with 1024. MemAvailable includes reclaimable memory and is not unused RAM. |
| VmSize | `/proc/PID/status` | Virtual address space, not physical consumption. |
| VmRSS, VmHWM | `/proc/PID/status` | Resident and kernel high-water counters; sampled RSS may miss short peaks. |
| RssAnon, RssFile, RssShmem | `/proc/PID/status` | RSS categories; file RSS includes libraries and other mappings, not just model weights. |
| Anonymous, Pss, SwapPss | `/proc/PID/smaps_rollup` | More detailed aggregate residency, proportional sharing and proportional swapped pages, when readable. |
| VmSwap | `/proc/PID/status` | Process swap counter; shared-memory swap accounting is incomplete here. |
| VmLck, VmPin | `/proc/PID/status` | Kernel locked/pinned counters; zero does not certify that no driver-managed pages are pinned. |
| Mapped weight virtual bytes | `/proc/PID/maps`, matched to resolved model/shard paths | Sum of virtual mapping lengths for the supplied files, not resident pages or an additional physical allocation. |
| Minor/major faults | `/proc/PID/stat` | Process counters and observed deltas. Parsing accounts for spaces/parentheses in comm. The PID start tick guards against PID reuse. |
| Physical storage read bytes | `/proc/PID/io:read_bytes` | Kernel-attributed storage reads, including readahead; not logical bytes requested or an NVMe throughput measurement. |
| PSI | `/proc/pressure/memory`, cgroup `memory.pressure` | `some`/`full`, average percentages and cumulative stall microseconds; not memory bytes. |
| Cgroup v2 | PID membership plus mountinfo | Current/max/high, swap current/max, events and PSI at the visible leaf and every visible ancestor. `max` is represented as null plus an explicit unlimited flag. |
| GGML model/KV/RS/output/compute allocations | Native log messages | Rounded MiB allocation messages with role/buffer type. They can overlap or refer to mappings; do not sum them into physical RSS. |
| Vulkan buffer lifetime events | Opt-in native hook | Exact logical buffer bytes at successful creation and actual buffer-object destruction, with unique allocation IDs. Includes weight, compute, staging and backend scratch buffers that use this path. |
| Vulkan heap size/budget/usage | `VK_EXT_memory_budget`, queried in the owning process | Driver estimates per physical-device heap. Budget/usage remain null if the extension/query is unavailable. |

The collector reads only the benchmark PID, not an entire process tree. Counters are sampled every 0.2 seconds by default. JSONL retains the individual samples; summary fields retain first/last snapshots, observed deltas, maxima and minimum MemAvailable. First/last samples do not capture the entire lifetime exactly. Values from different files are not atomic snapshots. Missing, inaccessible or unparseable counters stay null.

Cgroup ancestors may contain other applications. Their usage/events are group observations, not process-attributable counters. The smallest visible finite `memory.max` is reported separately; ancestor headroom uses each ancestor's own usage. Mount namespaces can hide additional constraints. The root cgroup can legitimately omit a memory.max file. No cgroup is created or modified.

Authoritative references: [Linux proc counters](https://docs.kernel.org/filesystems/proc.html), [cgroup v2 hierarchy and memory controller](https://docs.kernel.org/admin-guide/cgroup-v2.html), [PSI units](https://docs.kernel.org/accounting/psi.html), and [Vulkan memory budget semantics](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceMemoryBudgetPropertiesEXT.html).

## No double counting

VmSize, mapped weights, RSS, PSS, file-backed RSS and page cache overlap. MemAvailable can include reclaimable pages that are also in file RSS. They must not be added together. A mapped 8 GiB file does not imply either zero physical cost or 8 GiB of independent anonymous allocation.

On UMA, GPU allocations, imported host buffers, CPU mappings and driver heap estimates may describe the same physical RAM. The report retains them as separate attributed observations and never adds them to host RAM or RSS. The physical combined peak remains null. Discrete-device buffer bytes also are not interchangeable with physical driver allocation bytes: padding, residency, imported mappings, pipelines and driver bookkeeping differ.

`GGML_VK_RIGEL_MEMORY_LOG=1` enables native `rigel_vulkan_memory` JSON events in the raw log. Each event has device, allocation ID, buffer handle, logical byte size, imported-host flag, monotonic timestamp and a driver heap snapshot. Unique IDs disambiguate recycled Vulkan handles. The report's live-buffer maximum is an observed logical allocation measure, not a physical peak. Query/logging overhead is real; use a separate telemetry run or enable the same instrumentation for paired comparisons. The pristine binary does not implement this new hook.

The hardware inspector uses an optional backend registry procedure to obtain heap snapshots without changing the public llama API or linking CPU-only builds to Vulkan. Its heap usage belongs to the inspector process, not another inference process. Model benchmarks use their own native allocation events for attributable heap observations. Backend enumeration may initialize small buffers on a device not selected for model execution; use native model-placement logs to distinguish that from offloading.

`LLAMA_RIGEL_CACHE_METRICS=1` adds exact expert-cache payload byte counters to Rigel's existing cache footer. `cache_upload_bytes` covers these copies only, including the copied payloads counted by the existing cache; it is not all PCIe traffic. Pristine logs provide rounded uploaded MiB. Cache CPU/GPU expert counts describe planned expert contributions, not measured kernel dispatch counts. Global upload/download bytes and actual CPU/GPU kernel dispatch counts remain null. Older experimental reports used `upload_bytes` for cache payload; the exact footer defines that narrower scope, and current reports use `cache_upload_bytes`.

The Linux probe now reads MemTotal and MemAvailable from `/proc/meminfo` with checked KiB-to-byte multiplication. It labels the availability source. Profiles remain opt-in and advisory; host availability is not a cgroup-aware process allocation cap.

## Watchdog

The harness accepts these explicit safety thresholds:

```text
--min-available-mib N
--max-rss-mib N
--max-swap-mib N
--min-cgroup-headroom-mib N
--telemetry-interval SECONDS
```

No threshold activates silently. A configured threshold with unavailable required data fails closed. Equality at a maximum/minimum is allowed; crossing it triggers termination. On a violation the monitor records the sample/reason, sends SIGTERM to the benchmark, and escalates to kill after 15 seconds if needed. Bench mode and server mode both supervise the actual child process. Startup and request exceptions also preserve the telemetry report and terminate the child. Monitor failures terminate the benchmark rather than silently disabling safety.

This is sampled supervision with an overshoot window, not protection against every fast allocation or kernel OOM. It does not reserve memory, track every driver allocation, enforce a GPU heap cap, or implement allocator rollback. Production strict-memory enforcement remains unimplemented.

## Initial actual validation

Parser/threshold tests cover byte units, missing measurements, complex stat comm, PSI totals, finite ancestor limits, inclusive boundaries and unavailable required data. A lifetime test covers recycled buffer handles using unique IDs. The first live small-model run completed with streaming TTFT and memory supervision: 18 samples, maximum observed RSS/HWM 1,500,295,168 bytes, PSS 1,493,027,840 bytes, 60,196 minor and 5 major observed faults, 709,808,128 attributed read bytes, and zero observed process swap. First/warm client TTFT was 34.29/35.77 ms. It emitted 25 native Vulkan lifetime events. These values are that run's observations, not hardware guarantees; later summary records in VALIDATION.md supersede earlier missing telemetry fields.

Run artifacts, including intentionally triggered watchdog failures, live heap snapshots, target-model samples and exact commands, are retained under `build-rigel-results/p1a` and summarized in [VALIDATION.md](VALIDATION.md).

A separate instrumented Gemma cache run emitted 51 lifetime events with zero parse errors. Maximum live logical buffers were 2,199,536,516 bytes on Vulkan1 and 12,746,816 on Vulkan0 (enumeration buffers). At event times the largest driver-reported Vulkan1 device-local heap usage was 2,163,867,648 bytes, and non-local heap usage was 48,562,176. Process RSS/HWM peaked at 8,561,983,488 bytes, observed process swap stayed zero, and observed deltas were 125,027 minor faults, 45 major faults and zero attributed storage read bytes. These are separate overlapping observations, not a combined physical peak. Native logging was disabled for the matched timing series.

## Allocation reservation design (not implemented)

Reuse the existing `ggml_backend_buft_alloc_buffer[_n]`, buffer ownership and graph allocator. Add an optional accounting/reservation observer at the allocation boundary rather than creating a second allocator. The proposed interface is `reserve(domain, owner, requested_bytes, alignment) -> reservation`, `commit(reservation, buffer_identity, actual_bytes)` and `cancel(reservation)`; names are a design sketch, not available APIs.

Reservation uses checked addition/alignment before native allocation, distinguishes persistent from temporary commitments, and rolls back on every failure/exception. A successful allocation commits actual backend requirements. A buffer view or imported alias references its physical owner's charge instead of reserving again. Destruction releases the charge only after backend synchronization/in-flight references permit physical release. Failure after a partial multi-buffer allocation rolls back all uncommitted reservations and destroys already-created buffers through existing RAII.

Where the backend first creates an unbound buffer and queries native memory requirements, enlarge/check the reservation for its aligned physical requirement before allocating backing memory. Never allocate first and retroactively accept an over-budget commitment. Commit must not exceed the reservation. Host `malloc`, mmap residency, imported pages and driver allocations need different coverage rules; an unbounded file mapping cannot be treated as an enforced resident-page reservation.

Domains are proposed as host physical RAM, each discrete device identified by stable device identity, and a unified pool shared by the host/iGPU where applicable. The host and unified views refer to one physical pool on this machine; they are not additive budgets. Discrete-device allocations can also consume host staging/driver memory and need those separate charges. Alias records refer to backing ownership, and the planner's advisory estimates feed requested reservations rather than being relabeled measured physical limits. Unknown native requirements or unaccounted external allocations remain explicit strict-mode blockers.

| Allocation family | Audited ownership seam | Required future accounting |
| --- | --- | --- |
| Model weights and mappings | `llama_model::load_tensors`, `llama_model_loader::load_all_data`, `llama_mmap`, model `ctxs_bufs` | Shards, file mappings and resident pages are different; reserve copies/pinned buffers separately, count shared pages once. |
| KV and recurrent state | `llama_model::create_memory`, `llama_memory_bufs`, `llama_kv_cache`, recurrent/hybrid implementations | Use actual state geometry and buffer types before allocating; retain explicit context/sequence settings. |
| Graph compute | `llama_context::sched_reserve`, `ggml_gallocr_reserve_n`, scheduler buffer ownership | Worst-case prefill/decode reservations, graph replacement overlap and allocator alignment. |
| Expert cache | `llama_moe_cache::impl`, bank contexts and `memory_breakdown` | Quantized expert strides, scale/zero-slot overhead, minimum valid slot geometry, copy synchronization. |
| Host staging/pinned memory | Vulkan host buffer allocation/import, model loading modes and scheduler copies | Distinguish anonymous owned pages, imported aliases, mappings and driver pinning. |
| Dequantization/scratch | Vulkan prealloc buffers, split-K/stream-K and backend buffer allocation | Reserve peak simultaneous scratch and allocation padding; logical buffer length is insufficient. |
| Outputs and metadata | Context output reservation, tokenizer/model metadata, host allocations outside GGML | Identify incomplete coverage; strict mode must not pretend these are enforced. |

The existing planner can supply domain caps/reserves and mandatory-allocation estimates to this observer. Discrete host and device pools remain distinct; UMA logical allocations debit one physical pool. A later strict mode must account for cgroup limits, changing availability, external users and unknown coverage, reject impossible explicit configurations before allocation, and never silently reduce context/batch/placement/cache. No reservation interface or physical enforcement is claimed by this telemetry implementation.

## P2a managed reservations

MEMORY_ENFORCEMENT.md and ALLOCATION_COVERAGE.md supersede the earlier statement that reservation accounting is entirely unimplemented. Explicit enforced mode now covers default CPU backend payloads, owned Vulkan buffer VkDeviceMemory requirements and owned portable Vulkan host payloads. Unified allocations debit host once. File residency, external pinning, driver internals, repacked CPU weights and non-buffer heap paths remain outside enforcement. No strict whole-process physical limit is claimed. Existing telemetry/watchdog behavior is unchanged.

rigel_budget event identities describe ownership/reservations; rigel_vulkan_memory identities describe observed logical buffers. Their IDs and sizes are not interchangeable. Compare lifetime totals, not identifier equality. Mapped virtual weights, RSS/PSS, native heap budgets and managed committed bytes remain overlapping observations and must not be added into a supposed physical peak.
