# Host cache policy investigation

The native cache remains bounded global LRU over inactive original packed tensor slices. A lease prevents eviction. GPU residency and source-cache residency are separate; GPU hits do not populate the host cache. No new runtime policy flag is advertised.

`scripts/rigel/host_cache_replay.py` replays actual source-demand rows without changing inference. Calibration and held-out traces are separate teacher-forced CPU requests: `A lighthouse guides ships safely.` and `Careful maintenance protects a harbor during winter storms.` Each starts with three prefill tokens, then decodes the remainder. These small fixtures isolate layer traversal; they are not a representative quality or long-generation corpus. Their raw traces are in `build-rigel-results/p3c/cpu-traces/prompt-{0,1}-CPU-READ/expert-source.trace`.

```sh
python3 scripts/rigel/host_cache_replay.py --calibration build-rigel-results/p3c/cpu-traces/prompt-0-CPU-READ/expert-source.trace --held-out build-rigel-results/p3c/cpu-traces/prompt-1-CPU-READ/expert-source.trace > build-rigel-results/p3c/cache-policies-reviewed.json
```

The held-out trace has 9,189 distinct-slice acquisition events, 3,963 repeated keys and 5,829,992,448 requested bytes. Native 512 MiB LRU reports zero hits and 9,189 misses; offline LRU reproduces exactly those counts and bytes. Weighted stack reuse distance counts distinct intervening packed bytes plus the requested slice. The minimum required LRU window is 603,463,680 bytes, median 610,074,624 and p95 1,880,064,000. None fits 536,870,912 bytes. This measured traversal/reuse window explains zero hits for this fixture; it is not evidence that the cache lookup is broken. Keys include the original tensor and expert; up/gate/down slices do not alias.

| Held-out slice policy | 512 MiB hits | Logical read bytes |
| --- | ---: | ---: |
| Global LRU | 0 | 5829992448 |
| Layer-partitioned LRU | 458 | 5549850624 |
| Resident-entry LFU | 0 | 5829992448 |
| Calibration/recent frequency admission | 2117 | 4496990208 |
| Recency/frequency hybrid | 0 | 5829992448 |
| Scan-resistant probation priority | 0 | 5829992448 |

The script also evaluates byte-weighted frequency eviction and 256/1024/2048 MiB budgets. Admission rejects first encounters unless calibration/current history has already seen the key; its frequency table is an offline analysis structure, not a bounded native implementation. Bypassed requests would still need separately bounded staging in a runtime implementation. Per-operation live keys are protected during replay; entries, evictions, bypasses, logical bytes avoided and peak packed occupancy are recorded. Native metadata allocator overhead, physical SSD traffic and CPU policy overhead are unknown in this offline model. It must not be presented as a measured runtime speedup.

CPU-only expert-bundle replay groups all tensor slices for an expert within a layer, requiring identical actual selected sets across those tensors. It compares bundle LRU/layer partitions against individual slices, includes the entire bundle byte cost, and reports entry counts. Global bundle LRU still has zero hits at 512 MiB; its minimum reuse window is 595,206,144 bytes. Bundling alone does not remove the layer traversal working set. At 1024 MiB, slice LRU has 3,067 hits and bundle LRU 1,024 bundle hits; raw hit counts have different units, so compare bytes avoided instead.

These results suggest bounded admission or layer partitioning deserves a longer held-out study, especially near 512 MiB. They do not justify adding a production policy based on two short prompts. Global LRU remains the executable control. A bounded admission-history design, representative cross-token traces, live-lease pollution, multi-context behavior, metadata cost and end-to-end performance remain acceptance gates. No predictive reads or routing changes were introduced.
