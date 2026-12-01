# Adaptive dispatch research (no policy implemented)

Correctness takes priority. The scaled-Gemma full-model gate is failed; no adaptive dispatch, heterogeneous scheduling or new performance tuning was implemented. RAM and NVMe remain memory/storage domains.

## Existing measured evidence

P0c pristine Qwen, same cache 512 MiB and static shares 0/0.5/0.95, recorded median warm decode 10.8863/14.8785/20.3155 tokens/s and cumulative uploaded expert payload 59439.18/30380.77/3963.42 MiB. The 1024 MiB/share 0.95/FA-on point reached 22.5891 tokens/s; these are existing upstream configuration results. They are consistent with expensive unnecessary data movement on this system, but do not isolate transfer time or prove an adaptive-policy benefit. Counters include startup/first/warm requests, routing/cache locality differs between runs, and generated token sequences can diverge with backend arithmetic.

P1b confirms that native CPU/GPU arithmetic can change downstream routing. Future cost experiments must use teacher-forced token sequences and correctly aligned routing traces, with independently validated arithmetic. A cache hit or high CPU share alone does not certify numerical equivalence.

| Cost component | Available evidence | Missing controlled measurement |
| --- | --- | --- |
| GPU-resident expert compute | Uncached resident layer-1 outputs equal cached outputs | Per-shape GPU compute latency without transfer or observers |
| CPU expert compute | Existing CPU baselines and planned CPU miss counts | Matched expert-only CPU latency by quantization/batch/thread count |
| Upload plus GPU compute | Exact cache payload footer, static-share throughput sensitivity | Timestamped copy/compute overlap and activation/result transfers |
| Synchronization | Existing cache ID-read synchronization and graph boundaries audited | Queue wait, fences and callback overhead separately |
| Eviction/replacement | Audits verified fills, reused slots, packed weights and scales | Native replacement latency without diagnostic readback |
| Prefill versus decode | Separate teacher-forced prefix and single-token steps | Shape-dependent costs and sufficient uncontended repetitions |

Do not divide cumulative payload by decode-only time to claim PCIe bandwidth. Planned expert contributions are not kernel dispatches. Native readback audits deliberately perturb synchronization and cannot supply a production cost model. Isolated cost components remain unmeasured here.

## Proposed next experiment after the correctness gate

Reuse the upstream tuner and cache lifecycle. Measure resident GPU, CPU-resident and upload-plus-GPU paths for identical selected expert/activation data and batch shapes, preserving all selected experts and routing weights. Separate transfer, queue, compute and synchronization, record residency and bytes, then test cost predictions on held-out fixed traces. Compare against the best measured static configuration rather than share zero. Investigate reducing unnecessary transfers before adding complexity.

An eventual estimate could compare CPU compute/queue plus activation/result traffic against GPU queue/compute plus conditional weight upload and synchronization. Reuse state, eviction opportunity cost and prefill/decode geometry must enter the estimate. EWMA/hysteresis or exploration are proposals, not implemented mechanisms. Whether adaptation improves on static share 0.95 is UNKNOWN. Establish a validated advantage before any policy change; do not start NVMe paging or multi-device scheduling.
