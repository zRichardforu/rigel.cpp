# Bounded asynchronous demand loading

P3c adds the experimental portable `expert_demand_loader` worker pool after synchronous hybrid model checks passed. It parallelizes reads for already selected expert IDs. It neither predicts router output nor changes expert execution. Synchronous loading remains available with zero workers.

| Control | Implemented behavior |
| --- | --- |
| `GGML_RIGEL_EXPERT_WORKERS=0` | Synchronous acquisition, default |
| `GGML_RIGEL_EXPERT_WORKERS=1..8` | Fixed number of demand workers, positioned-read mode only |
| `GGML_RIGEL_EXPERT_INFLIGHT_MIB=64` | Default maximum queued plus running logical slice bytes |
| Queue capacity | Fixed at twice the worker count, at most 16 in model integration |
| Replacement | Existing global inactive-entry LRU |

A submitter blocks on queue/byte credits without holding the host cache mutex. Reads and allocations execute outside both queue and cache mutexes. Existing cache loading entries coalesce duplicate keys. Futures retain successful pinned handles until compact assembly consumes them. Completed futures no longer consume queued/running credits, but their backing allocations remain charged to the bounded host cache. The number of completed requests retained by one operation is bounded by the validated distinct-expert and compact-bank limits. Compact copies have separate managed reservations. There is no separate uncharged staging payload in this pool. Worker stacks, C++ metadata and allocator overhead are ordinary process memory, not packed-cache payload; the fixed worker bound and PID guard remain necessary.

Shutdown stops admission, wakes blocked submitters, completes queued requests with cancellation and joins active workers. Model source cancellation also cancels the shared cache. An active blocking positioned read cannot be forcibly interrupted portably; it finishes or checks cancellation between read attempts before shutdown can join it. Failed reads propagate through futures and release reservations/partial compact data. The context must be reloaded after a failed source execution. Cancellation is currently source/pool-wide; per-request handles that cancel an individual queued request are not exposed.

Deterministic tests cover duplicate requests, byte-limit rejection, failed reads, a blocked active worker with a queued request canceled during shutdown, repeated shutdown and pinned source ownership. Existing cache tests cover allocation failure, budget exhaustion and partial materialization. Native Q4 hybrid two-worker teacher-forced logits match the same-placement standard and compact-mmap paths exactly. One and two workers are supported; only two workers have model-path async controls in this phase. Four/eight-worker performance is not claimed.

An optional new-file `GGML_RIGEL_EXPERT_TRACE=/absolute/new.trace` records bounded source-demand rows, successful logical reader intervals and consumer-lease intervals. The file cap is 64 MiB; an exhausted demand/read trace fails rather than growing indefinitely. Completion rows can stop at the cap. `@read` timestamps include filesystem-cache work and are not device I/O latency. `@lease cpu|upload` spans a consumer wrapper from ready materialization to release, not a native GPU kernel timestamp. Tracing adds overhead and is explicitly disclosed in measurements using it.

The two-worker Q4 correctness trace observed 37,684 logical loads, peak concurrency two, 1,334,792,684 ns with at least two overlapping read intervals, median read duration 106,890 ns and p95 354,773 ns. These are one instrumented workload's logical positioned-read intervals, not a sustained NVMe bandwidth result. There were 2,109 upload leases. GPU compute overlap has not been measured. Each operation still waits for its required compact bank, and uploads retain conservative completion fences. No io_uring, O_DIRECT, speculative queue or cross-layer prefetch is implemented.
