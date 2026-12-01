# P3b integrated expert execution

Upstream remains pinned at f6d944f6d5d3fd08e21414811d592a68d1f2c558. Existing P3a changes were present at entry and preserved. The primary file is the original 22285080192-byte Qwen Q4_K_M with SHA256 b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772. No weights, router decisions, selected expert counts, quantization or public llama API change.

Implemented native changes connect the existing model loader and CPU MUL_MAT_ID to the P3a bounded storage cache. Internal ggml-rigel-source.{h,cpp} provides acquisition/ownership and error propagation; src/rigel/expert-source.{h,cpp} validates GGUF ranges and builds compact selected banks. The loader marks routed bank ranges lazy, forces their ordinary CPU buffer type and registers valid mapped identities after loading tensor metadata. The model retains the source. Attention, recurrent state, shared experts, embeddings, router and output weights keep normal loading and arithmetic.

This is an experimental CPU path, enabled explicitly by environment. Standard execution stays available. Vulkan source uploads, asynchronous workers and alternate cache policies remain unimplemented; GPU-enabled source placement fails explicitly. The exact outstanding seams are llama_moe_cache::copy uploads, CPU/GPU miss partitions, and scheduler selected-expert transfers for large-prefill/non-cache fallback. Changing only the cache upload loop would leave those fallback copies using the original mapping. Native GPU cache hits must eventually bypass source acquisition and transfer leases must survive verified backend completion.

## Reproduction

Build the existing Vulkan tree for its diagnostic CPU path, or a CPU-only tree with examples enabled. The previously configured CPU-only tree has LLAMA_BUILD_EXAMPLES=OFF, so its initial llama-debug build request failed with unknown target. No package or model download was required.

```sh
cmake --build build-vulkan --target llama-debug llama-server test-rigel-storage -j 2
build-vulkan/bin/test-rigel-storage
MODEL=/home/richard/Downloads/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf
python3 scripts/rigel/numerical.py --model "$MODEL" --pristine build-rigel-results/p1b/pristine-debug-driver --rigel build-vulkan/bin/llama-debug --out build-rigel-results/p3b-new-numerical --prompt 'A lighthouse guides ships safely.' --prefill 3 --cases CPU,CPU-MMAP,CPU-READ --threads 4
```

The existing teacher-forced harness now supports CPU-MMAP and CPU-READ alongside its CPU reference, requires bitwise-identical logits, and verifies positive source-operation counts. These cases freeze mmap-prefetch off, CPU-only, four threads, no repack, no GPU MoE cache, no warmup, FA off and a 256 MiB packed cache/compact cap. Storage candidates explicitly enforce 11264 MiB managed host budget. The unchanged PID watchdog guards RSS at 11264 MiB and swap at 256 MiB. The initial reference run with ordinary loader prefetch was terminated during startup at RSS 11840008192 bytes, above 11811160064; that failed run is retained under q4-first. Prefetch-off is a memory-layout experiment, not a relaxed guard.

Builds, test outputs, raw model logs, command arrays, model/executable/library fingerprints and PID memory samples are retained in ignored build-rigel-results/p3b. No timing from a build-overlapped correctness run is used for a performance claim. The scaled Vulkan prototype and unresolved Gemma quality gate are untouched.

## Actual CPU correctness and lifecycle results

| Model / workload | Logit positions per path | Standard vs compact mmap | Standard vs positioned reads |
| --- | ---: | --- | --- |
| Q4, prefill 3 + four decode steps, 256 MiB cache | 5 | bitwise identical | bitwise identical |
| Q4, prefill 16 + thirteen decode steps, 1024 MiB cache | 14 | bitwise identical | bitwise identical |
| IQ1 fixture, prefill 3 + four decode steps, 256 MiB cache | 5 | bitwise identical | bitwise identical |
| Hardened Q4, prefill 3 + four decode steps, 2048 MiB cache | 5 | bitwise identical | bitwise identical |

All paths use the same native CPU kernels and teacher-forced tokens. Q4 first controls each execute 600 storage-backed matrix operations across 120 active banks; the longer control executes 1680. Original scale blocks and tensor types remain packed. These are model-path regression controls, not a broad quality-corpus certification. In the first Q4 read control, observed peak RSS was 2204700672 bytes and process swap zero; compact mmap observed 4861730816 bytes and standard demand-mmap 4301807616. In the longer 1024 MiB read control RSS was 3048407040, and the 2048 MiB short control observed 4082429952 bytes with zero process swap. These observations justified the bounded cache-size follow-up; they do not establish a total physical-memory reduction because OS page cache is separate.

The existing test-rigel-lifecycle with source read mode loaded the primary model three times, created/destroyed two contexts per load, decoded and serialized state. All three model destructions ended with zero committed and reserved managed bytes. This is six context lifetimes in one process, not six fresh processes. Exact command/environment and PID monitoring are in lifecycle-result.json.

## Initial controlled CPU performance pilots

All rows generated 128 tokens per request. These are serial mmap/read/mmap/read sessions, followed by a two-request read session, using the same model SHA, explicit input token array, greedy sampling, no warmup, no repack, FA off, context 2048, batch 256, ubatch 64, four threads and CPU-only placement. Mmap prefetch is explicitly off for all paths; managed host enforcement and 11264 MiB RSS / 256 MiB swap guards stay active. Read uses a 1024 MiB host cache. No build/test overlaps these completed measurements.

| Session | Decode tokens/s | Prefill tokens/s | Client TTFT ms | Peak observed RSS bytes | Peak process swap bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| mmap-1, request 1 | 4.6066 | 3.4394 | 4654.02 | 8113090560 | 219082752 |
| read-1, request 1 | 3.8720 | 3.5470 | 4512.14 | 3145318400 | 0 |
| mmap-2, request 1 | 5.8316 | 6.0941 | 2627.18 | 8802385920 | 194342912 |
| read-2, request 1 | 4.1438 | 2.9307 | 5460.63 | 3093905408 | 163708928 |
| read-repeated, request 1 | 4.4411 | 3.9643 | 4036.98 | 3346608128 | 0 |
| read-repeated, request 2 | 4.4599 | 4.3736 | 3691.38 | 3346608128 | 0 |

The read prototype was slower in both initial interleaved pairs. Standard mmap also drifted materially between sessions, so these pilots do not establish a stable regression percentage. The 8 tokens/s target is unmet. The two read processes each requested 83738001408 logical packed bytes, read 53681332224 logical bytes through the file adapter, and reported 47540 cache hits / 84346 misses. Aggregate successful read wall times were 18322432797 and 16846226258 ns. The existing managed cache is LRU; these hit counters count distinct materializations/coalesced acquisitions, not all token/expert contributions. Both initial read sessions peaked at 1264351360 managed host bytes, separate from file-mapped residency.

| Session | PID reads before first streamed content, bytes | PID reads after first content, bytes |
| --- | ---: | ---: |
| mmap-1 | 10714116096 | 39740059648 |
| read-1 | 1928867840 | 10809397248 |
| mmap-2 | 4774064128 | 25067417600 |
| read-2 | 2809487360 | 7360761856 |

These are direct PID /proc/io differences at request start, first nonempty SSE content and completion, not whole-lifetime totals divided by output tokens. The first interval includes prefill and any work before the first content event. The second boundary can lag first-token compute, so it is labeled after-first-content rather than an exact decode-only measurement. Initialization and shutdown remain separate in the monitor timeline. Logical file-adapter reads are not physical SSD reads; warm filesystem pages explain why those counters differ. Read wall time includes positioned reads and their kernel-page-cache work. No asynchronous compute/I/O overlap exists in the source implementation; OS-level readahead overlap and GPU/CPU timing attribution are not measured.

Initial benchmark library fingerprints were frozen in bench-libraries.json before post-measurement hardening; each report contains the executable/model hashes and command. Hardening adds checked descriptor reservations, duplicate-bank rollback protection, an explicit routed-tensor registration set, and all-masked/strided-ID tests. It does not change arithmetic or the completed raw results. Final-binary numerical controls pass separately.

## Supported path and remaining work

A real source-backed CPU server can be launched with the validated settings:

```sh
GGML_RIGEL_EXPERT_SOURCE=read GGML_RIGEL_EXPERT_MODEL_SHA256=b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772 GGML_RIGEL_EXPERT_CACHE_MIB=1024 GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_MMAP_PREFETCH=0 build-vulkan/bin/llama-server -m "$MODEL" --device none -ngl 0 --fit off --no-repack --no-warmup -lm mmap -fa off -c 2048 -b 256 -ub 64 -t 4 --parallel 1 --host 127.0.0.1 --port 8080
```

This explicit prototype never changes a requested context, batch, expert count or quantization to obtain success. For controlled runs keep the existing PID watchdog; the managed budget is not an RSS cap. The retained original mappings are valid virtual bank addresses, not synthetic kernel data. Read-mode native execution accesses owned compact storage; mapped mandatory tensors and the OS page cache still consume physical memory outside the packed cache ledger.

Production functionality remains standard mmap and existing GPU caching. Experimental implemented functionality is synchronous CPU storage-backed execution. Diagnostic replay and teacher-forced tools remain separate. Vulkan source uploads, asynchronous loading and alternative cache replacement are future work. The currently measured LRU host cache does not introduce routing predictions or expert skipping. CPU correctness provides a basis for a future bounded demand-read worker pool; the current synchronous graph barrier provides no explicit compute/read overlap. No io_uring, direct I/O or speculative prefetch was added.

## Final cache-size observations

After the hardened 2048 MiB numerical gate passed and the CPU-only rebuild finished, a new standard CPU control and two cache-size pilots ran serially. Each completed exactly 128 generated tokens under the original guards. The canceled hashing-only attempt remains excluded.

| Final binary session | Host cache MiB | Decode tokens/s | Peak RSS bytes | Peak process swap bytes | Managed host peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| mmap-final-serial | 0 | 6.2687 | 9721974784 | 196169728 | 126113536 |
| read-512 | 512 | 4.0065 | 2553856000 | 0 | 727490048 |
| read-2048 | 2048 | 4.2256 | 4269285376 | 0 | 2324340224 |

Larger caches were evaluated only after short model-path observations showed adequate RSS headroom; 2048 MiB also passed an exact teacher-forced control before this performance request. The final control/candidates are serial pilots, not an optimal-size or sustained-acceleration study. The 256 MiB cache was validated numerically and during repeated lifecycle, with no claimed 128-token performance result.

`read-512: rigel_expert_source_summary mode=read banks=120 operations=15597 requested_bytes=83738001408 read_bytes=83738001408 read_ns=17028462367 hits=0 misses=131886`

`read-2048: rigel_expert_source_summary mode=read banks=120 operations=15597 requested_bytes=83738001408 read_bytes=40623169536 read_ns=12805471666 hits=68261 misses=63625`

The primary bank slices request 589824 or 860160 bytes per initial positioned-read call; positive short reads and interrupted calls may cause additional requests. The current counters time completed logical slice loads and record exact successful logical bytes, not retry-specific syscall counts or latency percentiles. The cache-size study does not justify a new production replacement algorithm. Frequency-aware, recency/frequency, layer partitions and reuse-distance sizing still require a separately defined held-out trace study.

Final self-review covered source lifetime, CPU-worker barriers, exception rollback, byte arithmetic, mixed types, masks/duplicate IDs, no full anonymous bank allocation, default-path behavior and the remaining unhandled GPU transfer paths. It corrected descriptor allocation accounting, duplicate registration cleanup, routed-only registration, and preservation of forced lazy status when ordinary lazy flags coexist. The reviewed Vulkan-build suite passed 6/6 again in 4.82 s. A fresh reviewed Q4 512 MiB CPU/compact-mmap/read control passed bitwise at all five positions. Targeted Python type/compile and nine tooling tests passed; the changed source lines are ASCII and git diff --check passes. The source and linked-library manifests plus changed-path list are in build-rigel-results/p3b. No publication or commit was performed.
