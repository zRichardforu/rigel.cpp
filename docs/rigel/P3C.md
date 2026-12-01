# P3c hybrid Vulkan out-of-core execution

The experimental model path now shares bounded original expert sources between native CPU execution and Vulkan expert-cache fills. Synchronous positioned reads and a bounded demand worker pool are implemented. Q4_K_M and IQ1_M matched-placement teacher-forced controls pass bitwise. This is real model execution, not diagnostic replay alone. Standard mmap remains the default. No acceleration or sustained throughput target is accepted.

The upstream ancestor remains `f6d944f6d5d3fd08e21414811d592a68d1f2c558`; the repository HEAD remains `f1d953785`. Completed uncommitted P3a/P3b work was preserved. The primary original GGUF remains `/home/richard/Downloads/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf`, 22285080192 bytes, SHA256 `b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772`. Completed numerical reports verify the model fingerprint. No weights, quantization, top-k, expert count or routing semantics were changed, and no model was downloaded. No commit or push was made.

## Implementation

| Path | P3c change |
| --- | --- |
| `ggml/src/ggml-rigel-source.{h,cpp}` | Shared source transfer helpers validate original IDs/slots, acquire compact leases, upload exact packed bytes and retain ownership through backend completion. Empty fill sets skip acquisition. |
| `src/llama-moe-cache.cpp` | Source-backed GPU fills share the CPU host cache; cache hits use existing GPU slots. Intrusive audits compare against leased source bytes. |
| `src/llama-context.{h,cpp}` | Scheduler selected-expert ranges use the source helper; existing device-to-device cache copies remain. Source errors synchronize and require reloading a failed context. |
| `ggml/src/ggml-backend.cpp` | Unsupported managed whole-bank transfer fails explicitly after the selected-expert callback declines it. |
| `src/llama-model.cpp` | Explicit hybrid opt-in, restricted to one Vulkan device and the validated source-loading constraints. |
| `src/rigel/expert-source.{h,cpp}` | Preserved CPU compact materialization, now shared with uploads; optional bounded demand workers and source interval tracing. |
| `src/rigel/expert-loading.{h,cpp}` | Fixed worker pool, bounded queue/bytes, futures, cancellation, failure propagation and clean shutdown. |
| `src/rigel/CMakeLists.txt` | Worker source and portable thread linkage. |
| `tests/test-rigel-storage.cpp` | Deferred-transfer ownership, slot replacement, last-owner retention, read/upload failure and bounded worker shutdown controls. |
| `tests/test-rigel-lifecycle.cpp` | Optional GPU-cache MiB argument, preserving the existing default. The new hybrid lifecycle run was not completed. |
| `scripts/rigel/numerical.py` | Matched standard/compact-mmap/read hybrid cases, worker/cache controls, exact same-placement acceptance. |
| `scripts/rigel/host_cache_replay.py` | Offline held-out slice/bundle policy and byte-weighted reuse analysis; no runtime routing or replacement change. |

P3b's loader lazy registration, checked GGUF index, original mapped bank identities, CPU native MUL_MAT_ID wrapper and host cache semantics are preserved. In particular, `src/rigel/expert-storage.{h,cpp}` and the existing model-loader/CPU arithmetic changes are unchanged from the completed P3b foundation. There is no full anonymous routed-bank allocation. The retained original virtual mappings and OS page cache are distinct from managed packed storage. Mandatory tensors, shared experts, recurrent state and normal graph arithmetic keep their existing paths.

See [VULKAN_EXPERT_SOURCE.md](VULKAN_EXPERT_SOURCE.md), [ASYNC_EXPERT_LOADING.md](ASYNC_EXPERT_LOADING.md) and [HOST_CACHE_POLICY.md](HOST_CACHE_POLICY.md) for ownership, limits and research details.

## Completed model correctness

These runs used Vulkan1, no repack, scaled Vulkan off, four CPU threads, matched CPU share 0.95 and FA on for hybrid controls. Default GPU cache was 512 MiB, which allocated approximately 508.59 MiB after native geometry rounding. Batch/ubatch were 256/64. Context capacity was 2048; prefill length and compared output positions below are much smaller. CPU controls use their normal CPU-only placement. CPU and Vulkan are not required to match one another bitwise.

| Workload | Compared positions per path | Result |
| --- | ---: | --- |
| Q4 short, prefill 3 | 5 | Standard hybrid / compact mmap / synchronous read bitwise equal |
| Q4 prefill 32 | 40 | All three hybrid paths bitwise equal |
| Q4 prefill 32, GPU cache disabled | 40 | All three hybrid paths bitwise equal |
| Q4 prefill 16, 1024 MiB host cache, two demand workers | 56 | All three hybrid paths bitwise equal |
| Q4 prefill 64 | 22 | All three hybrid paths bitwise equal |
| Q4 intrusive layer-1 cache audit | 5 | All three hybrid paths bitwise equal; audit bytes and slot/mask checks pass |
| IQ1 short hybrid | 5 | All three hybrid paths bitwise equal |
| Q4 CPU calibration/held-out prompts | 5 / 8 | CPU / compact mmap / read bitwise equal |
| IQ1 CPU short | 5 | CPU / compact mmap / read bitwise equal |

For the completed Q4 two-worker read case, peak sampled RSS was 2643648512 bytes, process swap zero, managed host peak 1124417024 bytes and managed Vulkan peak 2456720400 bytes. The source reported 8829 operations, 7724 hits, 37684 misses, 28785377280 requested logical bytes and 23912742912 reader bytes. A GPU hit does not need a host slice; these source counters are not GPU cache counters or total token/expert contribution counts. This functional workload was not a controlled throughput benchmark.

The real two-worker trace includes 2109 upload leases and concurrent logical reads. Exact interval measurements are in ASYNC_EXPERT_LOADING.md. Read concurrency does not establish read/compute overlap or physical SSD concurrency. Larger-prefill/cache-disabled correctness can select ordinary CPU execution for some operations and does not prove every possible fallback geometry is supported.

## Tests, failures and curtailed work

The full available Vulkan-build CTest suite passed twice: 81/81 entries, first in 150.85 s and reviewed in 245.22 s. Raw logs retain built-in skips: remote GGUF metadata was unavailable with external HTTPS blocked, and three model-dependent tests without a configured model reported their existing skip warning. Thus 81 passing CTest entries does not imply remote or absent-model branches ran. The existing model fixture hash was verified before running CTest; no additional weights were fetched. Nine existing Python tooling tests and the targeted Python type check passed. The expanded native storage/cache tests passed, including deferred source consumption, last-owner retention and deterministic queued cancellation.

The final 2048 MiB host-cache rerun completed the standard hybrid and compact-mmap controls but its positioned-read process was stopped before logits by the unchanged process-swap guard: 271212544 bytes observed, above 268435456. Exit status was -15; the report is retained as failed, not reclassified as a numerical pass. This does not invalidate completed 512/1024 MiB controls, but 2048 MiB hybrid validation remains incomplete. No guard was relaxed. Larger host-cache and 1024 MiB GPU-cache experiments were not accepted.

The initial async build failed because the Threads imported target was not visible in the Rigel subdirectory; explicit `find_package(Threads REQUIRED)` resolved it. Initial Python analysis type checking rejected a heterogeneous inferred report dictionary; an explicit report type fixed it. Logs of both failures are retained.

At the operator's request, remaining long checks and performance runs were skipped. The planned new hybrid repeated model/context lifecycle run did not start, and no P3c controlled 128-token performance session completed. There is no new decode/prefill/TTFT or speedup result. P3b's previously completed CPU lifecycle and throughput results remain historical controls. The final context-128 short check is recorded below. No queued benchmark or model process was left running.

## Reproduction

All commands, model/library fingerprints, logits, guard samples, failed reports and raw test output are under ignored `build-rigel-results/p3c/`. `gate-commands.json` and `remaining-gate-commands.json` contain the completed command arrays. `reviewed-command.json` is the guard-terminated rerun. Main commands:

```sh
cmake --build build-vulkan -j 2
build-vulkan/bin/test-rigel-storage
python3 scripts/rigel/numerical.py --model /home/richard/Downloads/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf --pristine build-rigel-results/p1b/pristine-debug-driver --rigel build-vulkan/bin/llama-debug --out /tmp/rigel-q4-hybrid-check --cases HYBRID,HYBRID-MMAP,HYBRID-READ --prompt 'A lighthouse guides ships safely.' --prefill 3 --host-cache-mib 512 --batch 256 --ubatch 64 --flash-attn on
```

The full-suite invocation used the existing local Python environment and blocked external HTTPS while permitting loopback:

```sh
env PATH="$PWD/build-rigel-results/p0c-linux/venv/bin:$PATH" HTTPS_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1 HF_HUB_OFFLINE=1 ctest --test-dir build-vulkan --output-on-failure
```

## Operator controls and existing Web UI

Run commands separately; stop one server before launching another. The server serves its existing Web UI at `http://127.0.0.1:8080`. These commands describe implemented controls and retain the normal upstream context/server interface. The managed ledger is not an RSS watchdog; keep the existing PID monitor for unattended memory experiments.

```sh
MODEL=/home/richard/Downloads/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf
MODEL_SHA=b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772
```

Standard enforced hybrid mmap, with no explicit source:

```sh
GGML_RIGEL_EXPERT_SOURCE=off GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_VULKAN1_MIB=3584 GGML_RIGEL_MMAP_PREFETCH=0 GGML_VK_RIGEL_SCALED_MATMUL=0 build-vulkan/bin/llama-server -m "$MODEL" --device Vulkan1 --split-mode none -ngl 99 --cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0.95 --fit off --no-repack --no-warmup -lm mmap -fa on -c 2048 -b 256 -ub 64 -t 4 --parallel 1 --host 127.0.0.1 --port 8080
```

Experimental explicit source-backed CPU execution:

```sh
GGML_RIGEL_EXPERT_SOURCE=read GGML_RIGEL_EXPERT_HYBRID=0 GGML_RIGEL_EXPERT_MODEL_SHA256="$MODEL_SHA" GGML_RIGEL_EXPERT_CACHE_MIB=512 GGML_RIGEL_EXPERT_WORKERS=0 GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_MMAP_PREFETCH=0 GGML_VK_RIGEL_SCALED_MATMUL=0 build-vulkan/bin/llama-server -m "$MODEL" --device none -ngl 0 --fit off --no-repack --no-warmup -lm mmap -fa off -c 2048 -b 256 -ub 64 -t 4 --parallel 1 --host 127.0.0.1 --port 8080
```

Experimental synchronous hybrid source execution:

```sh
GGML_RIGEL_EXPERT_SOURCE=read GGML_RIGEL_EXPERT_HYBRID=1 GGML_RIGEL_EXPERT_MODEL_SHA256="$MODEL_SHA" GGML_RIGEL_EXPERT_CACHE_MIB=512 GGML_RIGEL_EXPERT_WORKERS=0 GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_VULKAN1_MIB=3584 GGML_RIGEL_MMAP_PREFETCH=0 GGML_VK_RIGEL_SCALED_MATMUL=0 build-vulkan/bin/llama-server -m "$MODEL" --device Vulkan1 --split-mode none -ngl 99 --cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0.95 --fit off --no-repack --no-warmup -lm mmap -fa on -c 2048 -b 256 -ub 64 -t 4 --parallel 1 --host 127.0.0.1 --port 8080
```

For compact mmap reference sources, replace `GGML_RIGEL_EXPERT_SOURCE=read` with `mmap` and keep workers zero. For experimental parallel demand reads, use `read`, replace workers zero with `GGML_RIGEL_EXPERT_WORKERS=2`, optionally set `GGML_RIGEL_EXPERT_INFLIGHT_MIB=64`, and choose `GGML_RIGEL_EXPERT_CACHE_MIB=1024` for the completed larger two-worker correctness configuration. Host-cache payload is independent of `--moe-cache-mib`, which controls GPU expert capacity. No alternate native cache-policy, speculative-prefetch, direct-I/O or io_uring flag exists.

## Final small-context check

After the operator curtailed long runs, a final test used actual context capacity 128, prefill eight tokens, batch/ubatch 32/16, four threads, GPU cache 512 MiB and source cache 512 MiB. The prompt was `A lighthouse guides ships safely. The harbor is calm.` Standard hybrid, compact-mmap hybrid and two-worker positioned-read hybrid each completed five teacher-forced logit positions, all bitwise identical. Every process exited zero and passed the unchanged RSS/swap/MemAvailable guards. This is a short correctness check, not a 128-generated-token throughput benchmark.

| Small-context path | Peak sampled RSS bytes | Peak process swap bytes |
| --- | ---: | ---: |
| Standard hybrid mmap | 4695166976 | 117014528 |
| Compact mmap source | 5318037504 | 0 |
| Positioned reads, two workers | 2072809472 | 0 |

The read path executed 888 source operations, reported 683 host hits / 7294 misses, requested 5069709312 logical packed bytes and loaded 4637392896 reader bytes. Managed host/device peaks were 581110272 / 2207811216 bytes; both pools ended at zero committed and reserved bytes. These three fresh-process context lifetimes do not replace the unfinished repeated-context-in-one-process hybrid test. RSS differs from total physical residency because the filesystem cache remains outside process RSS.

The exact small test driver, command arrays, environment, logits and PID samples are retained in `build-rigel-results/p3c/small_context.py` and `small-context-128/report.json`. No further model checks or benchmarks were started after it.

## Remaining acceptance gates

Full-model hybrid repeated context/model teardown with GPU cache activity; native driver upload failure/device-loss recovery; source-backed sharded models and external expert scales; non-Linux and race-sanitizer runs; individually cancelable async requests; native queue occupancy and GPU execution timing; representative held-out cache-policy evaluation; guarded larger-cache experiments; and controlled interleaved 128-token performance sessions remain incomplete. Native backend fences currently limit overlap. Removing original virtual mappings is not implemented. Lower process RSS does not prove equivalent total physical-memory reduction because ordinary positioned reads still use filesystem cache. The unresolved scaled-Gemma quality gate is preserved without investigation.
