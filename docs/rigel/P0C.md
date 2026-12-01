# P0c: Linux Vulkan baseline

The P0c target baseline is established for the operator-approved Huihui-derived Qwen IQ1_M on the measured Navi 24 host. Strict allocator-level memory enforcement and sharded inference validation remain incomplete, so P0c as a whole is not declared complete. Migration repairs, explicit single-device benchmarks, positive cache validation, Linux telemetry and a safety watchdog are implemented. P0a/P0b remain advisory. The separate opt-in P1a scaled-operation prototype has an open full-model numerical gate; no Rigel inference acceleration is accepted. Actual runs and remaining gates are recorded in [VALIDATION.md](VALIDATION.md).

## Recorded results

| Check | Actual result on native Ubuntu |
| --- | --- |
| Original migrated CTest | 58/76 passed; 18 environment/fixture failures |
| Repaired Rigel Vulkan CTest | 78/78 passed, including both Rigel entries |
| Equivalent pristine Vulkan CTest | 76/76 passed |
| IQ1/IQ2 CPU-reference operation checks | On each GPU: 376 passed, 10 unsupported layouts |
| Small dense model, pristine/Rigel median warm decode | Vulkan1: 91.2352/91.0797; Vulkan0: 33.0506/33.4878; CPU: 33.4871/33.7690 tokens/s |
| Local mixed-quant Gemma, no-repack cache validation | Failed on both builds: cache allocated but no access statistics; scaled expert operations unsupported |
| Operator-approved Huihui Qwen IQ1_M | Downloaded and SHA256 verified; context 2048/128 tokens completed; pristine selected cache 22.0832 tokens/s FA off, 22.5891 FA on |
| Linux telemetry/watchdog | Implemented; intentional threshold violation terminated the child and retained failure evidence |
| Opt-in scaled matrix prototype | 170/170 CPU-reference cases on each GPU; full-model logits/router gate OPEN |

These short throughput observations do not establish a Rigel optimization or certify a regression threshold. Failed historical cache runs remain failed despite completing token generation. The target execution gate now passes for the authorized abliterated variant; strict physical enforcement and full-model prototype correctness remain open. Full commands, samples, hashes and failure evidence are in VALIDATION.md.

## Reproduce the validation environment

The upstream pin remains `f6d944f6d5d3fd08e21414811d592a68d1f2c558`. Rigel starts at `40729a29bd34bcc6ef0814b281e2888d89b40ab6`. Use native Linux paths and a repository-local venv; do not reuse Windows CMake caches or executables.

```sh
python3 -m venv build-rigel-results/p0c-linux/venv
source build-rigel-results/p0c-linux/venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install -r requirements/requirements-convert_legacy_llama.txt safetensors
python -m pip install -e ./gguf-py
python -m pip check
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_RIGEL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DPython3_EXECUTABLE:FILEPATH="$VIRTUAL_ENV/bin/python"
cmake --build build-vulkan -j 2
ctest --test-dir build-vulkan -N -R 'test-rigel|test-arg-parser'
ctest --test-dir build-vulkan --output-on-failure
```

The two upstream conversion tests invoke `python3` by name. Setting only `Python3_EXECUTABLE` does not select their interpreter: activate the venv or prepend its `bin` directory to PATH for CTest. Rigel tooling uses `Python3_EXECUTABLE`. `LLAMA_BUILD_RIGEL` defaults OFF; enable it together with tests/tools to register both `test-rigel-memory` and `test-rigel-tooling`.

The tokenizer `.inp` files contain byte-sensitive LF separators. The 30 migrated `.inp`/`.out` files and `tests/test-tokenizers-repo.sh` were restored byte-for-byte from the pin. Narrow `.gitattributes` rules preserve fixture bytes and the runner's LF shebang on future checkouts. Other pre-existing line-ending changes were preserved. Tokenizer code and assertions were not edited.

`test-tokenizers-ggml-vocabs` fetches an external tokenizer-only fixture repository. Git LFS must hydrate its objects; a successful Git clone alone is insufficient. This session instead fetched the 11 missing objects (61,094,918 bytes) from fixture revision `ccd0227b9ceac6cdf491742b7e35549e322e0d8b`, verifying each LFS size and SHA256. The exact manifest is in the local result directory. The upstream runner pulls the external repository on each run, so record its revision again whenever reproducing. It also does not reliably aggregate earlier child failures; inspect its raw log, not just CTest's exit code.

## Pristine comparison

Extract `git archive` outside any checkout to prevent CMake from discovering a parent repository's Git revision. Use the same Vulkan/native/Release/toolchain/shared-library settings, with Rigel absent. Do not reuse Rigel object files or generated shaders.

```sh
mkdir /tmp/rigel-p0c-upstream-src
git archive f6d944f6d5d3fd08e21414811d592a68d1f2c558 | tar -x -C /tmp/rigel-p0c-upstream-src
cmake -S /tmp/rigel-p0c-upstream-src -B build-rigel-p0c-pristine -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-rigel-p0c-pristine -j 2
ln -s "$PWD/models/ggml-vocabs" /tmp/rigel-p0c-upstream-src/models/ggml-vocabs
PYTHONPATH=/tmp/rigel-p0c-upstream-src/gguf-py ctest --test-dir build-rigel-p0c-pristine --output-on-failure
```

An archive has no Git metadata; native binary build revision is `unknown`. Supply the archive SHA as `--binary-source-revision` and retain its configure/build logs. That report field is explicitly operator-supplied, distinct from the harness checkout SHA and executable fingerprint. The `/tmp` source is temporary; recreate it from the pin when needed.

## Devices, quantized operations and existing cache

Use `llama-server --list-devices` before every benchmark session. On this machine Vulkan1 is the discrete RX 6500M (NAVI24), while Vulkan0 is the unified-memory Radeon 660M (REMBRANDT). Neither the RX 6550M target name nor Vulkan enumeration establishes a performance result. Keep both devices enumerated and select exactly one through `--device`; visibility masks can change enumeration and are recorded in the harness backend environment. Every GPU server workload now requires an explicit device. CPU mode selects `none`; every workload uses `--split-mode none`.

Source inspection at the pin found these existing paths:

| Area | Implementation and limit |
| --- | --- |
| IQ1/IQ2 Vulkan | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` registers IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S matrix/vector, indexed expert, dequantization and get-rows pipelines. The shaders use the original packed tensor formats. Integer-dot IQ1 vector paths exist; selection depends on device features, shape and pipeline availability. |
| Prefill versus decode | The backend selects matrix, vector and dequantization paths by shape/type. Some matrix paths use temporary FP16 dequantization. This is native upstream operation behavior, not proof that all execution is fused quantized arithmetic or that a whole model is expanded to FP16. |
| CPU fallback | `ggml_backend_vk_device_supports_op` checks precision, strides, indexed dimensions and shared-memory pipeline availability. Unsupported operations can be assigned to CPU through `ggml/src/ggml-backend.cpp`. `ggml/src/ggml-cpu/quants.c` and CPU type traits provide native IQ dot products. Availability still needs validation for each graph. |
| Scaled expert operations | The pinned Vulkan `supports_op` rejects any matrix operation with a source-0 scale. `build_lookup` probes the actual scaled expert matrix operation and declines the cache if unsupported. The local Gemma's per-expert down-projection scales trigger this limit; passing unscaled IQ tests does not certify this graph. |
| MoE cache | `src/llama-moe-cache.cpp` has bounded expert slots, classed recency/frequency eviction, selected-expert protection, copy statistics, trace output and `memory_breakdown`. `build_lookup` retains the original selected IDs; `build_experts` merges cached GPU and CPU-miss contributions. |
| CPU share | `copy` activates the configured CPU miss share only after the cache is full, carries fractional rounding across calls, and synchronizes selected IDs before planning uploads. A cache too small for selected experts can abort. A requested MiB size does not certify that slot geometry fits. |
| Loader and transfers | `src/llama-context.cpp::sched_copy_experts`, scheduler copy callbacks and upstream buffer lifetimes remain authoritative. `mmap` host experts are not pinned; `none` can pin them. Compare these load modes explicitly, including host physical memory cost. |

The local Gemma experiment also found that `CPU_REPACK` buffers can prevent layers from qualifying as host-cache weights. Use the existing `--no-repack` option (`--repack off` in the harness) for a matched control when needed. This does not add scaled-operation support: the experiment allocated cache banks after disabling repacking but still reported no cache accesses. The harness now uses verbosity 4, records rounded native cache allocation messages, and fails cache mode unless both allocation and access statistics are reported. An allocated bank is not proof of useful cache execution or a physical-memory peak. The initial P0c blocker runs made no kernel or cache implementation changes to bypass these checks; the later opt-in prototype is documented separately below.

The two GPUs have FP16 and integer-dot support, subgroup size 32, no matrix cores, and no native BF16/FP4. Those facts alone do not establish an operation's support. Existing CPU-reference tests exercised IQ1/IQ2 `MUL_MAT` and `MUL_MAT_ID` separately on each GPU; unsupported cases remain listed in VALIDATION.md.

## Target Qwen benchmark configurations

The authorized target is the third-party IQ1_M of Huihui's abliterated Qwen3.6-35B-A3B. The exact distribution revision, 8,239,209,632-byte size, SHA256, architecture, mixed tensor inventory and monolithic shard status are in [P1A.md](P1A.md). It has no separate tensor scales. This supersedes the earlier absent-model blocker; results do not transfer to unmodified Qwen or a different IQ1_M distribution. Only this authorized model was downloaded, into ignored `build-rigel-models/`.

Start with CPU and uncached Vulkan1 controls. The measured 512 MiB cache with CPU share zero was slower, so subsequent trials increased CPU miss share, then cache size, and tested FA. This was a limited evidence-driven sequence, not a Cartesian sweep. All runs used the same hashed model, fixed harness prompt, context 2048, one slot, 128 generated tokens, greedy sampling/seed 1234, batch 512/microbatch 128, mmap and F16 KV. First plus three warm requests completed at every point. Actual samples and memory counters are in VALIDATION.md.

| Configuration | Median warm tokens/s |
| --- | --- |
| Pristine CPU, threads 4 / 6, repack on | 16.7073 / 18.5511 |
| Pristine Vulkan1, CPU experts, repack off / on | 14.4843 / 14.5219 |
| Pristine Vulkan1, conventional 8-layer offload | 14.6669 |
| Pristine Vulkan1, cache 512 MiB, CPU share 0 / 0.5 / 0.95 | 10.8863 / 14.8785 / 20.3155 |
| Pristine Vulkan1, cache 1024 MiB, share 0.95, FA off / on | 22.0832 / 22.5891 |
| Rigel Vulkan1 matched 1024 MiB/share 0.95, FA off, prototype off | 22.5312 |
| Pristine Vulkan0 independently, CPU experts | 17.0070 |

Reproduce conservative controls and the selected cache point below with the venv active. Use fresh output paths; the harness refuses existing directories. These safety thresholds were explicit benchmark limits, not silently activated profiles. They supervise sampled counters and do not enforce physical allocation caps. Unknown driver/process memory remains null. No OS cache dropping or swap changes are needed.

```sh
TARGET_GGUF="$PWD/build-rigel-models/Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ1_M.gguf"
UPSTREAM_SHA=f6d944f6d5d3fd08e21414811d592a68d1f2c558
python scripts/rigel/baseline.py --executable build-rigel-p0c-pristine/bin/llama-server --binary-source-revision "$UPSTREAM_SHA" --model "$TARGET_GGUF" --out build-rigel-results/qwen-cpu-new --mode cpu --device none --threads 4 --context 2048 --batch 512 --ubatch 128 --repeats 3 --stream --load-mode mmap --flash-attn off --min-available-mib 1024 --max-rss-mib 11264 --max-swap-mib 512 --hash-model
python scripts/rigel/baseline.py --executable build-rigel-p0c-pristine/bin/llama-server --binary-source-revision "$UPSTREAM_SHA" --model "$TARGET_GGUF" --out build-rigel-results/qwen-vulkan1-experts-new --mode experts --repack off --device Vulkan1 --gpu-layers 99 --threads 4 --context 2048 --batch 512 --ubatch 128 --repeats 3 --stream --load-mode mmap --flash-attn off --min-available-mib 1024 --max-rss-mib 11264 --max-swap-mib 512 --hash-model
python scripts/rigel/baseline.py --executable build-rigel-p0c-pristine/bin/llama-server --binary-source-revision "$UPSTREAM_SHA" --model "$TARGET_GGUF" --out build-rigel-results/qwen-vulkan1-cache-new --mode cache --repack off --device Vulkan1 --cache-mib 1024 --cpu-share 0.95 --gpu-layers 99 --threads 4 --context 2048 --batch 512 --ubatch 128 --repeats 3 --stream --load-mode mmap --flash-attn off --min-available-mib 1024 --max-rss-mib 11264 --max-swap-mib 512 --hash-model
```

For the measured variants change only the named parameter: CPU `--threads 6`; experts `--repack on`; conventional `--mode gpu --gpu-layers 8`; cache `--cache-mib 512 --cpu-share 0`, then `0.5`, then `0.95`; selected cache `--flash-attn on`. Keep each pair's model/prompt/context/generation/sampling settings identical. Inspect each result before expanding. Explicit CPU share zero was measured only at 512 MiB. No attempt was made to load the full 8 GiB model into 4 GiB VRAM, or to pin all host weights with load mode `none`.

For the independent UMA baseline repeat experts with `--device Vulkan0`, repack off and a new output path. Debit host pages, iGPU allocations, KV/state, staging and OS reserve to one physical host pool. Do not add its heap to system RAM. GPU visibility and backend overrides are recorded; no timing run combined the two GPUs.

The server harness records direct streaming client TTFT separately from native prompt/decode timings. Readiness is not TTFT. First process requests are not storage-cold; the OS page cache was uncontrolled. Native cache statistics must contain positive accesses as well as a nonzero allocation. The execution MVP gate (context 2048, 128 generated tokens, median above 1 token/s, no OOM) passed on this measured Navi 24/14.32 GiB RAM machine with the authorized variant. Strict physical enforcement, an exact RX 6550M board, sharded integration and full-model prototype equivalence are not certified by that result.

## Memory gate and future heterogeneous research

Neither a 4 GiB profile nor a 4064 MiB enumeration query reserves memory. Linux currently exposes about 14.3 GiB host physical RAM to the OS on this nominal 16 GiB machine. The Linux inspector now reads MemTotal/MemAvailable and optional Vulkan heap budgets with explicit sources; the iGPU heap budget is not a second physical pool. A strict envelope still requires measured allocation lifetimes and peaks, complete host/mapped/pinned/shared accounting, cgroup limits where applicable, and safe rejection before allocation. RSS and summed GPU heap usage alone cannot prove this. Do not auto-activate a profile or pass an advisory cache bound directly to the runtime.

Future research may combine the discrete GPU for resident tensors/cache hits, the iGPU for selected compute on the shared pool, CPU for supported misses/fallback, and RAM for original packed experts/mappings. RAM is storage, not a compute backend. The existing scheduler, multi-GPU split modes and CPU-share cache already provide parts of this execution model; no new heterogeneous scheduler was implemented. Measure PCIe copies, shared-memory bandwidth contention, NUMA/topology, host duplication, synchronization, CPU/GPU overlap and power before designing dispatch. Preserve router top-k and all selected experts; validate logits and selected-expert traces against upstream before any policy change. Paging and custom quantization remain later phases.

## P1a boundary

See [MEMORY_TELEMETRY.md](MEMORY_TELEMETRY.md) for counter semantics, watchdog limitations and the allocation reservation proposal. [VULKAN_SCALED_OPS.md](VULKAN_SCALED_OPS.md) records the opt-in post-scale implementation and its unsupported layouts. [P1A.md](P1A.md) records the current blocker: unit operation correctness passes, but cached full-model logits and observed selected-expert sets do not establish equivalence. The prototype remains disabled by default. No new cache policy, adaptive multi-device scheduler, hidden requantization or strict allocator was implemented.
