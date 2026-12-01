# Validation record, 2026-11-30

Baseline revision: `f6d944f6d5d3fd08e21414811d592a68d1f2c558`. Platform: Windows x86-64, AMD Ryzen 5 7535HS. GGML CPU probe reported 16,330,170,368 physical bytes. Memory availability varied during the session; these are development-machine observations, not controlled power/thermal/performance certification. WMI driver queries returned access denied; driver metadata remains unknown.

Tools discovered locally: GCC/G++ 16.1.0 and Python 3.14.5 in `D:/msys64/ucrt64/bin`, CMake 3.30 in `C:/Qt/Tools/CMake_64/bin`, Ninja in `C:/Qt/Tools/Ninja`. The Python WindowsApps alias is unusable, and CMake/compiler are not on the initial PATH. No toolchain, driver or weight download was performed.

CPU configure and builds succeeded with exit 0. The initial build overlapped local source edits, so it is NOT used as pristine evidence. A second source tree was extracted from `git archive HEAD` and built separately as `build-rigel-pristine`. Both its source revision and untouched inference code are known; the archive lacks .git and CMake warned about build-info discovery. The modified tree is `build-rigel-base` (the directory name predates enabling Rigel).

Commands used, from a PowerShell session:

```powershell
$env:PATH = 'D:/msys64/ucrt64/bin;C:/Qt/Tools/Ninja;' + $env:PATH
$cmake_rigel = 'C:/Qt/Tools/CMake_64/bin/cmake.exe'
$ctest_rigel = 'C:/Qt/Tools/CMake_64/bin/ctest.exe'
& $cmake_rigel -S . -B build-rigel-base -G Ninja -DCMAKE_C_COMPILER=D:/msys64/ucrt64/bin/gcc.exe -DCMAKE_CXX_COMPILER=D:/msys64/ucrt64/bin/g++.exe -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
& $cmake_rigel -S . -B build-rigel-base -DLLAMA_BUILD_RIGEL=ON
& $cmake_rigel -S . -B build-rigel-base -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF
& $cmake_rigel --build build-rigel-base --target rigel-inspect test-rigel-memory test-arg-parser llama-bench llama-server llama-cli -j 4
& $ctest_rigel --test-dir build-rigel-base -R '^(test-rigel-memory|test-rigel-tooling|test-sampling|test-quantize-fns)$' --output-on-failure
& $ctest_rigel --test-dir build-rigel-base -R '^test-arg-parser$' --output-on-failure
```

The pristine archive was configured with the same CPU/toolchain/static-library settings and without Rigel; targets `llama-bench test-arg-parser test-quantize-fns test-sampling` built successfully. Reproduce the snapshot and configuration with:

```powershell
New-Item -ItemType Directory -Path build-rigel-pristine-src -Force
git archive --format=tar --output=build-rigel-pristine-src/upstream.tar f6d944f6d5d3fd08e21414811d592a68d1f2c558
tar -xf build-rigel-pristine-src/upstream.tar -C build-rigel-pristine-src
& $cmake_rigel -S build-rigel-pristine-src -B build-rigel-pristine -G Ninja -DCMAKE_C_COMPILER=D:/msys64/ucrt64/bin/gcc.exe -DCMAKE_CXX_COMPILER=D:/msys64/ucrt64/bin/g++.exe -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
& $cmake_rigel --build build-rigel-pristine --target llama-bench test-arg-parser test-quantize-fns test-sampling -j 4
& $ctest_rigel --test-dir build-rigel-pristine -R '^(test-sampling|test-quantize-fns|test-arg-parser)$' --output-on-failure
```

Modified tests: 5 CTest entries passed (planner, Python tooling with four unittest methods, sampling, quantization functions, argument parser). Pristine tests: 3 entries passed (sampling, quantization functions, argument parser). The first modified argument-parser run failed on its existing ggml.ai HTTP checks inside the sandbox; rerun with network access passed. Final modified and pristine argument-parser runs with network access both passed. No upstream test was disabled or weakened. A concurrent build/regeneration attempt hit a Ninja recompaction permission error; serializing the build resolved it and the final build exited 0.

`python -m py_compile scripts/rigel/baseline.py tests/test_rigel_tooling.py` passed. `git diff --check` passed. The optional `ty` type checker and editorconfig-checker binaries are unavailable; their full CI checks were NOT RUN. No model mappings were changed. Self-review covered scope, prior local history, reuse/design, checked arithmetic, untrusted estimate values, tests and general conventions; remote review-history coverage remains incomplete without gh. No publication was attempted.

Existing CLI/server compiled and their help paths ran. Rigel flags remain scoped to inspector; the added argument-parser assertions verify absence from legacy CLI options. No server routes, sampling behavior, kernels, model files or public llama API were changed. UI assets were unavailable; the server built without an embedded UI after explicitly disabling asset downloads. This does not certify Web UI behavior.

Real benchmark commands (local existing model, no download):

```powershell
D:/msys64/ucrt64/bin/python.exe scripts/rigel/baseline.py --executable build-rigel-pristine/bin/llama-bench.exe --model D:/GGUFfiles/llama3.2-1b-uncensored.gguf --out build-rigel-results/pristine-bench --mode bench --threads 4 --repeats 3 --hash-model
D:/msys64/ucrt64/bin/python.exe scripts/rigel/baseline.py --executable build-rigel-base/bin/llama-server.exe --model D:/GGUFfiles/llama3.2-1b-uncensored.gguf --out build-rigel-results/cpu-server --mode cpu --threads 4 --repeats 3 --hash-model
```

Both exited 0. Model bytes: 1,321,079,296; SHA256: `ad1aa74aede49a4e3586d0cdeb6c6b85c89516c7cc07b2b0f38cb94835726d77`. This is an operator-owned local dense model, not a licensed redistributable test fixture; no weights are included in this change. Filename text is not used to establish quantization compatibility.

| Workload | Actual samples, tokens/s | Median tokens/s |
| --- | --- | --- |
| pristine bench pp128 | 165.436, 160.666, 160.577 | 160.666 |
| pristine bench pp512 | 163.514, 172.182, 172.608 | 172.182 |
| pristine bench pp2048 | 144.436, 143.849, 117.671 | 143.849 |
| pristine bench tg128 | 21.0579, 22.8709, 17.2276 | 21.0579 |
| modified server warm, 128 predicted tokens | 19.3082, 22.0712, 20.6384 | 20.6384 |

Server context 2048, one slot, batch 512, microbatch 128, 4 threads, GPU layers 0. All four requests (first plus three warm) returned 128 predicted tokens and 17 evaluated prompt tokens with `cache_n=0`. First-request decode: 21.8737 tokens/s; warm nearest-rank p95: 22.0712 tokens/s; readiness: 1.666 seconds. No speculative decoding or weight changes. Bench and server are different workloads; this table cannot establish a regression percentage or speedup. Binary/model fingerprints, commands and raw outputs remain in ignored `build-rigel-results` directories. The initial bench report retains its raw samples; median values above are calculated from those samples, not invented measurements.

Peak host/device physical memory, TTFT, expert-cache rates, disk reads/faults and transfers were NOT MEASURED and remain null. The CPU-only build reports only CPU devices; absence of a compiled GPU backend is not proof of absent hardware. An explicitly selected Apple profile exceeded currently reported host availability during a live check and correctly failed rather than claiming fit.

Vulkan configure was attempted with `-DGGML_VULKAN=ON` in `build-rigel-vulkan` and exited 1: `Could NOT find Vulkan (missing: Vulkan_LIBRARY Vulkan_INCLUDE_DIR glslc)`. A Vulkan runtime DLL alone does not provide a build SDK. CUDA/HIP SDKs were not found; macOS Metal is unavailable on Windows. GPU builds, real GPU queries, RX 6550M/Qwen MoE throughput, Apple UMA/Metal, CUDA/HIP, Linux/cgroup behavior, mixed/sharded model integration, deterministic dense/MoE logits fixtures and cross-backend numerical tolerances are NOT RUN. These remain gates, not inferred successes.

P0a/P0b code and CPU validation are present; hardware validation is incomplete. The diagnostic is advisory, and no strict memory envelope or measurable inference improvement is claimed. The next concrete task is to provision an already installed Vulkan development SDK and run the target upstream MoE baseline before cache integration.

## Native Ubuntu validation, 2026-11-30

This section supersedes the Windows Vulkan/toolchain blockers above. Upstream pin: `f6d944f6d5d3fd08e21414811d592a68d1f2c558`; Rigel base: `40729a29bd34bcc6ef0814b281e2888d89b40ab6`. No commit, push, publication, driver installation or inference-weight download was performed. Work was done on the migrated checkout, preserving unrelated local changes.

Native tools measured here: GCC 15.2.0, CMake 4.2.3, Python 3.14.4 and glslc shaderc 2026.1-1. Vulkan SDK discovery reports 1.4.341; the live devices report API 1.4.335 and Mesa RADV `26.0.8-1ubuntu0.3`. These are different queries, not contradictory Vulkan versions. CPU: Ryzen 5 7535HS, governor `powersave`; power profile, thermals and clocks were not controlled. The OS reports 15,379,906,560 physical host bytes, about 14.32 GiB. Actual GPU enumeration:

| Device | Topology | Query and capabilities |
| --- | --- | --- |
| Vulkan1, RX 6500M / NAVI24 | Discrete | 4080 MiB reported total, 4064 MiB free in initial enumeration; FP16/integer dot, subgroup 32, ReBAR; no matrix cores, native BF16 or native FP4 |
| Vulkan0, Radeon 660M / REMBRANDT | Unified | 7845 MiB reported heap, initially 7065 MiB free; FP16/integer dot, subgroup 32, ReBAR; no matrix cores, native BF16 or native FP4 |

Free memory varied between queries. The UMA heap is part of the host physical pool; it is not extra RAM. A later live inspector snapshot recorded separate per-device availability and a 1 GiB maximum allocation for both Vulkan buffer types; that limit is not a total-memory limit. Inspector Linux host availability remains null. Neither these queries nor a profile proves a strict physical envelope.

### Migration audit and classification

Before substantive changes, 4756 tracked paths appeared modified; `git diff --ignore-space-at-eol --quiet` exited 0. This was pre-existing migration line-ending noise. No mass normalization was done. The audit compared the 134 pinned `models/` paths plus the shell runner, tokenizer implementation and tokenizer test source against Git blobs: all existed. All 19 vocabulary GGUF binaries matched the pin byte-for-byte. All 30 `.inp`/`.out` fixtures differed only by CRLF conversion; tokenizer source and test source also differed only by line endings. No missing bundled fixture, binary corruption or revision mismatch was found.

The 15 registered local tokenizer cases were bert-bge, command-r, deepseek-coder, deepseek-llm, falcon, gemma-4, gpt-2, llama-bpe, llama-spm, mpt, phi-3, qwen2, qwen35, refact and starcoder. Their reader searches the byte separator `\n__ggml_vocab_test__\n`; the migrated `.inp` files had zero matching LF separators and CRLF separators instead. All 15 reproduced the count mismatch before repair. The 16th tokenizer entry, `test-tokenizers-ggml-vocabs`, could not execute its CRLF `bash\r` shebang.

Only those 30 fixture files and the runner were restored to exact pinned bytes. `.gitattributes` now protects these byte-sensitive fixtures and the runner's LF shebang. Tokenizer implementations and assertions were unchanged. A pristine tokenizer binary was also run on reconstructed copies of the original fixture bytes, each checked against its pre-repair SHA256: 15/15 failed, reproducing the same migration issue independently of Rigel. The same pristine binary passed with canonical fixtures in its full suite.

After the runner repair, its first real run failed because `git-lfs` is absent: the external clone contained pointer text (`vers`) rather than GGUF magic. Eleven tokenizer-only objects totaling 61,094,918 bytes were fetched at external revision `ccd0227b9ceac6cdf491742b7e35549e322e0d8b`; each object's length and SHA256 matched its LFS pointer. Both final raw test logs contain 11 external vocabulary groups and zero `error:` messages. The runner's upstream loop does not reliably aggregate failures from earlier children, so the raw log was checked as well as CTest status. No test assertions were weakened to handle this.

Both Python failures were reproduced against pristine source with unchanged system Python: `ModuleNotFoundError: No module named 'torch'`. The local venv uses CPU-only torch `2.11.0+cpu`, numpy `2.5.5`, transformers `4.57.6`, safetensors `0.8.0`, sentencepiece `0.2.3`, protobuf `4.25.9`, and checkout-local gguf `0.19.0`. `pip check` passed; the full dependency freeze is retained locally. No global Python packages were changed. See [P0C.md](P0C.md) for installation and PATH requirements.

All original 18 failures are attributable to migration or missing environment/fixture dependencies. No remaining upstream failure or Rigel regression was observed in these suites; this does not certify other models or numerical equivalence.

### Builds and exact test results

The original Linux run's raw logs were copied before rerunning anything: 76 entries, 58 passed, 18 failed (16 tokenizer entries and two Python entries). `build-vulkan` originally had `LLAMA_BUILD_RIGEL=OFF`; that run did not execute Rigel tests. Reconfigured it with `LLAMA_BUILD_RIGEL=ON` and venv `Python3_EXECUTABLE`, retaining Vulkan/native/Release and disabling prebuilt UI downloads. Build targets `rigel-inspect test-rigel-memory test-arg-parser` succeeded with `-j 2`.

Pristine source was independently extracted with `git archive` into `/tmp/rigel-p0c-upstream-src`, configured in `build-rigel-p0c-pristine` and fully built with `-j 2`. Relevant `GGML_*`, `LLAMA_*`, compiler, shared-library and build-type cache values match the Rigel build; the only difference is Rigel's added `LLAMA_BUILD_RIGEL=ON`. The archive build correctly reports Git revision `unknown`; its actual source SHA is supplied separately to the harness. The first trial archive inside the checkout inherited the parent Git revision and was discarded as provenance evidence before validation. Initial sandbox builds failed because the configured ccache could not write its cache; the approved outside-sandbox builds succeeded. Sandboxed enumeration showed no GPUs; hardware results below use actual outside-sandbox device access.

| Validation | Actual result |
| --- | --- |
| Modified tokenizer tests before repair | 0/15 passed, all count mismatches |
| Pristine binary with original CRLF fixture bytes | 0/15 passed, all exit 1 |
| Modified tokenizer tests after canonical restoration | 15/15 passed, 2.19 s |
| External vocab runner before LFS hydration | 0/1 passed, invalid GGUF magic from LFS pointers |
| Focused Rigel + parser + two Python entries | 5/5 passed, 8.65 s |
| Complete Rigel Vulkan CTest, venv PATH | 78/78 passed, 148.13 s |
| Complete pristine Vulkan CTest, same environment and fixtures | 76/76 passed, 153.06 s |
| Rigel tooling within final full suite | 5 unittest methods passed |
| FP8 conversion within each final suite | 38 unittest methods passed |
| KV cache scales within each final suite | 1 unittest method passed |

Both `test-rigel-memory` and `test-rigel-tooling` are listed by `ctest -N -R 'test-rigel|test-arg-parser'` and executed in the 78-entry run. The memory test keeps assertions active in Release. No CTest entry was removed or skipped to reach these counts. Small-model Vulkan1 and Vulkan0 smoke commands also exited 0 independently, using `llama-bench` pp32/tg16, one repeat, four threads, batch/microbatch 128, GPU layers 99 and split mode none. These short smoke runs overlapped compilation and are not performance comparison evidence.

Existing operation correctness commands, each exit 0:

```sh
build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p 'type_a=iq(1_s|1_m|2_xxs|2_xs|2_s),type_b=f32'
build-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID -p 'type_a=iq(1_s|1_m|2_xxs|2_xs|2_s),type_b=f32'
```

On EACH GPU: 386 matching cases, 376 supported cases passed against CPU reference, 10 explicitly unsupported cases. Of these, `MUL_MAT` had 274 passed/10 unsupported and `MUL_MAT_ID` had 102 passed/0 unsupported. Types exercised: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S. All 10 unsupported cases are permuted/batched IQ2_XXS matrix layouts; they were not reclassified as passes. The tool also prints skipped unselected backends, so its final backend count alone must not be interpreted as test coverage. These synthetic checks do not prove target-model logits, routing or cache equivalence.

### Serial local dense-model baseline

Thirteen local GGUF files were found under `/home/richard/Desktop/New Folder`, including two CLIP projector files. Tensor metadata, not filenames, selected the small smoke model: Llama 3.2 1B, 34 F32 tensors and 113 Q8_0 tensors. Its 1,321,079,296 bytes and SHA256 `ad1aa74aede49a4e3586d0cdeb6c6b85c89516c7cc07b2b0f38cb94835726d77` match the earlier Windows model. No download was required.

After both builds and full suites finished, six server runs executed serially. Each used the same hashed model, fixed harness prompt/seed 1234, context 2048, one slot, 128 predicted tokens, threads 4, batch 512, microbatch 128, mmap, F16 KV, Flash Attention off, fit off, no draft model and prompt reuse disabled. CPU selected `--device none -ngl 0`; each GPU selected only its explicit name with `--split-mode none -ngl 99`. Each run completed a first request plus three warm requests, all exactly 128 tokens. Backend environment overrides were empty. Exact commands, fingerprints, first-request timings and every native server timing are retained in the reports.

| Build/device | Three actual warm decode samples, tokens/s | Median tokens/s |
| --- | --- | --- |
| pristine CPU | 33.5862, 33.4871, 33.3231 | 33.4871 |
| Rigel CPU | 33.8536, 33.7408, 33.7690 | 33.7690 |
| pristine Vulkan1 discrete | 91.7458, 91.2352, 90.8597 | 91.2352 |
| Rigel Vulkan1 discrete | 91.9869, 91.0797, 90.8173 | 91.0797 |
| pristine Vulkan0 unified | 33.0743, 33.0506, 33.0342 | 33.0506 |
| Rigel Vulkan0 unified | 33.5364, 33.4707, 33.4878 | 33.4878 |

All six harness runs exited 0. These are short uncontrolled dense-model observations, not a claimed Rigel optimization, statistical certification of a 5% regression threshold, or results for Qwen/MoE. First process requests are not storage-cold measurements; OS caches were not dropped. Readiness is not TTFT. Peak host/device physical memory, TTFT, disk reads/faults and transfer metrics remain unmeasured/null.

Raw artifacts are in ignored `build-rigel-results/p0c-linux/`: original and final CTest logs, fixture audit/manifests, pre-repair reproduction logs, dependency freeze, CMake caches/configure/build logs, operation logs, device/driver snapshots, model tensor inventory and per-run `report.json`/`server.log`. Reproduction commands and target Qwen configurations are in [P0C.md](P0C.md). Do not publish raw paths or logs without reviewing them.

### Local mixed-quant MoE and cache blocker

The existing Gemma 4 26B-A4B GGUF is 8,290,267,008 bytes, SHA256 `a4a31d88dba51a76c3b611b98fb4cd7600883d313f153f9938e7bf71119111ff`. Metadata reports architecture `gemma4`, 30 layers, 128 experts and 8 selected experts. Its 658 tensors comprise F32 (392), Q5_K (1), IQ1_S (150), IQ2_XXS (30), Q4_K (25), Q4_0 (3) and IQ4_NL (57). Tensor payload totals are 7,255,833,600 expert bytes and 1,018,614,392 other bytes, excluding file metadata/alignment. These are tensor payload sizes, not resident or peak memory. This is a different architecture/quantization from the target Qwen.

All runs below used Vulkan1 only, context 2048, one slot, batch 512, microbatch 128, four threads, 99 GPU layers, mmap, F16 KV, Flash Attention off, one first plus one warm request, each 128 generated tokens. No router or weights were changed. The first uncached CPU-expert run completed at 13.7342 first-request / 14.0275 warm tokens/s. A preliminary cache-flags run at default verbosity 3 also completed (14.1447 warm tokens/s), but did not establish cache activation; it is NOT a valid cached baseline. Raising verbosity exposed the disabled cache and made the strengthened harness fail. An allocation-only no-repack trial also completed at 14.0506 warm tokens/s before the activity check was added; it is likewise superseded by the verified failures below.

| Verified configuration | Harness exit / status | Actual warm decode, tokens/s | Cache evidence |
| --- | --- | --- | --- |
| pristine, repack on, cache 512 MiB/share 0.5 | 1 / failed | 14.0056 | `no layer has all of its experts in host memory, MoE cache is disabled`; CPU_REPACK model allocation 4083.75 MiB |
| pristine, repack off, experts/cache 0 | 0 / ok | 14.0848 | matched uncached native-host control |
| pristine, repack off, cache 512 MiB/share 0.5 | 1 / failed | 14.0482 | 493.75 MiB allocated, no expert-cache access statistics reported |
| Rigel, repack off, cache 512 MiB/share 0.5 | 1 / failed | 13.9983 | same 493.75 MiB allocation and missing cache-access statistics |

The latter runs generated all requested tokens successfully, but failed cache validation. Their timings are fallback observations, not cached throughput or evidence of a speedup. Native cache logs report one Q4_0 group with zero slots and one IQ4_NL group spanning 29 layers and sharing 265 slots; the 512 MiB request cannot cache the differently shaped remaining layer. This is preserved as an explicit warning, not a silently altered requested size.

Source inspection explains the fallback: `llama_moe_cache_is_host_weight` requires an ordinary host weight buffer, while CPU_REPACK can fail this test. Disabling repacking permits allocation. However, `ggml_backend_vk_device_supports_op` immediately rejects `ggml_get_src_scale(op, 0)`. This model has per-expert down-projection scales, and `llama_moe_cache::build_lookup` checks the actual scaled matrix operation before using the cache. Existing hardware support probes confirmed 10 scaled F32 matrix/indexed-matrix cases unsupported on Vulkan1:

```sh
build-vulkan/bin/test-backend-ops support -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p 'type_a=(f32|q4_k),.*scale_gran=[12]'
```

Probe exit 0 means the query completed, not that the operations are supported. The unscaled IQ tests above remain valid within their stated scope. This is a reproduced limitation of the pinned upstream Vulkan/model/cache combination, shared by Rigel. No kernel, tensor scale, selected expert, repack implementation or cache assertion was changed to force success.

The native no-repack cached memory breakdown reported Vulkan1 model 971 MiB, context 803 MiB (including cache), compute 115 MiB, self 1890 MiB after rounding; host model 7403 MiB and compute 19 MiB. These are native allocation/accounting snapshots, NOT physical resident peaks; host mapped bytes and GPU/shared views must not be summed as independent physical allocations. A post-run `free -h` snapshot showed about 1.7 GiB swap used, versus less than 1 MiB at initial inspection. No swap settings or OS caches were changed; the exact cause and workload-attributable fault/I/O totals were not measured. This reinforces the need for a physical-memory gate before claiming fit.

Cache mode now records native allocation messages and fails unless access statistics are also reported. Missing statistics mean unverified cache execution, not a fabricated zero hit rate. Structured hit/miss/transfer metrics remain null. The target Qwen model may have different scale/layout requirements; its cache eligibility must be measured from its actual tensors and graph rather than extrapolated from this Gemma result.

### Final tooling checks and remaining gates

The extended synthetic `bench` mode also completed on Vulkan1 for both binaries (exit 0, three repeats, pp128/512/2048 and tg128, four threads, batch 512/microbatch 128, GPU layers 99, split none, Flash Attention off, same hashed Llama model). Median native rates were: pristine pp128 2268.58, pp512 2163.17, pp2048 1738.93, tg128 92.7845 tokens/s; Rigel pp128 2222.86, pp512 2156.70, pp2048 1734.59, tg128 94.5876 tokens/s. These synthetic functional-validation runs overlapped the final focused checks; they are not controlled regression/performance comparison evidence and are separate from the serial server table above. Each raw synthetic repeat remains in its `bench.json`. Bench report fixed-text context, prompt hash and sampler seed are null.

After the final harness changes, focused CTest (`test-rigel|test-arg-parser|test-conversion-fp8|test-kv-cache-scales`) passed 5/5 in 7.12 s. `ty==0.0.100 check scripts/rigel/baseline.py tests/test_rigel_tooling.py --exit-zero-on-warning --output-format=concise` passed. Python compilation and whitespace review passed. Self-review used the repository code-review skill's scope, security, design, tests and general checklists; local prior history was inspected. GitHub CLI and editorconfig-checker are unavailable, and full repository-wide Python CI dependency coverage was not run. This is local fork work, not an upstream contribution or publication.

At the end of the initial migration slice, P0c was incomplete: the target was absent and no weight download was authorized. The follow-up below supersedes that target status. Physical enforcement and sharded integration remain open; P0a/P0b are advisory.

## Target baseline and P1a follow-up, 2026-11-30

The operator authorized downloading the Huihui abliterated version. Only distribution `mradermacher/Huihui-Qwen3.6-35B-A3B-abliterated-i1-GGUF`, revision `860d616938187b0a7fb2dfcb24d07911b6364904`, file `Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ1_M.gguf` was downloaded. Verified size 8,239,209,632 bytes and SHA256 `3d2cc8cd3027d32e29125b0fcfa679db6c728ffdc86f45bfbd4367d077152955` match its LFS object. It is ignored under `build-rigel-models/`. This is a third-party quantization of Huihui's modified weights, not the unmodified Qwen or earlier proposed bartowski file. No global Python/system/swap/cache changes, additional weights, commit or push were performed.

Checkout-local `gguf.GGUFReader` inspected all metadata/tensors: GGUF v3, architecture `qwen35moe`, 40 blocks (30 recurrent/10 full attention), embedding 2048, 256 experts/8 selected, expert FF dimension 512. One monolithic file has no split metadata or separate scale tensors. Of 733 tensors, 301 are F32, 375 IQ1_M, 6 Q2_K, 40 Q4_K, 10 IQ2_XXS and 1 Q5_K. Routed expert payload is 7,134,511,104 bytes: 80 IQ1_M `[2048,512,256]`, 37 IQ1_M down `[512,2048,256]` and three Q2_K down of that shape. Total tensor payload 8,228,219,392 excludes metadata/alignment. The complete inventory is retained as `qwen-inventory.json`; filenames were not used to infer compatibility.

### Target-model measured series

Every row below used the same verified model, fixed harness prompt SHA256 `041f1c73f41b3a6cc483ead8da59afc53613b2ce3fd6e23047387a6fae09975b`, context 2048, one slot, first plus three warm requests of 128 generated tokens, greedy temperature 0/seed 1234, batch 512/microbatch 128, mmap, F16 KV, fit off, no draft and prompt reuse disabled. Each reported 16 prompt tokens and `cache_n=0`. Threads 4 and FA off unless named. GPU runs selected exactly Vulkan1 or Vulkan0 with split none; CPU selected none/zero layers. The scale experiment and native lifetime logger were disabled. Runs were serial without competing compilation/tests. Power/thermals/clocks and OS page cache were uncontrolled; first is not storage-cold. With three samples nearest-rank p95 is the largest sample, not a tail-latency certification.

All twelve target reports have status ok/exit 0, all requested token counts, no OOM, monitor error or watchdog trigger, and zero observed process VmSwap. Explicit sampled safety limits were MemAvailable >=1024 MiB, VmRSS <=11264 MiB and VmSwap <=512 MiB, sampled every 0.2 seconds. These are supervision thresholds, not physical allocation reservations.

| Configuration (pristine unless named) | Three warm decode samples, tokens/s | Median | p95 |
| --- | --- | --- | --- |
| CPU t4, repack on | 16.7277, 16.7073, 16.5365 | 16.7073 | 16.7277 |
| CPU t6, repack on | 18.5511, 18.6391, 18.5430 | 18.5511 | 18.6391 |
| Vulkan1 CPU experts, repack off | 14.5871, 14.4843, 14.4721 | 14.4843 | 14.5871 |
| Vulkan1 CPU experts, repack on | 14.4991, 14.5219, 14.5556 | 14.5219 | 14.5556 |
| Vulkan1 conventional 8 layers | 14.6669, 14.7758, 14.4374 | 14.6669 | 14.7758 |
| Vulkan0 CPU experts, separate UMA | 16.9718, 17.0102, 17.0070 | 17.0070 | 17.0102 |
| Vulkan1 cache 512/share 0 | 10.8524, 10.8863, 11.0037 | 10.8863 | 11.0037 |
| Vulkan1 cache 512/share 0.5 | 14.8785, 14.9505, 14.5661 | 14.8785 | 14.9505 |
| Vulkan1 cache 512/share 0.95 | 20.3155, 20.8456, 20.2048 | 20.3155 | 20.8456 |
| Vulkan1 cache 1024/share 0.95, FA off | 22.3556, 22.0832, 21.7116 | 22.0832 | 22.3556 |
| Vulkan1 cache 1024/share 0.95, FA on | 22.7621, 22.4666, 22.5891 | 22.5891 | 22.7621 |
| Rigel Vulkan1 cache 1024/share 0.95, FA off | 22.5312, 22.4297, 22.5480 | 22.5312 | 22.5480 |

The 512 MiB/share-zero cache was slower than uncached CPU experts. Higher CPU shares, then 1024 MiB and FA were tried incrementally. Repacking was paired on the Vulkan1 CPU-expert path; the CPU thread pair used repack on. Conventional offload was limited to 8 layers. No blind combination sweep, full 8 GiB GPU placement or pinned-host load-mode experiment was performed. These are existing upstream configuration results, not a Rigel optimization. The Rigel control used the same selected FA-off point with the prototype disabled.

Native prefill rates are for this short 16-token prompt, not pp512/2048. TTFT is direct client time to first nonempty streamed content, separate from readiness.

| Configuration | First / median warm prefill, tokens/s | First / median warm client TTFT, ms |
| --- | --- | --- |
| CPU t4, repack on | 19.2645 / 25.8230 | 833.426 / 620.380 |
| CPU t6, repack on | 31.0063 / 30.8187 | 517.167 / 537.704 |
| Vulkan1 CPU experts, repack off | 22.8619 / 26.4262 | 700.971 / 645.087 |
| Vulkan1 CPU experts, repack on | 20.6958 / 25.6467 | 774.448 / 646.407 |
| Vulkan1 conventional 8 layers | 21.7990 / 26.5496 | 735.275 / 609.467 |
| Vulkan0 CPU experts, separate UMA | 18.8691 / 23.8954 | 849.145 / 719.067 |
| Vulkan1 cache 512/share 0 | 13.2439 / 14.9520 | 1209.034 / 1070.843 |
| Vulkan1 cache 512/share 0.5 | 20.6234 / 24.4780 | 776.900 / 711.250 |
| Vulkan1 cache 512/share 0.95 | 26.7497 / 37.3556 | 599.150 / 492.334 |
| Vulkan1 cache 1024/share 0.95, FA off | 23.9621 / 46.7902 | 668.879 / 450.931 |
| Vulkan1 cache 1024/share 0.95, FA on | 22.4093 / 48.0691 | 715.182 / 382.217 |
| Rigel Vulkan1 cache 1024/share 0.95, FA off | 23.2869 / 46.5705 | 688.221 / 388.010 |

| Configuration | Peak observed RSS / HWM, bytes | Minimum MemAvailable, bytes | Minor / major fault deltas | Storage read delta, bytes |
| --- | --- | --- | --- | --- |
| CPU t4, repack on | 8,304,758,784 / 8,304,758,784 | 11,100,930,048 | 272,318 / 3,996 | 10,492,928,000 |
| CPU t6, repack on | 9,031,405,568 / 9,031,405,568 | 10,996,703,232 | 258,917 / 0 | 0 |
| Vulkan1 CPU experts, repack off | 8,439,840,768 / 8,439,840,768 | 11,399,028,736 | 206,448 / 144 | 41,676,800 |
| Vulkan1 CPU experts, repack on | 8,440,176,640 / 8,440,176,640 | 10,154,545,152 | 204,451 / 68 | 40,960 |
| Vulkan1 conventional 8 layers | 8,440,041,472 / 8,440,041,472 | 11,192,410,112 | 208,266 / 5 | 0 |
| Vulkan0 CPU experts, separate UMA | 8,422,793,216 / 8,439,058,432 | 10,179,833,856 | 215,187 / 57 | 2,957,312 |
| Vulkan1 cache 512/share 0 | 8,440,053,760 / 8,440,053,760 | 11,321,401,344 | 212,016 / 59 | 110,592 |
| Vulkan1 cache 512/share 0.5 | 8,564,092,928 / 8,564,092,928 | 11,074,916,352 | 238,726 / 65 | 0 |
| Vulkan1 cache 512/share 0.95 | 8,562,962,432 / 8,562,962,432 | 11,054,190,592 | 238,390 / 61 | 0 |
| Vulkan1 cache 1024/share 0.95, FA off | 8,574,050,304 / 8,574,050,304 | 11,041,140,736 | 239,906 / 3 | 4,096 |
| Vulkan1 cache 1024/share 0.95, FA on | 8,576,835,584 / 8,576,835,584 | 10,056,552,448 | 241,656 / 6 | 245,760 |
| Rigel Vulkan1 cache 1024/share 0.95, FA off | 8,564,924,416 / 8,564,924,416 | 10,104,209,408 | 240,439 / 44 | 27,160,576 |

RSS includes mapped file pages and overlaps reclaimable memory in MemAvailable. Do not add them or add iGPU heap bytes to RAM. Kernel HWM may exceed sampled RSS. PSS, anonymous/file RSS, VmSize, mapped weight virtual bytes, system/process swap, PSI and ancestor cgroup samples remain in each report and memory.jsonl. Physical combined peaks and attributable GPU physical allocations remain unknown. No finite cgroup maximum was visible; ancestor groups include other processes. Zero observed process swap does not mean zero system swap: roughly 2 GiB was already swapped from other activity.

Cache counts are cumulative across startup/warmup/all requests, not warm-only rates. CPU misses describe planned expert contributions, not kernel dispatches. Pristine uploaded MiB is rounded expert payload, not total PCIe traffic.

| Cached configuration | Actual allocated MiB | Hits / misses | CPU miss contributions | Rounded uploaded expert MiB |
| --- | --- | --- | --- | --- |
| Vulkan1 cache 512/share 0 | 510.89 | 85,305 / 88,946 | 0 | 59439.18 |
| Vulkan1 cache 512/share 0.5 | 510.89 | 84,093 / 90,145 | 44,675 | 30380.77 |
| Vulkan1 cache 512/share 0.95 | 510.89 | 72,040 / 102,215 | 96,268 | 3963.42 |
| Vulkan1 cache 1024/share 0.95, FA off | 1023.20 | 101,087 / 73,965 | 68,711 | 3510.94 |
| Vulkan1 cache 1024/share 0.95, FA on | 1023.20 | 101,998 / 73,051 | 67,842 | 3481.30 |
| Rigel Vulkan1 cache 1024/share 0.95, FA off | 1023.20 | 101,087 / 73,965 | 68,711 | 3510.94 |

The execution MVP gate passed for the authorized variant on actual Navi 24/14.32 GiB RAM: context 2048, one slot, 128 generated tokens, median >1 token/s and no OOM. This does not certify an exact RX 6550M board, every IQ1_M, quality, sharded inference, router/logit equivalence or strict physical limits. P0c remains incomplete for allocator enforcement/sharded integration. Reproduction commands and incremental configuration choices are in P0C.md; each retained report contains its exact native command.

### Linux telemetry, safety and final tests

The Linux probe reads checked MemTotal/MemAvailable and labels the source. Optional Vulkan registry queries report per-heap budget/usage in the querying process. Benchmark sampling reads PID status/smaps/stat/io/maps plus system/cgroup PSI and cgroup v2 ancestors. `GGML_VK_RIGEL_MEMORY_LOG=1` adds unique-ID buffer lifetime events and owning-process heap snapshots. Unknowns stay null and overlapping measurements are never summed. See MEMORY_TELEMETRY.md for definitions, limitations and the proposed reserve/commit/cancel interface at existing allocation seams.

The intentional watchdog test requested a 1,000,000 MiB minimum availability: observed MemAvailable 11,858,190,336 was below the imposed 1,048,576,000,000 bytes. The child received SIGTERM (return -15), harness exited 1 and retained its violation reason. This is an expected failed benchmark proving supervision, not an OOM test. The small-model smoke exited 0: 18 samples, peak RSS/HWM 1,500,295,168, PSS 1,493,027,840 bytes, 60,196 minor/5 major observed faults, 709,808,128 attributed read bytes, zero process swap, first/warm direct TTFT 34.29/35.77 ms. No strict enforcement claim follows. A separate one-repeat synthetic bench telemetry smoke also exited 0: pp128/512/2048 and tg128 completed, 25 samples, peak RSS/HWM 1,494,151,168 bytes, PSS 1,453,538,304, zero process swap, 50,032 minor/46 major observed faults and 898,531,328 attributed read bytes. It ran alongside functional CTest work; its 95.28 tokens/s tg128 observation is not comparative performance evidence.

| Check | Actual result |
| --- | --- |
| Full Rigel Vulkan CTest, experiment off | 78/78 passed, 127.98 s |
| Full Rigel Vulkan CTest, experiment on | Final source: 78/78 passed, 125.34 s; earlier prototype/checked-index runs: 78/78 in 134.57/129.80 s |
| Pinned pristine full Vulkan CTest | Prior verified 76/76 passed, 153.06 s; pristine source/build unchanged |
| Fresh CPU-only build, Vulkan OFF | rigel-inspect, test-rigel-memory, test-arg-parser built successfully |
| CPU-only focused CTest in sandbox | 2/3 passed; parser failed existing GET request, exit 8 |
| Same CPU-only CTest with network access | 3/3 passed, 1.24 s |
| Rigel tooling methods | 7 passed, including telemetry/threshold/lifetime identity checks |
| Initial deterministic scaled CPU grid before implementation | 180/180 passed; Vulkan scaled cases unsupported |
| Final scaled CPU / Vulkan1 / Vulkan0 grids | 170/170 each, unchanged NMSE tolerance 5e-4 |
| Prototype-on existing unscaled IQ1/IQ2 tests, each GPU | 376 supported passed, 10 explicitly unsupported layouts |
| Targeted ty 0.0.100, Python compilation | Passed |
| CRLF-aware semantic whitespace check | Passed |

The final raw external-vocabulary log contains all 11 fixture groups and zero `error:` messages; it was checked independently of the runner exit status. Both Rigel entries and the argument parser remain registered by CTest. Final bounded-index and scalar negative-ID skip changes retain 170/170 passes on each GPU.

The final scaled grid removes duplicate scalar cases and adds non-broadcast down-projection cases. It covers F32, Q4_0, Q2_K, Q4_K, IQ1_S, IQ1_M, IQ2_XXS, IQ4_NL; scalar/channel/expert scales; signed/zero scales; repeated/non-contiguous/skipped IDs; batches 1/4/17; odd output dimension 33; and strided scale/ID row views. Deterministic data uses existing reference assertions. CUDA/Metal semantics were audited in source only. No tokenizer implementation/assertion or CTest entry was removed or weakened.

With the venv active, exact validation commands were:

```sh
cmake --build build-vulkan -j 2
ctest --test-dir build-vulkan --output-on-failure
GGML_VK_RIGEL_SCALED_MATMUL=1 ctest --test-dir build-vulkan --output-on-failure
cmake -S . -B build-rigel-p1a-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF -DLLAMA_BUILD_RIGEL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DPython3_EXECUTABLE="$PWD/build-rigel-results/p0c-linux/venv/bin/python"
cmake --build build-rigel-p1a-cpu --target rigel-inspect test-rigel-memory test-arg-parser -j 2
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
build-vulkan/bin/test-backend-ops test -b CPU -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID -p 'scaled_reference=1'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p 'type_a=iq(1_s|1_m|2_xxs|2_xs|2_s),type_b=f32'
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID -p 'type_a=iq(1_s|1_m|2_xxs|2_xs|2_s),type_b=f32'
build-rigel-results/p0c-linux/venv/bin/ty check scripts/rigel/baseline.py scripts/rigel/telemetry.py tests/test_rigel_tooling.py --exit-zero-on-warning --output-format=concise
python3 -m py_compile scripts/rigel/baseline.py scripts/rigel/telemetry.py tests/test_rigel_tooling.py
git -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol diff --ignore-space-at-eol --check
```

Existing ccache/GPU access required approved outside-sandbox runs; parser and external-fixture tests needed network. Initial prototype compiler errors were corrected before final passes. Pre-existing CRLF migration noise was preserved; a plain whitespace check misinterprets those CRLF lines, so use the documented cr-at-eol setting. Rigel P0a/P0b tests remain registered/executed. Public llama API, router code, cache policy and model weights were not changed.

### Full-model numerical gate: OPEN

Gemma is the same local 8,290,267,008-byte mixed-quant model/hash recorded above. Existing `llama-debug --save-logits` used prompt `A`, context 2048, batch 512/microbatch 128, threads 4, Vulkan1 only, repack off, FA off, fit off, no warmup, CPU experts, cache 0 versus 512 MiB/share 0.5. Entire final F32 logits vectors were compared in float64. Relative squared L2 is sum((candidate-reference)^2)/sum(reference^2). No full-model tolerance was invented from the operation NMSE threshold.

| Callback-free comparison to pristine uncached | Max absolute logit error | Relative squared L2 | Final argmax |
| --- | --- | --- | --- |
| Rigel off, uncached | 0 | 0 | 100790, same as pristine |
| Enabled Rigel, cached | 2.969421625137329 | 0.0017601946204616598 | 100790, same as pristine |

The initial router observer selected name prefixes and included view aliases: cached 87 events/1376 IDs versus uncached 30/472. Comparing only canonical tensors found seven ordered-ID differences and one changed selected set. Counting aliases as extra routing events was incorrect. The diagnostic was narrowed to exact `ffn_moe_topk-N` names and rerun on the final build: both traces have 30 events/472 IDs and still differ by seven ordered entries. Layer 8 row 1 changes expert 48 to 15; layers 19, 28 and 29 swap ordering within the same selected set. Sets must be compared per token, not by union across all token rows: the initial union-only summary masked layer 8's difference. Both that summary and the corrected per-token comparison are retained. No IDs were overridden.

With canonical callbacks on both candidates, cached versus Rigel-off logits have maximum absolute error 2.148708701133728 and relative squared L2 0.004477933469792956. Earlier observed scaled-uncached logits/IDs matched observed Rigel-off exactly, but observer-enabled Rigel-off itself differed from callback-free pristine (maximum 10.104142904, relative squared L2 0.021358183). The observed CPU-all reference also differed from pristine (maximum 5.966900349, relative squared L2 0.021426984, argmax 17193). These are retained diagnostics, not evidence of cross-backend equivalence. Scheduler callbacks execute synchronized graph views rather than the same unobserved asynchronous graph; their scheduling/fusion impact prevents treating them as a transparent oracle for the unobserved route.

The model-level drift remains unresolved. The prototype stays experimental/default-off; no routing preservation, accepted optimization or model-level accuracy success is claimed. The next step is localizing the first divergent intermediate under matched graph observation/fusion, not relaxing tolerances or overriding scales/routers. These short prompt traces do not prove routing equivalence for a 128-token decode.

Reproduce the callback-free pair with a new logits directory for each run:

```sh
GEMMA='/home/richard/Desktop/New Folder/gemma-4-26B-A4B-it-abliterated.i1-IQ1_S.gguf'
build-rigel-p0c-pristine/bin/llama-debug -m "$GEMMA" --device Vulkan1 --split-mode none -ngl 99 -c 2048 -b 512 -ub 128 -t 4 --fit off --no-repack -fa off --no-warmup --save-logits --logits-output-dir build-rigel-results/gemma-pristine-new -p A --verbosity 4 --cpu-moe --moe-cache-mib 0 --moe-cache-cpu-share 0
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/llama-debug -m "$GEMMA" --device Vulkan1 --split-mode none -ngl 99 -c 2048 -b 512 -ub 128 -t 4 --fit off --no-repack -fa off --no-warmup --save-logits --logits-output-dir build-rigel-results/gemma-cached-new -p A --verbosity 4 --cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0.5
```

The Rigel-off control uses the same command with the experiment unset and cache 0/share 0. For observed comparisons set `RIGEL_DEBUG_MOE_TRACE=NEW_FILE` on each Rigel command, using separate logits directories. Trace output checks strides/bounds and fails on I/O errors; existing files are refused. Compare equally shaped canonical tensors and every token row's IDs. Local comparison scripts retain the exact vector parsing and formulas.

### Gemma experimental timing and memory

Operation checks passed before this cache timing series. The full-model numerical gate remains open, so these timings do not demonstrate accepted acceleration. Matched settings were the fixed harness prompt (15 Gemma prompt tokens), context 2048, one slot, first plus three warm 128-token requests, threads 4, batch 512/microbatch 128, mmap, repack off, FA off, F16 KV and the same greedy sampling. Router callbacks/native lifetime events were disabled. Rigel's exact cache footer was enabled; pristine ignores that diagnostic flag. All four benchmark reports exited 0 with no watchdog event.

The initial pristine timing briefly overlapped an operation check (median 13.8369) and is retained but superseded by a separate serial pristine control below. Other timing rows ran without competing builds/tests. No performance comparison uses the overlapped control.

| Configuration | Three warm decode samples, tokens/s | Median | First / median warm prefill, tokens/s | First / median warm TTFT, ms |
| --- | --- | --- | --- | --- |
| pristine-uncached-serial | 13.9801, 13.8880, 13.9002 | 13.9002 | 18.8625 / 21.9950 | 796.435 / 716.052 |
| rigel-off-uncached | 13.7327, 13.6842, 13.7533 | 13.7327 | 20.2336 / 22.2345 | 742.479 / 730.951 |
| rigel-scaled-uncached | 13.8883, 13.8675, 13.7959 | 13.8675 | 20.1596 / 20.1770 | 745.765 / 744.391 |
| rigel-scaled-cache | 15.2365, 14.1446, 15.6866 | 15.2365 | 16.8635 / 21.8822 | 890.601 / 741.636 |

| Configuration | Peak observed RSS/HWM, bytes | Minor / major observed faults | Storage read delta, bytes | Process swap |
| --- | --- | --- | --- | --- |
| pristine-uncached-serial | 8,555,290,624 | 123,733 / 52 | 0 | 0 |
| rigel-off-uncached | 8,557,228,032 | 123,959 / 56 | 0 | 0 |
| rigel-scaled-uncached | 8,557,297,664 | 123,973 / 61 | 0 | 0 |
| rigel-scaled-cache | 8,630,988,800 | 141,960 / 42 | 8,192 | 0 |

Enabled Gemma cache allocated 493.75 MiB for 29 eligible layers, with one too-small group explicitly uncached. It recorded 57,927 hits/67,539 misses; 33,627 misses were planned for CPU. Exact existing-cache expert payload uploaded was 64,078,080,480 bytes: small batch 59,915,423,860 and large batch 4,162,656,620. Logical GPU expert contributions were 91,839. These are expert plan/payload counters across startup and requests, not measured kernel dispatches, warm-only hit rates or total PCIe traffic. Global transfers and actual CPU/GPU kernel counts remain null. Older experimental reports stored cache payload in `upload_bytes`; current reports use `cache_upload_bytes` and leave global upload/download unknown.

A separate first-plus-one-warm instrumented Gemma run exited 0, emitted 51 lifetime events with zero parse errors, recorded 28,376 hits/34,674 misses and 33,031,048,740 expert payload upload bytes. Maximum live logical buffers were Vulkan1 2,199,536,516 and Vulkan0 12,746,816 bytes (backend enumeration buffers, not model offload). Largest event-time Vulkan1 driver heap usage was 2,163,867,648 device-local and 48,562,176 nonlocal bytes. Process RSS/HWM peaked at 8,561,983,488, PSS at 8,554,664,960, observed process swap stayed zero, and deltas were 125,027 minor/45 major faults and zero attributed storage reads. These overlapping observations are not a combined/enforced physical peak. Logger overhead excludes this run's timing from matched comparisons.

The timing and telemetry series used this harness command with fresh output paths, the existing Gemma file and explicit cache/flag variants:

```sh
python scripts/rigel/baseline.py --executable build-vulkan/bin/llama-server --binary-source-revision 40729a29bd34bcc6ef0814b281e2888d89b40ab6+P1a-working-tree --model "$GEMMA" --out build-rigel-results/gemma-new --mode experts --device Vulkan1 --repack off --threads 4 --repeats 3 --stream --flash-attn off --min-available-mib 1024 --max-rss-mib 11264 --max-swap-mib 512 --timeout 600 --hash-model
```

For pristine uncached, the binary/revision were the pinned pristine build/SHA. Rigel-off leaves the prototype unset. Scaled uncached sets `GGML_VK_RIGEL_SCALED_MATMUL=1`; scaled cached additionally uses `--mode cache --cache-mib 512 --cpu-share 0.5`. Rigel series set `LLAMA_RIGEL_CACHE_METRICS=1`. The separate native telemetry run additionally set `GGML_VK_RIGEL_MEMORY_LOG=1` and used one warm repeat. Defaults context 2048, batch 512/microbatch 128, mmap and F16 KV were retained. Full exact native commands/environments/fingerprints are in each report and local command manifests.

### Evidence and remaining gates

Ignored `build-rigel-results/p1a/` retains the download manifest/log, GGUF inventory, hardware probe, CMake/build/CTest logs, initial/final scaled and unscaled operation logs, watchdog/smoke reports, twelve target report directories, `qwen-followup-commands.json`, Gemma numerical command manifests/logit binaries/traces/comparisons, serial timing reports and native memory events. Per-report commands identify binary/model hashes, source provenance and backend overrides. Archive source provenance is separate from native build revision `unknown`; Rigel results describe a working tree, not an unmade commit. Do not publish raw paths, hostnames or logs without reviewing them.

Self-review applied the repository code-review skill's scope, security, approach/design, backend, test and general checks. The prototype reuses packed-weight kernels, synchronization and existing cache validation; it does not mutate the graph or add an allocator. Unsupported layouts and source-1 scaling stay unsupported. Optional features are default-off. Pre-existing migration noise was preserved. GitHub CLI/editorconfig-checker and Windows/Metal/CUDA/HIP hardware validation remain unavailable/unrun; no upstream publication was attempted.

Verified: authorized target baseline, active upstream Qwen cache, Linux telemetry/watchdog, P0a/P0b CTest coverage, scaled operation reference tests and positive experimental Gemma cache accesses. Experimental: opt-in Vulkan scales and observer diagnostics, with full-model equivalence unresolved. Unimplemented: allocator reservations/enforcement, complete physical peak attribution/dispatch counts, sharded inference integration, adaptive heterogeneous scheduling and paging. RAM and NVMe are memory/storage domains, not compute backends. The next optimization step is the numerical blocker, not speculative tuning.


## P1b numerical investigation follow-up

The operator-defined P1b is a numerical investigation, not the earlier roadmap's Metal phase. Existing uncommitted work was backed up under build-rigel-results/p1b/initial-source and initial-semantic.diff. Initial status listed 4774 paths including migration noise; ignoring line endings identified 22 substantive tracked paths. No reset, mass normalization, model download, commit or push was performed. P0a/P0b/P0c/P1a were preserved.

The callback-free A-F/CPU reproduction and three teacher-forced matrices completed: native fusion callback-free, fusion disabled callback-free, and fusion disabled with canonical router observation. Each used the same hashed Gemma, fresh state, threads 4, context 2048, batch 512/microbatch 128, mmap, repack off, FA off, prefix three and fixed remaining tokens. A/B/C logits match bit-for-bit at all 12 output positions across two prompts, both unobserved and observed. Cached D/E/F and CPU diagnostic differences remain; maximum errors, relative squared L2, top-10 overlap, argmax and per-token/layer selected-set comparisons are recorded in NUMERICAL_DIVERGENCE.md. Completion of a comparison is not numerical acceptance.

First observed divergence: layer 1/token 0/selected ordinal 0/channel 0, unscaled IQ1_S MUL_MAT_ID gate/up. Expert 122 maps to slot 13. CPU -0.31475875 versus GPU -0.2999558; tensor maximum difference 0.04013863951, relative squared L2 0.0001059063598. An independently uncached GPU-resident layer-1 control matches the cached gate/up, scaled down, MoE and residual outputs exactly. The earliest error therefore precedes additional down scaling and is reproduced by native CPU/GPU dispatch arithmetic without cache remapping. This does not certify every later difference as acceptable backend noise.

At layer 8/token 1, router logit(48)-logit(15) changes from +0.000424742699 to -0.000133752823. Actual selected sets match each run's own top-8 logits; this is downstream numerical selection change, not a modified router. Disabling native MMVQ in a separate resident diagnostic worsened the gate/up discrepancy (max 2.612214565, relative squared L2 0.119510341); it was not adopted as a fix.

Layer-17 audits verify actual LRU ownership, packed weights/scales, zero slots and original-ID partitions over fills, replacement and repeated hits. E/F together check 308 packed expert slices and 154 scale slices, 31 fills/reused slots and 320 actual matrix-ID partition entries. Correctly timed pre-merge snapshots show exact GPU+CPU addition, original routing-weight multiplication and selected-order expert aggregation at all eight output steps in each audited run. The first offline post-operation source comparison was invalid because in-place operations overwrite their inputs; its artifact is retained, and the corrected analysis uses separate pre-merge snapshots. No mismatch was hidden by a tolerance change.

Eighteen new deterministic bank-state tests cover distinct original-expert/channel scales, remapped slots, replacement layouts, all-hit/all-miss/mixed masks, negative IDs and original routing weights for F32/IQ1_M/IQ4_NL. All 18 pass CPU, Vulkan1 and Vulkan0 at the existing matrix tolerance 5e-4. Real LRU eviction and reuse are additionally checked by the live readback audits; the synthetic tests do not claim to implement the LRU policy.

Final default-off full CTest: 78/78 passed in 130.84 s; an earlier phase run passed in 125.65 s. Nine Python tooling methods passed. Existing 170 scaled cases passed again on each Vulkan GPU. CPU-only diagnostic targets rebuilt successfully. Targeted ty and Python compilation passed; CRLF-aware semantic whitespace check passed. CPU 170 cases retain the prior P1a result (no kernel change), rather than being reported as a new P1b run.

The Qwen regression control used the authorized existing model, prototype disabled, cache 1024 MiB/share 0.95/FA on, fixed tokens and fresh pristine/Rigel processes. All compared logit vectors match exactly, including top-10 and argmax. This was a correctness control, not a throughput measurement or a new 22.5891 tokens/s result.

Actual implementation changes: examples/debug/debug.cpp (explicit bounded teacher/targeted diagnostics), src/llama-moe-cache.cpp (default-off layer audit/labels only), scripts/rigel/numerical.py (reproducible matrix), scripts/rigel/telemetry.py (exit-race handling), tests/test-backend-ops.cpp (18 cases), tests/test_rigel_tooling.py (numerical metrics and exit regression). No model execution correction was justified; no before/after cache-fix claim is made. Native Vulkan shaders, router, cache eviction policy and model weights remain unchanged by P1b.

The first attempted matrix stopped after B wrote valid logits: the monitor treated unavailable shutdown-process counters as an active-process safety failure. A zombie/exit transition is now skipped using stat state and process exit status; unavailable metrics on active processes still fail configured limits. A deterministic zombie-state regression test passes. A probe command mistakenly used batch zero and was excluded/repeated with batch 512; initial JSON-wrapper/link build errors were corrected. All failed attempts remain in local logs. Pristine driver compilation uses pinned headers to avoid common_params ABI mismatch.

No Gemma performance series was run because the full-model gate remains FAILED. No router forcing, scale discarding, expert dropping, threshold relaxation, scheduler or precision policy was introduced. ADAPTIVE_DISPATCH_RESEARCH.md separates existing static-share evidence from unmeasured compute/copy/synchronization costs and makes no adaptive-policy improvement claim.

Exact runnable commands include:

```sh
python scripts/rigel/numerical.py --model "$GEMMA" --pristine build-rigel-results/p1b/pristine-debug-driver --rigel build-vulkan/bin/llama-debug --out build-rigel-results/new-numerical --prompt 'A lighthouse guides ships.' --prompt 'The sum of two and three is five.' --prefill 3
# Separate fresh directories for --fusion off and for --fusion off --routers.
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b CPU -o SUM_ROWS -p cache_scale_identity=1
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan1 -o SUM_ROWS -p cache_scale_identity=1
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan0 -o SUM_ROWS -p cache_scale_identity=1
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT,MUL_MAT_ID -p scaled_reference=1
GGML_VK_RIGEL_SCALED_MATMUL=1 build-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID -p scaled_reference=1
ctest --test-dir build-vulkan --output-on-failure
cmake --build build-rigel-p1a-cpu --target rigel-inspect test-rigel-memory test-arg-parser -j 2
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
```

The existing isolated venv PATH is required by the upstream Python tests. Approved GPU/network/ccache access was required as in P0c. Exact compiler/link commands, per-run commands/environments, linked-library fingerprints, raw tensors/logits, per-step metrics, cache identity records, monitor samples and analysis scripts are retained in ignored build-rigel-results/p1b. See P1B.md and NUMERICAL_DIVERGENCE.md for reproduction and acceptance criteria. No full-model error threshold has been invented; portability hardware and strict allocation enforcement remain separate unimplemented/unrun gates.

P1b final CPU-only focused CTest passed 3/3 in 1.43 s. Final Vulkan raw external-vocabulary output again contains 11 groups and zero error messages.

## P1c backend precision calibration (2026-12-01)

Pinned upstream is unchanged. P1C.md records scope, exact reproduction commands, artifacts, environmental failures and remaining gates; BACKEND_PRECISION.md records the actual independent FP64 measurements; MODEL_QUALITY_PROTOCOL.md records acceptance requirements before any fresh candidate corpus evaluation. No native kernel, cache policy, router, weight or default feature activation changed. Prior working-tree functionality and migration line-ending noise are preserved.

Actual checks: full Vulkan CTest 78/78 passed in 151.29 s with the existing isolated venv on PATH; CPU focused CTest 3/3 in 1.78 s; scaled cases 170/170 and identity/mask cases 18/18 independently on CPU, Vulkan1 and Vulkan0; new optional precision tests 7/7 methods (including six decoder fixtures), existing tooling tests 9/9, targeted ty/Python compilation and CRLF-aware whitespace checks passed. First full CTest used system Python: 76/78 in 162.07 s, two torch imports failed. Initial CPU sandbox attempt was 2/3 because the argument parser could not make its download request; approved network rerun passed. Logs are retained under build-rigel-results/p1c, not overwritten with a claimed all-pass result.

Primary IQ1_S decoder checks are exact. Native CPU versus Q8_K FP64: max 7.889710272e-7, relative squared L2 5.713674162e-15. Native Vulkan1 versus encoded Q8_1 FP64: max 6.814225344e-7, relative squared L2 6.946697628e-15; Vulkan0 gives the same result. CPU/GPU error against original F32 differs (CPU max 0.04160921383; GPU 0.01845578283). The direct native replay matches resident/cache GPU captures exactly. The alternative locally selected Vulkan path matches original-F32 FP64 to 6.212936334e-7. These explain the first local difference without certifying full-model quality.

Fresh Gemma/Qwen captures and 24 targeted CPU/Vulkan1 expert/dense replays cover all six requested weight formats, three-token prefill and one-token decode, scaled down projection and strided IDs. Larger prefills and exhaustive activation-encoding ties are not certified. Q2_K prefill remains unexplained against the modelled Q8_1 reference (max 4.976602486e-5, relative squared L2 2.943223606e-8). No verified defect justified a native fix or tolerance change.

Fresh Qwen prototype-off/pristine control: four logit positions exact, maximum error 0, KL 0; three next-token scores have identical mean NLL 5.209642197. Historical Gemma scores are exploratory only. No broad evaluation corpus, full-model numerical/quality acceptance or new acceleration has been demonstrated. Scaled execution remains default-off. Allocator enforcement, adaptive precision/dispatch and heterogeneous scheduling remain unimplemented; independent memory-enforcement preparation may proceed.

## P2a final managed-budget results (2026-12-01)

Implemented: thread-safe pool ledger, RAII reservation/ownership/transaction rollback, planner-limit bridge, default CPU backend payload hooks, owned Vulkan backing hooks and owned Vulkan portable host hooks. Full coverage, exclusions and exact controls: P2A.md, MEMORY_ENFORCEMENT.md and ALLOCATION_COVERAGE.md. Mode is explicit opt-in via GGML_RIGEL_MEMORY_MODE=enforced; no profile activates silently. Native buffer views/imports do not get a second physical charge; Vulkan0/CPU debit host, Vulkan1 local memory debits its separate pool. Scaled Vulkan execution remains default-off and no numerical investigation was resumed.

Actual validation: full Vulkan CTest 80/80 passed in 173.88 s, then reviewed build 80/80 in 166.58 s. CPU-only build focused tests passed 5/5 (reviewed run 1.61 s). Final incremental ownership-transfer state fix rebuilt the affected native targets and passed the five focused Vulkan-build tests again, plus repeated allocation/free and controlled rejection on each GPU. Native CPU alias and transferred-ticket cancellation tests pass. Existing scaled cases passed 170/170 and identity/mask cases 18/18 independently on CPU, Vulkan1 and Vulkan0. No assertions were weakened.

Small local 1B model: CPU/Vulkan1/Vulkan0 off/on teacher-forced logits match exactly. Zero host/device budgets reject initialization with exit 1. Qwen off/on logits match exactly at four positions; the off logits also match the saved pristine P1c control exactly. Qwen 3584 MiB device / 11264 MiB host managed peaks: Vulkan1 2240146960 bytes and host 6860864 bytes; debug-driver teardown ended at zero committed and reserved bytes. The unchanged 1024 MiB cache fails under 2048 MiB: request 132383760, available 39933440, committed 2107550208 bytes; cleanup returns both pools to zero.

Serial server runs after CTest, three warm repetitions each, FA on, context 2048, batch 512, ubatch 128, four threads, no repack, CPU miss share 0.95, 128 generated tokens, identical prompt/sampling and matched 1024 MiB cache for the off/on pair:

| Mode | Cache MiB | Warm decode median tokens/s | Warm prefill median tokens/s | Client TTFT median ms | Peak observed RSS/HWM bytes | Managed device peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| isolated-off | 1024 | 15.94511666 | 29.18515060 | 638.54815 | 8568143872 | off / unaccounted |
| isolated-on | 1024 | 18.22864113 | 31.33488572 | 550.48348 | 8565551104 | 2210632208 |
| isolated-2048 | 256 | 16.41462251 | 27.77088327 | 635.97980 | 8564318208 | 1405150736 |

No speedup is claimed: these are short serial instrumented diagnostics, with different physical read activity/OS cache state and no randomized multi-session overhead study. Earlier concurrent-CTest timing results are retained separately in P2A.md. The previous upstream 22.5891 tokens/s result remains upstream tuning, not a Rigel gain.

| Mode | Minimum sampled MemAvailable bytes | Process swap maximum bytes | Minor faults delta | Major faults delta | Storage read bytes delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| isolated-off | 11651026944 | 0 | 220548 | 16 | 318554112 |
| isolated-on | 11690848256 | 0 | 220565 | 4 | 724992 |
| isolated-2048 | 11782160384 | 0 | 219534 | 67 | 0 |

The matched 1024 MiB pair has identical 101998 cache hits, 73051 misses and 3650404352 expert upload bytes. Each reports 1023.20 MiB actual logical cache allocation. Their native traces each have 24 owned allocation and 23 destruction events; observed device-local driver heap usage maximum is 2212532224 bytes. One 68792320-byte host buffer remains at server termination in BOTH off/on traces. The ledger retains that owner charge, with zero reservations, rather than pretending it was released. Complete long-lived server lifecycle remains a gate. Debug-driver and direct native buffer tests did fully release covered owners.

The 2048 MiB / 256 MiB-cache candidate completes at device peak 1405150736 bytes, actual logical cache 255.06 MiB, 50295 hits / 123573 misses and 4664246272 upload bytes. Native observed device-local heap usage maximum is 1407049728 bytes. Those driver figures overlap managed bytes and must not be added. Software cap on a 4 GiB GPU is not physical 2 GiB hardware certification. No per-component physical attribution beyond the backing seam, CPU repack coverage, external pinning control or whole-process physical limit is claimed.

Artifacts: build-rigel-results/p2a model-runs.json, summary.json, lifetime-summary.json, pristine-off-control.json, isolated-timing-commands.json, isolated-summary.json, isolated-native-summary.json, raw server/debug/CTest/build logs and per-PID memory samples. Exact commands/environments are retained; no models were downloaded or system memory configuration changed. Initial development compile/export/C-interoperability errors and overlapping-build linker failures are retained, followed by successful serialized builds. The final change is confined to the allocation paths, planner bridge, tests and requested documentation; migration line-ending noise and prior changes were preserved.

Final post-transfer-fix CPU-only rebuild/focused CTest passed 5/5 in 1.10 s. Final rebuilt native targets passed focused CTest 5/5 in 3.65 s and both GPU native tests. A fresh final-binary Qwen off/on pair (final-models/model-runs.json) exited 0/0, matched logits exactly at all four positions and again released all covered charges with zero reservations; device peak remained 2240146960 bytes.

## P2b hardening and low-VRAM tuning

Pinned upstream is unchanged. P2B.md, MEMORY_LIFECYCLE.md and LOW_VRAM_OPTIMIZATION.md document the implementation, exact commands, raw sample tables and limitations. No weights, routing, quantization, kernels, eviction or dispatch policy changed. Scaled Vulkan remains default-off; Gemma precision investigation was not resumed.

Implemented: owned CPU backend/graph-plan workspace accounting, independent accounting/event controls with exit summaries, quiescent native Vulkan staging trim, repeated model/context/state-serialization lifecycle test, and an opt-in measured-cache startup selector connected to optional existing advisory-plan bounds. CPU_REPACK backing already delegates to the default CPU buffer hook; the earlier exclusion was corrected after source audit and a direct backing-allocation test, without double charging.

Full Vulkan CTest passed 80/80 in 162.65 s; CPU-only focused tests passed 5/5 in 1.48 s, then final CPU-only tests passed 5/5 in 1.24 s with the new backing/workspace cases. Existing scaled cases passed 170/170 and identity/mask cases 18/18 on CPU, Vulkan1 and Vulkan0. Final focused Vulkan-build tests passed 5/5 in 3.44 s. Three startup selector unit methods passed, including reserve, manual priority, mismatched identity, unknown/NaN measurements and advisory-bound cases; targeted Python type/compile and semantic whitespace checks passed.

Retained failures: an initial lifecycle test build referenced a nonexistent unload-all API, corrected to supported lifecycle calls and an explicit staging-trim hook. One late focused CTest rerun passed 4/5: test-arg-parser aborted at tests/test-arg-parser.cpp:478 because the negative HTTP max-size test did not throw. It calls external http://ggml.ai/. The immediate isolated rerun passed 1/1 in 2.13 s; the matched pristine parser test passed 1/1 in 0.71 s; the subsequent focused suite passed 5/5. The original response was not captured, so this is a transient remote-dependent failure with unresolved exact cause, not proof of a Rigel regression or an upstream arithmetic defect. No assertions were changed or failures overwritten.

Native tests positively verified CPU_REPACK backing charged once/released. With a 1 MiB host budget, both CPU workspace paths rejected requested 2331072 bytes with 226016 bytes available and 822560 committed; native buffers then unwound to zero with no outstanding reservations. These are safe budget failures, not deliberately triggered OS OOM. Additional non-buffer arenas, serialized prompt vectors and other host paths remain outside enforcement.

Repeated in-process lifecycle tests passed for the small local model on CPU/Vulkan0/Vulkan1 and for Qwen CPU experts/64 MiB cache: three model loads and six context/cache destructions per process. Qwen retained exactly 68792320 host bytes after ordinary destruction, then actual quiescent native staging destruction returned every managed pool to zero each iteration. This establishes the device-level sequence-serialization staging-cache owner and distinguishes its persistent lifetime from an accumulating model leak. The test does not claim full Vulkan registry/DLL teardown or safe trim during active inference.

Cache sweep under explicit 2048 MiB device / 11264 MiB host caps, initial four threads, .95 CPU miss share, context 2048, batch 512, ubatch 128, FA on, no repack/mmap:

| Requested cache MiB | Managed device peak bytes | Exploratory warm median tokens/s (n=2) |
| --- | ---: | ---: |
| 256 | 1405150736 | 14.33439356 |
| 384 | 1539679760 | 15.12219495 |
| 512 | 1673405968 | 15.48560949 |
| 640 | 1807934992 | 16.43029432 |

Expansion stopped before 768 MiB using a predeclared 192 MiB reserve plus 64 MiB projection allowance. 896 MiB was not attempted. One-variable trials selected 640 MiB cache / threads 4 / CPU share .95 / ubatch 64 / FA on as the best observed bounded candidate; the ubatch-64 pilot median was 16.45901133 tokens/s, a tiny unresolved advantage over 128. Actual rounded cache is 639.19 MiB; selected managed device peak is 1800594448 bytes. Physical GPU is still 4 GiB; no physical 2 GiB certification follows.

Five warm repetitions in each selected session, no concurrent tests/compilation: off/on/off/on medians 16.01204307 / 15.60302561 / 12.99623621 / 13.04819768 tokens/s. Accounting-only median 13.06637730; detailed logging median 13.05707845; matched pristine median 13.05408554 Paired mode changes were -2.55% then +0.40%, while between-session drift was larger. These data do not establish causal allocator/logging overhead, an acceleration or a universal optimal configuration. LOW_VRAM_OPTIMIZATION.md retains raw sample dispersion, first/warm prefill/decode, client TTFT, RSS/HWM, MemAvailable, faults/swap, driver observations and cache traffic. The prior 22.5891 tokens/s result remains upstream tuning, not a Rigel gain. Clocks, power mode and temperatures were recorded when readable without modifying them.

Matched selected sessions have identical reported 122981 hits / 137765 misses / 129861 CPU contributions. Rigel exact expert-upload bytes are 5526585344; pristine exact bytes remain null. Enforced logging-off and logging-on peaks match; logging-off emitted zero detailed budget events, logging-on emitted 74, and both retained summaries and zero pending reservations. Accounting-only tracks the same peak with an unlimited logical pool, independently of admission checks. Normal server termination can still retain the native staging owner; summaries truthfully retain its host charge.

Fresh off/on small-model controls on CPU/Vulkan0/Vulkan1 and Qwen controls passed exact teacher-forced logits. A final selected 640 MiB / ubatch-64 / 2048 MiB Qwen off/on pair also exited 0/0 and matched all four logit positions. The benchmark input token IDs were recorded explicitly in prompt-token-ids.txt: 16 tokens, same model SHA and input bytes across sessions.

Automatic startup tests: matching measurements select 640 MiB; adding the existing planner's conservative mandatory envelope and 512 MiB profile reserve selects 384 MiB. Explicit manual 1024 stays 1024, never silently shrinks. Identity/artifact checks include model, executable, linked libraries, frozen arguments and loader/backend environment. The actual exec-based selector smoke generated eight tokens under the 2048 MiB ledger with the existing watchdog. Calibration remains local/configuration-specific and does not replace actual reservation checks. Unknown or insufficient estimates fail rather than changing explicit placement/context/batch.

Artifacts under ignored build-rigel-results/p2b include benchmark-commands.json (unknown ledger peaks normalized to null where accounting is disabled), original manifest, results.json, per-session reports and hardware snapshots, lifecycle logs/results, controls and selected-controls model-runs.json, startup calibration/identity/advisory-plan/smoke files, and raw build/CTest failures/reruns. No global memory/clock configuration, swap or filesystem caches were changed. No whole-process physical limit or other-backend enforcement is claimed.

Final independent native GPU allocation/free/rejection reruns passed on Vulkan1 and Vulkan0. Vulkan1 used a 1 MiB device pool and 32 MiB host pool; Vulkan0 used the shared 32 MiB host pool. Oversized 64 MiB requests were rejected, ten small backing allocations were released, and final committed/reserved counters were zero. Exact commands match P2A's native test form; raw outputs are native-Vulkan1-final.log and native-Vulkan0-final.log under p2b. Final source/binary fingerprints and a tracked-phase path audit are retained in final-manifest.json and changed-tracked-paths.txt.


## P3 Q4_K_M storage foundation

The working tree was clean at entry; no preexisting P3a source files were found. Existing functionality and upstream pin f6d944f6d5d3fd08e21414811d592a68d1f2c558 are preserved. Q4KM_BASELINE.md records the strategic target change, exact model SHA/metadata, physical inventory and guarded mmap measurements. OUT_OF_CORE_ARCHITECTURE.md records the loader/CPU-bank ownership blocker. EXPERT_STORAGE.md, HOST_EXPERT_CACHE.md and NVME_STREAMING.md separate implemented experimental code, diagnostic replay and future work. This is not completed full-model SSD offloading.

Implemented: optional GGUF-backed expert range validation, mmap reference adapter, POSIX positioned-read adapter with portable Windows FILE fallback, shared-handle host cache with existing reservation ledger, coalesced synchronous loads, inactive LRU eviction and cancellation/error rollback. Default inference, routing, packed weights, scales and upstream GPU cache policies are unchanged. No new public llama API or production storage option is advertised.

Build and correctness commands (existing configured CPU/Vulkan trees, LLAMA_BUILD_RIGEL=ON):

```sh
cmake --build build-rigel-p1a-cpu --target test-rigel-storage rigel-storage-replay test-rigel-memory test-rigel-budget test-rigel-budget-native test-arg-parser -j 2
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
cmake --build build-vulkan --target test-rigel-storage rigel-storage-replay test-rigel-memory test-rigel-budget test-rigel-budget-native test-arg-parser -j 2
ctest --test-dir build-vulkan -R 'test-rigel|test-arg-parser' --output-on-failure
build-rigel-p1a-cpu/bin/rigel-storage-replay "$MODEL" b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772
build-rigel-p1a-cpu/bin/rigel-storage-replay build-rigel-models/Huihui-Qwen3.6-35B-A3B-abliterated.i1-IQ1_M.gguf 3d2cc8cd3027d32e29125b0fcfa679db6c728ffdc86f45bfbd4367d077152955
python3 tests/test_rigel_tooling.py build-rigel-p1a-cpu/bin/rigel-inspect
python3 scripts/rigel/storage_inventory.py "$MODEL"
python3 scripts/rigel/expert_trace.py build-rigel-results/p3/B-short-single.mct
build-rigel-results/p0c-linux/venv/bin/ty check scripts/rigel/baseline.py scripts/rigel/storage_inventory.py scripts/rigel/storage_profile.py scripts/rigel/expert_trace.py --python build-rigel-results/p0c-linux/venv/bin/python
git diff --check
```

CPU focused CTest passed 6/6 in 1.94 s; Vulkan-build focused CTest passed 6/6 in 2.09 s. Nine Python tooling methods passed. Q4 replay compared 238583808 bytes over 369 slices, with 369 bitwise-identical same-backend CPU outputs and an 8388608-byte cache managed peak. Verified IQ1 replay compared 83607552 bytes over 360 slices and 360 bitwise-identical CPU outputs, managed peak 8372224 bytes. Both release all cache charges/reservations after destruction. These are isolated original-bank slices with deterministic activations, not a model generation test through explicit storage. Existing tolerances are unchanged; scaled-Gemma quality remains unresolved and scaled Vulkan remains off.

Failures retained under ignored build-rigel-results/p3: initial replay build used the wrong JSON include path, corrected to vendor/nlohmann/json.hpp; initial typecheck found two heterogeneous-dictionary inference errors, corrected with an explicit row annotation. The initial storage-test version used assert with Release NDEBUG; this was corrected before the acceptance suite to ensure assertions and fixture operations execute. An initial IQ1 replay used a noncanonical diagnostic identity string; acceptance uses replay-iq1-verified.json after SHA256 verification. A-short warm repeat and A-long startup were stopped by predeclared swap/RSS guards. They were not counted as complete benchmark sessions or overwritten with successful results.

Exact benchmark commands and environments are in benchmark-commands.json and sweep-commands.json, generated by run_baselines.py and sweep.py in the artifact directory. Each baseline report records executable/model hashes, input tokens and native command. First sessions use existing P2b binaries; subsequent rebuilds add only the optional storage component and diagnostics. Linked-library fingerprints were not independently frozen for the first mmap pilots, which is an additional reproducibility limit. Artifacts include inventory.json, model.sha256, per-PID memory.jsonl, raw logs, MCT1 traces, cache-geometry-512.json, summary.json, system-profile.jsonl and clock-thermal-summary.json. Hashing and replay warm file pages; no storage-cold acceptance is asserted. No system configuration, swap or global cache settings were changed, and no weights were downloaded or modified.

Remaining gates: production loader/scheduler/CPU-source lease integration; external scale-descriptor execution; complete same-placement teacher-forced acceptance through a storage-backed model; sharded model execution; deterministic EINTR/positive-short-read injection; ThreadSanitizer and non-Linux builds; bounded asynchronous queues/staging/cancellation; prefetch/demand-only held-out-corpus comparison; per-read latency distributions; exact decode-only storage bytes/token; compute/I/O overlap and loading stalls; repeated long-prompt A/B controls and sustained performance. Proposed async/prefetch interfaces have no placeholder success implementations. No 8+ tokens/s target or Rigel acceleration is claimed.

Final guarded cache sweep completed all requests at 0/256/1024 MiB (512 measured in B-short): decode 5.8268 / 5.3818 / 6.1582 tokens/s, with actual backing 0 / 266649600 / 1070407680 bytes and managed device peaks 1923534864 / 2190184464 / 2993942544 bytes. Q4KM_BASELINE.md retains the full table and cautions against selecting an optimum from one request per configuration.

The existing model-level teacher-forced harness was attempted with pristine/Rigel prototype-off cases, same placement, three-token prefill and the prompt 'A lighthouse guides ships.':

```sh
python3 scripts/rigel/numerical.py --model "$MODEL" --pristine build-rigel-results/p1b/pristine-debug-driver --rigel build-vulkan/bin/llama-debug --out build-rigel-results/p3/numerical --prompt 'A lighthouse guides ships.' --prefill 3 --cases A,B --device Vulkan1 --threads 4 --cache-mib 512
```

A completed four logit positions. B was terminated during model loading at RSS 12284542976 bytes, exceeding the existing 11811160064-byte guard. No B logits were available, so this is an incomplete model-level comparison, not numerical acceptance or evidence of corruption. Its report/logs are retained. The guard was not relaxed. Full storage-backed model acceptance is separately blocked by the missing integration seam, regardless of this control attempt.

Self-review applied the scope, design, security, general-style and tests checklists to the working-tree change, including new files. Review corrected Release-disabled assertions and checked row-size arithmetic before calling ggml_row_size. No backend operation/kernel or public llama API changed; no new backend tolerance was introduced. Final Python tooling tests passed 9/9; targeted ty and compilation passed. Untracked files are only the requested documentation, implementation, diagnostics and test; measurements/build products remain ignored. No commit, push or PR was made.

An additional 512 MiB cache telemetry attempt (metrics-command.json) enabled LLAMA_RIGEL_CACHE_METRICS=1 and GGML_RIGEL_MEMORY_LOG=1. It was stopped during loading at RSS 12503285760 bytes by the unchanged guard, before inference or cache statistics. Its failed report is retained as B-512-metrics. Exact expert upload bytes and driver allocation peaks therefore remain unknown for these pilots; upstream rounded MiB uploads are available in completed baseline reports. The separately verified final Q4 SHA256 still equals the initial SHA256.

## P3b integrated CPU storage execution

P3B.md, EXPERT_SOURCE_LEASES.md and COMPACT_EXPERT_EXECUTION.md describe the implemented native model path. The earlier P3a replay-only limitation is superseded for experimental CPU execution, not for hybrid Vulkan. New internal source leases, loader lazy ranges and a synchronized CPU MUL_MAT_ID dispatch wrapper materialize only required distinct packed slices. The existing native kernel computes all original token/expert associations. Original router IDs and quantized bytes remain unchanged. No new quantization or public llama API is introduced.

The initial working tree contained the completed uncommitted P3a foundation; it was preserved. The pinned upstream ancestor is unchanged. Relevant source changes are ggml/src/ggml-rigel-source.{h,cpp}, ggml/src/ggml-cpu/ggml-cpu.c, GGML CMake registration, src/rigel/expert-source.{h,cpp}, llama-model-loader.{h,cpp}, llama-model.cpp and associated CMake, tests/test-rigel-storage.cpp, scripts/rigel/numerical.py and baseline.py. The new source is built only into llama with LLAMA_BUILD_RIGEL; the generic internal registry in ggml-base stays inactive without registrations. Changed-path and source/library manifests are retained with the artifacts.

Actual checks before performance: mixed F32/Q4_K/Q6_K/IQ1_M compact execution fixtures pass with repeated IDs, four threads and masked slots. Final tests additionally use strided selected-ID views, duplicate IDs within one token, all-masked operations, duplicate-bank registration failure, partial materialization/read failure, permanent cancellation and leases retaining their source after the caller resets it. Failed operations return GGML_STATUS_FAILED and all owners unwind. Existing storage-cache failure and budget tests remain active. Final focused CTests passed 6/6 in the Vulkan build (5.26 s) and CPU-only build (2.99 s). The initial focused runs also passed 6/6 (5.73 s Vulkan / 2.90 s CPU). Native unscaled MUL_MAT_ID controls passed 137/137 selected cases on CPU and 119/119 supported cases on Vulkan1; unsupported Vulkan cases are reported in the raw log, not counted as passes. Scaled Vulkan was not enabled.

Model-path numerical controls: primary Q4 prefill-three/four-decode, Q4 prefill-sixteen/thirteen-decode and IQ1 prefill-three/four-decode all completed on standard CPU mmap, compact mmap sources and explicit read sources, with bitwise-identical logits at every compared position. Final hardened Q4 controls with 2048 MiB host cache again match at all five positions. The source footer verifies positive native operation counts (120 active banks, 600 operations for the short controls, 1680 for the longer one). These are teacher-forced full-model forward passes, not fixed-expert production routing or isolated matrix replay. No broader quality-corpus or scaled-Gemma acceptance is asserted.

The existing native lifecycle test completed three model loads and six context destructions on primary Q4 read mode, including decode and sequence-state serialization. Every model unload returned all managed committed/reserved counters to zero. The normal caller contract still requires model lifetime to cover its contexts and consumers to join before destruction. GPU upload leases, transfer fences and arbitrary concurrent model destruction are not certified.

Exact test/model commands are in P3B.md and the raw harness reports. Additional commands used:

```sh
cmake --build build-rigel-p1a-cpu --target test-rigel-storage test-rigel-memory test-rigel-budget test-rigel-budget-native test-arg-parser rigel-inspect -j 2
ctest --test-dir build-rigel-p1a-cpu -R 'test-rigel|test-arg-parser' --output-on-failure
ctest --test-dir build-vulkan -R 'test-rigel|test-arg-parser' --output-on-failure
build-vulkan/bin/test-backend-ops test -b CPU -o MUL_MAT_ID -p 'type_a=(q4_K|q6_K),type_b=f32'
build-vulkan/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT_ID -p 'type_a=(q4_K|q6_K),type_b=f32'
GGML_RIGEL_EXPERT_SOURCE=read GGML_RIGEL_EXPERT_MODEL_SHA256=b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772 GGML_RIGEL_EXPERT_CACHE_MIB=256 GGML_RIGEL_MEMORY_MODE=enforced GGML_RIGEL_HOST_MIB=11264 GGML_RIGEL_MMAP_PREFETCH=0 build-vulkan/bin/test-rigel-lifecycle "$MODEL" CPU
python3 tests/test_rigel_tooling.py build-vulkan/bin/rigel-inspect
build-rigel-results/p0c-linux/venv/bin/ty check scripts/rigel/baseline.py scripts/rigel/numerical.py --python build-rigel-results/p0c-linux/venv/bin/python
```

Failures/limitations retained: initial CPU-only diagnostic build requested llama-debug in a tree configured with examples OFF and failed with unknown target; the configured Vulkan tree built the CPU diagnostic successfully. The first Q4 standard CPU control exceeded the unchanged RSS guard during loader prefetch (11840008192 > 11811160064 bytes) and was stopped before inference. All later CPU comparisons explicitly disable mapping prefetch, with the original 11264 MiB RSS and 256 MiB process-swap guards unchanged. An internal include-edit assertion failed before applying the CPU dispatch edit; the inspected real include location was used on retry. One additional cache pilot was stopped during hashing, before server startup, when concurrent CPU-only compilation was noticed; mmap-final/aborted.txt records its exclusion, and serial retries use separate directories. No failed/aborted result was overwritten or labeled passing.

The five initial benchmark sessions were serial and completed all requests: two mmap/read pairs plus one two-request read session, every request generating 128 tokens. Explicit read mode was slower in both initial pairs, with lower sampled RSS and post-first-content PID read counters. No acceleration or sustained 8 tokens/s target is claimed. Numerical, lifecycle and operation checks precede these measurements. Model/file hashing and OS caches remain uncontrolled warm-filesystem influences. Read-mode logical bytes and blocking time are separate from physical PID read_bytes. Optional --phase-io snapshots distinguish request start, first nonempty SSE content and completion; they do not supply exact kernel-only decode boundaries. P3B.md retains commands, raw figures, output lengths, cache statistics and budget peaks.

Remaining gates: native Vulkan miss-source uploads, large-prefill/non-cache scheduler transfers and GPU fences; removing unnecessary original virtual bank mappings; per-read latency distributions and syscall-level short-read/EINTR injection; held-out LRU/LFU/hybrid/layer-partition comparisons; bounded worker queues and async demand-read scheduling; source/CPU/GPU time attribution and verified overlap; non-Linux builds, ThreadSanitizer, sharded model execution and external-scale associations. Current production cache policy is unchanged and the new host cache uses simple LRU. These future features have no placeholder success paths. Model data was only read; no weights were downloaded, no global cache/swap/system settings changed, and no commit or push was made.

Final self-review covered source lifetime, CPU-worker barriers, exception rollback, byte arithmetic, mixed types, masks/duplicate IDs, no full anonymous bank allocation, default-path behavior and the remaining unhandled GPU transfer paths. It corrected descriptor allocation accounting, duplicate registration cleanup, routed-only registration, and preservation of forced lazy status when ordinary lazy flags coexist. The reviewed Vulkan-build suite passed 6/6 again in 4.82 s. A fresh reviewed Q4 512 MiB CPU/compact-mmap/read control passed bitwise at all five positions. Targeted Python type/compile and nine tooling tests passed; the changed source lines are ASCII and git diff --check passes. The source and linked-library manifests plus changed-path list are in build-rigel-results/p3b. No publication or commit was performed.

Reviewed CPU-only rebuild/focused tests also passed 6/6 in 2.68 s. Final serial 512/2048 MiB pilots generated 128 tokens each at 4.0065 / 4.2256 tokens/s, with peak observed RSS 2553856000 / 4269285376 bytes, zero observed process swap and managed host peaks 727490048 / 2324340224 bytes. The separately measured final standard CPU control was 6.2687 tokens/s. These observations do not support acceleration. Exact raw commands are in cache-commands.json; the hashing-only interrupted attempt is preserved separately in cache-commands-aborted.json. All accepted benchmark inputs and 128-token output counts were checked, and every Q4 model fingerprint still matches the supplied SHA256 and size.

## P3c integrated hybrid source execution

Implemented native Vulkan cache fills and scheduler selected-expert source transfers share the P3b CPU source/cache and preserve original IDs, packed weights, masks and contribution merging. Backend synchronization precedes lease release; unsupported whole-bank transfers reject. The optional fixed demand worker pool bounds workers, queue entries and queued/running logical bytes, and reuses the same cache/ledger. Experimental functionality is opt-in. See P3C.md, VULKAN_EXPERT_SOURCE.md, ASYNC_EXPERT_LOADING.md and HOST_CACHE_POLICY.md.

Completed Q4 hybrid standard/compact-mmap/positioned-read controls are bitwise equal: short 5 positions, prefill-32 40 positions, disabled GPU cache 40 positions, two-worker prefill-16 56 positions, and prefill-64 22 positions. An intrusive layer-1 audit also passes at 5 positions. IQ1 hybrid passes 5 positions. Q4 CPU two-prompt controls pass at 5/8 positions; IQ1 CPU passes 5 positions. These compare equivalent placement; CPU/Vulkan differences are not relabeled storage errors. Native storage tests cover deferred GPU-transfer ownership with a mock backend, slot replacement, failure unwinding and deterministic queued cancellation. Mock submission failure is not native device-loss certification.

The full available Vulkan-build CTest suite passed 81/81 entries twice (150.85 s and reviewed 245.22 s). Raw LastTest.log copies retain coverage limits: remote GGUF metadata has built-in skips with external HTTPS blocked, and three absent-model tests retain their existing skip warning. Existing local fixtures were reused; no weights were downloaded. Nine existing tooling tests and targeted Python type checks passed. The exact full CTest invocation and artifact paths are in P3C.md. Focused native tests also passed after the final ownership/failure changes.

One final 2048 MiB hybrid read run was guard-terminated before producing logits: process swap 271212544 bytes exceeded the unchanged 268435456-byte threshold, exit -15. Its standard and compact-mmap controls completed; read acceptance did not. No guard was relaxed. Initial thread-target CMake visibility and Python report-dictionary type failures were corrected; their failed logs are preserved. The operator then requested skipping remaining long checks/performance runs. The new hybrid lifecycle run and controlled throughput sessions did not complete and are not claimed. The final context-128/prefill-eight short check passed all five compared positions bitwise across standard hybrid, compact mmap and two-worker positioned reads, with zero exit codes and no guard termination; details are in P3C.md. Broader lifecycle, native GPU failure recovery, queue/compute telemetry, sharded/external-scale execution, non-Linux/race checks and accepted acceleration remain gates. Scaled Gemma remains unresolved and untouched.

Artifacts are under build-rigel-results/p3c: completed gate command arrays/reports, original packed-byte/cache diagnostics, source traces, cache-policies-reviewed.json, ctest-full.log, ctest-final.log and raw logs, storage-tests-reviewed.log, tooling-tests.log, reviewed-hybrid/report.json (failed), and small-context-128/report.json. No commit/push or model modification was performed.
