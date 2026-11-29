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
