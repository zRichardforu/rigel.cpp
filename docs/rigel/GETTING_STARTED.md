# Rigel build and run guide

This guide covers a normal llama.cpp build with the optional Rigel tools, test commands, and the optional Vulkan backend. Rigel is disabled by default. It does not configure or change inference behavior unless a separate feature explicitly documents that behavior.

## Requirements

Install Git, CMake, a C/C++17 compiler, and a build tool such as Ninja or Make. Python 3 is optional and is needed for Rigel tooling tests and Python scripts. Vulkan builds also need the Vulkan SDK and a working Vulkan driver.

Run the commands below from the repository root. They use Ninja and write generated files to `build-rigel`.

## Configure and build

Configure the standard CPU build with Rigel, tests, tools, examples, and server enabled:

```sh
cmake -S . -B build-rigel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_RIGEL=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF
```

Build the Rigel inspector and its focused tests:

```sh
cmake --build build-rigel --target rigel-inspect test-rigel-memory test-rigel-budget test-rigel-budget-native test-rigel-lifecycle test-arg-parser -j 4
```

Build the common inference tools as well:

```sh
cmake --build build-rigel --target llama-cli llama-server llama-bench llama-quantize -j 4
```

Omit targets that are not needed. To build everything enabled by the configuration, run `cmake --build build-rigel -j 4`.

On a system without Ninja, remove `-G Ninja` and use the generator installed on that system. On Windows, use a Visual Studio Developer PowerShell or configure with `-G "Visual Studio 17 2022" -A x64`; CMake's `--build` command works with that generator too. Choose `-j` based on available RAM.

## Run tests

Run all registered Rigel and argument parser tests:

```sh
ctest --test-dir build-rigel -R 'test-rigel|test-arg-parser' --output-on-failure
```

List matching tests without running them:

```sh
ctest --test-dir build-rigel -N -R 'test-rigel|test-arg-parser'
```

The lifecycle test needs a real GGUF model and is intentionally run manually:

```sh
build-rigel/bin/test-rigel-lifecycle /path/to/model.gguf
```

Use the platform's executable suffix on Windows, for example `build-rigel/bin/test-rigel-lifecycle.exe`.

## Inspect memory plans

Run the inspector with host and device measurements reported by the tool:

```sh
build-rigel/bin/rigel-inspect
```

Choose a built-in policy profile and override a device cap explicitly:

```sh
build-rigel/bin/rigel-inspect --rigel-profile discrete-4gb --rigel-vram-mib 3072
```

For a unified memory policy:

```sh
build-rigel/bin/rigel-inspect --rigel-profile apple-16gb --rigel-unified-mib 12288
```

Pass allocation estimates as JSON using `--rigel-plan PATH`. The expected schema and allocation categories are documented in [README.md](README.md). These estimates and built-in profiles are advisory. They are not measurements of a model's actual allocation, do not prove that a model fits, and are not passed to `llama-cli` or `llama-server`.

Rigel-specific inspector options are visible with:

```sh
build-rigel/bin/rigel-inspect --help
```

## Optional Vulkan build

If the Vulkan SDK and driver are installed, configure a separate build directory so CPU and Vulkan settings do not overwrite each other:

```sh
cmake -S . -B build-rigel-vulkan -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DLLAMA_BUILD_RIGEL=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-rigel-vulkan --target rigel-inspect llama-cli llama-server test-rigel-memory test-rigel-budget-native -j 4
ctest --test-dir build-rigel-vulkan -R 'test-rigel|test-arg-parser' --output-on-failure
```

This verifies compilation and focused tests only. A successful build does not certify memory limits, model compatibility, numerical quality, or performance on a GPU. See [VALIDATION.md](VALIDATION.md) and [VULKAN_SCALED_OPS.md](VULKAN_SCALED_OPS.md) for recorded checks and their limits.

## Python tooling

The test suite registers `test-rigel-tooling` when CMake finds Python. Run the scripts directly to see their required inputs:

```sh
python3 scripts/rigel/baseline.py --help
python3 scripts/rigel/numerical.py --help
python3 scripts/rigel/precision.py --help
python3 scripts/rigel/quality.py --help
python3 scripts/rigel/startup.py --help
python3 scripts/rigel/telemetry.py --help
```

These tools operate on explicit local measurements, model paths, result files, or executables. They do not download models automatically. Keep generated reports and benchmark data outside source directories, for example under `build-rigel-results/`.

## Clean reconfigure

Change CMake options by rerunning the configure command with the same build directory. To start from a clean configuration, remove only that generated build directory and configure it again:

```sh
rm -rf build-rigel
cmake -S . -B build-rigel -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_RIGEL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF
```

Do not use the cleanup command if `build-rigel` contains files you want to keep.

## Troubleshooting

- `rigel-inspect` is missing: reconfigure with `-DLLAMA_BUILD_RIGEL=ON`, then build the `rigel-inspect` target.
- No Rigel tests are listed: configure with both `-DLLAMA_BUILD_RIGEL=ON` and `-DLLAMA_BUILD_TESTS=ON`.
- Python tooling test is missing: install Python 3 and rerun CMake so it can discover the interpreter.
- Vulkan is not detected: install the Vulkan SDK and driver, then configure a fresh build directory with `-DGGML_VULKAN=ON`.
- Build fails after changing generator or compiler: use a new build directory. CMake does not support changing a build tree's generator in place.
- A measured value is unknown: leave it unknown. Do not substitute a GPU model name, product specification, or guessed capacity for a runtime measurement.

## More documentation

- [Rigel overview and estimate format](README.md)
- [Architecture and scope](ARCHITECTURE.md)
- [Validation record](VALIDATION.md)
- [Memory enforcement status](MEMORY_ENFORCEMENT.md)
- [Benchmark protocol](BENCHMARKS.md)
- [Project phases](ROADMAP.md)
