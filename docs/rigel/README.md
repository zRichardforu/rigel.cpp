# Rigel P0 tools

For end-to-end configure, build, test, inspector, and Vulkan commands, see [GETTING_STARTED.md](GETTING_STARTED.md).

Use C++17 and the upstream toolchain. No new third-party dependency is required. Python is optional for tooling tests and benchmarks.

```sh
cmake -S . -B build -DLLAMA_BUILD_RIGEL=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target rigel-inspect test-rigel-memory test-arg-parser
ctest --test-dir build -R 'test-rigel|test-arg-parser' --output-on-failure
build/bin/rigel-inspect
build/bin/rigel-inspect --rigel-profile discrete-4gb --rigel-vram-mib 3072
build/bin/rigel-inspect --rigel-profile apple-16gb --rigel-unified-mib 12288
```

Output is JSON schema 1 in bytes, with capability source, limits, reservations, reasons and nullable cache upper bound. It is advisory and never changes a running model. No model argument is needed. The inspector does not yet inspect GGUF metadata; `model_metadata` is null. `--rigel-plan FILE` supplies allocation estimates. Existing model, context, placement and cache options are not used to estimate a graph by this tool; use upstream `llama-fit-params` for model-aware estimates. Rigel arguments are not accepted by llama-cli or llama-server.

Profiles are compiled, versioned policies in `src/rigel/memory.cpp`:

| Profile v1 | Cap | Policy reserve |
| --- | --- | --- |
| discrete-2gb | device 2048 MiB; host 12288 MiB process envelope | device 512 MiB |
| discrete-4gb | device 4096 MiB; host 12288 MiB process envelope | device 512 MiB |
| apple-8gb | one shared 8192 MiB pool | 2048 MiB |
| apple-16gb | one shared 16384 MiB pool | 4096 MiB |
| apple-24gb | one shared 24576 MiB pool | 4096 MiB |
| cpu-only | host availability if measured, otherwise unknown | 2048 MiB |

These are initial policies, not tested hardware certifications. In particular the 12 GiB host envelope must be overridden on an 8 GiB host; observed availability clamps it when trustworthy. Device reserve and shared OS reserve are included in the cap, not added to it. Explicit `--rigel-vram-mib`, `--rigel-host-mib`, and `--rigel-unified-mib` replace profile caps, then observed availability clamps the result. Unified policy rejects separate host/device budgets. No argument order causes a profile to overwrite an explicit cap. Policy reserve cannot be removed by overriding a cap.

Allocation estimate format (numbers below demonstrate the schema; they are NOT model measurements):

```json
{
  "schema_version": 1,
  "metadata": [{"domain": "host", "bytes": null, "alignment": 64}],
  "weights": [{"domain": "device", "bytes": null, "alignment": 256}],
  "state": [{"domain": "device", "bytes": null, "alignment": 256}],
  "kv": [{"domain": "device", "bytes": null, "alignment": 256}],
  "compute": [{"domain": "device", "bytes": null, "alignment": 256}],
  "staging": [{"domain": "host_pinned", "bytes": null, "alignment": 4096}]
}
```

Each role is a nonempty array; split it across domains as needed. Allowed domains: host, host_pinned, file_mapped, device, unified. Count each physical allocation once. Enter exact tensor/buffer byte sizes including quantization layout and overhead; use each backend buffer's actual alignment. The returned cache upper bound is MiB-aligned but does not prove that cache slot layouts, graph allocations or individual allocation limits fit. Do not feed it automatically to `--moe-cache-mib`. Use the upstream tuner and real allocation telemetry first.

See UPSTREAM.md for audited seams, BENCHMARKS.md for real workload commands, VALIDATION.md for run results, and ROADMAP.md for remaining gates.

Linux Vulkan migration and P0c benchmark preparation are documented in [P0C.md](P0C.md). Both discrete and unified devices now have independent validation records; the approved Huihui Qwen target baseline has passed the execution gate; strict physical enforcement and sharded integration remain open. [P1A.md](P1A.md) records telemetry and the disabled-by-default scaled-operation prototype with its OPEN full-model numerical gate.
