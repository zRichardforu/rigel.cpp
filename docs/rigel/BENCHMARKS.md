# Baseline protocol

Run `scripts/rigel/baseline.py --help`. It never downloads weights or changes system cache/swap settings. Supply a real binary and model path; output must be a new directory. JSON reports and raw tool logs stay there. Use an ignored `build-rigel-results` directory to avoid committing logs, paths or weights. No prompts or generated completions are saved in report JSON; the fixed prompt's hash is recorded. Default server verbosity is retained in the raw log; inspect logs before sharing them.

Examples (adapt executable suffixes on Windows):

```sh
python scripts/rigel/baseline.py --executable build/bin/llama-bench --model /models/model.gguf --out build-rigel-results/bench --mode bench --threads 4 --repeats 5 --hash-model
python scripts/rigel/baseline.py --executable build/bin/llama-server --model /models/model.gguf --out build-rigel-results/cpu --mode cpu --threads 4 --repeats 5 --hash-model
python scripts/rigel/baseline.py --executable build/bin/llama-server --model /models/model.gguf --out build-rigel-results/experts --mode experts --gpu-layers 99 --threads 4 --repeats 5 --hash-model
python scripts/moe-cache-tune.py -- build/bin/llama-server -m /models/model.gguf -cmoe -t 4 -c 2048
python scripts/rigel/baseline.py --executable build/bin/llama-server --model /models/model.gguf --out build-rigel-results/cache --mode cache --cache-mib 1024 --cpu-share 0.5 --threads 4 --repeats 5 --hash-model
```

The last command demonstrates invocation only; 1024 MiB/0.5 are not tuning results. Use a measured safe cache size and the upstream tuner's measured runs, distinguishing replay predictions from measurements. The same server harness can benchmark a later Rigel-enabled binary; P0b has no runtime optimization mode to compare.

Server modes start the supplied native server on localhost with one slot, explicit context 2048, batch 512, microbatch 128 and threads, fit disabled, no draft model, then send the fixed text prompt with seed 1234, greedy temperature, no prompt reuse and ignore_eos. Every request must return exactly 128 predicted tokens or the run fails. First request and subsequent warm requests are recorded separately. First request is NOT a storage-cold measurement: OS page cache is uncontrolled. Model readiness includes process startup/loading and is not TTFT or isolated model-load time. The harness terminates the server after measurements; its termination return code is retained separately from workload success.

Bench mode invokes actual `llama-bench` pp128/512/2048 and tg128 with repeats and JSON output, preserving every result including per-repeat timings. It is a synthetic random-token workload with context derived by upstream, no sampler seed CLI, no fixed text prompt and no storage-cold guarantee. It must not be presented as the server acceptance scenario. The installed tool's `--help` is captured and checked; cache modes fail if the server lacks the cache flags.

`source_sha` is the harness checkout SHA, NOT proof of the binary's source. The report records the binary SHA256; retain build provenance (pristine archive SHA and CMake cache) with results. Native bench output records its build metadata. `source_dirty` records all local changes, including the supplied documents. Use separate pristine and modified builds for comparisons. Do not infer speedups from different workloads, machines, power states or model representations.

Model hashes are opt-in because large files are expensive to hash; skipped hashes remain null. For split GGUF pass each additional shard with `--shard`; the operator is responsible for a complete shard manifest. Paths are retained locally for reproducibility. Tensor quantization is not inferred from filenames; report-level quantization remains null unless sourced from actual metadata, while native raw logs/bench rows retain the loader's metadata. Add driver and power state metadata using `--hardware-json FILE`; those fields are otherwise unknown. LLAMA_ARG_* environment options are removed from child processes to avoid inherited inference settings.

TTFT, peak physical/shared host/device memory, cache hits/misses, disk physical reads, faults, transfers and isolated load time are currently uninstrumented and remain null, not zero. The harness is a reproducible throughput baseline, not proof of a strict memory envelope. Warm decode median and nearest-rank p95 are computed from measured runs; with 3-5 samples p95 is only the largest sample. Server timings retain actual prefill counts and rates. Primary quality/logit/selected-expert comparisons require dedicated real-model fixtures and remain separate from throughput.

No new performance improvement is claimed by P0a/P0b. See VALIDATION.md for actual runs and unmet gates.
