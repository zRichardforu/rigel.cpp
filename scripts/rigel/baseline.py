#!/usr/bin/env python3
"""Run real upstream tools. No model downloads or OS cache manipulation."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from telemetry import Monitor, native_log_summary, snapshot

ROOT = Path(__file__).resolve().parents[2]
PROMPT = "Explain how a lighthouse helps ships navigate at night. Use clear sentences."
ENV = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}


def fingerprint(path, enabled):
    result = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": None}
    if enabled:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result


def request(port, endpoint, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def summarize(values):
    if not values:
        return {"median": None, "p95": None, "count": 0}
    ordered = sorted(values)
    return {"median": statistics.median(values), "p95": ordered[math.ceil(len(values) * .95) - 1], "count": len(values)}


def stream_request(port, body, timeout, on_first=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    final = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            if item.get("content") and first is None:
                first = (time.monotonic() - start) * 1000
                if on_first is not None:
                    on_first()
            if item.get("stop"):
                final = item
    if final is None:
        raise RuntimeError("stream ended without a final completion event")
    return final, first


def server_run(args, command, report):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command += ["--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--ctx-size", str(args.context),
                "--batch-size", str(args.batch), "--ubatch-size", str(args.ubatch), "--threads", str(args.threads), "--fit", "off"]
    command += ["--n-gpu-layers", "0" if args.mode == "cpu" else str(args.gpu_layers)]
    command += ["--device", args.device, "--split-mode", "none", "--load-mode", args.load_mode,
                "--flash-attn", args.flash_attn, "--cache-type-k", "f16", "--cache-type-v", "f16", "--verbosity", "4"]
    command += ["--repack" if args.repack == "on" else "--no-repack"]
    if args.mode in ("experts", "cache"):
        command += ["--cpu-moe", "--moe-cache-mib", str(args.cache_mib if args.mode == "cache" else 0),
                    "--moe-cache-cpu-share", str(args.cpu_share if args.mode == "cache" else 0)]
    if args.no_warmup:
        command += ["--no-warmup"]
    report["command"] = command
    log_path = args.out / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=ENV)
        monitor = Monitor(proc, args.out / "memory.jsonl", args.safety_limits, args.telemetry_interval, [args.model, *args.shard])
        try:
            monitor.start()
            deadline = start + args.timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited during startup: {proc.returncode}")
                try:
                    request(port, "/health")
                    break
                except (OSError, ValueError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("server startup timed out")
                    time.sleep(.1)
            report["ready_seconds"] = time.monotonic() - start
            tokens = request(port, "/tokenize", {"content": args.prompt, "add_special": True})["tokens"]
            report["input_token_ids"] = tokens
            for index in range(args.repeats + 1):
                body = {"prompt": tokens, "n_predict": args.predict, "seed": args.seed,
                        "temperature": 0, "ignore_eos": True, "cache_prompt": False, "stream": args.stream}
                phase_io = {"start": snapshot(proc.pid)} if args.phase_io else {}
                def first_token():
                    if args.phase_io:
                        phase_io["first_token"] = snapshot(proc.pid)
                request_start = time.monotonic()
                result, ttft = stream_request(port, body, args.timeout, first_token) if args.stream else (request(port, "/completion", body, timeout=args.timeout), None)
                if args.phase_io:
                    phase_io["end"] = snapshot(proc.pid)
                timings = result.get("timings", {})
                sample = {"phase_io": phase_io or None, "request_start_monotonic": request_start, "request_end_monotonic": time.monotonic(),
                          "phase": "first_request" if index == 0 else "warm", "timings": timings,
                          "stop_type": result.get("stop_type"), "tokens_predicted": result.get("tokens_predicted"),
                          "ttft_ms": ttft}
                report["samples"].append(sample)
                if timings.get("predicted_n") != args.predict:
                    raise RuntimeError("request did not generate requested token count; see timings")
                if index:
                    report["decode_tps"].append(timings["predicted_per_second"])
        finally:
            monitor.stop()
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            report["process_returncode"] = proc.returncode
            report["termination"] = "harness terminates server after measurements"
            report["memory_telemetry"] = monitor.summary()
        if monitor.reason or monitor.error:
            raise RuntimeError(f"memory watchdog or monitor stopped the benchmark: {monitor.reason or monitor.error}")
    report["cache_allocations"] = []
    log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in log_lines:
        if "MoE cache size =" in line:
            device, size = line.split("MoE cache size =", 1)
            report["cache_allocations"].append({"device": device.split()[-1], "reported_mib": float(size.split()[0])})
    if args.mode == "cache" and not any(item["reported_mib"] > 0 for item in report["cache_allocations"]):
        raise RuntimeError("server did not report an active MoE cache; see server.log")
    stats = []
    for line in log_lines:
        match = re.search(r"llama_moe_cache: (.*): hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = [\d.]+%, uploaded = ([\d.]+) MiB", line)
        if match:
            stats.append({"batch_bin": match[1], "hits": int(match[2]), "misses": int(match[3]),
                          "cpu_misses": int(match[4]), "uploaded_mib_rounded": float(match[5])})
    report["cache_statistics"] = stats or None
    if stats:
        report["cache_hits"] = sum(int(row["hits"]) for row in stats)
        report["cache_misses"] = sum(int(row["misses"]) for row in stats)
        report["cache_plan_cpu_experts"] = sum(int(row["cpu_misses"]) for row in stats)
        report["cache_plan_gpu_experts"] = report["cache_hits"] + report["cache_misses"] - report["cache_plan_cpu_experts"]
    report["cache_activity_reported"] = bool(stats) and report["cache_hits"] + report["cache_misses"] > 0
    if args.mode == "cache" and not report["cache_activity_reported"]:
        raise RuntimeError("cache allocated but no positive expert cache accesses were reported; see server.log")
    exact = []
    for line in log_lines:
        match = re.search(r"rigel_moe_cache_metrics: (.*): hits = (\d+), misses = (\d+), cpu = (\d+), upload_bytes = (\d+)", line)
        if match:
            exact.append({"batch_bin": match[1], "hits": int(match[2]), "misses": int(match[3]),
                          "cpu_misses": int(match[4]), "upload_bytes": int(match[5])})
    report["exact_cache_statistics"] = exact or None
    if exact:
        report["cache_upload_bytes"] = sum(int(row["upload_bytes"]) for row in exact)


def bench_run(args, command, report):
    command += ["-p", "128,512,2048", "-n", "128", "-r", str(args.repeats), "-o", "json",
                "-t", str(args.threads), "-b", str(args.batch), "-ub", str(args.ubatch),
                "-ngl", "0" if args.device == "none" else str(args.gpu_layers),
                "--device", args.device, "--split-mode", "none", "--flash-attn", args.flash_attn]
    report["command"] = command
    report["seed"] = None
    report["workload"] = "upstream synthetic random tokens; no sampler or fixed text prompt; context = n_prompt + n_gen"
    with (args.out / "bench.json").open("w", encoding="utf-8") as output, (args.out / "bench.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=output, stderr=log, cwd=ROOT, env=ENV)
        monitor = Monitor(proc, args.out / "memory.jsonl", args.safety_limits, args.telemetry_interval, [args.model, *args.shard])
        try:
            monitor.start()
            proc.wait(timeout=args.timeout)
        finally:
            monitor.stop()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            report["memory_telemetry"] = monitor.summary()
            report["process_returncode"] = proc.returncode
    if monitor.reason or monitor.error:
        raise RuntimeError(f"memory watchdog or monitor stopped the benchmark: {monitor.reason or monitor.error}")
    if proc.returncode:
        raise RuntimeError(f"llama-bench exited with {proc.returncode}")
    report["samples"] = json.loads((args.out / "bench.json").read_text(encoding="utf-8"))
    report["prefill_summary_tps"] = {}
    for sample in report["samples"]:
        if sample["n_prompt"] == 0 and sample["n_gen"] == 128:
            report["decode_tps"].extend(sample.get("samples_ts", []))
        elif sample["n_gen"] == 0:
            report["prefill_summary_tps"][str(sample["n_prompt"])] = summarize(sample.get("samples_ts", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", default=[], help="additional shard paths for fingerprinting")
    parser.add_argument("--out", type=Path, required=True, help="new directory; existing results are never overwritten")
    parser.add_argument("--mode", choices=["cpu", "gpu", "experts", "cache", "bench"], default="cpu")
    parser.add_argument("--device", help="one exact upstream device name, e.g. Vulkan1; CPU modes default to none")
    parser.add_argument("--load-mode", choices=["mmap", "none"], default="mmap", help="server weight loading mode")
    parser.add_argument("--flash-attn", choices=["on", "off", "auto"], default="auto")
    parser.add_argument("--repack", choices=["on", "off"], default="on", help="server CPU weight repacking; off may be needed for host experts to enter the cache")
    parser.add_argument("--binary-source-revision", help="operator-supplied source revision of the tested binary; not inferred from harness checkout")
    parser.add_argument("--hash-model", action="store_true")
    parser.add_argument("--hardware-json", type=Path, help="optional machine/driver/power metadata supplied by operator")
    parser.add_argument("--repeats", type=int, default=5, help="warm requests after the first request; zero permits a guarded fresh-process pilot")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--ubatch", type=int, default=128)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--cpu-share", type=float, default=0)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--predict", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--no-warmup", action="store_true", help="disable native server warmup explicitly")
    parser.add_argument("--phase-io", action="store_true", help="sample PID counters before request, first content and completion")
    parser.add_argument("--stream", action="store_true", help="measure client time to first nonempty SSE content")
    parser.add_argument("--telemetry-interval", type=float, default=0.2, help="Linux sampling interval in seconds")
    parser.add_argument("--min-available-mib", type=int, help="stop below this system MemAvailable")
    parser.add_argument("--max-rss-mib", type=int, help="stop above this benchmark-process VmRSS")
    parser.add_argument("--max-swap-mib", type=int, help="stop above this benchmark-process VmSwap")
    parser.add_argument("--min-cgroup-headroom-mib", type=int, help="stop below this headroom at any finite cgroup ancestor")
    args = parser.parse_args()
    if args.mode == "bench" and (args.repeats == 0 or args.predict != 128 or args.prompt != PROMPT):
        parser.error("bench needs positive repeats; prompt and predict overrides are server-only")
    if args.phase_io and (not args.stream or args.mode == "bench"):
        parser.error("phase I/O requires streaming server mode")
    if args.mode == "bench" and args.no_warmup:
        parser.error("no-warmup is server-only")
    if args.mode == "bench" and args.stream:
        parser.error("streaming TTFT is available only in server modes")
    if not math.isfinite(args.telemetry_interval) or not 0.05 <= args.telemetry_interval <= 60:
        parser.error("telemetry interval must be in [0.05,60] seconds")
    thresholds = (args.min_available_mib, args.max_rss_mib, args.max_swap_mib, args.min_cgroup_headroom_mib)
    if any(value is not None and value < 0 for value in thresholds):
        parser.error("memory safety thresholds must be nonnegative")
    args.safety_limits = dict(zip(("min_available_bytes", "max_rss_bytes", "max_swap_bytes", "min_cgroup_headroom_bytes"),
                                 (value * 1024**2 if value is not None else None for value in thresholds)))
    if args.repeats < 0 or min(args.predict, args.context, args.batch, args.ubatch, args.threads, args.timeout) <= 0:
        parser.error("counts and timeout must be positive")
    if args.cache_mib < 0 or not 0 <= args.cpu_share <= 1:
        parser.error("cache MiB must be nonnegative; CPU share must be in [0,1]")
    if args.mode == "cache" and args.cache_mib == 0:
        parser.error("cache mode needs --cache-mib > 0 (tune with upstream script first)")
    if args.mode in ("gpu", "experts", "cache") and args.device in (None, "none"):
        parser.error("GPU server modes require --device with one explicit device name")
    args.device = args.device or "none"
    if any(char in args.device for char in ",/;") or not args.device.strip():
        parser.error("select exactly one device; multi-device scheduling is outside this baseline")
    if args.mode == "cpu" and args.device != "none":
        parser.error("CPU mode requires --device none")
    args.model = args.model.resolve(strict=True)
    args.executable = args.executable.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 3, "mode": args.mode, "status": "running", "error": None,
              "memory_telemetry": None,
              "stream": args.stream, "cache_statistics": None,
              "exact_cache_statistics": None, "cache_plan_cpu_experts": None, "cache_plan_gpu_experts": None,
              "cache_upload_bytes": None,
              "cpu_kernel_dispatches": None, "gpu_kernel_dispatches": None,
              "binary_source_revision": args.binary_source_revision,
              "binary_source_revision_source": "operator" if args.binary_source_revision else None,
              "device": args.device, "split_mode": "none", "flash_attn": args.flash_attn,
              "backend_environment": {key: value for key, value in ENV.items()
                                      if key.startswith(("GGML_", "VK_", "MESA_", "LLAMA_RIGEL_")) or key in ("DRI_PRIME", "LLAMA_MOE_CACHE_TRACE")},
              "load_mode": args.load_mode if args.mode != "bench" else None,
              "server_verbosity": 4 if args.mode != "bench" else None,
              "repack": args.repack if args.mode != "bench" else None,
              "kv_type_k": "f16" if args.mode != "bench" else None,
              "kv_type_v": "f16" if args.mode != "bench" else None,
              "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
              "binary": fingerprint(args.executable, True), "model_files": [], "model_hash_skipped": not args.hash_model,
              "quantization": None, "seed": args.seed, "context": args.context if args.mode != "bench" else None, "batch": args.batch,
              "ubatch": args.ubatch, "threads": args.threads, "machine": platform.uname()._asdict(),
              "driver": None, "power_profile": None, "samples": [], "decode_tps": [],
              "peak_host_bytes": None, "peak_device_bytes": None, "cache_hits": None, "cache_misses": None,
              "cache_allocations": None,
              "cache_activity_reported": None,
              "disk_read_bytes": None, "page_faults": None, "upload_bytes": None, "download_bytes": None,
              "cold_semantics": "first request in fresh process; OS page cache uncontrolled, NOT storage-cold",
              "warm_semantics": "subsequent identical requests in same process with prompt reuse disabled",
              "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest() if args.mode != "bench" else None,
              "environment_policy": "LLAMA_ARG_* removed; backend overrides retained and recorded"}
    try:
        report["model_files"] = [fingerprint(p.resolve(strict=True), args.hash_model) for p in [args.model, *args.shard]]
        if args.hardware_json:
            report["operator_hardware"] = json.loads(args.hardware_json.read_text(encoding="utf-8"))
        help_result = subprocess.run([str(args.executable), "--help"], capture_output=True, text=True, timeout=30, env=ENV)
        help_text = help_result.stdout + help_result.stderr
        (args.out / "help.txt").write_text(help_text, encoding="utf-8")
        needed = ["--n-prompt", "--n-gen"] if args.mode == "bench" else ["--parallel", "--ctx-size", "--fit"]
        needed += ["--device", "--split-mode", "--flash-attn"]
        if args.mode != "bench":
            needed += ["--load-mode", "--cache-type-k", "--cache-type-v", "--verbosity", "--no-repack"]
        if args.mode in ("experts", "cache"):
            needed += ["--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share"]
        if help_result.returncode or any(flag not in help_text for flag in needed):
            raise RuntimeError("installed tool --help does not support this workload; see help.txt")
        devices = subprocess.run([str(args.executable), "--list-devices"], capture_output=True, text=True, timeout=30, env=ENV)
        device_text = devices.stdout + devices.stderr
        (args.out / "devices.txt").write_text(device_text, encoding="utf-8")
        if args.device != "none" and (devices.returncode or not any(
                line.strip().startswith(args.device + ":") for line in device_text.splitlines())):
            raise RuntimeError(f"requested device {args.device} is unavailable; see devices.txt")
        command = [str(args.executable), "-m", str(args.model)]
        if args.mode == "bench":
            bench_run(args, command, report)
        else:
            server_run(args, command, report)
        report["status"] = "ok"
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        memory = report["memory_telemetry"] or {}
        reason = memory.get("watchdog_triggered") or memory.get("monitor_error")
        if reason:
            report["error"] += f"; memory monitor: {reason}"
    finally:
        report["decode_summary_tps"] = summarize(report["decode_tps"])
        native_log = args.out / ("bench.log" if args.mode == "bench" else "server.log")
        report["native_memory"] = native_log_summary(native_log.read_text(encoding="utf-8", errors="replace").splitlines()) if native_log.exists() else None
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
