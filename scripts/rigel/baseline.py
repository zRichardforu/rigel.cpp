#!/usr/bin/env python3
"""Run real upstream tools. No model downloads or OS cache manipulation."""

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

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


def server_run(args, command, report):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command += ["--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--ctx-size", str(args.context),
                "--batch-size", str(args.batch), "--ubatch-size", str(args.ubatch), "--threads", str(args.threads), "--fit", "off"]
    command += ["--n-gpu-layers", "0" if args.mode == "cpu" else str(args.gpu_layers)]
    if args.mode != "cpu":
        command += ["--cpu-moe", "--moe-cache-mib", str(args.cache_mib if args.mode == "cache" else 0),
                    "--moe-cache-cpu-share", str(args.cpu_share if args.mode == "cache" else 0)]
    report["command"] = command
    log_path = args.out / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=ENV)
        try:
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
            for index in range(args.repeats + 1):
                result = request(port, "/completion", {"prompt": PROMPT, "n_predict": 128, "seed": args.seed,
                    "temperature": 0, "ignore_eos": True, "cache_prompt": False, "stream": False}, timeout=args.timeout)
                timings = result.get("timings", {})
                sample = {"phase": "first_request" if index == 0 else "warm", "timings": timings,
                          "stop_type": result.get("stop_type"), "tokens_predicted": result.get("tokens_predicted"),
                          "ttft_ms": None}
                report["samples"].append(sample)
                if timings.get("predicted_n") != 128:
                    raise RuntimeError("request did not generate exactly 128 tokens; see timings")
                if index:
                    report["decode_tps"].append(timings["predicted_per_second"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            report["process_returncode"] = proc.returncode
            report["termination"] = "harness terminates server after measurements"


def bench_run(args, command, report):
    command += ["-p", "128,512,2048", "-n", "128", "-r", str(args.repeats), "-o", "json",
                "-t", str(args.threads), "-b", str(args.batch), "-ub", str(args.ubatch), "-ngl", "0"]
    report["command"] = command
    report["seed"] = None
    report["workload"] = "upstream synthetic random tokens; no sampler or fixed text prompt; context = n_prompt + n_gen"
    with (args.out / "bench.json").open("w", encoding="utf-8") as output, (args.out / "bench.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=output, stderr=log, timeout=args.timeout, cwd=ROOT, env=ENV)
    report["process_returncode"] = result.returncode
    if result.returncode:
        raise RuntimeError(f"llama-bench exited with {result.returncode}")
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
    parser.add_argument("--mode", choices=["cpu", "experts", "cache", "bench"], default="cpu")
    parser.add_argument("--hash-model", action="store_true")
    parser.add_argument("--hardware-json", type=Path, help="optional machine/driver/power metadata supplied by operator")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--ubatch", type=int, default=128)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--cpu-share", type=float, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if min(args.repeats, args.context, args.batch, args.ubatch, args.threads, args.timeout) <= 0:
        parser.error("counts and timeout must be positive")
    if args.cache_mib < 0 or not 0 <= args.cpu_share <= 1:
        parser.error("cache MiB must be nonnegative; CPU share must be in [0,1]")
    if args.mode == "cache" and args.cache_mib == 0:
        parser.error("cache mode needs --cache-mib > 0 (tune with upstream script first)")
    args.model = args.model.resolve(strict=True)
    args.executable = args.executable.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "mode": args.mode, "status": "running", "error": None,
              "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
              "binary": fingerprint(args.executable, True), "model_files": [], "model_hash_skipped": not args.hash_model,
              "quantization": None, "seed": args.seed, "context": args.context, "batch": args.batch,
              "ubatch": args.ubatch, "threads": args.threads, "machine": platform.uname()._asdict(),
              "driver": None, "power_profile": None, "samples": [], "decode_tps": [],
              "peak_host_bytes": None, "peak_device_bytes": None, "cache_hits": None, "cache_misses": None,
              "disk_read_bytes": None, "page_faults": None, "upload_bytes": None, "download_bytes": None,
              "cold_semantics": "first request in fresh process; OS page cache uncontrolled, NOT storage-cold",
              "warm_semantics": "subsequent identical requests in same process with prompt reuse disabled",
              "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
              "environment_policy": "LLAMA_ARG_* removed from child environment; no inherited inference options"}
    try:
        report["model_files"] = [fingerprint(p.resolve(strict=True), args.hash_model) for p in [args.model, *args.shard]]
        if args.hardware_json:
            report["operator_hardware"] = json.loads(args.hardware_json.read_text(encoding="utf-8"))
        help_result = subprocess.run([str(args.executable), "--help"], capture_output=True, text=True, timeout=30, env=ENV)
        help_text = help_result.stdout + help_result.stderr
        (args.out / "help.txt").write_text(help_text, encoding="utf-8")
        needed = ["--n-prompt", "--n-gen"] if args.mode == "bench" else ["--parallel", "--ctx-size", "--fit"]
        if args.mode in ("experts", "cache"):
            needed += ["--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share"]
        if help_result.returncode or any(flag not in help_text for flag in needed):
            raise RuntimeError("installed tool --help does not support this workload; see help.txt")
        command = [str(args.executable), "-m", str(args.model)]
        if args.mode == "bench":
            bench_run(args, command, report)
        else:
            server_run(args, command, report)
        report["status"] = "ok"
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
    finally:
        report["decode_summary_tps"] = summarize(report["decode_tps"])
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
