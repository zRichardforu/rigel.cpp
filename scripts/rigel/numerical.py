#!/usr/bin/env python3
"""Compare fixed teacher-forced sequences using the opt-in debug driver."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np

from baseline import fingerprint
from telemetry import Monitor


def log_softmax(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("finite nonempty logit vector required")
    shifted = values - np.max(values)
    return shifted - np.log(np.exp(shifted).sum())


def likelihood(values, target):
    logp = log_softmax(values)
    if not 0 <= target < len(logp):
        raise ValueError("target outside vocabulary")
    return float(-logp[target])


def compare(reference, candidate):
    if reference.ndim != 1 or reference.size == 0 or reference.shape != candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("logits must have matching shapes and finite values")
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    difference = b - a
    loga, logb = log_softmax(a), log_softmax(b)
    pa, pb = np.exp(loga), np.exp(logb)
    energy = float(np.sum(a*a))
    top_a = np.argsort(-a, kind="stable")[:10].tolist()
    top_b = np.argsort(-b, kind="stable")[:10].tolist()
    return {"max_abs_error": float(np.max(np.abs(difference))),
            "abs_error_percentiles": dict(zip(["p50", "p90", "p99", "p100"], np.percentile(np.abs(difference), [50, 90, 99, 100]).tolist())),
            "kl_reference_to_candidate": float(np.sum(pa*(loga-logb))),
            "top10_reference_mass": float(pa[top_a].sum()),
            "candidate_mass_on_reference_top10": float(pb[top_a].sum()),
            "top10_probability_mass_overlap": float(np.minimum(pa[top_a], pb[top_a]).sum()),
            "relative_l2_squared": float(np.sum(difference*difference)/energy) if energy else None,
            "bitwise_equal": reference.tobytes() == candidate.tobytes(),
            "argmax_equal": top_a[0] == top_b[0], "top10_reference": top_a, "top10_candidate": top_b,
            "top10_set_overlap": len(set(top_a) & set(top_b)), "top10_order_equal": top_a == top_b}


def linked_libraries(executable):
    try:
        result = subprocess.run(["ldd", str(executable)], capture_output=True, text=True, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    paths = re.findall(r"lib(?:ggml|llama)[^ ]* => (.+?) \(", result.stdout)
    return [fingerprint(Path(path).resolve(strict=True), True) for path in sorted(set(paths))]


def read_sequence(directory):
    rows = [json.loads(line) for line in (directory / "sequence.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("empty numerical sequence")
    return [(row, np.fromfile(directory / row["file"], dtype=np.float32)) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pristine", type=Path, required=True, help="same diagnostic source linked to pinned pristine libraries")
    parser.add_argument("--rigel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--prefill", type=int, required=True)
    parser.add_argument("--fusion", choices=["default", "off"], default="default")
    parser.add_argument("--observe", help="explicit full-match tensor filter; absent means no observer")
    parser.add_argument("--audit-layer", type=int, help="intrusive cache readback audit for one explicit layer")
    parser.add_argument("--routers", action="store_true", help="observe canonical top-k tensors, separately from callback-free runs")
    parser.add_argument("--cases", default="A,B,C,D,E,F,CPU")
    parser.add_argument("--device", default="Vulkan1")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--host-cache-mib", type=int, default=256)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--ubatch", type=int, default=128)
    parser.add_argument("--flash-attn", choices=("on", "off"), default="off")
    parser.add_argument("--cpu-share", type=float, default=.95)
    parser.add_argument("--source-workers", type=int, default=0)
    parser.add_argument("--source-trace", action="store_true")
    args = parser.parse_args()
    if args.prefill < 1 or args.threads < 1 or args.cache_mib < 0 or args.host_cache_mib < 1 or args.batch < 1 or args.ubatch < 1 or not 0 <= args.cpu_share <= 1 or not 0 <= args.source_workers <= 8:
        parser.error("counts must be positive")
    configurations = {"A": (True, False, None), "B": (False, False, None), "C": (False, True, None),
                      "D": (False, True, 0), "E": (False, True, .5), "F": (False, True, .95), "CPU": (False, False, None), "CPU-MMAP": (False, False, None), "CPU-READ": (False, False, None), "HYBRID": (False, False, args.cpu_share), "HYBRID-MMAP": (False, False, args.cpu_share), "HYBRID-READ": (False, False, args.cpu_share)}
    cases = args.cases.split(",")
    if any(case in ("CPU-MMAP", "CPU-READ") for case in cases) and cases[0] != "CPU":
        parser.error("storage CPU cases require the standard CPU reference first")
    if any(case in ("HYBRID-MMAP", "HYBRID-READ") for case in cases) and cases[0] != "HYBRID":
        parser.error("hybrid source cases require HYBRID reference first")
    if any(case not in configurations for case in cases) or cases[0] not in ("A", "B", "C", "CPU", "HYBRID"):
        parser.error("cases must start with an uncached reference A, B, C or CPU")
    args.out.mkdir(parents=True, exist_ok=False)
    args.model = args.model.resolve(strict=True)
    report = {"model": fingerprint(args.model, True), "fusion": args.fusion,
              "observer": {"tensor_filter": args.observe, "routers": args.routers, "cache_audit_layer": args.audit_layer}, "runs": [],
              "acceptance": "not established; cross-backend differences require matched diagnostics", "status": "running"}
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_", "RIGEL_DEBUG_", "LLAMA_RIGEL_", "VK_", "MESA_"))
             and k not in ("DRI_PRIME", "LD_LIBRARY_PATH", "LLAMA_MOE_CACHE_TRACE")}
    references = {}
    try:
        for prompt_index, prompt in enumerate(args.prompt):
            for case in cases:
                pristine, enabled, share = configurations[case]
                directory = args.out / f"prompt-{prompt_index}-{case}"
                directory.mkdir()
                executable = (args.pristine if pristine else args.rigel).resolve(strict=True)
                env = clean.copy()
                env.update(RIGEL_DEBUG_SEQUENCE_DIR=str(directory / "sequence"), RIGEL_DEBUG_PREFILL_TOKENS=str(args.prefill), LLAMA_RIGEL_CACHE_METRICS="1")
                if args.audit_layer is not None and share is not None:
                    if args.audit_layer < 0:
                        raise ValueError("audit layer must be nonnegative")
                    env["LLAMA_RIGEL_CACHE_AUDIT_LAYER"] = str(args.audit_layer)
                if case.startswith("CPU"):
                    env["GGML_RIGEL_MMAP_PREFETCH"] = "0"
                if case.startswith("HYBRID"):
                    env.update(GGML_RIGEL_MMAP_PREFETCH="0", GGML_RIGEL_MEMORY_MODE="enforced", GGML_RIGEL_HOST_MIB="11264")
                    env["GGML_RIGEL_" + args.device.upper() + "_MIB"] = "3584"
                if case in ("CPU-MMAP", "CPU-READ", "HYBRID-MMAP", "HYBRID-READ"):
                    if case.startswith("HYBRID"):
                        env["GGML_RIGEL_EXPERT_HYBRID"] = "1"
                    env.update(GGML_RIGEL_EXPERT_SOURCE="mmap" if case.endswith("MMAP") else "read",
                               GGML_RIGEL_EXPERT_MODEL_SHA256=report["model"]["sha256"],
                               GGML_RIGEL_EXPERT_CACHE_MIB=str(args.host_cache_mib), GGML_RIGEL_MEMORY_MODE="enforced", GGML_RIGEL_HOST_MIB="11264")
                if case.endswith("READ"):
                    env["GGML_RIGEL_EXPERT_WORKERS"] = str(args.source_workers)
                if args.source_trace and case in ("CPU-MMAP", "CPU-READ", "HYBRID-MMAP", "HYBRID-READ"):
                    env["GGML_RIGEL_EXPERT_TRACE"] = str(directory / "expert-source.trace")
                if enabled:
                    env["GGML_VK_RIGEL_SCALED_MATMUL"] = "1"
                if args.fusion == "off":
                    env["GGML_VK_DISABLE_FUSION"] = "1"
                if args.observe:
                    env.update(RIGEL_DEBUG_TENSOR_DIR=str(directory / "tensors"), RIGEL_DEBUG_TENSOR_FILTER=args.observe)
                if args.routers:
                    env["RIGEL_DEBUG_MOE_TRACE"] = str(directory / "experts.jsonl")
                command = [str(executable), "-m", str(args.model), "--device", "none" if case.startswith("CPU") else args.device,
                           "--split-mode", "none", "-ngl", "0" if case.startswith("CPU") else "99", "-c", "2048", "-b", str(args.batch), "-ub", str(args.ubatch),
                           "-t", str(args.threads), "--fit", "off", "--no-repack", "-fa", args.flash_attn, "--no-warmup", "--save-logits",
                           "-lm", "mmap", "-p", prompt, "--verbosity", "4", "--cpu-moe", "--moe-cache-mib", str(args.cache_mib if share is not None else 0),
                           "--moe-cache-cpu-share", str(share or 0)]
                row: dict[str, Any] = {"case": case, "prompt_index": prompt_index, "command": command, "binary": fingerprint(executable, True), "linked_libraries": linked_libraries(executable),
                       "environment": {k: v for k, v in env.items() if k.startswith(("GGML_", "RIGEL_", "LLAMA_RIGEL_"))}}
                report["runs"].append(row)
                print(f"Starting prompt {prompt_index} case {case}", flush=True)
                with (directory / "debug.log").open("w") as log:
                    proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                    monitor = Monitor(proc, directory / "memory.jsonl", {"min_available_bytes": 1024**3,
                                      "max_rss_bytes": 11264*1024**2, "max_swap_bytes": 256*1024**2}, model_paths=[args.model])
                    try:
                        monitor.start()
                        proc.wait(timeout=300)
                    finally:
                        monitor.stop()
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                        row.update(exit_code=proc.returncode, memory=monitor.summary())
                if proc.returncode or monitor.reason or monitor.error:
                    raise RuntimeError(f"numerical run failed: {directory}")
                sequence = read_sequence(directory / "sequence")
                if case == cases[0]:
                    references[prompt_index] = sequence
                reference = references[prompt_index]
                if len(sequence) != len(reference):
                    raise ValueError("different sequence lengths")
                row["comparisons"] = []
                losses, reference_losses = [], []
                for (metadata, values), (expected, baseline) in zip(sequence, reference):
                    if metadata != expected or values.size != metadata["vocab_size"]:
                        raise ValueError("different token sequence or output geometry")
                    comparison = {"token_position": metadata["token_position"], **compare(baseline, values)}
                    next_position = metadata["token_position"] + 1
                    if next_position < len(metadata["tokens"]):
                        target = metadata["tokens"][next_position]
                        losses.append(likelihood(values, target))
                        reference_losses.append(likelihood(baseline, target))
                        comparison.update(target_token=target, nll=losses[-1], reference_nll=reference_losses[-1])
                    row["comparisons"].append(comparison)
                mean_nll = float(np.mean(losses)) if losses else None
                row["likelihood"] = {"scored_tokens": len(losses), "nll_sum": sum(losses), "mean_nll": mean_nll,
                                     "perplexity": float(np.exp(mean_nll)) if mean_nll is not None and mean_nll < 709 else None,
                                     "mean_nll_delta": float(np.mean(np.array(losses)-reference_losses)) if losses else None}

                if case in ("B", "C") and cases[0] == "A" and not all(item["bitwise_equal"] for item in row["comparisons"]):
                    raise RuntimeError("uncached Rigel logits differ from matched pristine reference")
                if case in ("CPU-MMAP", "CPU-READ", "HYBRID-MMAP", "HYBRID-READ"):
                    if not all(item["bitwise_equal"] for item in row["comparisons"]):
                        raise RuntimeError("storage logits differ from matched native reference")
                    text = (directory / "debug.log").read_text(errors="replace")
                    summaries = re.findall(r"rigel_expert_source_summary .*operations=(\d+)", text)
                    if not summaries or not any(int(n) > 0 for n in summaries):
                        raise RuntimeError("storage source did not execute real expert operations")
                row["cache_statistics"] = [line for line in (directory / "debug.log").read_text(errors="replace").splitlines()
                                           if re.search(r"(llama_moe_cache|rigel_moe_cache_metrics): .*hits =", line)]
                print(case, max(x["max_abs_error"] for x in row["comparisons"]), flush=True)
                (args.out / "report.json").write_text(json.dumps(report, indent=2))
        report["status"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report.update(status="failed", error=str(error))
    finally:
        (args.out / "report.json").write_text(json.dumps(report, indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
