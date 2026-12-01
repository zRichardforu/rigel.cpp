"""Read Linux counters without adding overlapping memory measurements."""

import json
import platform
import re
import subprocess
import threading
import time
from pathlib import Path


def read_text(path):
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def counters(text):
    result = {}
    for line in (text or "").splitlines():
        parts = line.replace(":", " ", 1).split()
        if len(parts) >= 2:
            try:
                value = int(parts[1])
                if value >= 0:
                    result[parts[0]] = value * (1024 if parts[2:] == ["kB"] else 1)
            except ValueError:
                pass
    return result


def pressure(text):
    result = {}
    for line in (text or "").splitlines():
        parts = line.split()
        values = {}
        for item in parts[1:]:
            try:
                key, value = item.split("=", 1)
                values[key] = int(value) if key == "total" else float(value)
            except ValueError:
                continue
        if parts and values:
            result[parts[0]] = values
    return result or None


def cgroup_snapshot(pid, proc_root=Path("/proc")):
    membership = read_text(proc_root / str(pid) / "cgroup")
    mounts = read_text(proc_root / "self/mountinfo")
    if membership is None or mounts is None:
        return None
    group = next((line[3:] for line in membership.splitlines() if line.startswith("0::")), None)
    if group is None or ".." in Path(group).parts:
        return None
    for line in mounts.splitlines():
        fields = line.split()
        if " - cgroup2 " not in line or len(fields) < 6:
            continue
        mount_root, mount = (Path(s.replace("\\040", " ").replace("\\134", "\\")) for s in fields[3:5])
        try:
            relative = Path(group).relative_to(mount_root)
        except ValueError:
            continue
        current = mount / relative
        levels = []
        while True:
            row = {"path": str(current), "mount_root": current == mount, "pressure": pressure(read_text(current / "memory.pressure")),
                   "events": counters(read_text(current / "memory.events")) or None}
            for key in ("memory.current", "memory.max", "memory.high", "memory.swap.current", "memory.swap.max"):
                text = read_text(current / key)
                value = text.strip() if text is not None else None
                row[key] = int(value) if value is not None and value.isdecimal() else None
                if key.endswith(("max", "high")):
                    row[key + ".unlimited"] = value == "max" if value is not None else None
            levels.append(row)
            if current == mount:
                break
            current = current.parent
        finite = [row["memory.max"] for row in levels if row["memory.max"] is not None]
        return {"levels": levels, "effective_limit_bytes": min(finite) if finite else None}
    return None


def snapshot(pid, proc_root=Path("/proc"), model_paths=()):
    memory = counters(read_text(proc_root / "meminfo"))
    status = counters(read_text(proc_root / str(pid) / "status"))
    rollup = counters(read_text(proc_root / str(pid) / "smaps_rollup"))
    io = counters(read_text(proc_root / str(pid) / "io"))
    stat = read_text(proc_root / str(pid) / "stat")
    faults = {"minor": None, "major": None}
    identity = None
    state = None
    mapped = None
    maps = read_text(proc_root / str(pid) / "maps")
    if maps is not None and model_paths:
        mapped = 0
        for line in maps.splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].removesuffix(" (deleted)") in model_paths:
                start, end = fields[0].split("-")
                mapped += int(end, 16) - int(start, 16)
    if stat:
        # The comm field may contain spaces and parentheses.
        fields = stat[stat.rfind(")") + 2:].split()
        try:
            faults = {"minor": int(fields[7]), "major": int(fields[9])}
            identity = int(fields[19])
            state = fields[0]
        except (IndexError, ValueError):
            pass
    swap_total, swap_free = memory.get("SwapTotal"), memory.get("SwapFree")
    return {"monotonic_seconds": time.monotonic(), "pid": pid, "start_ticks": identity, "state": state,
            "system": {"total_bytes": memory.get("MemTotal"), "available_bytes": memory.get("MemAvailable"),
                       "swap_total_bytes": swap_total,
                       "swap_used_bytes": swap_total - swap_free if swap_total is not None and swap_free is not None else None,
                       "pressure": pressure(read_text(proc_root / "pressure/memory"))},
            "process": {"virtual_bytes": status.get("VmSize"), "rss_bytes": status.get("VmRSS"),
                        "hwm_bytes": status.get("VmHWM"), "anonymous_rss_bytes": status.get("RssAnon"),
                        "file_rss_bytes": status.get("RssFile"), "shared_rss_bytes": status.get("RssShmem"),
                        "pss_bytes": rollup.get("Pss"), "anonymous_smaps_bytes": rollup.get("Anonymous"),
                        "swap_bytes": status.get("VmSwap"), "swap_pss_bytes": rollup.get("SwapPss"),
                        "locked_bytes": status.get("VmLck"), "pinned_bytes": status.get("VmPin"),
                        "mapped_weight_virtual_bytes": mapped,
                        "read_bytes": io.get("read_bytes"), "faults": faults},
            "cgroup": cgroup_snapshot(pid, proc_root)}


def violations(sample, limits):
    result = []
    system, process = sample["system"], sample["process"]
    for name, value, limit, below in (
            ("MemAvailable", system["available_bytes"], limits.get("min_available_bytes"), True),
            ("VmRSS", process["rss_bytes"], limits.get("max_rss_bytes"), False),
            ("VmSwap", process["swap_bytes"], limits.get("max_swap_bytes"), False)):
        if limit is not None:
            if value is None:
                result.append(name + " is unavailable for the configured safety limit")
            elif (below and value < limit) or (not below and value > limit):
                result.append(f"{name} safety limit exceeded: {value} bytes, limit {limit}")
    headroom = limits.get("min_cgroup_headroom_bytes")
    if headroom is not None:
        levels = (sample["cgroup"] or {}).get("levels", [])
        if not levels:
            result.append("cgroup data unavailable for the configured safety limit")
        for level in levels:
            cap, usage = level["memory.max"], level["memory.current"]
            if (level.get("memory.max.unlimited") is None and not level.get("mount_root")) or (cap is not None and usage is None):
                result.append("cgroup data unavailable for the configured safety limit at " + level["path"])
            if cap is not None and usage is not None and cap - usage < headroom:
                result.append("cgroup memory headroom safety limit exceeded at " + level["path"])
    return result


def native_log_summary(lines):
    live = {}
    peak = {}
    heaps = {}
    events = []
    allocations = []
    parse_errors = 0
    for line in lines:
        marker = "rigel_vulkan_memory "
        if line.startswith(marker):
            try:
                event = json.loads(line.split(marker, 1)[1])
                key = (event["device"], event.get("id", event["buffer"]))
                if event["event"] == "allocate":
                    live[key] = event["buffer_bytes"]
                elif event["event"] == "destroy":
                    live.pop(key, None)
                device = event["device"]
                peak[device] = max(peak.get(device, 0), sum(size for (dev, _), size in live.items() if dev == device))
                heaps[device] = event.get("memory")
                events.append(event)
            except (ValueError, KeyError, TypeError):
                parse_errors += 1
                continue
        match = re.search(r"(\S+) (model|KV|RS|compute|output) buffer size =\s*([\d.]+) MiB", line)
        if match:
            allocations.append({"buffer_type": match[1], "role": match[2], "reported_mib": float(match[3])})
    return {"vulkan_buffer_events": events or None, "peak_live_vulkan_buffer_bytes": peak or None,
            "last_vulkan_heap_snapshot": heaps or None, "ggml_allocation_messages": allocations or None,
            "event_parse_errors": parse_errors, "physical_peak_bytes": None}


class Monitor:
    def __init__(self, proc, output, limits, interval=0.2, model_paths=()):
        self.proc = proc
        self.output = output
        self.limits = limits
        self.interval = interval
        self.model_paths = tuple(str(Path(p).resolve()) for p in model_paths)
        self.stop_event = threading.Event()
        self.thread = None
        self.reason = None
        self.error = None
        self.first = None
        self.last = None
        self.peak = {}
        self.low_available = None
        self.samples = 0
        self.terminate_at = None

    def start(self):
        if platform.system() != "Linux":
            if any(value is not None for value in self.limits.values()):
                raise RuntimeError("Linux safety thresholds require Linux telemetry")
            return
        self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def sample(self):
        sample = snapshot(self.proc.pid, model_paths=self.model_paths)
        if sample["state"] in ("Z", "X", "x") or self.proc.poll() is not None:
            return
        if sample["start_ticks"] is None:
            if self.proc.poll() is None:
                raise RuntimeError("benchmark process telemetry is unavailable")
            return
        if self.first is not None and sample["start_ticks"] != self.first["start_ticks"]:
            raise RuntimeError("benchmark PID identity changed")
        self.first = self.first or sample
        self.last = sample
        self.samples += 1
        for key, value in sample["process"].items():
            if key.endswith("_bytes") and value is not None:
                self.peak[key] = max(self.peak.get(key, 0), value)
        available = sample["system"]["available_bytes"]
        if available is not None:
            self.low_available = available if self.low_available is None else min(self.low_available, available)
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample) + "\n")
        reasons = violations(sample, self.limits)
        if reasons and self.reason is None:
            self.reason = reasons
            self.terminate_at = time.monotonic()
            self.proc.terminate()

    def run(self):
        try:
            while not self.stop_event.wait(self.interval) and self.proc.poll() is None:
                self.sample()
                if self.terminate_at is not None and time.monotonic() - self.terminate_at >= 15:
                    self.proc.kill()
        except (OSError, RuntimeError, ValueError) as error:
            self.error = str(error)
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def summary(self):
        delta = {}
        if self.first and self.last:
            for key in ("read_bytes",):
                a, b = self.first["process"][key], self.last["process"][key]
                delta[key] = b - a if a is not None and b is not None and b >= a else None
            for key in ("minor", "major"):
                a, b = self.first["process"]["faults"][key], self.last["process"]["faults"][key]
                delta[key + "_faults"] = b - a if a is not None and b is not None and b >= a else None
        return {"schema_version": 1, "scope": "benchmark PID only; overlapping counters are never summed",
                "interval_seconds": self.interval, "samples": self.samples, "first": self.first, "last": self.last,
                "peak_observed_process_bytes": self.peak or None, "minimum_available_bytes": self.low_available,
                "observed_deltas": delta or None, "watchdog_limits": self.limits,
                "watchdog_triggered": self.reason, "monitor_error": self.error,
                "driver_heap_usage_bytes": None, "process_gpu_allocation_bytes": None}
