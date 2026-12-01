import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from typing import Any
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/rigel"))
INSPECT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
spec = importlib.util.spec_from_file_location("baseline", ROOT / "scripts/rigel/baseline.py")
assert spec is not None and spec.loader is not None
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
telemetry = sys.modules[baseline.Monitor.__module__]


class ToolingTests(unittest.TestCase):
    def run_inspect(self, *args):
        assert INSPECT is not None
        return subprocess.run([str(INSPECT), *args], capture_output=True, text=True, timeout=30)

    def test_statistics(self):
        self.assertEqual(baseline.summarize([]), {"median": None, "p95": None, "count": 0})
        self.assertEqual(baseline.summarize([5, 1, 2, 4, 3]), {"median": 3, "p95": 5, "count": 5})

    def test_linux_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            (proc / "123").mkdir(parents=True)
            (proc / "self").mkdir()
            (proc / "pressure").mkdir()
            group = root / "cgroup"
            (group / "leaf").mkdir(parents=True)
            (group / "memory.max").write_text("4096")
            (group / "memory.current").write_text("3900")
            (group / "leaf/memory.max").write_text("max")
            (group / "leaf/memory.current").write_text("100")
            (proc / "123/cgroup").write_text("0::/leaf\n")
            (proc / "self/mountinfo").write_text(f"1 0 0:1 / {group} ro - cgroup2 cgroup rw\n")
            (proc / "meminfo").write_text("MemTotal: 4096 kB\nMemAvailable: 1234 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB\n")
            (proc / "123/status").write_text("VmSize: 1000 kB\nVmRSS: 100 kB\nVmHWM: 120 kB\nRssAnon: 60 kB\nRssFile: 40 kB\nVmSwap: 0 kB\n")
            (proc / "123/smaps_rollup").write_text("Pss: 70 kB\n")
            (proc / "123/io").write_text("read_bytes: 4096\n")
            fields = ["0"] * 20
            fields[0], fields[7], fields[9], fields[19] = "R", "11", "3", "99"
            (proc / "123/stat").write_text("123 (name ) with spaces) " + " ".join(fields))
            (proc / "pressure/memory").write_text("some avg10=0.12 avg60=0.01 avg300=0.00 total=123\n")
            sample = telemetry.snapshot(123, proc)
            self.assertEqual(sample["process"]["rss_bytes"], 100 * 1024)
            self.assertEqual(sample["process"]["pss_bytes"], 70 * 1024)
            self.assertEqual(sample["process"]["faults"], {"minor": 11, "major": 3})
            self.assertEqual(sample["process"]["read_bytes"], 4096)
            self.assertEqual(sample["system"]["swap_used_bytes"], 1024 * 1024)
            self.assertEqual(sample["system"]["pressure"]["some"]["total"], 123)
            self.assertEqual(sample["cgroup"]["effective_limit_bytes"], 4096)
            self.assertTrue(telemetry.violations(sample, {"min_cgroup_headroom_bytes": 256}))
            self.assertFalse(telemetry.violations(sample, {"max_rss_bytes": 100 * 1024}))
            self.assertTrue(telemetry.violations(sample, {"max_rss_bytes": 99 * 1024}))
            (proc / "123/status").unlink()
            self.assertIsNone(telemetry.snapshot(123, proc)["process"]["rss_bytes"])
            self.assertTrue(telemetry.violations(telemetry.snapshot(123, proc), {"max_rss_bytes": 1}))

    def test_numerical_metrics(self):
        try:
            np = importlib.import_module("numpy")
        except ImportError:
            self.skipTest("optional numerical tool requires NumPy")
        numerical = importlib.import_module("numerical")
        a = np.array([3, 2, 1], dtype=np.float32)
        b = np.array([3, 1, 2], dtype=np.float32)
        metrics = numerical.compare(a, b)
        self.assertEqual(metrics["max_abs_error"], 1)
        self.assertAlmostEqual(metrics["relative_l2_squared"], 2/14)
        self.assertTrue(metrics["argmax_equal"])
        self.assertFalse(metrics["top10_order_equal"])
        self.assertFalse(metrics["bitwise_equal"])
        for invalid in (np.array([]), np.array([np.nan, 1, 2]), np.zeros(2)):
            with self.assertRaises(ValueError):
                numerical.compare(a, invalid)

    def test_monitor_ignores_exited_process(self):
        proc = Mock(pid=123)
        proc.poll.return_value = None
        monitor = telemetry.Monitor(proc, Path("unused"), {"max_rss_bytes": 1})
        with patch.object(telemetry, "snapshot", return_value={"state": "Z"}):
            monitor.sample()
        self.assertEqual(monitor.samples, 0)
        self.assertIsNone(monitor.reason)
        proc.terminate.assert_not_called()

    def test_native_allocation_identity(self):
        events = [{"device": "Vulkan1", "buffer": "reused-handle", "id": identity, "event": event,
                   "buffer_bytes": size, "memory": None}
                  for identity, event, size in [(1, "allocate", 8), (2, "allocate", 16), (1, "destroy", 8), (2, "destroy", 16)]]
        lines = ["rigel_vulkan_memory " + json.dumps(event) for event in events]
        lines.append("rigel_vulkan_memory invalid")
        report = telemetry.native_log_summary(lines)
        self.assertEqual(report["peak_live_vulkan_buffer_bytes"], {"Vulkan1": 24})
        self.assertEqual(report["event_parse_errors"], 1)
        self.assertIsNone(report["physical_peak_bytes"])

    def test_baseline_device_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "result"
            command = [sys.executable, str(ROOT / "scripts/rigel/baseline.py"),
                       "--executable", str(INSPECT), "--model", __file__, "--out", str(out), "--threads", "1"]
            for options, error in [(["--mode", "gpu"], "require --device"),
                                   (["--mode", "experts"], "require --device"),
                                   (["--mode", "cpu", "--device", "Vulkan1"], "CPU mode requires"),
                                   (["--mode", "bench", "--device", "Vulkan0,Vulkan1"], "exactly one device")]:
                with self.subTest(options=options):
                    result = subprocess.run(command + options, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(error, result.stderr)
                    self.assertFalse(out.exists())

    def test_probe(self):
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertTrue(data["advisory"])
        self.assertIsNone(data["plan"])
        self.assertFalse(data["fit_guaranteed"])

    def test_unknown_and_overrides(self):
        result = self.run_inspect("--rigel-profile", "discrete-4gb", "--rigel-vram-mib", "2048")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)["plan"]
        self.assertEqual(data["device"]["limit_bytes"], 2048 * 1024**2)
        self.assertIsNone(data["cache_upper_bound_bytes"])
        for args in [("--rigel-profile", "apple-8gb", "--rigel-host-mib", "1"),
                     ("--rigel-profile", "typo"), ("--rigel-host-mib", "1"),
                     ("--rigel-profile", "cpu-only", "--rigel-host-mib", "-1")]:
            self.assertNotEqual(self.run_inspect(*args).returncode, 0)

    def test_estimates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            data: dict[str, Any] = {role: [{"domain": "device", "bytes": 1, "alignment": 256}]
                    for role in ["metadata", "weights", "state", "kv", "compute", "staging"]}
            data["schema_version"] = 1
            path.write_text(json.dumps(data), encoding="utf-8")
            result = self.run_inspect("--rigel-profile", "discrete-4gb", "--rigel-plan", str(path))
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)["plan"]
            self.assertEqual(plan["device"]["reserved_bytes"], 512 * 1024**2 + 6 * 256)
            data["weights"][0]["bytes"] = -1
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertNotEqual(self.run_inspect("--rigel-profile", "cpu-only", "--rigel-plan", str(path)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
