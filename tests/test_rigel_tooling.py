import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSPECT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else None
spec = importlib.util.spec_from_file_location("baseline", ROOT / "scripts/rigel/baseline.py")
assert spec is not None and spec.loader is not None
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class ToolingTests(unittest.TestCase):
    def run_inspect(self, *args):
        assert INSPECT is not None
        return subprocess.run([str(INSPECT), *args], capture_output=True, text=True, timeout=30)

    def test_statistics(self):
        self.assertEqual(baseline.summarize([]), {"median": None, "p95": None, "count": 0})
        self.assertEqual(baseline.summarize([5, 1, 2, 4, 3]), {"median": 3, "p95": 5, "count": 5})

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
