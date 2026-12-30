import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "qps_summary.py"
RESULT = {
    "duration": 10,
    "completed": 5,
    "request_throughput": 0.5,
    "output_throughput": 64,
    "median_ttft_ms": 10,
    "p99_ttft_ms": 15,
    "median_tpot_ms": 2,
    "p99_tpot_ms": 3,
    "p99_itl_ms": 4,
}


class QpsSummaryTests(unittest.TestCase):
    def summarize(self, *paths):
        with tempfile.TemporaryDirectory() as tmp:
            for path in paths:
                result = Path(tmp) / path
                result.parent.mkdir(parents=True, exist_ok=True)
                result.write_text(json.dumps(RESULT))
            return subprocess.run(
                [sys.executable, SCRIPT, *paths], cwd=tmp, capture_output=True, text=True
            )

    def test_rate_and_concurrency_come_from_the_filename(self):
        for path, expected in [
            ("qps0.5.json", "qps=0.5"),
            ("c4.json", "c=4"),
            ("runs/c8/qps2.json", "qps=2"),
            ("runs/qps8/pegainfer-c4-seed42.json", "c=4"),
            ("vllm-c8-random-qps0.25-seed42.json", "qps=0.25"),
        ]:
            with self.subTest(path=path):
                result = self.summarize(path)
                self.assertEqual(result.returncode, 0, result.stderr)
                point = result.stdout.split(" dur=")[0].split(maxsplit=1)[1]
                self.assertEqual(point.replace(" ", ""), expected)

    def test_sweep_results_sort_numerically(self):
        result = self.summarize(
            "vllm-in1024-out128-qps10-seed42.json",
            "vllm-in1024-out128-qps2-seed42.json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [line.split()[:3] for line in result.stdout.splitlines()],
            [["vllm", "qps=", "2"], ["vllm", "qps=", "10"]],
        )

    def test_missing_marker_names_the_file(self):
        for path in ["unknown.json", "runs/c8/unknown.json"]:
            with self.subTest(path=path):
                result = self.summarize(path)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("unknown.json", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
