"""Checks of what the stage "evaluate" left on disk (reports/benchmarks).

Re-derives from the stored numbers: latency percentiles and frames per second from the stored
per-frame latencies, the counting totals from the per-scene rows, the speed-target sentence, and
that the chain used the detector and score threshold the stage "detect" selected. Skipped until
"train.bat evaluate" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"benchmarks{SUFFIX}"
DETECT = REPO / "models" / f"detect{SUFFIX}"
FIGURES = ["benchmark_latency", "benchmark_counting"]
FPS_TARGET, MEMORY_TARGET_MIB = 15.0, 1536          # docs/DESIGN.md section 8


@unittest.skipUnless((REPORT / "results.json").exists(), "no benchmark results yet: run 'train.bat evaluate' first")
class EvaluateArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")

    def test_full_run_report_and_figures(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", self.report, f"{name} is not shown in the report")

    def test_the_chain_used_the_selected_detector(self):
        if SUFFIX:                       # the smoke detector folder may have been rewritten since
            return
        stored = read_json(DETECT / "selected.json")
        self.assertEqual(self.r["detector"], stored["run"])
        qc_file = REPO / "models" / "qc" / "selected.json"
        if qc_file.exists() and read_json(qc_file)["detector_run"] == stored["run"]:
            qc = read_json(qc_file)
            self.assertEqual(self.r["qc"], qc, "the chain must use the settings the stage qc chose")
            self.assertEqual(self.r["thresholds"], qc["thresholds"])
        else:
            self.assertEqual(self.r["thresholds"], [stored["score_threshold"]] * len(self.r["class_names"]))

    def test_latency_figures_follow_from_the_stored_latencies(self):
        for b in self.r["speed"]:
            ms = np.asarray(b["latencies_ms"], dtype=np.float64)
            self.assertEqual(b["frames"], len(ms))
            for key, q in (("ms_p50", 50), ("ms_p95", 95), ("ms_p99", 99)):
                self.assertAlmostEqual(b[key], float(np.percentile(ms, q)), places=9)
            self.assertAlmostEqual(b["fps"], 1000.0 / float(ms.mean()), places=9)
            self.assertLessEqual(b["ms_p50"], b["ms_p95"])
            self.assertLessEqual(b["ms_p95"], b["ms_p99"])

    def test_speed_target_sentence(self):
        gpu = [b for b in self.r["speed"] if b["device"] == "cuda"]
        if not gpu:
            return
        best = max(gpu, key=lambda b: b["fps"])
        mem = max(b.get("peak_gpu_memory_mib", 0) for b in gpu)
        m = re.search(r"15 frames per second or more, \*\*(met|not met)\*\*.*?1\.5 GB or less at inference, \*\*(met|not met)\*\*",
                      self.report)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "met" if best["fps"] >= FPS_TARGET else "not met")
        self.assertEqual(m.group(2), "met" if mem <= MEMORY_TARGET_MIB else "not met")

    def test_counting_totals_add_up(self):
        c = self.r["counting"]
        scenes = c["scenes"]
        self.assertEqual(c["true_total"], sum(s["true_total"] for s in scenes))
        self.assertEqual(c["counted_total"], sum(s["counted_total"] for s in scenes))
        self.assertEqual(c["true_total"], sum(c["true_per_class"]))
        self.assertEqual(c["counted_total"], sum(c["counted_per_class"]))
        for i in range(len(self.r["class_names"])):
            self.assertEqual(c["true_per_class"][i], sum(s["true_per_class"][i] for s in scenes))
            self.assertEqual(c["counted_per_class"][i], sum(s["counted_per_class"][i] for s in scenes))
        if not SUFFIX:
            self.assertEqual(len(scenes), 4)                       # the four SortWaste test scenes

    def test_forecaster_rows_present_when_an_lstm_exists(self):
        if SUFFIX:
            return
        if (REPO / "models" / "lstm" / "selected.json").exists():
            rows = {(f["features"], f["model"]) for f in self.r["forecast"]}
            expected = {("annotations", "LSTM trained on annotations"), ("detections", "LSTM trained on annotations"),
                        ("detections", "persistence")}
            qc = self.r.get("qc")
            if qc and read_json(REPO / qc["forecaster_dir"] / "selected.json").get("features") == "detections":
                expected.add(("detections", "LSTM trained on detections"))
            self.assertEqual(rows, expected)
            windows = {f["windows"] for f in self.r["forecast"]}
            self.assertEqual(len(windows), 1, "the three rows must be scored on the same windows")


if __name__ == "__main__":
    unittest.main()
