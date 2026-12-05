"""Checks of what the stage "detect" left on disk.

The report of week 5 states which epoch and which detector were selected, which score threshold the
quality control uses and whether the acceptance targets are met. Each of these is re-derived here
from the files of the run (metrics.csv of each detector, results.json, selected.json, the source of
the stage), so a rerun that no longer supports a sentence fails a test. Skipped until
"train.bat detect" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import math
import os
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_csv, read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"detect{SUFFIX}"
EXP = REPO / "experiments" / f"detect{SUFFIX}"
MODELS = REPO / "models" / f"detect{SUFFIX}"
FIGURES = ["detect_curves", "detect_per_class_ap", "detect_pr_curves", "detect_purity"]
MAP_TARGET, PURITY_TARGET = 0.45, 8.0          # docs/DESIGN.md section 8


def finite(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


@unittest.skipUnless((REPORT / "results.json").exists(), "no detection results yet: run 'train.bat detect' first")
class DetectArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "DETECT_REPORT.md").read_text(encoding="utf-8")

    def test_full_run_report_and_figures(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", self.report, f"{name} is not shown in the report")
        for sample in self.r["samples"]:
            if not withheld(REPORT / sample):
                self.assertTrue((REPORT / sample).exists(), sample)

    def test_epoch_kept_is_the_best_validation_epoch(self):
        for name, run in self.r["runs"].items():
            self.assertEqual(run["status"], "finished", name)
            history = read_csv(EXP / name / "metrics.csv")
            self.assertEqual(len(history), run["epochs_run"], name)
            evaluated = [(int(h["epoch"]), float(h["val_map50_95"])) for h in history if h["val_map50_95"] not in ("", None)]
            self.assertTrue(evaluated, f"{name}: no validation epoch")
            best_value = max(v for _, v in evaluated)
            first_best = next(e for e, v in evaluated if v == best_value)
            # metrics.csv rounds to 5 decimals, run.json keeps the full value
            self.assertAlmostEqual(run["best"]["map50_95"], best_value, delta=1e-5, msg=name)
            row = dict(evaluated)[run["best"]["epoch"]]
            self.assertAlmostEqual(row, best_value, delta=1e-5, msg=name)
            self.assertLessEqual(first_best, run["best"]["epoch"], name)
            if run["stopped_early"]:
                self.assertLess(run["epochs_run"], run["config"]["epochs"], name)
            if not withheld(MODELS / name / "best.pt"):
                self.assertTrue((MODELS / name / "best.pt").exists(), name)
            self.assertFalse((MODELS / name / "last.pt").exists(), f"{name}: resume file left behind")

    def test_selection_used_validation_only(self):
        runs = self.r["runs"]
        self.assertEqual(self.r["selected"], max(runs, key=lambda n: runs[n]["best"]["map50_95"]))
        stored = read_json(MODELS / "selected.json")
        self.assertEqual(stored["run"], self.r["selected"])
        self.assertEqual(stored["score_threshold"], self.r["quality_control"]["models"][self.r["selected"]]["chosen_threshold"])
        self.assertIn("Selected on validation: ", self.report)
        # the test frames are loaded once, after the selection
        source = (REPO / "tools" / "run_detect.py").read_text(encoding="utf-8")
        self.assertLess(source.index('R["selected"] = '), source.index('"test.json"'))
        self.assertEqual(source.count('"test.json"'), 1)

    def test_final_validation_score_matches_training(self):
        """The kept weights, evaluated again at the end, give the score recorded during training
        (up to float16 nondeterminism on the GPU)."""
        for name, ev in self.r["evaluation"].items():
            self.assertAlmostEqual(ev["val"]["map50_95"], self.r["runs"][name]["best"]["map50_95"], delta=0.005, msg=name)

    def test_map_is_the_mean_over_classes_with_objects(self):
        for name, ev in self.r["evaluation"].items():
            for split in ("val", "test"):
                m = ev[split]
                present = [i for i, n in enumerate(m["n_gt"]) if n > 0]
                ap = m["ap"]
                self.assertAlmostEqual(m["map50"], sum(ap[i][0] for i in present) / len(present), places=9)
                self.assertAlmostEqual(m["map50_95"], sum(sum(ap[i]) / len(ap[i]) for i in present) / len(present), places=9)
                self.assertGreaterEqual(m["map50"] + 1e-12, m["map75"])
                self.assertGreaterEqual(m["map50"] + 1e-12, m["map50_95"])
                for row in ap:
                    self.assertTrue(all(0.0 <= v <= 1.0 for v in row))

    def test_quality_control_threshold_chosen_on_validation(self):
        for name, q in self.r["quality_control"]["models"].items():
            rows = [row for row in q["val_rows"] if finite(row["mae_points"])]
            if not rows:                                   # smoke runs have no complete window
                continue
            best = min(rows, key=lambda row: row["mae_points"])
            self.assertEqual(q["chosen_threshold"], best["score_threshold"], name)
            self.assertAlmostEqual(q["val_mae_points"], best["mae_points"], places=9)
            self.assertEqual(q["test"]["score_threshold"], q["chosen_threshold"], name)

    def test_target_sentences_follow_the_numbers(self):
        sel = self.r["selected"]
        test_map50 = self.r["evaluation"][sel]["test"]["map50"]
        sentence = re.search(r"acceptance target of 0\.45 .*? is \*\*(met|not met)\*\*", self.report)
        self.assertIsNotNone(sentence)
        self.assertEqual(sentence.group(1), "met" if test_map50 >= MAP_TARGET else "not met")
        mae = self.r["quality_control"]["models"][sel]["test"]["mae_points"]
        purity = re.search(r"target for purity .*? is \*\*(met|not met)\*\*", self.report)
        self.assertIsNotNone(purity)
        if finite(mae):
            self.assertEqual(purity.group(1), "met" if mae <= PURITY_TARGET else "not met")


if __name__ == "__main__":
    unittest.main()
