"""Checks of what the stage "explain" left on disk.

Re-derives from the run's own files: each deletion-test difference from its two drops, the stage the
dashboard shows first from the validation numbers and the fixed rule, the agreement of
models/explain/selected.json with the results and with the classifiers the stage "classify"
selected, the case bank as a copy of rows of the per-crop table (and of the prepared test crops), and
the numbers the report states. Skipped until "train.bat explain" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"explain{SUFFIX}"
MODELS = REPO / "models" / f"explain{SUFFIX}"
CROPS = REPO / "data" / ("processed" if not SUFFIX else "processed_smoke") / "sortwaste" / "crops" / "crops_test.npy"
FIGURES = ["deletion", "gradcam_examples", "gradcam_difficult"]
TAG_BITS = {"confident_error": 1, "uncertain": 2, "correct_reference": 4}


@unittest.skipUnless((REPORT / "results.json").exists(), "no Grad-CAM results yet: run 'train.bat explain' first")
@unittest.skipIf(withheld(MODELS / "case_bank.npz"), "the case bank is not in the public repository: 'train.bat explain' rebuilds it")
class ExplainArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.sel = read_json(MODELS / "selected.json")
        cls.report = (REPORT / "EXPLAIN_REPORT.md").read_text(encoding="utf-8")
        cls.table = dict(np.load(REPORT / "data" / "test_cases.npz"))
        cls.bank = dict(np.load(MODELS / "case_bank.npz"))
        cls.j = cls.r["headline_index"]
        cls.split = cls.r["config"]["selection"]["report_split"]

    def test_full_run_report_and_figures(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", self.report, f"{name} is not shown in the report")

    def test_differences_and_intervals(self):
        cfg = self.r["config"]["deletion"]
        self.assertEqual(cfg["fractions"][self.j], cfg["headline_fraction"])
        for g in self.r["groups"]:
            for s in self.r["stages"]:
                for split, block in self.r["deletion"][g][s].items():
                    d = block["delete"]
                    for i in range(len(cfg["fractions"])):
                        self.assertAlmostEqual(d["difference"][i], d["drop_cam"][i] - d["drop_random"][i], places=6)
                        lo, hi = d["interval"][i]
                        self.assertLessEqual(lo, d["difference"][i] + 1e-9, (g, s, split, i))
                        self.assertLessEqual(d["difference"][i], hi + 1e-9, (g, s, split, i))
                    self.assertEqual(block["n"], self.r["splits"][split]["n"])

    def test_the_stage_shown_first_follows_the_rule_on_validation(self):
        val = self.r["config"]["selection"]["split"]
        self.assertNotEqual(val, self.split)                                     # chosen on another split than reported
        mean = {s: float(np.mean([self.r["deletion"][g][s][val]["delete"]["difference"][self.j] for g in self.r["groups"]]))
                for s in self.r["stages"]}
        best = max(self.r["stages"], key=lambda s: mean[s])
        self.assertEqual(self.r["selection"]["default_stage"], best)
        self.assertEqual(self.sel["default_stage"], best)
        for s in self.r["stages"]:
            self.assertAlmostEqual(self.sel["validation_difference"][s], mean[s], places=9)
        self.assertEqual(self.sel["headline_fraction"], self.r["config"]["deletion"]["headline_fraction"])

    def test_the_explained_classifiers_are_the_selected_ones(self):
        selection = read_json(REPO / "reports" / f"classify{SUFFIX}" / "results.json")["selection"]
        for g in self.r["groups"]:
            run = self.r["models"][g]["run"]
            self.assertEqual(self.sel["models"][g]["run"], run)
            self.assertEqual(selection[g], run, f"{run} is not the run the stage 'classify' selected for {g}")
        self.assertEqual(self.sel["class_names"], self.r["class_names"])

    def test_per_crop_table(self):
        t = self.table
        n = self.r["splits"][self.split]["n"]
        for key, value in t.items():
            self.assertEqual(len(value), n, key)
        self.assertEqual(len(np.unique(t["crop_id"])), n)
        for g in self.r["groups"]:
            p = t[f"probs_{g}"]
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-3)
            errors = int((p.argmax(1) != t["label"]).sum())
            self.assertEqual(errors, self.r["case_bank"]["per_model"][g]["errors_total"], g)
            mean_conf = self.r["deletion"][g][self.r["stages"][0]][self.split]["mean_confidence"]
            self.assertAlmostEqual(float(p.max(1).astype(np.float64).mean()), mean_conf, places=5)

    def test_case_bank_is_a_copy_of_tagged_rows(self):
        b, t = self.bank, self.table
        rows = b["row"]
        self.assertTrue(np.all(np.diff(rows) > 0))                               # sorted, no repeats
        self.assertEqual(len(rows), self.r["case_bank"]["n"])
        for key in t:
            np.testing.assert_array_equal(b[key], t[key][rows], err_msg=key)
        tagged = np.zeros(len(t["label"]), bool)
        for g in self.r["groups"]:
            tags = t[f"tags_{g}"]
            tagged |= tags > 0
            for name, bit in TAG_BITS.items():
                self.assertEqual(int(((tags & bit) > 0).sum()), self.r["case_bank"]["per_model"][g][name], (g, name))
            wrong = (tags & TAG_BITS["confident_error"]) > 0
            self.assertTrue(np.all(t[f"probs_{g}"][wrong].argmax(1) != t["label"][wrong]), g)
            right = (tags & TAG_BITS["correct_reference"]) > 0
            self.assertTrue(np.all(t[f"probs_{g}"][right].argmax(1) == t["label"][right]), g)
        np.testing.assert_array_equal(np.flatnonzero(tagged), rows)              # every tagged row, nothing else
        self.assertEqual(b["images"].shape[1:], (128, 128, 3))
        if CROPS.exists():
            crops = np.load(CROPS, mmap_mode="r")
            np.testing.assert_array_equal(b["images"], crops[b["crop_id"]])

    def test_report_states_the_numbers(self):
        for g in self.r["groups"]:
            for s in self.r["stages"]:
                d = self.r["deletion"][g][s][self.split]["delete"]
                self.assertIn(f"{d['drop_cam'][self.j]:.3f}", self.report, (g, s))
                self.assertIn(f"{d['difference'][self.j]:+.3f} ({d['interval'][self.j][0]:+.3f} to "
                              f"{d['interval'][self.j][1]:+.3f})", self.report, (g, s))
        self.assertIn(f"{self.r['case_bank']['n']} test crops", self.report)


if __name__ == "__main__":
    unittest.main()
