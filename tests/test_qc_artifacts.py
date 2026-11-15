"""Checks of what the stage "qc" left on disk.

Re-derives every choice from the stored validation numbers with the rules of configs/qc.yaml: the
per-class thresholds (best validation F1, ties to the higher threshold), the threshold decision, the
tracker settings (lowest validation count error, ties to the fewest changes), the forecaster seed and
decision; checks that the count-error breakdown adds up and that the application's settings file is
the one the report describes. Skipped until "train.bat qc" has been run.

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

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"qc{SUFFIX}"
MODELS = REPO / "models" / f"qc{SUFFIX}"


@unittest.skipUnless((REPORT / "results.json").exists(), "no qc results yet: run 'train.bat qc' first")
class QcArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "QC_REPORT.md").read_text(encoding="utf-8")

    def test_report_and_settings_file(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        self.assertEqual(read_json(MODELS / "selected.json"), self.r["selected"])
        self.assertEqual(self.r["selected"]["detector_run"], read_json(REPO / "models" / f"detect{SUFFIX}" / "selected.json")["run"])

    def test_thresholds_follow_the_rule(self):
        b = self.r["thresholds"]
        table = np.asarray(b["val_f1_table"])
        for k, chosen in enumerate(b["per_class"]):
            f1 = table[k, :, 2]
            best = max(j for j in range(len(f1)) if f1[j] == f1.max())        # ties: the higher threshold
            self.assertEqual(chosen, b["grid"][best], self.r["class_names"][k])
        v = b["purity"]["val"]
        self.assertEqual(b["adopted"], v["per_class"]["mae_points"] <= v["single"]["mae_points"])
        expected = b["per_class"] if b["adopted"] else [b["single"]] * len(b["per_class"])
        self.assertEqual(self.r["selected"]["thresholds"], expected)
        self.assertIn(b["decision"], self.report)

    def test_tracker_follows_the_rule(self):
        a = self.r["tracker"]
        default = a["default"]
        keys = list(default)
        grid = a["grid"]
        best = min(range(len(grid)), key=lambda i: (grid[i]["val_error"], sum(grid[i][k] != default[k] for k in keys), i))
        self.assertEqual({k: grid[best][k] for k in keys}, a["chosen"])
        self.assertEqual(a["chosen_val_error"], grid[best]["val_error"])
        self.assertEqual(self.r["selected"]["tracker"], a["chosen"])

    def test_count_breakdown_adds_up(self):
        for row in self.r["tracker"]["diagnosis"]:
            self.assertEqual(row["counted"] - row["annotated"],
                             row["broken_tracks"] + row["tracks_on_nothing"] - row["objects_missed"], row["input"])
        for key in ("default", "chosen"):
            t = self.r["tracker"]["test"][key]
            self.assertEqual(t["counted"], sum(t["counted_per_class"]))
            self.assertEqual(t["annotated"], sum(t["annotated_per_class"]))

    def test_forecaster_follows_the_rule(self):
        c = self.r["forecaster"]
        runs = c["runs"]
        self.assertEqual(c["chosen_seed"], min(runs, key=lambda r: r["val"]["composition_mae_points"])["seed"])
        rows = {r["model"]: r for r in c["rows"] if r["features"] == "detections"}
        own, ann = rows["LSTM trained on detections"], rows["LSTM trained on annotations"]
        self.assertEqual(c["adopted"], own["val"]["purity_mae_points"] < ann["val"]["purity_mae_points"])
        expected = "models/lstm_det" if c["adopted"] else "models/lstm"
        self.assertEqual(self.r["selected"]["forecaster_dir"], expected + SUFFIX)
        windows = {(r["test"]["windows"], r["test"]["alerts_due"]) for r in c["rows"] if r["features"] == "detections"}
        self.assertEqual(len(windows), 1, "the detection rows must be scored on the same windows")
        self.assertIn(c["decision"], self.report)


if __name__ == "__main__":
    unittest.main()
