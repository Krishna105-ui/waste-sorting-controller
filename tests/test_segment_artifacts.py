"""Checks of what the stage "segment" left on disk.

Re-derives from the run's own files: the kept epoch (best validation mean of mask mAP@0.5:0.95 and
mIoU), the semantic scores from the stored confusion matrices, the area-purity error from the stored
frame pairs, and the order of decisions in the source (the test frames are loaded after training and
selection). Skipped until "train.bat segment" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_csv, read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"segment{SUFFIX}"
EXP = REPO / "experiments" / f"segment{SUFFIX}"
MODELS = REPO / "models" / f"segment{SUFFIX}"
RUN = "wasteyolo_r18_multitask"
FIGURES = ["segment_curves", "segment_per_class", "segment_confusion", "segment_purity"]


@unittest.skipUnless((REPORT / "results.json").exists(), "no segmentation results yet: run 'train.bat segment' first")
class SegmentArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "SEGMENT_REPORT.md").read_text(encoding="utf-8")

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
        run = self.r["run"]
        history = read_csv(EXP / RUN / "metrics.csv")
        self.assertEqual(len(history), run["epochs_run"])
        evaluated = [h for h in history if h["val_score"] not in ("", None)]
        for h in evaluated:                     # the score is the mean of mask mAP@0.5:0.95 and mIoU (5 decimals)
            self.assertAlmostEqual(float(h["val_score"]),
                                   0.5 * (float(h["val_mask_map50_95"]) + float(h["val_miou"])), delta=2e-5)
        best_value = max(float(h["val_score"]) for h in evaluated)
        self.assertAlmostEqual(run["best"]["score"], best_value, delta=1e-5)
        kept = next(h for h in evaluated if int(h["epoch"]) == run["best"]["epoch"])
        self.assertAlmostEqual(float(kept["val_score"]), best_value, delta=1e-5)
        if not withheld(MODELS / RUN / "best.pt"):
            self.assertTrue((MODELS / RUN / "best.pt").exists())
        self.assertFalse((MODELS / RUN / "last.pt").exists(), "resume file left behind")
        self.assertEqual(read_json(MODELS / "selected.json")["val"], run["best"])

    def test_final_validation_score_matches_training(self):
        val = self.r["evaluation"]["val"]
        score = 0.5 * (val["mask"]["map50_95"] + val["semantic"]["miou_classes"])
        self.assertAlmostEqual(score, self.r["run"]["best"]["score"], delta=0.005)

    def test_test_frames_loaded_after_training(self):
        source = (REPO / "tools" / "run_segment.py").read_text(encoding="utf-8")
        self.assertEqual(source.count('load("test")'), 1)
        self.assertLess(source.index("train_segmenter("), source.index('load("test")'))

    def test_semantic_scores_follow_from_the_confusion_matrix(self):
        for split in ("val", "test"):
            cm = np.asarray(self.r["evaluation"][split]["confusion"], dtype=np.float64)
            s = self.r["evaluation"][split]["semantic"]
            tp = np.diag(cm)
            denom = cm.sum(0) + cm.sum(1) - tp
            iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
            np.testing.assert_allclose(np.asarray(s["iou"], dtype=np.float64), iou, atol=1e-12)
            self.assertAlmostEqual(s["miou_classes"], float(np.nanmean(iou[1:])), places=12)   # index 0: background
            self.assertAlmostEqual(s["pixel_accuracy"], float(tp.sum() / cm.sum()), places=12)
            self.assertEqual(s["pixels"], int(cm.sum()))

    def test_area_purity_follows_from_the_frame_pairs(self):
        a = self.r["area_purity"]
        pairs = np.asarray(a["pairs"], dtype=np.float64).reshape(-1, 2)
        self.assertEqual(a["frames"], len(pairs))
        self.assertTrue(((pairs >= 0) & (pairs <= 1)).all())
        err = 100 * np.abs(pairs[:, 0] - pairs[:, 1])
        self.assertAlmostEqual(a["mae_points"], float(err.mean()), places=9)
        self.assertAlmostEqual(a["bias_points"], float(100 * (pairs[:, 0] - pairs[:, 1]).mean()), places=9)
        self.assertIn(f"{a['mae_points']:.1f} percentage points", self.report)


if __name__ == "__main__":
    unittest.main()
