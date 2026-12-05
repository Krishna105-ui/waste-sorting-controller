"""Corruptions and detection error breakdowns (wsc/evaluation/robustness.py) on hand-computed cases."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.evaluation.robustness import corrupt, location_confusion, recall_by_size, size_bucket  # noqa: E402
from _withheld import withheld  # noqa: E402


def frame(value=128, shape=(40, 60, 3)):
    return np.full(shape, value, dtype=np.uint8)


class CorruptionTest(unittest.TestCase):
    def test_none_and_brightness(self):
        img = frame(100)
        self.assertIs(corrupt(img, "none", 0), img)
        self.assertTrue((corrupt(img, "brightness", 0.5) == 50).all())
        self.assertTrue((corrupt(frame(200), "brightness", 1.5) == 255).all())     # clipped, not wrapped
        self.assertEqual(corrupt(img, "brightness", 0.5).dtype, np.uint8)

    def test_blur_keeps_a_flat_image_and_smooths_an_edge(self):
        self.assertTrue((corrupt(frame(77), "blur", 2.0) == 77).all())
        img = frame(0)
        img[:, 30:] = 255
        out = corrupt(img, "blur", 2.0)
        self.assertTrue(0 < out[20, 29, 0] < 255 and 0 < out[20, 30, 0] < 255)
        self.assertEqual(out[20, 0, 0], 0)
        self.assertEqual(out[20, 59, 0], 255)

    def test_noise_is_repeatable_and_has_the_requested_spread(self):
        a = corrupt(frame(128, (200, 200, 3)), "noise", 10, np.random.default_rng(5))
        b = corrupt(frame(128, (200, 200, 3)), "noise", 10, np.random.default_rng(5))
        self.assertTrue((a == b).all())
        self.assertAlmostEqual(float(a.astype(float).std()), 10.0, delta=0.3)
        self.assertAlmostEqual(float(a.astype(float).mean()), 128.0, delta=0.3)
        with self.assertRaises(ValueError):
            corrupt(frame(), "noise", 10)

    def test_jpeg_loses_more_at_low_quality(self):
        rng = np.random.default_rng(0)
        img = np.clip(rng.normal(128, 40, (64, 64, 3)), 0, 255).astype(np.uint8)
        high = np.abs(corrupt(img, "jpeg", 95).astype(int) - img).mean()
        low = np.abs(corrupt(img, "jpeg", 10).astype(int) - img).mean()
        self.assertEqual(corrupt(img, "jpeg", 10).shape, img.shape)
        self.assertLess(high, low)

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            corrupt(frame(), "fog", 1)


class ErrorBreakdownTest(unittest.TestCase):
    def setUp(self):
        # one frame: a small object of class 0 (20x20) and a large one of class 1 (100x100)
        self.gt = [{"boxes": np.array([[0, 0, 20, 20], [200, 200, 300, 300]], float), "classes": np.array([0, 1])}]
        self.pred = [{"boxes": np.array([[0, 0, 20, 21],          # finds the small object (IoU 0.95), class 0
                                         [200, 200, 300, 300],    # on the large object, but class 0
                                         [200, 200, 300, 300],    # right class, below the threshold
                                         [500, 500, 520, 520]],   # on nothing, class 1
                                        float),
                      "scores": np.array([0.9, 0.8, 0.3, 0.6]), "classes": np.array([0, 0, 1, 1])}]

    def test_size_buckets_follow_coco(self):
        boxes = [[0, 0, 31, 31], [0, 0, 32, 32], [0, 0, 95, 95], [0, 0, 96, 96]]
        self.assertEqual(size_bucket(boxes).tolist(), [0, 1, 1, 2])

    def test_recall_by_size(self):
        r = recall_by_size(self.pred, self.gt, score_threshold=0.5)
        self.assertEqual(r["objects"], [1, 0, 1])
        self.assertEqual(r["found"], [1, 0, 0])
        self.assertEqual(r["recall"][0], 1.0)
        self.assertTrue(np.isnan(r["recall"][1]))
        self.assertEqual(r["recall"][2], 0.0)
        # with a threshold under 0.3 the right-class detection finds the large object
        self.assertEqual(recall_by_size(self.pred, self.gt, score_threshold=0.2)["found"], [1, 0, 1])

    def test_one_detection_finds_one_object(self):
        gt = [{"boxes": np.array([[0, 0, 50, 50], [0, 0, 50, 50]], float), "classes": np.array([0, 0])}]
        pred = [{"boxes": np.array([[0, 0, 50, 50]], float), "scores": np.array([0.9]), "classes": np.array([0])}]
        self.assertEqual(recall_by_size(pred, gt, 0.5)["found"], [0, 1, 0])

    def test_location_confusion(self):
        c = location_confusion(self.pred, self.gt, n_classes=2, score_threshold=0.5)
        # class 0 found as 0; class 1 covered by a class-0 detection (the right-class one is below threshold)
        self.assertEqual(c["matrix"], [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(c["false_positives_per_class"], [0, 1])
        missed = location_confusion([{"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "classes": np.zeros(0, int)}],
                                    self.gt, n_classes=2, score_threshold=0.5)
        self.assertEqual(missed["matrix"], [[0, 0, 1], [0, 0, 1]])
        self.assertEqual(missed["false_positives_per_class"], [0, 0])


ROBUSTNESS = REPO / "reports" / "robustness"


@unittest.skipUnless((ROBUSTNESS / "results.json").exists(), "no robustness results yet: run 'train.bat robustness' first")
class RobustnessArtifactsTest(unittest.TestCase):
    """The clean condition of the stage "robustness" must reproduce what the stages "detect" and
    "classify" report for the same weights on the same test data."""

    @classmethod
    def setUpClass(cls):
        from wsc.core import read_json
        cls.r = read_json(ROBUSTNESS / "results.json")
        cls.detect = read_json(REPO / "reports" / "detect" / "results.json")
        cls.classify = read_json(REPO / "reports" / "classify" / "results.json")

    def test_full_run(self):
        self.assertFalse(self.r["smoke"])
        report = (ROBUSTNESS / "ROBUSTNESS_REPORT.md").read_text(encoding="utf-8")
        self.assertIn("(robustness_conditions.png)", report)
        for f in self.r["errors"]["failure_frames"]:
            if not withheld(ROBUSTNESS / f["file"]):
                self.assertTrue((ROBUSTNESS / f["file"]).exists(), f["file"])

    def test_clean_detector_score_matches_the_detect_stage(self):
        run = self.r["detector"]["run"]
        self.assertEqual(run, self.detect["selected"])
        clean = self.r["detector"]["conditions"][0]
        self.assertEqual(clean["kind"], "none")
        self.assertAlmostEqual(clean["map50"], self.detect["evaluation"][run]["test"]["map50"], delta=0.005)

    def test_clean_classifier_score_matches_the_classify_stage(self):
        bench = next(b for b in self.classify["benchmark"] if b["run"] == self.r["classifier"]["run"])
        clean = self.r["classifier"]["conditions"][0]
        self.assertAlmostEqual(clean["macro_f1"], bench["test"]["per_crop"]["macro_f1"], delta=0.005)

    def test_error_breakdowns_cover_every_test_object(self):
        e = self.r["errors"]
        objects = sum(e["recall_by_size"]["objects"])
        self.assertEqual(objects, int(np.asarray(e["confusion"]["matrix"]).sum()))
        self.assertEqual(objects, sum(self.detect["data"]["test"]["boxes_per_class"]))


if __name__ == "__main__":
    unittest.main()
