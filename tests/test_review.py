"""The review queue and the verified dataset (wsc/quality_control/review.py): what is queued, what labelling does,
and that crops of a test scene can never be trained on. No model needed."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.quality_control import review as RV  # noqa: E402

NAMES = ["pet", "metal"]


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.queue, self.verified = self.tmp / "queue", self.tmp / "verified"
        self.frame = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
        self.boxes = np.array([[10, 10, 60, 50], [100, 80, 160, 150]], float)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def q(self, source="belt.mp4", cap=3):
        return RV.ReviewQueue(source, "run1", NAMES, root=self.queue, every=5, cap=cap)

    def test_one_frame_in_five_and_the_cap(self):
        q = self.q()
        self.assertEqual(q.add(self.frame, 0, self.boxes, [0.5, 0.4], [0, 1]), 2)
        self.assertEqual(q.add(self.frame, 3, self.boxes, [0.5, 0.4], [0, 1]), 0)      # not a fifth frame
        self.assertEqual(q.add(self.frame, 5, self.boxes, [0.5, 0.4], [0, 1]), 1)      # the cap of 3
        self.assertEqual(q.add(self.frame, 10, self.boxes, [0.5, 0.4], [0, 1]), 0)
        items = RV.pending(self.queue)
        self.assertEqual([i["id"] for i in items], ["run1_000000_0", "run1_000000_1", "run1_000005_0"])
        self.assertEqual((items[1]["detector_class"], items[1]["detector_score"], items[1]["test_scene"]), ("metal", 0.4, False))
        self.assertEqual(RV.queue_size(self.queue), 3)

    def test_labelling_moves_the_crop_and_writes_a_row(self):
        self.q().add(self.frame, 0, self.boxes, [0.5, 0.4], [0, 1])
        RV.label("run1_000000_1", "pet", NAMES, self.queue, self.verified)          # the detector said metal
        RV.label("run1_000000_0", "discard", NAMES, self.queue, self.verified)
        self.assertEqual(RV.queue_size(self.queue), 0)
        self.assertTrue((self.verified / "pet" / "run1_000000_1.png").exists())
        rows = RV.verified_rows(self.verified)
        self.assertEqual([(r["id"], r["label"], r["detector_class"]) for r in rows], [("run1_000000_1", "pet", "metal")])

    def test_bad_labels_and_ids_are_refused(self):
        self.q().add(self.frame, 0, self.boxes, [0.5, 0.4], [0, 1])
        with self.assertRaises(ValueError):
            RV.label("run1_000000_0", "glass", NAMES, self.queue, self.verified)
        for bad in ("../run1_000000_0", "run1_000000_0/../x", "", "nothere"):
            with self.assertRaises(ValueError):
                RV.label(bad, "pet", NAMES, self.queue, self.verified)

    def test_crops_of_a_test_scene_are_never_trained_on(self):
        self.assertTrue(RV.is_test_source("sortwaste_test_scene.mp4"))
        self.assertTrue(RV.is_test_source(r"C:\x\data\processed\sortwaste\images\test"))
        self.assertFalse(RV.is_test_source("my_belt.mp4"))
        self.q("sortwaste_test_scene.mp4").add(self.frame, 0, self.boxes[:1], [0.5], [0])
        RV.label("run1_000000_0", "pet", NAMES, self.queue, self.verified)
        q = RV.ReviewQueue("belt.mp4", "run2", NAMES, root=self.queue, every=5, cap=5)
        q.add(self.frame, 0, self.boxes, [0.5, 0.4], [0, 1])
        RV.label("run2_000000_0", "metal", NAMES, self.queue, self.verified)
        RV.label("run2_000000_1", "not_waste", NAMES, self.queue, self.verified)
        crops, labels, rows, refused = RV.load_verified(NAMES, self.verified)
        self.assertEqual(crops.shape, (1, 128, 128, 3))
        self.assertEqual(labels.tolist(), [1])                       # metal; not_waste has no class to train
        self.assertEqual([r["id"] for r in refused], ["run1_000000_0"])


if __name__ == "__main__":
    unittest.main()
