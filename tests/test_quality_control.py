"""Quality control: purity windows and alert agreement by hand; the IoU tracker on scripted scenes."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.quality_control import purity as qc  # noqa: E402
from wsc.quality_control.tracker import IoUTracker  # noqa: E402


class PurityTest(unittest.TestCase):
    def test_counts_windows_and_purity(self):
        counts = qc.frame_counts([np.array([0, 0, 1]), np.array([1]), np.array([], int), np.array([0, 2])], [0])
        np.testing.assert_array_equal(counts, [[2, 3], [0, 1], [0, 0], [1, 2]])
        win = qc.windows(["a", "a", "a", "a"], [3, 1, 2, 4], 2)
        self.assertEqual([w.tolist() for w in win], [[1, 2], [0, 3]])          # frames 1,2 then 3,4
        np.testing.assert_allclose(qc.window_purity(counts, win), [0 / 1, 3 / 5])
        self.assertTrue(np.isnan(qc.window_purity(np.zeros((2, 2), int), [np.array([0, 1])])[0]))

    def test_compare(self):
        r = qc.compare(np.array([0.9, 0.5, np.nan, 0.6]), np.array([0.8, 0.6, 0.7, 0.9]), alert_share=0.35)
        self.assertEqual(r["windows"], 3)
        self.assertAlmostEqual(r["mae_points"], (10 + 10 + 30) / 3)
        # contaminant shares: predicted 0.1, 0.5, 0.4 -> two alerts; true 0.2, 0.4, 0.1 -> one alert (window 2)
        self.assertEqual((r["raised_alerts"], r["true_alerts"]), (2, 1))
        self.assertEqual((r["alert_precision"], r["alert_recall"]), (0.5, 1.0))
        r = qc.compare(np.array([0.9]), np.array([0.9]), alert_share=0.35)
        self.assertTrue(np.isnan(r["alert_precision"]) and np.isnan(r["alert_recall"]))

    def test_stream_ids(self):
        self.assertEqual(qc.stream_class_ids({"s": ["b", "c"]}, ["a", "b", "c"], "s"), [1, 2])
        with self.assertRaises(ValueError):
            qc.stream_class_ids({"s": ["z"]}, ["a"], "s")


class TrackerTest(unittest.TestCase):
    def test_two_objects_moving_along_the_belt(self):
        tr = IoUTracker(3, iou_match=0.3, max_age=1, min_hits=2)
        for f in range(6):
            boxes = [[10 + 3 * f, 10, 40 + 3 * f, 40], [100 - 2 * f, 50, 130 - 2 * f, 80]]
            ids = tr.update(boxes, [0.9, 0.8], [1, 2])
            self.assertEqual(ids.tolist(), [1, 2])
        np.testing.assert_array_equal(tr.counts(), [0, 1, 1])

    def test_a_missed_frame_inside_max_age_keeps_the_track(self):
        tr = IoUTracker(2, max_age=2, min_hits=2)
        tr.update([[0, 0, 10, 10]], [0.9], [0])
        tr.update(np.zeros((0, 4)), [], [])
        ids = tr.update([[1, 0, 11, 10]], [0.9], [0])
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(len(tr.confirmed()), 1)

    def test_flicker_is_not_an_object_and_the_vote_decides_the_class(self):
        tr = IoUTracker(3, min_hits=2, max_age=0)
        tr.update([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.5], [0, 2])   # second box appears once only
        tr.update([[1, 0, 11, 10]], [0.4], [1])                              # one frame of class 1, low score
        tr.update([[2, 0, 12, 10]], [0.8], [0])
        conf = tr.confirmed()
        self.assertEqual(len(conf), 1)
        self.assertEqual(conf[0]["class"], 0)                                # 0.9 + 0.8 against 0.4
        np.testing.assert_array_equal(tr.counts(), [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
