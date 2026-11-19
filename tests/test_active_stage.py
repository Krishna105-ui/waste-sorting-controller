"""The parts of the stages "active" and "openset" that decide what is trained on, on hand-made cases: which pool
detections go into conditions B and C, and the array views the trainer indexes. No model needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import run_active  # noqa: E402
import run_openset  # noqa: E402


def row(obj, score, uncertain, label=0):
    return {"object": obj, "score": score, "uncertain": uncertain, "label": None if obj is None else label}


class ChooseTest(unittest.TestCase):
    def test_b_takes_each_uncertain_object_once_at_its_lowest_score(self):
        rows = [row("v:1", 0.6, True), row("v:1", 0.4, True), row("v:2", 0.9, False), row("v:3", 0.5, True),
                row(None, 0.35, True), row("v:2", 0.65, True)]
        b, c = run_active.choose(rows, seed=0)
        self.assertEqual(b, [1, 3, 5])                  # v:1 at 0.4, v:3, v:2 at 0.65; the unmatched one has no label
        self.assertEqual(len(c), len(b))                # the same budget
        objects = [rows[i]["object"] for i in c]
        self.assertEqual(len(set(objects)), len(objects))        # one detection per object
        self.assertNotIn(None, objects)

    def test_c_is_drawn_from_every_object_the_detector_boxes(self):
        rows = [row(f"v:{k}", 0.9, False) for k in range(50)] + [row("v:99", 0.5, True)]
        draws = {rows[run_active.choose(rows, seed=s)[1][0]]["object"] for s in range(40)}
        self.assertGreater(len(draws), 5)               # not only the uncertain object


class ViewsTest(unittest.TestCase):
    def test_joined_rows(self):
        base = np.arange(10)[:, None] * np.ones((1, 2), int)
        j = run_active.Joined(base, [1, 3, 5], np.array([[100, 100], [200, 200]]))
        self.assertEqual(len(j), 5)
        np.testing.assert_array_equal(j[np.array([0, 2, 3, 4])][:, 0], [1, 5, 100, 200])
        np.testing.assert_array_equal(j[3:5][:, 0], [100, 200])
        np.testing.assert_array_equal(j[np.array([1])][:, 0], [3])

    def test_rows(self):
        r = run_openset.Rows(np.arange(10) * 10, [2, 4, 6])
        self.assertEqual(len(r), 3)
        np.testing.assert_array_equal(r[np.array([0, 2])], [20, 60])
        np.testing.assert_array_equal(r[0:2], [20, 40])

    def test_box_iou(self):
        a = np.array([[0, 0, 10, 10]], float)
        b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]], float)
        np.testing.assert_allclose(run_active.iou_matrix(a, b), [[50 / 150, 0.0]])
        np.testing.assert_allclose(run_openset.box_iou(a, b), [[50 / 150, 0.0]])


if __name__ == "__main__":
    unittest.main()
