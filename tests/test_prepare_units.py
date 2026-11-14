"""Unit tests of the pure helper functions of tools/prepare_data.py. They need no dataset."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare_data as pd  # noqa: E402


class PolygonTest(unittest.TestCase):
    def test_parts_with_fewer_than_three_points_are_ignored(self):
        parts = pd.valid_polygon_parts([[0, 0, 4, 0, 4, 3], [1, 1, 2, 2], [0, 0, 1, 1, 2]])
        self.assertEqual(parts, [[0, 0, 4, 0, 4, 3]])
        self.assertEqual(pd.valid_polygon_parts({"counts": "rle"}), [])

    def test_extent_covers_all_parts(self):
        self.assertEqual(pd.polygon_extent([[10, 20, 30, 20, 30, 50], [5, 60, 8, 60, 8, 70]]), (5, 20, 30, 70))

    def test_area_of_a_right_triangle_and_a_square(self):
        self.assertAlmostEqual(pd.polygon_area([[0, 0, 4, 0, 4, 3]]), 6.0)
        self.assertAlmostEqual(pd.polygon_area([[0, 0, 2, 0, 2, 2, 0, 2], [0, 0, 4, 0, 4, 3]]), 10.0)


class BoxTest(unittest.TestCase):
    def test_clip_keeps_inside_boxes_and_cuts_outside_ones(self):
        self.assertEqual(pd.clip_box((10, 10, 50, 40), 100, 80), (10, 10, 50, 40))
        self.assertEqual(pd.clip_box((-5, 70, 120, 95), 100, 80), (0, 70, 100, 80))

    def test_iou_hand_computed(self):
        # 10x10 boxes overlapping in a 5x10 strip: 50 / (100 + 100 - 50).
        self.assertAlmostEqual(pd.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0)
        self.assertEqual(pd.box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertEqual(pd.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)


class SamplingTest(unittest.TestCase):
    def test_short_tracks_are_used_completely(self):
        self.assertEqual(pd.evenly_spaced(3, 4), [0, 1, 2])
        self.assertEqual(pd.evenly_spaced(0, 4), [])

    def test_long_tracks_give_segment_midpoints(self):
        self.assertEqual(pd.evenly_spaced(16, 4), [2, 6, 10, 14])
        for n in range(5, 200):
            idx = pd.evenly_spaced(n, 4)
            self.assertEqual(len(idx), 4)
            self.assertEqual(idx, sorted(set(idx)))
            self.assertTrue(0 <= idx[0] and idx[-1] < n)

    def test_runs_break_at_gaps(self):
        self.assertEqual(pd.segment_runs([5, 6, 7, 13, 14, 20]), [0, 0, 0, 1, 1, 2])
        self.assertEqual(pd.segment_runs([]), [])


class CropTest(unittest.TestCase):
    def setUp(self):
        self.img = np.arange(100 * 200 * 3, dtype=np.uint32).reshape(100, 200, 3).astype(np.uint8)

    def test_inside_window_is_an_exact_copy(self):
        crop = pd.square_crop(self.img, 50, 40, 20, 20)
        np.testing.assert_array_equal(crop, self.img[30:50, 40:60])

    def test_window_past_the_border_repeats_the_edge(self):
        crop = pd.square_crop(self.img, 0, 50, 20, 20)
        self.assertEqual(crop.shape, (20, 20, 3))
        np.testing.assert_array_equal(crop[:, 10:], self.img[40:60, 0:10])
        for col in range(10):
            np.testing.assert_array_equal(crop[:, col], self.img[40:60, 0])

    def test_window_fully_outside_gives_none(self):
        self.assertIsNone(pd.square_crop(self.img, -500, -500, 20, 20))


class SplitDecisionTest(unittest.TestCase):
    def test_frame_in_two_splits_stays_in_the_later_split(self):
        drop = pd.frames_listed_in_two_splits({
            "train": [("09", 3000), ("09", 3100)],
            "val": [("01", 49000), ("01", 100)],
            "test": [("09", 3000), ("01", 49000)],
        })
        self.assertEqual(set(drop["train"]), {("09", 3000)})
        self.assertEqual(set(drop["val"]), {("01", 49000)})
        self.assertEqual(drop["test"], {})

    def test_training_frames_that_show_a_held_out_object_are_dropped(self):
        shared, drop = pd.train_frames_sharing_a_track({
            "train": {("a", 1): {1, 2}, ("a", 2): {2, 3}, ("a", 3): {3}, ("b", 1): {9}},
            "val": {("a", 9): {2}},
            "test": {("b", 5): {3}},  # same id 3, but another video: a different object
        })
        self.assertEqual(shared, {("a", 2)})
        self.assertEqual(set(drop), {("a", 1), ("a", 2)})


if __name__ == "__main__":
    unittest.main()
