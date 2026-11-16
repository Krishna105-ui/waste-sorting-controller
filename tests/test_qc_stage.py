"""Stage "qc" building blocks on hand-made cases: which detections count, the tracker's motion option,
windows with targets from another source, greedy matching and F1 per threshold, and the breakdown of
a count error into broken tracks, tracks on nothing and missed objects."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from wsc.data.stream import make_windows  # noqa: E402
from wsc.quality_control.filtering import select_detections  # noqa: E402
from wsc.quality_control.tracker import IoUTracker, estimate_shift  # noqa: E402


def box(x, y=100, w=50, h=50):
    return [x, y, x + w, y + h]


class SelectDetectionsTest(unittest.TestCase):
    def test_per_class_thresholds(self):
        b = np.array([box(0), box(200), box(400)])
        s, c = np.array([0.5, 0.3, 0.2]), np.array([0, 1, 1])
        kb, ks, kc = select_detections(b, s, c, [0.6, 0.25])
        np.testing.assert_array_equal(kc, [1])                     # class 0 needs 0.6; class 1 keeps 0.3, not 0.2
        np.testing.assert_allclose(ks, [0.3])

    def test_cross_class_duplicates(self):
        b = np.array([box(0), [2, 100, 52, 150], box(300)])        # first two overlap by IoU 0.92
        s, c = np.array([0.9, 0.8, 0.7]), np.array([0, 1, 1])
        _, _, kept_all = select_detections(b, s, c, [0.1, 0.1])
        self.assertEqual(len(kept_all), 3)
        _, ks, kc = select_detections(b, s, c, [0.1, 0.1], agnostic_iou=0.7)
        np.testing.assert_allclose(ks, [0.9, 0.7])                 # the lower box of the other class is dropped
        np.testing.assert_array_equal(kc, [0, 1])
        _, ks, _ = select_detections(b, s, c, [0.1, 0.1], agnostic_iou=0.95)
        self.assertEqual(len(ks), 3)                               # overlap below the limit: kept


class TrackerMotionTest(unittest.TestCase):
    def run_scene(self, motion):
        tr = IoUTracker(2, iou_match=0.3, max_age=5, min_hits=2, motion=motion)
        for f in range(8):                                         # 20 px per frame (IoU 0.43); frames 2, 3 missed
            boxes = [] if f in (2, 3) else [box(20 * f)]
            tr.update(np.array(boxes).reshape(-1, 4), np.ones(len(boxes)), np.zeros(len(boxes), int))
        return int(tr.counts().sum())

    def test_motion_bridges_missed_frames_on_a_moving_belt(self):
        self.assertEqual(self.run_scene(motion=False), 2)          # the old box no longer overlaps: a second track
        self.assertEqual(self.run_scene(motion=True), 1)           # the box moved on by 20 px per frame matches

    def test_default_is_unchanged(self):
        self.assertFalse(IoUTracker(2).motion)


class BeltShiftTest(unittest.TestCase):
    def test_the_common_shift_wins_over_an_entering_and_a_leaving_object(self):
        prev = np.array([box(100, 50), box(220, 120), box(400, 300), box(560, 200)], np.float64)
        cur = prev[:3] + [-60, 1, -60, 1]                          # the last object left the view
        cur = np.vstack([cur, box(900, 100)])                      # a new object entered
        shift, support = estimate_shift(prev, cur)
        np.testing.assert_allclose(shift, [-60, 1])
        self.assertEqual(support, 3)

    def test_the_median_of_the_matched_boxes_refines_the_shift(self):
        prev = np.array([box(100), box(300), box(500)], np.float64)
        cur = prev + np.array([[-58, 0, -58, 0], [-60, 0, -60, 0], [-63, 0, -63, 0]])
        shift, support = estimate_shift(prev, cur)
        np.testing.assert_allclose(shift, [-60, 0])
        self.assertEqual(support, 3)

    def test_too_few_boxes_keep_the_last_shift(self):
        self.assertEqual(estimate_shift([box(100)], [box(40)], prior=(-55, 0))[1], 0)
        np.testing.assert_allclose(estimate_shift([box(100)], [box(40)], prior=(-55, 0))[0], [-55, 0])
        np.testing.assert_allclose(estimate_shift(np.zeros((0, 4)), [box(40), box(300)], prior=(-55, 0))[0], [-55, 0])


class BeltTrackerTest(unittest.TestCase):
    def run_scene(self, motion, missed=()):
        """Three objects 50 px wide, 150 px apart, carried 60 px per frame: consecutive boxes of one object do
        not overlap at all (and no box overlaps another object's box of up to 3 frames before by IoU 0.3).
        Object 1 is missed in the frames listed."""
        tr = IoUTracker(2, iou_match=0.3, max_age=2, min_hits=2, motion=motion)
        for f in range(7):
            boxes = [box(600 + 150 * k - 60 * f) for k in range(3) if not (k == 1 and f in missed)]
            tr.update(np.array(boxes, np.float64), np.ones(len(boxes)), np.zeros(len(boxes), int))
        return tr

    def test_belt_links_objects_that_move_more_than_their_size(self):
        self.assertEqual(int(self.run_scene(False).counts().sum()), 0)          # every box starts a new track
        self.assertEqual(int(self.run_scene(True).counts().sum()), 0)           # no first link, so no velocity
        tr = self.run_scene("belt")
        self.assertEqual(int(tr.counts().sum()), 3)
        np.testing.assert_allclose([s[:2] for s in tr.shifts[1:]], [[-60, 0]] * 6)

    def test_belt_bridges_missed_frames(self):
        tr = self.run_scene("belt", missed=(2, 3))
        self.assertEqual(int(tr.counts().sum()), 3)                 # object 1 is found 3 shifts later
        self.assertEqual(len(tr.confirmed()), 3)

    def test_unknown_motion_is_refused(self):
        for bad in ("velocity", 1, None):
            with self.assertRaises(ValueError):
                IoUTracker(2, motion=bad)
        self.assertEqual(IoUTracker(2, motion="belt").motion, "belt")


class WindowTargetsTest(unittest.TestCase):
    def scene(self, counts):
        counts = np.asarray(counts, np.float64)
        return {"scene": "s", "frames": np.arange(len(counts)), "counts": counts, "new": np.zeros_like(counts)}

    def test_inputs_from_one_source_targets_from_the_other(self):
        seen = self.scene([[1, 0]] * 6)                            # the system sees only class 0
        truth = self.scene([[1, 0]] * 3 + [[0, 2]] * 3)            # the annotations: class 1 in the last frames
        x, y, pers, _, _ = make_windows([seen], 3, 2, target_scenes=[truth])
        np.testing.assert_allclose(y[0], [0, 1])                   # target from the annotations
        np.testing.assert_allclose(pers[0], [1, 0])                # persistence from what the system saw
        np.testing.assert_allclose(x[0][:, :2], [[1, 0]] * 3)
        x2, y2, *_ = make_windows([seen], 3, 2)
        np.testing.assert_allclose(y2[0], [1, 0])

    def test_mismatched_scenes_are_refused(self):
        other = self.scene([[1, 0]] * 5)
        with self.assertRaises(ValueError):
            make_windows([self.scene([[1, 0]] * 6)], 3, 2, target_scenes=[other])


class QcHelpersTest(unittest.TestCase):
    def test_matching_and_f1_per_threshold(self):
        import run_qc
        gts = [{"boxes": np.array([box(0), box(200)], np.float64), "classes": np.array([0, 0]), "tracks": np.array([1, 2])}]
        dets = [(np.array([box(0), box(2), box(500)], np.float64), np.array([0.9, 0.8, 0.4]), np.array([0, 0, 0]))]
        flags = run_qc.true_positive_flags(dets, gts, 1, 0.5)
        np.testing.assert_array_equal(flags[0], [True, False, False])   # the second box on object 1 is a duplicate
        t = run_qc.f1_by_threshold(dets, flags, gts, 1, [0.3, 0.85])
        np.testing.assert_allclose(t[0, 0], [1 / 3, 1 / 2, 0.4])      # 3 boxes, 1 right, 2 objects
        np.testing.assert_allclose(t[0, 1], [1.0, 1 / 2, 2 / 3])      # only the 0.9 box

    def test_count_error_breakdown(self):
        import run_qc
        gts, dets = [], []
        for f in range(6):                                         # one annotated object moving 10 px per frame
            gts.append({"boxes": np.array([box(10 * f)], np.float64), "classes": np.array([0]), "tracks": np.array([7])})
            b = [box(10 * f)] if f != 2 else []                    # missed in frame 2
            if f >= 3:
                b = [box(10 * f + 300)] if f == 3 else b           # frame 3: the box lands elsewhere (on nothing)
            dets.append((np.array(b, np.float64).reshape(-1, 4), np.ones(len(b)), np.zeros(len(b), int)))
        dets.append((np.array([box(900)], np.float64), np.ones(1), np.zeros(1, int)))
        dets.append((np.array([box(900)], np.float64), np.ones(1), np.zeros(1, int)))
        gts += [{"boxes": np.zeros((0, 4)), "classes": np.zeros(0, int), "tracks": np.zeros(0, int)}] * 2
        setting = {"agnostic_iou": None, "motion": False, "max_age": 0, "iou_match": 0.3, "min_hits": 2}
        tr, bd = run_qc.track_scene(dets, [0.5], setting, 1, gts)
        # tracks: frames 0-1 (object 7), frames 4-5 (object 7 again: broken), frames 6-7 on nothing; frame 3 is a flicker
        self.assertEqual(bd, {"annotated": 1, "counted": 3, "broken_tracks": 1, "tracks_on_nothing": 1, "objects_missed": 0})
        self.assertEqual(bd["counted"] - bd["annotated"], bd["broken_tracks"] + bd["tracks_on_nothing"] - bd["objects_missed"])


if __name__ == "__main__":
    unittest.main()
