"""The application chain end to end on a few real frames (CPU). Uses the trained detector if it
exists, otherwise the smoke-run detector; skipped when neither has been trained."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.app.__main__ import run_stream  # noqa: E402
from wsc.app.pipeline import PALETTE, Pipeline, bgr, draw_label, text_colour  # noqa: E402

DETECT = next((d for d in (REPO / "models" / "detect", REPO / "models" / "detect_smoke") if (d / "selected.json").exists()), None)
FRAMES = REPO / "data" / "processed" / "sortwaste" / "images" / "test"


class LabelTest(unittest.TestCase):
    """Labels sit on a filled box of the class colour (readable on the dark belt) and stay inside the image."""

    def test_label_above_the_box_on_its_colour(self):
        img = np.full((540, 960, 3), 30, np.uint8)                 # dark, like the belt
        colour = bgr(PALETTE[0])
        x1, y1, x2, y2 = draw_label(img, "pet #12 0.91", 100, 200, colour)
        self.assertEqual((x1, y2), (100, 200))                     # ends where the object's box begins
        patch = img[y1:y2, x1:x2].reshape(-1, 3)
        self.assertGreater(np.mean(np.all(patch == colour, axis=1)), 0.5)       # mostly the class colour
        self.assertTrue(np.any(np.all(patch == text_colour(colour), axis=1)))   # with the text on it

    def test_label_stays_inside_the_image(self):
        img = np.zeros((540, 960, 3), np.uint8)
        x1, y1, x2, y2 = draw_label(img, "mixed_plastic_rigid #38 0.80", 930, 3, bgr(PALETTE[6]))
        self.assertGreaterEqual(y1, 0)                             # no room above: inside the box's top
        self.assertEqual(y1, 3)
        self.assertLessEqual(x2, 960)                              # shifted left from the right edge
        self.assertGreaterEqual(x1, 0)

    def test_text_contrasts_with_every_palette_colour(self):
        for hex_colour in PALETTE:
            b, g, r = bgr(hex_colour)
            lum = 0.114 * b + 0.587 * g + 0.299 * r
            t = text_colour((b, g, r))
            self.assertGreater(abs(lum - (0.114 * t[0] + 0.587 * t[1] + 0.299 * t[2])), 100, hex_colour)


@unittest.skipUnless(DETECT is not None and FRAMES.exists(), "no trained detector: run 'train.bat detect' (or 'train.bat smoke')")
class ApplicationTest(unittest.TestCase):
    def setUp(self):
        self.files = sorted(FRAMES.glob("*.jpg"))[:4]

    def test_pipeline_on_frames_of_two_sizes(self):
        pipe = Pipeline(torch.device("cpu"), DETECT, precision="fp32", score_threshold=0.0)
        for f in self.files[:2]:
            frame = cv2.imread(str(f))
            for img in (frame, cv2.resize(frame, (640, 480))):            # 16:9 and 4:3
                r = pipe.process(img)
                h, w = img.shape[:2]
                self.assertTrue(len(r["boxes"]) == len(r["scores"]) == len(r["classes"]) == len(r["track_ids"]))
                if len(r["boxes"]):
                    self.assertTrue(bool((r["boxes"][:, [0, 2]] <= w).all() and (r["boxes"][:, [1, 3]] <= h).all()))
                    self.assertTrue(bool((r["boxes"] >= 0).all()))
                self.assertEqual(pipe.draw(img, r).shape, img.shape)
        self.assertEqual(pipe.frame_index, 3)

    def test_the_review_queue_leaves_the_counted_detections_unchanged(self):
        # decoding down to the queue's low score must not change one box above the thresholds
        plain = Pipeline(torch.device("cpu"), DETECT, precision="fp32")
        queued = Pipeline(torch.device("cpu"), DETECT, precision="fp32", review_low=0.3)
        # the threshold reported to the user is the counting one, not the queue's lower decoding score
        self.assertEqual(queued.count_threshold, plain.count_threshold)
        self.assertLess(queued.detector.score_threshold, queued.count_threshold)
        for f in self.files:
            frame = cv2.imread(str(f))
            a, b = plain.process(frame), queued.process(frame)
            np.testing.assert_array_equal(a["boxes"], b["boxes"])
            np.testing.assert_array_equal(a["classes"], b["classes"])
            np.testing.assert_array_equal(a["track_ids"], b["track_ids"])
            _boxes, scores, classes = b["uncertain"]
            self.assertTrue(bool(np.all(scores >= 0.3 - 1e-6)))
            self.assertTrue(bool(np.all(scores < queued.thresholds[classes.astype(int)])))

    def test_every_box_carries_the_unknown_flag(self):
        pipe = Pipeline(torch.device("cpu"), DETECT, precision="fp32")
        for f in self.files[:2]:
            r = pipe.process(cv2.imread(str(f)))
            self.assertEqual(len(r["unknown"]), len(r["boxes"]))
            self.assertIsInstance(r["unknown_flagged"], int)
            if pipe.unknown is None:
                self.assertFalse(r["unknown"].any())
            pipe.draw(cv2.imread(str(f)), r)
        if pipe.unknown is not None:
            self.assertIn("unknown, inspect", pipe.status_text(r))
            self.assertEqual(r["unknown_flagged"], len(pipe.unknown.flagged(pipe.min_hits)))

    def test_one_image_reports_the_objects_in_it_not_the_tracker_count(self):
        pipe = Pipeline(torch.device("cpu"), DETECT, precision="fp32", score_threshold=0.0)
        r = pipe.process(cv2.imread(str(self.files[0])))
        text = pipe.status_text(r, single_image=True)
        self.assertIn(f"objects in this image: {r['objects']}", text)
        self.assertNotIn("objects counted", text)                  # a track needs 2 frames: one image would show 0
        self.assertIn("objects counted", pipe.status_text(r))      # video modes keep the tracker's count

    def test_image_mode_saves_the_result_and_shows_it_with_show(self):
        import contextlib
        import io
        from unittest import mock
        from wsc.app import __main__ as app

        shown = []

        class FakeViewer:                                          # no real window during the tests
            def __init__(self, title):
                self.title = title

            def show(self, frame):
                shown.append(("show", frame.shape))
                return True

            def hold(self):
                shown.append(("hold", None))

            def destroy(self):
                shown.append(("destroy", None))

        tmp = Path(tempfile.mkdtemp())
        try:
            out = io.StringIO()
            with mock.patch.object(app, "Viewer", FakeViewer), mock.patch.object(app, "out_dir", lambda mode, name: tmp), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(app.main(["image", str(self.files[0]), "--cpu", "--detect-dir", str(DETECT), "--show"]), 0)
            self.assertTrue((tmp / "annotated.png").exists() and (tmp / "result.json").exists())
            frame = cv2.imread(str(self.files[0]))
            self.assertEqual([s[0] for s in shown], ["show", "hold", "destroy"])   # shown, held until closed, closed
            self.assertEqual(shown[0][1], frame.shape)
            self.assertIn("objects", out.getvalue())
            shown.clear()
            with mock.patch.object(app, "Viewer", FakeViewer), mock.patch.object(app, "out_dir", lambda mode, name: tmp), \
                    contextlib.redirect_stdout(io.StringIO()):
                app.main(["image", str(self.files[0]), "--cpu", "--detect-dir", str(DETECT)])
            self.assertEqual(shown, [])                            # without --show: saved only
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_camera_mode_states_its_limits_before_opening_the_camera(self):
        import contextlib
        import io
        from unittest import mock
        from wsc.app import __main__ as app

        class NoCamera:
            def __init__(self, index):
                pass

            def isOpened(self):
                return False

        out = io.StringIO()
        with mock.patch.object(app.cv2, "VideoCapture", NoCamera), contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit):
                app.main(["camera", "--cpu", "--detect-dir", str(DETECT)])
        self.assertIn(app.CAMERA_NOTE, out.getvalue())          # shown even when no camera can be opened

    def test_video_outputs(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            pipe = Pipeline(torch.device("cpu"), DETECT, precision="fp32")
            summary = run_stream(pipe, (cv2.imread(str(f)) for f in self.files), 5.0, len(self.files), tmp)
            self.assertEqual(summary["frames"], len(self.files))
            for name in ("annotated.mp4", "frames.csv", "summary.json", "preview.png"):
                self.assertTrue((tmp / name).exists(), name)
            stored = json.loads((tmp / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["unique_objects"], sum(stored["unique_objects_per_class"].values()))
            cap = cv2.VideoCapture(str(tmp / "annotated.mp4"))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(self.files))
            cap.release()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
