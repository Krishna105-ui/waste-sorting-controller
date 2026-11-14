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
from wsc.app.pipeline import Pipeline  # noqa: E402

DETECT = next((d for d in (REPO / "models" / "detect", REPO / "models" / "detect_smoke") if (d / "selected.json").exists()), None)
FRAMES = REPO / "data" / "processed" / "sortwaste" / "images" / "test"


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

    def test_video_outputs(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            pipe = Pipeline(torch.device("cpu"), DETECT, precision="fp32")
            summary = run_stream(pipe, (cv2.imread(str(f)) for f in self.files), 5.0, len(self.files), tmp)
            self.assertEqual(summary["frames"], len(self.files))
            for name in ("annotated.mp4", "frames.csv", "summary.json"):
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
