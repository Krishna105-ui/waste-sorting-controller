"""The "Explainable AI" page's server side (wsc/dashboard/explain.py).

1. The dashboard cuts objects out of a frame with its own copy of the crop window of the stage
   "prepare"; the two must agree pixel for pixel, or the classifiers would see crops unlike their
   training crops. Checked on hand-made windows and, where the raw SortWaste frames are present, by
   cutting stored test crops again from their source frames.
2. The case filters, on a table small enough to read.
3. Explanations with the trained classifiers (skipped until "train.bat explain" has run).
"""
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from prepare_data import square_crop  # noqa: E402
from wsc.dashboard.explain import CaseStore, XaiService, cut_square, object_crops  # noqa: E402

CROP_DIR = REPO / "data" / "processed" / "sortwaste" / "crops"
PROCESSED_TEST = REPO / "data" / "processed" / "sortwaste" / "test.json"
SORTWASTE = yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["datasets"]["sortwaste"]
RAW_TEST = (REPO / SORTWASTE["root"] / SORTWASTE["splits"]["test"]["images"]).resolve()
EXPLAIN_READY = (REPO / "models" / "explain" / "selected.json").exists() and (REPO / "models" / "classify" / "selected.json").exists()


class CropWindowTest(unittest.TestCase):
    def test_same_window_as_the_prepare_stage(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(120, 200, 3), dtype=np.uint8)
        windows = [(100, 60, 40), (3, 4, 50), (198, 118, 30), (100, 60, 300), (-10, 60, 25), (100.4, 59.6, 33.3),
                   (5, 5, 1)]
        windows += [tuple(v) for v in np.column_stack([rng.uniform(-20, 220, 40), rng.uniform(-20, 140, 40), rng.uniform(2, 150, 40)])]
        for cx, cy, side in windows:
            for size in (128, 32):
                a, b = cut_square(img, cx, cy, side, size), square_crop(img, cx, cy, side, size)
                if b is None:
                    self.assertIsNone(a, (cx, cy, side))
                else:
                    np.testing.assert_array_equal(a, b, err_msg=str((cx, cy, side, size)))

    def test_object_crops_keep_the_boxes_they_could_cut(self):
        img = np.zeros((100, 160, 3), np.uint8)
        img[:, :, 2] = 255                                                      # red in BGR
        boxes = [[10, 10, 50, 30], [500, 500, 520, 520], [150, 90, 170, 110]]   # the second lies outside the frame
        crops, kept = object_crops(img, boxes, size=32, margin=0.1)
        self.assertEqual(kept, [0, 2])
        self.assertEqual(crops.shape, (2, 32, 32, 3))
        self.assertTrue(np.all(crops[..., 0] == 255) and np.all(crops[..., 2] == 0))   # returned as RGB
        empty, none = object_crops(img, np.zeros((0, 4)), size=32, margin=0.1)
        self.assertEqual((empty.shape, none), ((0, 32, 32, 3), []))

    @unittest.skipUnless((CROP_DIR / "crops_test.npy").exists() and PROCESSED_TEST.exists() and RAW_TEST.is_dir(),
                         "needs the prepared test crops and the raw SortWaste test frames")
    def test_stored_test_crops_are_cut_again_exactly(self):
        import cv2
        crops = np.load(CROP_DIR / "crops_test.npy", mmap_mode="r")
        with open(CROP_DIR / "crops_test.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        source = {Path(im["file_name"]).stem: im["source_file"]
                  for im in json.loads(PROCESSED_TEST.read_text(encoding="utf-8"))["images"]}
        cfg = yaml.safe_load((REPO / "configs" / "prepare.yaml").read_text(encoding="utf-8"))["crops"]
        for i in np.linspace(0, len(rows) - 1, 6).astype(int):
            r = rows[i]
            frame = cv2.imread(str(RAW_TEST / source[r["image"]]), cv2.IMREAD_COLOR)   # read only
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
            got, kept = object_crops(frame, [[x, y, x + w, y + h]], size=int(cfg["size"]), margin=float(cfg["margin"]))
            self.assertEqual(kept, [0])
            np.testing.assert_array_equal(got[0], crops[int(r["crop_id"])], err_msg=f"crop {r['crop_id']}")


def store(probs_a, probs_b, labels, tags=None):
    """A CaseStore over a hand-made table, without files."""
    cs = CaseStore.__new__(CaseStore)
    n = len(labels)
    cs.suffix, cs.source, cs.n, cs.reason = "", "test split", n, None
    cs.table = {"label": np.array(labels), "crop_id": np.arange(n), "object": np.array([f"v:{k}" for k in range(n)]),
                "frame": np.array(["1"] * n), "probs_a": np.array(probs_a, np.float32), "probs_b": np.array(probs_b, np.float32)}
    if tags is not None:
        cs.table["tags_a"] = np.array(tags, np.uint8)
    cs.groups, cs.class_names, cs.selected = ["a", "b"], ["x", "y", "z"], {}
    cs._images, cs._rows = np.zeros((n, 4, 4, 3), np.uint8), None
    return cs


class CaseFilterTest(unittest.TestCase):
    def setUp(self):
        # rows:           0 right, sure   1 wrong, sure    2 wrong, unsure   3 right, unsure   4 right, sure
        a = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.45, 0.35, 0.2], [0.05, 0.05, 0.9]]
        b = [[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3], [0.45, 0.35, 0.2], [0.1, 0.1, 0.8]]
        self.cs = store(a, b, labels=[0, 0, 1, 0, 2], tags=[4, 1, 2, 2, 0])

    def ids(self, **kw):
        return [it["i"] for it in self.cs.select("a", **kw)["items"]]

    def test_kinds(self):
        self.assertEqual(self.ids(kind="errors"), [1, 2])                       # most confident first
        self.assertEqual(self.ids(kind="correct"), [0, 4, 3])                   # equal confidence: table order
        self.assertEqual(self.ids(kind="uncertain"), [2, 3])                    # top probability below 0.5, least sure first
        self.assertEqual(self.ids(kind="disagree"), [1, 2])                     # b predicts another class
        self.assertEqual(self.ids(kind="all"), [0, 4, 1, 3, 2])

    def test_filters_order_and_paging(self):
        self.assertEqual(self.ids(kind="all", true=0), [0, 1, 3])
        self.assertEqual(self.ids(kind="all", predicted=2), [4, 2])
        self.assertEqual(self.ids(kind="errors", order="asc"), [2, 1])
        page = self.cs.select("a", kind="all", offset=1, limit=2)
        self.assertEqual((page["total"], [it["i"] for it in page["items"]]), (5, [4, 1]))

    def test_one_row(self):
        row = self.cs.row(1, "a")
        self.assertEqual((row["label"], row["predicted"], row["correct"]), (0, 1, False))
        self.assertAlmostEqual(row["confidence"], 0.8, places=6)
        self.assertAlmostEqual(row["p_true"], 0.1, places=6)
        self.assertEqual(row["tags"], ["confident error"])
        self.assertEqual(self.cs.row(0, "a")["tags"], ["correct, for reference"])
        self.assertEqual(self.cs.row(0, "b")["tags"], [])                       # b has no tags in this table

    def test_unknown_names_are_refused(self):
        with self.assertRaises(ValueError):
            self.cs.select("c")
        with self.assertRaises(ValueError):
            self.cs.select("a", kind="everything")


@unittest.skipUnless(EXPLAIN_READY, "needs the stage 'explain' and the trained classifiers")
class TrainedExplanationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xai = XaiService(cpu=True)
        cls.cases = cls.xai.cases
        if not cls.cases.available:
            raise unittest.SkipTest(cls.cases.reason)

    def test_explaining_a_stored_error(self):
        model = self.cases.groups[0]
        first = self.cases.select(model, kind="errors", limit=1)["items"][0]
        out = self.xai.explain_case(first["i"], model, "last")
        stored = self.cases.table[f"probs_{model}"][first["i"]]
        # stored by the stage on the GPU in float16, recomputed here on the CPU in float32
        np.testing.assert_allclose(out["probabilities"][model], stored, atol=0.02)
        self.assertEqual(out["predicted"], int(stored.argmax()))
        self.assertEqual([m["role"] for m in out["maps"]], ["predicted", "true"])
        self.assertEqual(out["maps"][1]["class"], first["label"])
        self.assertEqual(out["maps"][0]["grid"], [4, 4])
        self.assertTrue(out["maps"][0]["overlay"].startswith("data:image/png;base64,"))
        self.assertEqual(set(out["probabilities"]), set(self.cases.groups))
        self.assertIsNotNone(out["masking"])

    def test_a_chosen_class_and_the_finer_stage(self):
        model = self.cases.groups[-1]
        first = self.cases.select(model, kind="correct", limit=1)["items"][0]
        other = (first["predicted"] + 1) % len(self.cases.class_names)
        out = self.xai.explain_case(first["i"], model, "previous", extra_class=other)
        self.assertEqual([(m["role"], m["class"]) for m in out["maps"]], [("predicted", first["predicted"]), ("chosen", other)])
        self.assertEqual(out["maps"][0]["grid"], [8, 8])
        with self.assertRaises(ValueError):
            self.xai.explain_case(first["i"], model, "first")
        with self.assertRaises(ValueError):
            self.xai.explain_case(self.cases.n, model)


if __name__ == "__main__":
    unittest.main()
