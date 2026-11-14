"""Checks of the prepared data on disk (output of "train.bat prepare").

These tests compare data/processed/ with the raw datasets, which they only read.
They are skipped, with a message, when the prepare stage has not been run.
"""
import collections
import csv
import json
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import prepare_data as pd  # noqa: E402

PROCESSED = REPO / "data" / "processed"
SPLITS = REPO / "data" / "splits"
SPLIT_ORDER = ["train", "val", "test"]


@unittest.skipUnless((PROCESSED / "manifest.json").exists(),
                     "data/processed is missing: run 'train.bat prepare' first")
class PreparedDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))
        cls.dcfg = yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
        cls.pcfg = yaml.safe_load((REPO / "configs" / "prepare.yaml").read_text(encoding="utf-8"))
        cls.seed = int(cls.dcfg["seed"])
        cls.width, cls.height = cls.manifest["frame_size"]
        cls.proc, cls.anns = {}, {}
        for key in cls.dcfg["datasets"]:
            for split in SPLIT_ORDER:
                data = json.loads((PROCESSED / key / f"{split}.json").read_text(encoding="utf-8"))
                cls.proc[(key, split)] = data
                by_image = collections.defaultdict(list)
                for a in data["annotations"]:
                    by_image[a["image_id"]].append(a)
                cls.anns[(key, split)] = by_image
        cls._raw = {}

    def raw(self, key, split):
        """Raw COCO file of one split, as {image_id: [annotations]} (read-only)."""
        if (key, split) not in self._raw:
            cfg = self.dcfg["datasets"][key]
            path = (REPO / cfg["root"] / cfg["splits"][split]["coco"]).resolve()
            coco = json.loads(path.read_text(encoding="utf-8"))
            by_image = collections.defaultdict(list)
            for a in coco["annotations"]:
                by_image[a["image_id"]].append(a)
            self._raw[(key, split)] = (coco, by_image)
        return self._raw[(key, split)]

    def raw_image_path(self, key, split, im):
        cfg = self.dcfg["datasets"][key]
        return (REPO / cfg["root"] / cfg["splits"][split]["images"] / im["source_file"]).resolve()

    # ------------------------------------------------------------------ splits
    def test_no_frame_is_in_two_splits(self):
        for key in self.dcfg["datasets"]:
            names = {s: {im["file_name"] for im in self.proc[(key, s)]["images"]} for s in SPLIT_ORDER}
            frames = {s: {(im["video"], im["frame"]) for im in self.proc[(key, s)]["images"]} for s in SPLIT_ORDER}
            for s in SPLIT_ORDER:
                self.assertEqual(len(frames[s]), len(self.proc[(key, s)]["images"]), f"{key}/{s}: a frame is stored twice")
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                self.assertEqual(names[a] & names[b], set(), f"{key}: file in {a} and {b}")
                self.assertEqual(frames[a] & frames[b], set(), f"{key}: video frame in {a} and {b}")

    def test_no_object_is_shared_between_training_and_held_out_data(self):
        tracks = {}
        for s in SPLIT_ORDER:
            video = {im["id"]: im["video"] for im in self.proc[("sortwaste", s)]["images"]}
            tracks[s] = {(video[a["image_id"]], a["track_id"]) for a in self.proc[("sortwaste", s)]["annotations"]}
        self.assertTrue(tracks["train"] and tracks["val"] and tracks["test"])
        self.assertEqual(tracks["train"] & tracks["val"], set())
        self.assertEqual(tracks["train"] & tracks["test"], set())

    def test_published_evaluation_splits_are_complete(self):
        for key, split in (("sortwaste", "val"), ("sortwaste", "test"), ("zerowaste_f", "test")):
            coco, _ = self.raw(key, split)
            self.assertEqual(len(self.proc[(key, split)]["images"]), len(coco["images"]), f"{key}/{split}")

    def test_dropped_frame_counts_match_the_dataset_card(self):
        expected = self.pcfg["decisions"]["expected"]
        for key, want in expected.items():
            got = {s: self.manifest["datasets"][key]["splits"][s]["frames_dropped"] for s in SPLIT_ORDER}
            self.assertEqual(got, want["frames_dropped"], key)

    def test_split_lists_match_the_annotation_files(self):
        for (key, split), data in self.proc.items():
            listed = (SPLITS / f"{key}_{split}.txt").read_text(encoding="utf-8").split()
            self.assertEqual(sorted(listed), sorted(Path(im["file_name"]).stem for im in data["images"]))

    # ------------------------------------------------------------- annotations
    def test_boxes_survive_the_round_trip(self):
        """Processed box, scaled back, equals the raw box (SortWaste) or polygon extent (ZeroWaste-f)."""
        rng = random.Random(self.seed)
        for key in self.dcfg["datasets"]:
            polygons = self.manifest["datasets"][key]["has_polygons"]
            for split in SPLIT_ORDER:
                _, raw_by_image = self.raw(key, split)
                images = [im for im in self.proc[(key, split)]["images"] if self.anns[(key, split)][im["id"]]]
                for im in rng.sample(images, 7):
                    sx, sy = im["width"] / im["source_width"], im["height"] / im["source_height"]
                    raw = {a["id"]: a for a in raw_by_image[im["id"]]}
                    for a in self.anns[(key, split)][im["id"]]:
                        r = raw[a["id"]]
                        if polygons and a["bbox_source"] == "polygon":
                            box = pd.polygon_extent(pd.valid_polygon_parts(r["segmentation"]))
                        else:
                            x, y, w, h = r["bbox"]
                            box = (x, y, x + w, y + h)
                        x0, y0, x1, y1 = pd.clip_box(box, im["source_width"], im["source_height"])
                        want = [x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy]
                        np.testing.assert_allclose(a["bbox"], want, atol=0.011, err_msg=f"{key}/{split}/{im['file_name']}")
                        x, y, w, h = a["bbox"]
                        self.assertTrue(0 <= x and 0 <= y and x + w <= im["width"] + 0.011 and y + h <= im["height"] + 0.011)
                        self.assertEqual(self.proc[(key, split)]["categories"][a["category_id"]]["name"],
                                         {c["id"]: c["name"] for c in self.raw(key, split)[0]["categories"]}[r["category_id"]])

    def test_every_annotation_points_to_a_listed_image_and_class(self):
        for (key, split), data in self.proc.items():
            ids = {im["id"] for im in data["images"]}
            n_classes = len(data["categories"])
            self.assertEqual(len(ids), len(data["images"]))
            for a in data["annotations"]:
                self.assertIn(a["image_id"], ids)
                self.assertTrue(0 <= a["category_id"] < n_classes)
                self.assertTrue(a["bbox"][2] > 0 and a["bbox"][3] > 0)

    # ------------------------------------------------------------------ pixels
    def test_stored_frames_are_the_resized_raw_frames(self):
        rng = random.Random(self.seed + 1)
        for key in self.dcfg["datasets"]:
            for split in SPLIT_ORDER:
                for im in rng.sample(self.proc[(key, split)]["images"], 3):
                    stored = cv2.imread(str(PROCESSED / key / "images" / split / im["file_name"]), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(stored, im["file_name"])
                    self.assertEqual(stored.shape, (self.height, self.width, 3))
                    raw = cv2.imread(str(self.raw_image_path(key, split, im)), cv2.IMREAD_COLOR)
                    want = cv2.resize(raw, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    diff = float(np.abs(stored.astype(np.int16) - want.astype(np.int16)).mean())
                    self.assertLess(diff, 3.0, f"{key}/{split}/{im['file_name']}: mean abs difference {diff:.2f}")

    def test_semantic_masks_agree_with_the_scaled_polygons(self):
        key = "zerowaste_f"
        n_classes = len(self.proc[(key, "train")]["categories"])
        rng = random.Random(self.seed + 2)
        for split in SPLIT_ORDER:
            images = [im for im in self.proc[(key, split)]["images"] if self.anns[(key, split)][im["id"]]]
            agreement = []
            for im in rng.sample(images, 8):
                mask = cv2.imread(str(PROCESSED / key / "sem_seg" / split / (Path(im["file_name"]).stem + ".png")),
                                  cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(mask, im["file_name"])
                self.assertEqual(mask.shape, (self.height, self.width))
                self.assertLessEqual(int(mask.max()), n_classes)
                label = np.zeros_like(mask)
                for a in self.anns[(key, split)][im["id"]]:
                    for part in a["segmentation"]:
                        pts = np.round(np.array(part, np.float32).reshape(-1, 2)).astype(np.int32)
                        cv2.fillPoly(label, [pts], a["category_id"] + 1)
                agreement.append(float((label == mask).mean()))
            self.assertGreater(min(agreement), 0.95, f"{split}: {agreement}")
            self.assertGreater(sum(agreement) / len(agreement), 0.98, f"{split}: {agreement}")

    # ------------------------------------------------------------------- crops
    def load_crops(self, split):
        crop_dir = PROCESSED / "sortwaste" / "crops"
        with open(crop_dir / f"crops_{split}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows, np.load(crop_dir / f"crops_{split}.npy", mmap_mode="r")

    def test_crop_index_and_array_agree(self):
        ccfg = self.pcfg["crops"]
        for split in SPLIT_ORDER:
            rows, crops = self.load_crops(split)
            self.assertEqual(crops.shape, (len(rows), ccfg["size"], ccfg["size"], 3))
            self.assertEqual(crops.dtype, np.uint8)
            self.assertEqual([int(r["crop_id"]) for r in rows], list(range(len(rows))))
            stems = {Path(im["file_name"]).stem for im in self.proc[("sortwaste", split)]["images"]}
            per_track = collections.Counter()
            track_class = {}
            for r in rows:
                self.assertIn(r["image"], stems)
                self.assertTrue(0 <= int(r["class_id"]) < 8)
                self.assertGreaterEqual(min(float(r["w"]), float(r["h"])), ccfg["min_side_px"])
                per_track[(r["video"], r["track_id"])] += 1
                self.assertEqual(track_class.setdefault((r["video"], r["track_id"]), r["class_id"]), r["class_id"])
            self.assertLessEqual(max(per_track.values()), ccfg["max_per_track"])

    def test_stored_crops_are_cut_from_the_right_place(self):
        """Recut a few crops from the raw frames; they must equal the stored ones bit for bit."""
        ccfg = self.pcfg["crops"]
        rng = random.Random(self.seed + 3)
        for split in SPLIT_ORDER:
            rows, crops = self.load_crops(split)
            by_stem = {Path(im["file_name"]).stem: im for im in self.proc[("sortwaste", split)]["images"]}
            for r in rng.sample(rows, 6):
                raw = cv2.imread(str(self.raw_image_path("sortwaste", split, by_stem[r["image"]])), cv2.IMREAD_COLOR)
                x, y, w, h = (float(r[k]) for k in "xywh")
                side = max(w, h) * (1.0 + 2.0 * ccfg["margin"])
                want = pd.square_crop(raw, x + w / 2, y + h / 2, side, ccfg["size"])[..., ::-1]
                np.testing.assert_array_equal(np.asarray(crops[int(r["crop_id"])]), want)

    # ------------------------------------------------------------ stream table
    def test_stream_table_matches_the_annotations(self):
        with open(PROCESSED / "sortwaste" / "stream_frames.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        names = [c["name"] for c in self.proc[("sortwaste", "train")]["categories"]]
        self.assertEqual(len(rows), sum(len(self.proc[("sortwaste", s)]["images"]) for s in SPLIT_ORDER))
        objects, tracks_in_scene = {}, collections.defaultdict(set)
        for s in SPLIT_ORDER:
            images = {im["id"]: im for im in self.proc[("sortwaste", s)]["images"]}
            for im in images.values():
                objects[(s, Path(im["file_name"]).stem)] = collections.Counter()
            for a in self.proc[("sortwaste", s)]["annotations"]:
                im = images[a["image_id"]]
                objects[(s, Path(im["file_name"]).stem)][names[a["category_id"]]] += 1
                tracks_in_scene[(s, im["scene"])].add(a["track_id"])
        new_in_scene, frames_in_scene = collections.Counter(), collections.defaultdict(list)
        for r in rows:
            want = objects[(r["split"], r["image"])]
            for n in names:
                self.assertEqual(int(r[f"count_{n}"]), want[n], r["image"])
            self.assertEqual(int(r["objects"]), sum(want.values()))
            new_in_scene[(r["split"], r["scene"])] += sum(int(r[f"new_{n}"]) for n in names)
            frames_in_scene[(r["split"], r["scene"])].append(int(r["frame"]))
        for scene, frames in frames_in_scene.items():
            self.assertEqual(frames, list(range(frames[0], frames[0] + len(frames))), f"gap inside scene {scene}")
            self.assertEqual(new_in_scene[scene], len(tracks_in_scene[scene]), f"scene {scene}")


if __name__ == "__main__":
    unittest.main()
