"""Active learning: a review queue of the detections the detector is unsure of, and the verified dataset an operator
builds from it (stage "active" measures what the corrected crops are worth).

    uncertain      a detection scored at least `low` (configs/active.yaml) but below the threshold of its class, so the
                   application does not count it. Its crop (cut as "prepare" cut the training crops) is queued.
    queue          outputs/review/queue/<id>.png and <id>.json: crop, detector's class and score, source, frame, box
    verified       data/verified/<label>/<id>.png and data/verified/labels.csv, one row per crop an operator labelled:
                   one of the 8 classes, "not_waste" (no object, or not waste) or "unknown" (none of the classes)

Each queued crop is written once; labelling moves it from the queue to the verified folder. Crops from a TEST scene
(the demo video is one) are marked, and the stage "active" refuses them, so they cannot leak into the test split.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..core import REPO

QUEUE = REPO / "outputs" / "review" / "queue"
VERIFIED = REPO / "data" / "verified"
EXTRA_LABELS = ("not_waste", "unknown")
ITEM_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")
FIELDS = ["id", "label", "detector_class", "detector_score", "source", "test_scene", "frame", "x1", "y1", "x2", "y2",
          "queued", "labelled"]


def settings():
    return yaml.safe_load((REPO / "configs" / "active.yaml").read_text(encoding="utf-8"))["queue"]


def is_test_source(source):
    """True for the demo video and for frames of the prepared test split: their crops must never be trained on."""
    s = str(source).replace("\\", "/").lower()
    return "sortwaste_test_scene" in s or "/images/test" in s or s.startswith("test")


class ReviewQueue:
    """Collects the uncertain detections of one run, at most one frame in `every` and `cap` crops in all."""

    def __init__(self, source, run_id, class_names, root=None, every=None, cap=None):
        cfg = settings()
        self.root = Path(root or QUEUE)
        self.source, self.run_id, self.class_names = str(source), run_id, list(class_names)
        self.every, self.cap = int(every or cfg["every_frames"]), int(cap or cfg["max_per_run"])
        self.saved = 0

    def add(self, frame_bgr, frame_index, boxes, scores, classes):
        """Queue the uncertain detections of one frame; returns how many were saved."""
        from ..dashboard.explain import object_crops
        if not len(boxes) or frame_index % self.every or self.saved >= self.cap:
            return 0
        crops, kept = object_crops(frame_bgr, boxes)
        self.root.mkdir(parents=True, exist_ok=True)
        n = 0
        for crop, j in zip(crops, kept):
            if self.saved >= self.cap:
                break
            item = f"{self.run_id}_{frame_index:06d}_{j}"
            cv2.imwrite(str(self.root / f"{item}.png"), crop[..., ::-1])
            meta = {"id": item, "detector_class": self.class_names[int(classes[j])], "detector_score": round(float(scores[j]), 4),
                    "source": self.source, "test_scene": is_test_source(self.source), "frame": int(frame_index),
                    "box": [round(float(v), 1) for v in boxes[j]], "queued": time.strftime("%Y-%m-%d %H:%M:%S")}
            (self.root / f"{item}.json").write_text(json.dumps(meta), encoding="utf-8")
            self.saved += 1
            n += 1
        return n


def pending(root=None, limit=200):
    """Queued items, oldest first."""
    root = Path(root or QUEUE)
    if not root.is_dir():
        return []
    items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*.json"))[:limit]]
    return [i for i in items if (root / f"{i['id']}.png").exists()]


def queue_size(root=None):
    root = Path(root or QUEUE)
    return len(list(root.glob("*.json"))) if root.is_dir() else 0


def crop_path(item_id, root=None):
    if not ITEM_ID.match(str(item_id)):
        raise ValueError("not a queue item")
    p = Path(root or QUEUE) / f"{item_id}.png"
    if not p.is_file():
        raise ValueError("no such queue item")
    return p


def label(item_id, value, class_names, root=None, verified=None):
    """Record the operator's label: the crop moves to verified/<label>/, a row is added to labels.csv. "discard"
    removes the item without a label."""
    root, verified = Path(root or QUEUE), Path(verified or VERIFIED)
    png = crop_path(item_id, root)
    meta_path = root / f"{item_id}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if value == "discard":
        png.unlink()
        meta_path.unlink()
        return {"ok": True, "id": item_id, "label": None}
    if value not in list(class_names) + list(EXTRA_LABELS):
        raise ValueError(f"label must be one of the classes, {', '.join(EXTRA_LABELS)} or discard")
    (verified / value).mkdir(parents=True, exist_ok=True)
    png.replace(verified / value / png.name)
    table = verified / "labels.csv"
    new = not table.exists()
    with open(table, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        x1, y1, x2, y2 = meta["box"]
        w.writerow({"id": item_id, "label": value, "detector_class": meta["detector_class"],
                    "detector_score": meta["detector_score"], "source": meta["source"], "test_scene": int(meta["test_scene"]),
                    "frame": meta["frame"], "x1": x1, "y1": y1, "x2": x2, "y2": y2, "queued": meta["queued"],
                    "labelled": time.strftime("%Y-%m-%d %H:%M:%S")})
    meta_path.unlink()
    return {"ok": True, "id": item_id, "label": value}


def verified_rows(verified=None):
    table = Path(verified or VERIFIED) / "labels.csv"
    if not table.exists():
        return []
    with open(table, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_verified(class_names, verified=None):
    """The operator's crops of the known classes that may be trained on: (crops uint8 RGB, labels, rows, refused),
    refused = rows from test scenes (they would leak into the test split) or whose file is gone."""
    verified = Path(verified or VERIFIED)
    crops, labels, rows, refused = [], [], [], []
    for r in verified_rows(verified):
        if r["label"] not in class_names:
            continue                                   # not_waste / unknown: no class to train
        p = verified / r["label"] / f"{r['id']}.png"
        if int(r["test_scene"]) or is_test_source(r["source"]) or not p.exists():
            refused.append(r)
            continue
        crops.append(cv2.imread(str(p))[..., ::-1])
        labels.append(class_names.index(r["label"]))
        rows.append(r)
    size = crops[0].shape[0] if crops else 128
    return (np.stack(crops) if crops else np.zeros((0, size, size, 3), np.uint8)), np.array(labels, np.int64), rows, refused
