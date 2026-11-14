"""Image corruptions for the robustness tests and two breakdowns of detection errors (week 8).

Corruptions act on uint8 images (H, W, 3) in either channel order: brightness scaling, Gaussian blur,
Gaussian pixel noise and JPEG re-compression. They are applied where a camera or a video link
would degrade the picture: to the full prepared frame (960x540) before it is shrunk for the
detector, and to the crops for the classifier.

Error breakdowns, both at one IoU and one score threshold:
    recall_by_size      share of annotated objects found, per COCO size bucket (area in frame pixels)
    location_confusion  for every annotated object, the class of the best overlapping detection of
                        any class (or "missed"); and the detections that overlap no object
"""
from __future__ import annotations

import cv2
import numpy as np

from .detection import iou_matrix

SIZE_EDGES = (32 ** 2, 96 ** 2)          # COCO: small < 32x32 pixels <= medium < 96x96 pixels <= large
SIZE_NAMES = ("small", "medium", "large")


def corrupt(img, kind, level, rng=None):
    """A corrupted copy of the uint8 image `img`. `rng` (numpy Generator) is needed for noise."""
    if kind == "none":
        return img
    if kind == "brightness":
        return np.clip(np.rint(img.astype(np.float32) * float(level)), 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(level), sigmaY=float(level))
    if kind == "noise":
        if rng is None:
            raise ValueError("noise needs a random generator")
        return np.clip(np.rint(img + rng.normal(0.0, float(level), img.shape)), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(f"unknown corruption {kind!r}")


def size_bucket(boxes, edges=SIZE_EDGES):
    """0 small, 1 medium, 2 large, from the box area (x1, y1, x2, y2)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return np.digitize(area, edges)


def _above(pred, score_threshold):
    keep = np.asarray(pred["scores"]) >= score_threshold
    order = np.argsort(-np.asarray(pred["scores"])[keep], kind="stable")
    return (np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)[keep][order],
            np.asarray(pred["classes"])[keep][order])


def match_frame(pred, gt, score_threshold, iou=0.5):
    """Greedy matching in one frame. Detections with score >= score_threshold are taken in falling
    score order; each finds at most one annotated object of its own class with IoU >= iou (the
    unfound one it overlaps most). Returns (found flag per object, kept detection boxes, their
    classes, matched flag per kept detection)."""
    gb = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
    gc = np.asarray(gt["classes"])
    db, dc = _above(pred, score_threshold)
    found, matched = np.zeros(len(gb), bool), np.zeros(len(db), bool)
    if len(db) and len(gb):
        ious = iou_matrix(db, gb)
        for d in range(len(db)):
            cand = np.flatnonzero((gc == dc[d]) & ~found & (ious[d] >= iou))
            if len(cand):
                found[cand[np.argmax(ious[d, cand])]] = True
                matched[d] = True
    return found, db, dc, matched


def recall_by_size(predictions, ground_truth, score_threshold, iou=0.5, edges=SIZE_EDGES):
    """Per size bucket: annotated objects, and how many of them `match_frame` finds."""
    total, found = np.zeros(len(edges) + 1, int), np.zeros(len(edges) + 1, int)
    for pred, gt in zip(predictions, ground_truth):
        gb = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
        if len(gb) == 0:
            continue
        buckets = size_bucket(gb, edges)
        np.add.at(total, buckets, 1)
        hit, _, _, _ = match_frame(pred, gt, score_threshold, iou)
        np.add.at(found, buckets[hit], 1)
    recall = np.where(total > 0, found / np.maximum(total, 1), np.nan)
    return {"buckets": list(SIZE_NAMES[:len(edges) + 1]), "objects": total.tolist(), "found": found.tolist(),
            "recall": recall.tolist()}


def location_confusion(predictions, ground_truth, n_classes, score_threshold, iou=0.5):
    """Rows: true class. Columns: class of the highest-scoring detection (score >= threshold, any
    class) that overlaps the object with IoU >= iou, or column n_classes ("missed") if none does.
    Also counts, per predicted class, the detections that overlap no object at that IoU."""
    cm = np.zeros((n_classes, n_classes + 1), int)
    background = np.zeros(n_classes, int)
    for pred, gt in zip(predictions, ground_truth):
        gb = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
        gc = np.asarray(gt["classes"])
        db, dc = _above(pred, score_threshold)
        ious = iou_matrix(db, gb) if len(db) and len(gb) else np.zeros((len(db), len(gb)))
        for g in range(len(gb)):
            hits = np.flatnonzero(ious[:, g] >= iou) if len(db) else np.zeros(0, int)
            cm[gc[g], dc[hits[0]] if len(hits) else n_classes] += 1      # db is sorted by score
        if len(db):
            lonely = (ious.max(1) < iou) if len(gb) else np.ones(len(db), bool)
            np.add.at(background, dc[lonely], 1)
    return {"matrix": cm.tolist(), "false_positives_per_class": background.tolist()}
