"""Which detections count: per-class score thresholds and cross-class duplicate suppression.

One function, used by the application chain (`wsc/app/pipeline.py`) and by the stage "qc" that chooses
the settings on the validation scenes, so both apply exactly the same rule.

  thresholds   one score threshold per class (a detection of class c counts if its score >= thresholds[c])
  agnostic_iou the detector's NMS runs per class, so one object can keep a box of two classes. With a value,
               a detection is dropped when it overlaps a higher-scoring kept detection by more than this IoU
               (class-agnostic NMS over the survivors; the detector's own NMS has already removed same-class
               overlaps above its IoU of 0.6, so above that value only boxes of another class are dropped).
               None keeps them all.
"""
from __future__ import annotations

import numpy as np

from .tracker import _iou


def select_detections(boxes, scores, classes, thresholds, agnostic_iou=None):
    """Returns the boxes, scores and classes that count, sorted by score (highest first)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    scores, classes = np.asarray(scores, np.float64).reshape(-1), np.asarray(classes).reshape(-1).astype(np.int64)
    thr = np.asarray(thresholds, np.float64)
    keep = scores >= thr[classes] if len(scores) else np.zeros(0, bool)
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    order = np.argsort(-scores, kind="stable")
    boxes, scores, classes = boxes[order], scores[order], classes[order]
    if agnostic_iou is not None and len(boxes) > 1:
        iou = _iou(boxes, boxes)
        kept = []
        for i in range(len(boxes)):
            if all(iou[i, j] <= agnostic_iou for j in kept):
                kept.append(i)
        boxes, scores, classes = boxes[kept], scores[kept], classes[kept]
    return boxes, scores, classes
