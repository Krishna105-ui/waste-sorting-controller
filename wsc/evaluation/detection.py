"""COCO-style detection metrics on NumPy arrays: average precision per class and IoU threshold.

Procedure (the one of the COCO evaluation, written out):
  * per image and class, at most `max_detections` detections (highest scores) take part;
  * detections of one class are sorted by score over all images; each in turn is matched to the
    not yet matched ground-truth box of the same image and class with the highest IoU, if that IoU
    reaches the threshold (a true positive), otherwise it is a false positive;
  * precision is made monotone (running maximum from the right) and sampled at 101 recall points
    0, 0.01, ..., 1; AP is the mean of those samples;
  * a class without ground truth in the evaluated set has no AP and is left out of the mean.
mAP@0.5 uses the threshold 0.5; mAP@0.5:0.95 averages the ten thresholds 0.50, 0.55, ..., 0.95.
Boxes are (x1, y1, x2, y2).
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def iou_matrix(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def interpolated_ap(tp, n_gt):
    """AP from true-positive flags of detections sorted by score, and the number of ground-truth boxes."""
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    tp = np.asarray(tp, dtype=np.float64)
    if tp.size == 0:
        return 0.0, np.zeros(0), np.zeros(0)
    ctp, cfp = np.cumsum(tp), np.cumsum(1.0 - tp)
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    monotone = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(monotone), monotone[np.minimum(idx, len(monotone) - 1)], 0.0)
    return float(sampled.mean()), recall, precision


def match_class(dets, gts, threshold, ious=None):
    """dets: list over images of (boxes (n, 4), scores (n,)); gts: list over images of boxes (m, 4);
    ious: optional list over images of (n, m) overlap matrices (mask IoU) used instead of box IoU.

    Returns the true-positive flags and scores of all detections, sorted by score (stable)."""
    entries = [(img, i, s) for img, (_, scores) in enumerate(dets) for i, s in enumerate(scores)]
    entries.sort(key=lambda e: -e[2])
    if ious is None:
        ious = [iou_matrix(d[0], g) if len(d[0]) and len(g) else np.zeros((len(d[0]), len(g)))
                for d, g in zip(dets, gts)]
    taken = [np.zeros(len(g), dtype=bool) for g in gts]
    tp = np.zeros(len(entries))
    for k, (img, i, _) in enumerate(entries):
        if ious[img].shape[1] == 0:
            continue
        row = np.where(taken[img], -1.0, ious[img][i])
        j = int(row.argmax())
        if row[j] >= threshold:
            taken[img][j] = True
            tp[k] = 1.0
    return tp, np.array([e[2] for e in entries])


def evaluate_detections(predictions, ground_truth, n_classes, max_detections=100, ious=None):
    """predictions: list over images of dicts {"boxes" (n, 4), "scores" (n,), "classes" (n,)};
    ground_truth: list over images of dicts {"boxes" (m, 4), "classes" (m,)}.
    ious: optional list over images of (n, m) matrices, overlap of every prediction with every
    ground-truth object of that image in the given order; for mask AP these are mask IoUs.

    Returns AP per class and threshold, mAP@0.5, mAP@0.5:0.95, and precision / recall of each class
    at IoU 0.5 for the operating threshold that maximises F1."""
    ap = np.full((n_classes, len(IOU_THRESHOLDS)), np.nan)
    n_gt = np.zeros(n_classes, dtype=int)
    best_f1 = []
    curves = {}
    for c in range(n_classes):
        dets, gts, sub_ious = [], [], []
        for k, (p, g) in enumerate(zip(predictions, ground_truth)):
            pb, ps_, pc = np.asarray(p["boxes"]).reshape(-1, 4), np.asarray(p["scores"]), np.asarray(p["classes"])
            sel = np.flatnonzero(pc == c)
            sel = sel[np.argsort(-ps_[sel], kind="stable")][:max_detections]
            dets.append((pb[sel], ps_[sel]))
            gb, gc = np.asarray(g["boxes"]).reshape(-1, 4), np.asarray(g["classes"])
            gts.append(gb[gc == c])
            if ious is not None:
                sub_ious.append(np.asarray(ious[k]).reshape(len(pc), len(gc))[np.ix_(sel, np.flatnonzero(gc == c))])
        n_gt[c] = sum(len(g) for g in gts)
        for t, thr in enumerate(IOU_THRESHOLDS):
            tp, scores = match_class(dets, gts, thr, sub_ious if ious is not None else None)
            ap[c, t], recall, precision = interpolated_ap(tp, n_gt[c])
            if t == 0 and n_gt[c]:
                curves[c] = {"recall": recall, "precision": precision, "scores": scores}
                if len(recall):
                    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
                    k = int(f1.argmax())
                    best_f1.append({"class": c, "f1": float(f1[k]), "precision": float(precision[k]),
                                    "recall": float(recall[k]), "score_threshold": float(scores[k])})
                else:
                    best_f1.append({"class": c, "f1": 0.0, "precision": 0.0, "recall": 0.0, "score_threshold": None})
    present = n_gt > 0
    ap50_95 = [float(ap[c].mean()) if present[c] else float("nan") for c in range(n_classes)]
    return {
        "ap": ap.tolist(), "n_gt": n_gt.tolist(), "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "ap50_per_class": ap[:, 0].tolist(), "ap50_95_per_class": ap50_95,
        "map50": float(np.mean(ap[present, 0])) if present.any() else float("nan"),
        "map50_95": float(np.mean(ap[present])) if present.any() else float("nan"),
        "map75": float(np.mean(ap[present, 5])) if present.any() else float("nan"),
        "best_f1": best_f1, "curves": curves,
    }
