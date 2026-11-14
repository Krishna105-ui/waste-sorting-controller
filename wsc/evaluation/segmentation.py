"""Segmentation metrics: per-pixel confusion, IoU, mean IoU, Dice; IoU between instance masks.

Semantic labels: 0 is background, 1..C the classes; 255 marks pixels to ignore.
  IoU_c  = TP / (TP + FP + FN)          Dice_c = 2 TP / (2 TP + FP + FN)
mIoU is reported twice: over the C material classes (the headline number) and over C + 1 including
background. A class absent from both the prediction and the ground truth of the evaluated set has
no IoU and is left out of the mean.
"""
from __future__ import annotations

import numpy as np
import torch

IGNORE = 255


def confusion(pred, target, n_labels):
    """Pixel confusion counts [true, predicted] over labels 0..n_labels-1, ignoring 255 in target."""
    pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
    keep = target != IGNORE
    return np.bincount(target[keep].astype(np.int64) * n_labels + pred[keep].astype(np.int64),
                       minlength=n_labels * n_labels).reshape(n_labels, n_labels)


def confusion_torch(pred, target, n_labels):
    keep = target != IGNORE
    idx = target[keep].long() * n_labels + pred[keep].long()
    return torch.bincount(idx, minlength=n_labels * n_labels).reshape(n_labels, n_labels).cpu().numpy()


def scores(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    dice = np.where(denom > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return {"iou": iou.tolist(), "dice": dice.tolist(),
            "miou_classes": float(np.nanmean(iou[1:])) if np.isfinite(iou[1:]).any() else float("nan"),
            "miou_with_background": float(np.nanmean(iou)),
            "mdice_classes": float(np.nanmean(dice[1:])) if np.isfinite(dice[1:]).any() else float("nan"),
            "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)), "pixels": int(cm.sum())}


def mask_iou(pred, gt):
    """IoU of every predicted mask with every ground-truth mask: pred (n, H, W), gt (m, H, W) bool -> (n, m)."""
    if isinstance(pred, np.ndarray):
        pred, gt = torch.from_numpy(pred), torch.from_numpy(gt)
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return np.zeros((pred.shape[0], gt.shape[0]))
    p = pred.reshape(pred.shape[0], -1).float()
    g = gt.reshape(gt.shape[0], -1).float().to(p.device)
    inter = p @ g.T
    union = p.sum(1, keepdim=True) + g.sum(1)[None] - inter
    return (inter / union.clamp(min=1)).cpu().numpy().astype(np.float64)


def area_purity(label_map, target_labels):
    """Pixels of the target labels / pixels of all non-background labels (NaN without objects)."""
    lm = np.asarray(label_map)
    objects = (lm > 0) & (lm != IGNORE)
    total = int(objects.sum())
    return float(np.isin(lm, target_labels).sum() / total) if total else float("nan")
