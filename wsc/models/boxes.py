"""Box geometry for the detectors, in PyTorch: IoU, complete IoU, non-maximum suppression.

Boxes are (x1, y1, x2, y2) in pixels unless a name says otherwise. Written here because the
project does not use torchvision; every function is checked against a direct computation in
tests/test_detection.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def xywh_to_xyxy(b):
    return torch.cat([b[..., :2], b[..., :2] + b[..., 2:4]], -1)


def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a, b):
    """Pairwise IoU: a (N, 4), b (M, 4) -> (N, M)."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter).clamp(min=1e-9)


def complete_iou(a, b, eps=1e-7):
    """Complete IoU of matching boxes, a and b (..., 4) -> (...).

    CIoU = IoU - d^2 / c^2 - alpha v, where d is the distance between the box centres, c the
    diagonal of the smallest box enclosing both, v = 4/pi^2 (atan(w_b/h_b) - atan(w_a/h_a))^2
    measures the difference in aspect ratio and alpha = v / (1 - IoU + v) (Zheng et al., 2020).
    """
    w1, h1 = a[..., 2] - a[..., 0], (a[..., 3] - a[..., 1]).clamp(min=eps)
    w2, h2 = b[..., 2] - b[..., 0], (b[..., 3] - b[..., 1]).clamp(min=eps)
    inter = ((torch.minimum(a[..., 2], b[..., 2]) - torch.maximum(a[..., 0], b[..., 0])).clamp(min=0)
             * (torch.minimum(a[..., 3], b[..., 3]) - torch.maximum(a[..., 1], b[..., 1])).clamp(min=0))
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = torch.maximum(a[..., 2], b[..., 2]) - torch.minimum(a[..., 0], b[..., 0])
    ch = torch.maximum(a[..., 3], b[..., 3]) - torch.minimum(a[..., 1], b[..., 1])
    c2 = cw ** 2 + ch ** 2 + eps
    d2 = ((b[..., 0] + b[..., 2] - a[..., 0] - a[..., 2]) ** 2 + (b[..., 1] + b[..., 3] - a[..., 1] - a[..., 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (d2 / c2 + v * alpha)


def nms(boxes, scores, iou_threshold):
    """Greedy non-maximum suppression: indices of the kept boxes, highest score first.

    The IoU matrix is computed in one go on the boxes' device; the greedy pass then runs over a
    boolean matrix on the CPU and only does work for boxes that are kept.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True)
    overlap = (box_iou(boxes[order], boxes[order]) > iou_threshold).cpu().numpy()
    suppressed = np.zeros(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= overlap[i]
    return order[torch.as_tensor(keep, device=boxes.device)]


def batched_nms(boxes, scores, classes, iou_threshold):
    """NMS within each class: boxes of different classes are moved apart so they never overlap."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    offset = classes.to(boxes.dtype)[:, None] * (boxes.max() + 1.0)
    return nms(boxes + offset, scores, iou_threshold)
