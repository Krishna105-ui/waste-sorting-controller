"""Label assignment and losses of the two detectors.

WasteYOLO-R18 (anchor-free), following the task-aligned recipe of YOLOv8 / TOOD:
  assignment  for every ground-truth box, the anchor points inside it are ranked by the alignment
              metric t = s^alpha * IoU^beta (s: predicted score of the box's class, IoU of the
              predicted box with the ground truth); the top k become positives. A point claimed by
              several boxes goes to the one it overlaps most. Positives get a soft class target:
              t normalised so that each box's best point gets that point's IoU.
  losses      classes: binary cross-entropy against the soft targets, summed over all points and
              classes and divided by the sum of the targets; boxes: 1 - complete IoU and the
              distribution focal loss of the four side distances, both weighted by the targets.
RetinaNet-R18 (anchor-based):
  assignment  an anchor is positive if its IoU with a ground-truth box is at least 0.5, negative
              below 0.4 and ignored in between; every box also claims its best anchor.
  losses      sigmoid focal loss (alpha 0.25, gamma 2) over positives and negatives, L1 on the
              encoded box offsets of the positives, both divided by the number of positives.

Targets come as a padded tensor (B, M, 5): class, x1, y1, x2, y2 in input pixels, and a mask (B, M).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..models.boxes import box_iou, complete_iou
from ..models.detection import (anchor_points, box_to_distance, distance_to_box, distribution_to_distance,
                                encode_boxes)


# --------------------------------------------------------------------------- #
# WasteYOLO
# --------------------------------------------------------------------------- #
@torch.no_grad()
def task_aligned_assign(pd_scores, pd_boxes, points, gt_labels, gt_boxes, gt_mask, topk=10, alpha=0.5, beta=6.0,
                        eps=1e-9, return_index=False):
    """pd_scores (B, A, C) probabilities, pd_boxes (B, A, 4) pixels, points (A, 2) pixels,
    gt_labels (B, M) long, gt_boxes (B, M, 4), gt_mask (B, M) bool.

    Returns target boxes (B, A, 4), soft class targets (B, A, C) and the positive mask (B, A); with
    return_index also the index of the assigned box per point (B, A) (instance masks need it)."""
    b, a, c = pd_scores.shape
    m = gt_boxes.shape[1]
    if m == 0:
        empty = (torch.zeros_like(pd_boxes), torch.zeros_like(pd_scores),
                 torch.zeros(b, a, dtype=torch.bool, device=pd_scores.device))
        return empty + (torch.zeros(b, a, dtype=torch.long, device=pd_scores.device),) if return_index else empty
    # anchor point strictly inside the box
    lt = points[None, None] - gt_boxes[:, :, None, :2]
    rb = gt_boxes[:, :, None, 2:] - points[None, None]
    inside = torch.cat([lt, rb], -1).amin(-1) > eps                                     # (B, M, A)
    valid = inside & gt_mask[:, :, None]
    # alignment metric
    batch_idx = torch.arange(b, device=pd_scores.device)[:, None].expand(b, m)
    scores = pd_scores[batch_idx, :, gt_labels.clamp(min=0)]                             # (B, M, A)
    overlaps = complete_iou(gt_boxes[:, :, None, :].expand(b, m, a, 4),
                            pd_boxes[:, None, :, :].expand(b, m, a, 4)).clamp(min=0)
    overlaps = torch.where(valid, overlaps, torch.zeros_like(overlaps))
    align = scores.pow(alpha) * overlaps.pow(beta)
    align = torch.where(valid, align, torch.zeros_like(align))
    # top k anchor points per box
    k = min(topk, a)
    top_idx = align.topk(k, dim=-1).indices                                              # (B, M, k)
    topk_mask = torch.zeros_like(align, dtype=torch.bool).scatter_(-1, top_idx, True)
    pos = topk_mask & valid                                                              # (B, M, A)
    # a point claimed by several boxes goes to the box it overlaps most
    multiple = pos.sum(1) > 1                                                            # (B, A)
    if multiple.any():
        best = torch.where(pos, overlaps, torch.full_like(overlaps, -1.0)).argmax(1)    # (B, A)
        only_best = F.one_hot(best, m).permute(0, 2, 1).bool()
        pos = torch.where(multiple[:, None, :], pos & only_best, pos)
    fg = pos.any(1)                                                                      # (B, A)
    gt_idx = pos.float().argmax(1)                                                       # (B, A)
    target_boxes = gt_boxes[batch_idx[:, :1].expand(b, a), gt_idx]                       # (B, A, 4)
    target_labels = gt_labels[batch_idx[:, :1].expand(b, a), gt_idx].clamp(min=0)
    # soft targets: alignment normalised per box so that the best point gets its IoU
    align = align * pos
    best_overlap = (overlaps * pos).amax(-1, keepdim=True)                               # over the box's positives
    norm = (align * best_overlap / (align.amax(-1, keepdim=True) + eps)).amax(1)          # (B, A)
    target_scores = F.one_hot(target_labels, c).float() * (norm * fg)[..., None]
    if return_index:
        return target_boxes, target_scores, fg, gt_idx
    return target_boxes, target_scores, fg


def distribution_focal_loss(pred_dist, target, reg_max):
    """pred_dist (N, 4, reg_max) logits, target (N, 4) distances in [0, reg_max - 1): the cross-entropy
    of the two bins around the target, weighted by how close the target is to each (Li et al., 2020)."""
    left = target.long()
    right = left + 1
    wl = right.float() - target
    wr = 1.0 - wl
    flat = pred_dist.reshape(-1, reg_max)
    loss = (F.cross_entropy(flat, left.reshape(-1), reduction="none") * wl.reshape(-1)
            + F.cross_entropy(flat, right.reshape(-1), reduction="none") * wr.reshape(-1))
    return loss.view(-1, 4).mean(-1)


class YoloLoss:
    def __init__(self, nc, reg_max=16, strides=(8, 16, 32), box_gain=7.5, cls_gain=0.5, dfl_gain=1.5, topk=10):
        self.nc, self.reg_max, self.strides = nc, reg_max, strides
        self.gains = (box_gain, cls_gain, dfl_gain)
        self.topk = topk

    def __call__(self, out, targets, target_mask):
        pred = out["pred"].float().permute(0, 2, 1)                                     # (B, A, 4R + C ...)
        b = pred.shape[0]
        r = self.reg_max
        pred_dist, pred_cls = pred[..., :4 * r], pred[..., 4 * r:4 * r + self.nc]
        points, stride = anchor_points(out["shapes"], self.strides, pred.device)
        grid_points = points / stride
        pred_boxes = distance_to_box(grid_points, distribution_to_distance(pred_dist, r))   # in strides
        target_boxes, target_scores, fg = task_aligned_assign(
            pred_cls.detach().sigmoid(), (pred_boxes.detach() * stride).to(targets.dtype), points,
            targets[..., 0].long(), targets[..., 1:5], target_mask, topk=self.topk)
        score_sum = target_scores.sum().clamp(min=1.0)
        loss_cls = F.binary_cross_entropy_with_logits(pred_cls, target_scores, reduction="sum") / score_sum
        if fg.any():
            weight = target_scores.sum(-1)[fg]
            tb = target_boxes / stride
            loss_box = ((1.0 - complete_iou(pred_boxes[fg], tb[fg])) * weight).sum() / score_sum
            ltrb = box_to_distance(grid_points[None].expand(b, -1, -1), tb, r - 1 - 0.01)
            loss_dfl = (distribution_focal_loss(pred_dist[fg].view(-1, 4, r), ltrb[fg], r) * weight).sum() / score_sum
        else:
            loss_box = loss_dfl = pred_dist.sum() * 0.0
        g = self.gains
        parts = torch.stack([loss_box * g[0], loss_cls * g[1], loss_dfl * g[2]])
        values = parts.detach().cpu().tolist()                     # one transfer instead of three
        return parts.sum() * b, {"box": values[0], "cls": values[1], "dfl": values[2], "positives": int(fg.sum())}


# --------------------------------------------------------------------------- #
# RetinaNet
# --------------------------------------------------------------------------- #
def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * (1 - p_t) ** gamma
    return loss * (alpha * targets + (1 - alpha) * (1 - targets))


@torch.no_grad()
def retina_assign(anchors, gt_boxes, gt_mask, pos_iou=0.5, neg_iou=0.4):
    """Per image: index of the matched box per anchor, or -1 (negative) or -2 (ignored)."""
    if not gt_mask.any():
        return torch.full((anchors.shape[0],), -1, dtype=torch.long, device=anchors.device)
    boxes = gt_boxes[gt_mask]
    iou = box_iou(boxes, anchors)                                                        # (G, N)
    best_iou, best_gt = iou.max(0)
    match = torch.where(best_iou >= pos_iou, best_gt, torch.full_like(best_gt, -1))
    match = torch.where((best_iou >= neg_iou) & (best_iou < pos_iou), torch.full_like(match, -2), match)
    # low-quality matches: every box keeps the anchor(s) it overlaps most
    best_for_gt = iou.max(1, keepdim=True).values
    g_idx, a_idx = torch.nonzero((iou == best_for_gt) & (best_for_gt > 0), as_tuple=True)
    match[a_idx] = g_idx
    # match indexes into the masked boxes; convert to the padded index
    padded = torch.nonzero(gt_mask).squeeze(1)
    return torch.where(match >= 0, padded[match.clamp(min=0)], match)


class RetinaLoss:
    def __init__(self, nc, alpha=0.25, gamma=2.0):
        self.nc, self.alpha, self.gamma = nc, alpha, gamma

    def __call__(self, out, anchors, targets, target_mask):
        cls, box = out["cls"].float(), out["box"].float()
        loss_cls, loss_box, n_pos = cls.sum() * 0.0, box.sum() * 0.0, 0
        for b in range(cls.shape[0]):
            match = retina_assign(anchors, targets[b, :, 1:5], target_mask[b])
            pos, valid = match >= 0, match != -2
            t = torch.zeros_like(cls[b])
            t[pos, targets[b, match[pos], 0].long()] = 1.0
            loss_cls = loss_cls + sigmoid_focal_loss(cls[b][valid], t[valid], self.alpha, self.gamma).sum()
            if pos.any():
                deltas = encode_boxes(anchors[pos], targets[b, match[pos], 1:5])
                loss_box = loss_box + F.l1_loss(box[b][pos], deltas, reduction="sum")
            n_pos += int(pos.sum())
        norm = max(1, n_pos)
        return (loss_cls + loss_box) / norm, {"cls": float(loss_cls.detach() / norm),
                                              "box": float(loss_box.detach() / norm), "positives": n_pos}


# --------------------------------------------------------------------------- #
# Multi-task WasteYOLO (ZeroWaste-f): boxes + instance masks + semantic map
# --------------------------------------------------------------------------- #
def dice_loss(logits, target, ignore=255, eps=1.0):
    """1 - mean Dice over the labels present in the batch, on softmax probabilities."""
    n = logits.shape[1]
    keep = (target != ignore)
    prob = logits.softmax(1) * keep[:, None]
    onehot = F.one_hot(target.clamp(max=n - 1), n).permute(0, 3, 1, 2).float() * keep[:, None]
    inter = (prob * onehot).sum((0, 2, 3))
    total = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    dice = (2 * inter + eps) / (total + eps)
    return 1.0 - dice[present].mean() if present.any() else logits.sum() * 0.0


def image_mask_loss(coef, proto, instances, gt_idx, box):
    """Instance-mask loss of the positive points of ONE image, summed over the points.

    coef (n, nm) mask coefficients, proto (nm, h, w) prototypes, instances (M, h, w) the image's
    object masks, gt_idx (n,) the object each point is assigned to, box (n, 4) that object's box in
    mask pixels. Per point: binary cross-entropy of coef . proto against the object's mask, counted
    inside the box and divided by the box area in mask pixels."""
    nm, h, w = proto.shape
    logits = (coef @ proto.reshape(nm, h * w)).view(-1, h, w)
    gt = instances[gt_idx].to(logits.dtype)
    xs = torch.arange(w, device=coef.device, dtype=box.dtype)[None, None, :] + 0.5
    ys = torch.arange(h, device=coef.device, dtype=box.dtype)[None, :, None] + 0.5
    inside = ((xs >= box[:, 0, None, None]) & (xs <= box[:, 2, None, None])
              & (ys >= box[:, 1, None, None]) & (ys <= box[:, 3, None, None]))
    bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
    return (torch.where(inside, bce, 0.0).sum((1, 2)) / inside.sum((1, 2)).clamp(min=1)).sum()


class SegmentationLoss(YoloLoss):
    """YoloLoss + instance-mask loss + semantic loss.

    Instance masks: for every positive point, mask logits = coefficients . prototypes (at 1/4
    resolution); binary cross-entropy against the assigned object's mask, counted only inside that
    object's box and averaged over the box area (as YOLACT / YOLOv8-seg). Semantic: cross-entropy and
    Dice loss over background + classes, ignoring label 255."""

    def __init__(self, nc, mask_gain=7.5, semantic_gain=1.0, **kw):
        super().__init__(nc, **kw)
        self.mask_gain, self.semantic_gain = mask_gain, semantic_gain

    def __call__(self, out, targets, target_mask, semantic, instances):
        pred = out["pred"].float().permute(0, 2, 1)
        b = pred.shape[0]
        r = self.reg_max
        pred_dist, pred_cls = pred[..., :4 * r], pred[..., 4 * r:4 * r + self.nc]
        coef = pred[..., 4 * r + self.nc:]
        points, stride = anchor_points(out["shapes"], self.strides, pred.device)
        grid_points = points / stride
        pred_boxes = distance_to_box(grid_points, distribution_to_distance(pred_dist, r))
        target_boxes, target_scores, fg, gt_idx = task_aligned_assign(
            pred_cls.detach().sigmoid(), (pred_boxes.detach() * stride).to(targets.dtype), points,
            targets[..., 0].long(), targets[..., 1:5], target_mask, topk=self.topk, return_index=True)
        score_sum = target_scores.sum().clamp(min=1.0)
        loss_cls = F.binary_cross_entropy_with_logits(pred_cls, target_scores, reduction="sum") / score_sum
        proto = out["proto"].float()                                                  # (B, nm, H, W)
        if fg.any():
            weight = target_scores.sum(-1)[fg]
            tb = target_boxes / stride
            loss_box = ((1.0 - complete_iou(pred_boxes[fg], tb[fg])) * weight).sum() / score_sum
            ltrb = box_to_distance(grid_points[None].expand(b, -1, -1), tb, r - 1 - 0.01)
            loss_dfl = (distribution_focal_loss(pred_dist[fg].view(-1, 4, r), ltrb[fg], r) * weight).sum() / score_sum
            # instance masks, one image at a time. The per-pixel tensors of an image (n x h x w) are
            # recomputed in the backward pass instead of being kept, so memory follows the busiest
            # frame, not the whole batch (a batch of 16 ZeroWaste-f frames has ~900 positives).
            box = target_boxes * (proto.shape[-1] / out["input_size"][1])            # pixels -> mask pixels
            loss_mask = 0.0
            for j in range(b):
                sel = fg[j]
                if sel.any():
                    loss_mask = loss_mask + checkpoint(image_mask_loss, coef[j][sel], proto[j], instances[j],
                                                       gt_idx[j][sel], box[j][sel], use_reentrant=False)
            loss_mask = loss_mask / int(fg.sum())
        else:
            loss_box = loss_dfl = loss_mask = pred_dist.sum() * 0.0 + proto.sum() * 0.0
        sem_logits = out["semantic"].float()
        loss_sem = F.cross_entropy(sem_logits, semantic, ignore_index=255) + dice_loss(sem_logits, semantic)
        g = self.gains
        parts = torch.stack([loss_box * g[0], loss_cls * g[1], loss_dfl * g[2], loss_mask * self.mask_gain,
                             loss_sem * self.semantic_gain])
        values = parts.detach().cpu().tolist()
        return parts.sum() * b, {"box": values[0], "cls": values[1], "dfl": values[2], "mask": values[3],
                                 "semantic": values[4], "positives": int(fg.sum())}
