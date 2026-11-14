"""Frames, boxes, instance masks and semantic masks of ZeroWaste-f for the multi-task detector.

Built on wsc/data/detection.py: the same 640x360 frames in a 640x384 canvas and the same random
affine map per image. Masks are produced at a quarter of the canvas (160x96, the resolution of the
prototype masks and of the semantic head):

  instance masks  the polygons, filled at 160x90, one per object (in the order of its boxes)
  semantic mask   the stored 960x540 mask (0 background, class + 1), nearest-neighbour shrunk to
                  160x90; the two grey bands of the canvas and whatever the zoom-out brings in from
                  outside the frame are marked 255 (ignored)
Both go through the image's affine map with nearest-neighbour sampling.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..core import read_json
from .augment import colour_jitter, normalize
from .detection import DetectionSet, pack_targets, random_affine, to_canvas, warp_with_boxes

IGNORE = 255


class SegmentationSet(DetectionSet):
    def __init__(self, coco_path, image_dir, mask_dir, width=640, limit=0, seed=0, mask_stride=4):
        super().__init__(coco_path, image_dir, width, limit, seed)
        coco = read_json(coco_path)
        keep = {im["id"]: i for i, im in enumerate(self.images)}
        self.polygons = [[] for _ in self.images]
        for a in coco["annotations"]:
            if a["image_id"] in keep:
                self.polygons[keep[a["image_id"]]].append(a["segmentation"])
        self.mask_dir = Path(mask_dir)
        self.mask_stride = mask_stride
        self.mask_size = (self.width // mask_stride, self.height // mask_stride)          # 160 x 90

    def semantic(self, i, size=None):
        """Stored semantic mask of frame i, nearest-neighbour resized to `size` (w, h); default 960x540."""
        m = cv2.imread(str(self.mask_dir / (Path(self.images[i]["file_name"]).stem + ".png")), cv2.IMREAD_UNCHANGED)
        if m is None:
            raise FileNotFoundError(self.images[i]["file_name"])
        return m if size is None else cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)

    def instance_masks(self, i, size):
        """(m, h, w) uint8: each object's polygons filled, at `size` (w, h) of the frame."""
        sx, sy = size[0] / self.frame_size[0], size[1] / self.frame_size[1]
        out = np.zeros((len(self.polygons[i]), size[1], size[0]), dtype=np.uint8)
        for k, polys in enumerate(self.polygons[i]):
            pts = [np.round(np.array(p, dtype=np.float64).reshape(-1, 2) * [sx, sy] - 0.5).astype(np.int32) for p in polys]
            cv2.fillPoly(out[k], pts, 1)
        return out

    def read_extras(self, i):
        return self.semantic(i, self.mask_size), self.instance_masks(i, self.mask_size)


def masks_to_canvas(semantic, instances, ds, device):
    """Lists of (h, w) semantic and (m_i, h, w) instance masks -> canvas tensors at the mask stride."""
    pad = ds.pad_top // ds.mask_stride
    h, w = ds.mask_size[1], ds.mask_size[0]
    H = ds.canvas[1] // ds.mask_stride
    sem = torch.full((len(semantic), H, w), IGNORE, dtype=torch.uint8, device=device)
    sem[:, pad:pad + h] = torch.from_numpy(np.stack(semantic)).to(device)
    inst = []
    for m in instances:
        t = torch.zeros((len(m), H, w), dtype=torch.uint8, device=device)
        if len(m):
            t[:, pad:pad + h] = torch.from_numpy(m).to(device)
        inst.append(t)
    return sem, inst


def warp_masks(masks, theta):
    """Nearest-neighbour warp of (N, H, W) uint8 masks; the area brought in from outside becomes 255."""
    x = (masks.float() + 1.0)[:, None]                                    # 0 outside after the warp
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
    return torch.where(out == 0, torch.full_like(out, IGNORE + 1.0), out).sub_(1.0).to(torch.uint8)


class SegmentationAugment:
    def __init__(self, cfg):
        self.cfg = cfg or {}

    def __call__(self, frames, boxes, classes, extras, ds, gen, train=True):
        """-> normalised canvas, targets (B, M, 5), mask (B, M), semantic (B, 96, 160) long, instance masks (B, M, 96, 160)."""
        device = frames.device
        x = to_canvas(frames, (ds.canvas[1], ds.canvas[0]), ds.pad_top)
        sem, inst = masks_to_canvas([e[0] for e in extras], [e[1] for e in extras], ds, device)
        if train and self.cfg.get("enabled", True):
            c = self.cfg
            s, tx, ty, fx, fy = random_affine(x.shape[0], gen, device, c.get("scale", 0.5), c.get("translate", 0.1),
                                              c.get("flip_lr", 0.5), c.get("flip_ud", 0.5))
            x, boxes, idx = warp_with_boxes(x, boxes, s, tx, ty, fx, fy)
            zero = torch.zeros_like(s)
            theta = torch.stack([torch.stack([fx / s, zero, -fx * tx / s], 1),
                                 torch.stack([zero, fy / s, -fy * ty / s], 1)], 1)
            sem = warp_masks(sem, theta)
            counts = [len(m) for m in inst]
            if sum(counts):
                rep = torch.repeat_interleave(theta, torch.tensor(counts, device=device), 0)
                warped = warp_masks(torch.cat(inst), rep)
                warped = torch.where(warped == IGNORE, torch.zeros_like(warped), warped)
                inst = list(torch.split(warped, counts))
            inst = [m[i] for m, i in zip(inst, idx)]
            classes = [torch.as_tensor(cl, device=device)[i] for cl, i in zip(classes, idx)]
            x = colour_jitter(x, gen, c.get("brightness", 0.2), c.get("contrast", 0.2), c.get("saturation", 0.2))
        targets, mask = pack_targets(boxes, classes, device)
        H, W = sem.shape[1:]
        inst_t = torch.zeros((len(inst), targets.shape[1], H, W), dtype=torch.uint8, device=device)
        for b, m in enumerate(inst):
            if len(m):
                inst_t[b, :len(m)] = m
        return normalize(x), targets, mask, sem.long(), inst_t
