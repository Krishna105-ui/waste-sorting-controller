"""Frames and boxes for the detectors: loading, batching and augmentation.

Frames are the 960x540 JPEGs written by the stage "prepare". A pool of threads decodes them and
shrinks them to 640x360 (OpenCV releases the interpreter lock, so threads run in parallel), a
background thread keeps a few batches ready, and the GPU does the rest:

  canvas      640x360 frame placed in a 640x384 canvas (12 grey rows above and below; both sides
              must be multiples of 32 for the detector strides)
  geometry    training only: zoom by a factor in [1 - scale, 1 + scale], shift by up to
              `translate` of the canvas, horizontal and vertical flips (the belt is filmed from
              above, so neither direction is special). One affine map per image; the boxes go
              through the same map, are clipped to the canvas, and a box that keeps less than a
              quarter of its area or is under 2 pixels wide or high is dropped.
  colour      training only: brightness, contrast, saturation (no hue: colour is evidence of the
              material), as for the crops
Boxes are (x1, y1, x2, y2). `to_frame` maps canvas coordinates back to the 960x540 frame.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..core import read_json
from .augment import colour_jitter, normalize

PAD_GREY = 114 / 255.0


class DetectionSet:
    """One split of a prepared COCO-style file: images, boxes and classes."""

    def __init__(self, coco_path, image_dir, width=640, limit=0, seed=0):
        coco = read_json(coco_path)
        images = sorted(coco["images"], key=lambda im: im["id"])
        if limit and limit < len(images):
            rng = np.random.default_rng(seed)
            images = [images[i] for i in sorted(rng.choice(len(images), limit, replace=False))]
        self.image_dir = Path(image_dir)
        self.images = images
        self.frame_size = (images[0]["width"], images[0]["height"])          # 960 x 540
        self.width = width
        self.height = int(round(self.frame_size[1] * width / self.frame_size[0]))   # 360
        self.canvas = (width, int(np.ceil(self.height / 32) * 32))              # 640 x 384
        self.pad_top = (self.canvas[1] - self.height) // 2
        self.scale = width / self.frame_size[0]
        by_image = {im["id"]: ([], []) for im in images}
        for a in coco["annotations"]:
            if a["image_id"] in by_image:
                x, y, w, h = a["bbox"]
                by_image[a["image_id"]][0].append([x, y, x + w, y + h])
                by_image[a["image_id"]][1].append(a["category_id"])
        self.frame_boxes = [np.array(by_image[im["id"]][0], dtype=np.float32).reshape(-1, 4) for im in images]
        self.classes = [np.array(by_image[im["id"]][1], dtype=np.int64) for im in images]
        self.class_names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]

    def __len__(self):
        return len(self.images)

    def read(self, i):
        """Frame i at 640x360, RGB uint8."""
        path = self.image_dir / self.images[i]["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        if bgr.shape[1] != self.width:
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def canvas_boxes(self, i):
        b = self.frame_boxes[i] * self.scale
        b[:, [1, 3]] += self.pad_top
        return b

    def to_frame(self, boxes):
        """Canvas coordinates (any array or tensor (..., 4)) -> 960x540 frame coordinates."""
        out = boxes.clone() if isinstance(boxes, torch.Tensor) else np.array(boxes, dtype=np.float64)
        out[..., [1, 3]] -= self.pad_top
        out = out / self.scale
        out[..., [0, 2]] = out[..., [0, 2]].clip(0, self.frame_size[0])
        out[..., [1, 3]] = out[..., [1, 3]].clip(0, self.frame_size[1])
        return out


class BatchLoader:
    """Batches of (uint8 frames (B, 360, 640, 3) in pinned memory, canvas boxes, classes, indices)."""

    def __init__(self, dataset, batch_size, shuffle, seed=0, drop_last=False, threads=6, prefetch=3):
        self.ds, self.batch_size, self.shuffle, self.seed = dataset, batch_size, shuffle, seed
        self.drop_last, self.threads, self.prefetch = drop_last, threads, prefetch

    def __len__(self):
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def order(self, epoch):
        idx = np.arange(len(self.ds))
        return np.random.default_rng([self.seed, epoch]).permutation(idx) if self.shuffle else idx

    def epoch(self, epoch=0):
        order = self.order(epoch)
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        q = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        # A dataset with a read_extras(i) method (segmentation masks) gets a fifth element per batch:
        # the list of what read_extras returned, read in the same threads as the frames.
        extras = getattr(self.ds, "read_extras", None)

        def load(i):
            return self.ds.read(i), (extras(i) if extras else None)

        def produce():
            try:
                with ThreadPoolExecutor(self.threads) as pool:
                    for idx in batches:
                        if stop.is_set():
                            return
                        loaded = list(pool.map(load, idx))
                        frames = torch.from_numpy(np.stack([f for f, _ in loaded]))
                        item = (frames.pin_memory() if torch.cuda.is_available() else frames,
                                [self.ds.canvas_boxes(i) for i in idx], [self.ds.classes[i] for i in idx], idx)
                        q.put(item + ([e for _, e in loaded],) if extras else item)
                q.put(None)
            except BaseException as exc:          # hand the error to the consumer
                q.put(exc)

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()


def to_canvas(frames_uint8, canvas_hw, pad_top):
    """(B, h, w, 3) uint8 on the device -> (B, 3, H, W) float in [0, 1] with grey bands."""
    x = frames_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    b, _, h, w = x.shape
    out = torch.full((b, 3, canvas_hw[0], canvas_hw[1]), PAD_GREY, device=x.device)
    out[:, :, pad_top:pad_top + h, :w] = x
    return out


def random_affine(n, gen, device, scale=0.5, translate=0.1, flip_lr=0.5, flip_ud=0.5):
    """Per image: zoom s, shift (tx, ty) in normalised coordinates, flips fx, fy in {-1, 1}."""
    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)

    s = uniform(1 - scale, 1 + scale)
    tx, ty = uniform(-2 * translate, 2 * translate), uniform(-2 * translate, 2 * translate)
    fx = torch.where(torch.rand(n, generator=gen, device=device) < flip_lr, -1.0, 1.0)
    fy = torch.where(torch.rand(n, generator=gen, device=device) < flip_ud, -1.0, 1.0)
    return s, tx, ty, fx, fy


def warp_with_boxes(x, boxes, s, tx, ty, fx, fy, min_keep=0.25, min_side=2.0):
    """Apply out = s * f * in + t (normalised coordinates) to images and boxes.

    grid_sample needs the inverse map, in = f * (out - t) / s. Returns the warped images and, per
    image, the kept boxes and the indices of the boxes that were kept."""
    b, _, h, w = x.shape
    zero = torch.zeros_like(s)
    theta = torch.stack([torch.stack([fx / s, zero, -fx * tx / s], 1),
                         torch.stack([zero, fy / s, -fy * ty / s], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    kept_boxes, kept_idx = [], []
    for i, bx in enumerate(boxes):
        bx = torch.as_tensor(bx, dtype=torch.float32, device=x.device).reshape(-1, 4)
        if bx.numel() == 0:
            kept_boxes.append(bx)
            kept_idx.append(torch.zeros(0, dtype=torch.long, device=x.device))
            continue
        nx = 2 * bx[:, [0, 2]] / w - 1
        ny = 2 * bx[:, [1, 3]] / h - 1
        ox = (s[i] * fx[i] * nx + tx[i] + 1) * w / 2
        oy = (s[i] * fy[i] * ny + ty[i] + 1) * h / 2
        moved = torch.stack([ox.amin(1), oy.amin(1), ox.amax(1), oy.amax(1)], 1)
        clipped = torch.stack([moved[:, 0].clamp(0, w), moved[:, 1].clamp(0, h),
                               moved[:, 2].clamp(0, w), moved[:, 3].clamp(0, h)], 1)
        area = lambda z: (z[:, 2] - z[:, 0]).clamp(min=0) * (z[:, 3] - z[:, 1]).clamp(min=0)  # noqa: E731
        keep = (area(clipped) >= min_keep * area(moved)) & ((clipped[:, 2] - clipped[:, 0]) >= min_side) \
            & ((clipped[:, 3] - clipped[:, 1]) >= min_side)
        kept_boxes.append(clipped[keep])
        kept_idx.append(torch.nonzero(keep).squeeze(1))
    return out, kept_boxes, kept_idx


def pack_targets(boxes, classes, device):
    """Lists of (n_i, 4) boxes and (n_i,) classes -> padded (B, M, 5) [class, x1, y1, x2, y2] and mask (B, M)."""
    m = max([len(b) for b in boxes] + [1])
    t = torch.zeros(len(boxes), m, 5, device=device)
    mask = torch.zeros(len(boxes), m, dtype=torch.bool, device=device)
    for i, (bx, cl) in enumerate(zip(boxes, classes)):
        n = len(bx)
        if n:
            t[i, :n, 0] = torch.as_tensor(cl, device=device, dtype=torch.float32)
            t[i, :n, 1:] = torch.as_tensor(bx, device=device, dtype=torch.float32)
            mask[i, :n] = True
    return t, mask


class DetectionAugment:
    def __init__(self, cfg):
        self.cfg = cfg or {}

    def __call__(self, frames, boxes, classes, ds, gen, train=True):
        """uint8 frames on the device -> normalised canvas, padded targets, mask."""
        x = to_canvas(frames, (ds.canvas[1], ds.canvas[0]), ds.pad_top)
        if train and self.cfg.get("enabled", True):
            c = self.cfg
            s, tx, ty, fx, fy = random_affine(x.shape[0], gen, x.device, c.get("scale", 0.5), c.get("translate", 0.1),
                                              c.get("flip_lr", 0.5), c.get("flip_ud", 0.5))
            x, boxes_t, idx = warp_with_boxes(x, boxes, s, tx, ty, fx, fy)
            classes = [torch.as_tensor(cl, device=x.device)[i] for cl, i in zip(classes, idx)]
            boxes = boxes_t
            x = colour_jitter(x, gen, c.get("brightness", 0.2), c.get("contrast", 0.2), c.get("saturation", 0.2))
        targets, mask = pack_targets(boxes, classes, x.device)
        return normalize(x), targets, mask
