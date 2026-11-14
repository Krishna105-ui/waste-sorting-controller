"""Batch transforms for object crops, run on the GPU with PyTorch.

Crops arrive as uint8 tensors (N, H, W, 3), RGB. Training augmentation, per crop:

  geometry   one random affine map: zoom into a window of 70 to 100% of the side, aspect ratio
             3:4 to 4:3, a shift that keeps the window inside the crop, any rotation (the belt is
             filmed from above, so an object has no preferred orientation) and a mirror flip with
             probability 1/2. Areas the window takes from outside the crop are filled by
             reflection.
  colour     brightness, contrast and saturation each scaled by a factor in [0.8, 1.2]. Hue is
             not changed: colour carries material information (PET for oil is yellowish).

Evaluation applies no randomness: only the resize to the model's input size. Both end with the
ImageNet normalisation. Shrinking uses area averaging (no aliasing for the 2x reduction 128 -> 64);
enlarging (only the ImageNet check, 128 -> 224) is bilinear.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..models.classifiers import IMAGENET_MEAN, IMAGENET_STD

DEFAULTS = {"scale": (0.7, 1.0), "aspect": (0.75, 4.0 / 3.0), "rotate": True, "flip": True,
            "brightness": 0.2, "contrast": 0.2, "saturation": 0.2}


def to_unit_float(x_uint8):
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32 in [0, 1]."""
    return x_uint8.permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    # Plain NCHW layout on purpose: with channels_last, batch norm in float16 was measured 6 times
    # slower on this GPU (cuDNN 9.19, RTX 3050: 255 against 45 ms per WasteCNN step, 2026-11-14).
    return ((x - mean) / std).contiguous()


def resize(x, size):
    """Area averaging when shrinking (no aliasing), bilinear when enlarging."""
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    if size < x.shape[-1]:
        return F.interpolate(x, size=(size, size), mode="area")
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def eval_transform(x_uint8, size):
    return normalize(resize(to_unit_float(x_uint8), size))


def affine_matrices(n, gen, device, scale=(0.7, 1.0), aspect=(0.75, 4.0 / 3.0), rotate=True, flip=True):
    """Random 2x3 matrices theta that map output coordinates to input coordinates in [-1, 1]:

        [x_in, y_in] = R(angle) @ diag(sx, sy) @ diag(flip, 1) @ [x_out, y_out] + [tx, ty]

    sx, sy < 1 zoom in (the output shows a window of half-width sx of the input).
    """
    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)

    s = uniform(*scale)
    ratio = torch.exp(uniform(math.log(aspect[0]), math.log(aspect[1])))
    sx = (s * torch.sqrt(ratio)).clamp(max=1.0)
    sy = (s / torch.sqrt(ratio)).clamp(max=1.0)
    angle = uniform(-math.pi, math.pi) if rotate else torch.zeros(n, device=device)
    mirror = torch.where(torch.rand(n, generator=gen, device=device) < 0.5, -1.0, 1.0) if flip \
        else torch.ones(n, device=device)
    tx = uniform(-1.0, 1.0) * (1.0 - sx)
    ty = uniform(-1.0, 1.0) * (1.0 - sy)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([cos * sx * mirror, -sin * sy, tx], 1),
                         torch.stack([sin * sx * mirror, cos * sy, ty], 1)], 1)
    return theta


def warp(x, theta):
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def colour_jitter(x, gen, brightness=0.2, contrast=0.2, saturation=0.2):
    n = x.shape[0]

    def factor(amount):
        return (1.0 + amount * (2.0 * torch.rand(n, generator=gen, device=x.device) - 1.0)).view(n, 1, 1, 1)

    weights = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    if brightness:
        x = x * factor(brightness)
    if contrast:
        mean = (x * weights).sum(1, keepdim=True).mean((2, 3), keepdim=True)
        x = (x - mean) * factor(contrast) + mean
    if saturation:
        grey = (x * weights).sum(1, keepdim=True)
        x = (x - grey) * factor(saturation) + grey
    return x.clamp_(0.0, 1.0)


class CropAugment:
    """mode: "full" (geometry and colour), "geometric" (geometry only) or "none" (evaluation transform)."""

    def __init__(self, size, mode="full", **settings):
        if mode not in ("full", "geometric", "none"):
            raise ValueError(f"unknown augmentation mode {mode!r}")
        self.size, self.mode = int(size), mode
        self.settings = {**DEFAULTS, **settings}

    def __call__(self, x_uint8, gen):
        if self.mode == "none":
            return eval_transform(x_uint8, self.size)
        s = self.settings
        x = to_unit_float(x_uint8)
        theta = affine_matrices(x.shape[0], gen, x.device, s["scale"], s["aspect"], s["rotate"], s["flip"])
        x = warp(x, theta)
        if self.mode == "full":
            x = colour_jitter(x, gen, s["brightness"], s["contrast"], s["saturation"])
        return normalize(resize(x, self.size))
