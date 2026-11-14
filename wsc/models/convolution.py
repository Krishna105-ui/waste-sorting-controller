"""2D and 3D convolution, shown with fixed kernels on real belt frames.

A 2D convolution slides a (kh, kw) kernel over one image. A 3D convolution slides a (kt, kh, kw)
kernel over a stack of consecutive frames, so it can respond to how the picture changes over time,
which no 2D kernel applied to a single frame can do. The kernels below are set by hand so that
each response has a known meaning; `conv3d_reference` is a direct loop over the definition, used
to check that torch's conv3d computes exactly that.

Like torch, "convolution" here is cross-correlation (the kernel is not flipped).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
TIME_DIFFERENCE = np.array([-0.5, 0.0, 0.5])        # central difference along time
TIME_MEAN = np.full(3, 1.0 / 3.0)


def fixed_kernels():
    """Four (3, 3, 3) kernels (time, height, width). Smaller kernels are embedded in the centre.

    spatial_edge         Sobel x on the middle frame only: a 2D convolution applied frame by frame
    temporal_difference  (frame t+1 - frame t-1) / 2 at every pixel: responds to change only
    temporal_mean        average of three frames: blurs whatever moves, keeps what stands still
    moving_edge          Sobel x times the time difference: vertical edges that move
    """
    k = {}
    edge = np.zeros((3, 3, 3))
    edge[1] = SOBEL_X
    k["spatial_edge"] = edge
    diff = np.zeros((3, 3, 3))
    diff[:, 1, 1] = TIME_DIFFERENCE
    k["temporal_difference"] = diff
    mean = np.zeros((3, 3, 3))
    mean[:, 1, 1] = TIME_MEAN
    k["temporal_mean"] = mean
    k["moving_edge"] = TIME_DIFFERENCE[:, None, None] * SOBEL_X[None] * 2.0
    return k


def conv3d_torch(volume, kernels):
    """volume (T, H, W) float; kernels {name: (kt, kh, kw)} all the same shape.

    Valid in time (T - kt + 1 output frames), zero-padded in space (same height and width).
    Returns {name: (T - kt + 1, H, W) float64 array}.
    """
    names = list(kernels)
    weight = torch.tensor(np.stack([kernels[n] for n in names])[:, None], dtype=torch.float64)
    kt, kh, kw = weight.shape[2:]
    x = torch.tensor(np.asarray(volume, dtype=np.float64))[None, None]
    out = F.conv3d(x, weight, padding=(0, kh // 2, kw // 2))[0]
    return {n: out[i].numpy() for i, n in enumerate(names)}


def conv2d_torch(image, kernel):
    """image (H, W), kernel (kh, kw): zero-padded 2D cross-correlation, same size."""
    weight = torch.tensor(np.asarray(kernel, dtype=np.float64))[None, None]
    x = torch.tensor(np.asarray(image, dtype=np.float64))[None, None]
    return F.conv2d(x, weight, padding=(kernel.shape[0] // 2, kernel.shape[1] // 2))[0, 0].numpy()


def conv3d_reference(volume, kernel):
    """The definition, written out: out[t, y, x] = sum_{a,b,c} k[a, b, c] * v[t + a, y + b - ph, x + c - pw]
    with zeros outside the frame. Slow; for tests and for checking the torch result on a patch."""
    volume = np.asarray(volume, dtype=np.float64)
    kt, kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    t_out = volume.shape[0] - kt + 1
    padded = np.pad(volume, ((0, 0), (ph, ph), (pw, pw)))
    out = np.zeros((t_out, volume.shape[1], volume.shape[2]))
    for t in range(t_out):
        for a in range(kt):
            for b in range(kh):
                for c in range(kw):
                    out[t] += kernel[a, b, c] * padded[t + a, b:b + volume.shape[1], c:c + volume.shape[2]]
    return out


def box_mask(shape, boxes, scale):
    """Boolean (H, W) mask of the union of boxes [x, y, w, h] given in pixels of a frame `scale` times larger."""
    mask = np.zeros(shape, dtype=bool)
    for x, y, w, h in boxes:
        x0, y0 = int(np.floor(x / scale)), int(np.floor(y / scale))
        x1, y1 = int(np.ceil((x + w) / scale)), int(np.ceil((y + h) / scale))
        mask[max(0, y0):min(shape[0], y1), max(0, x0):min(shape[1], x1)] = True
    return mask


def inside_outside(response, mask):
    """Mean absolute response inside and outside the mask, and their ratio."""
    a = np.abs(response)
    inside, outside = float(a[mask].mean()), float(a[~mask].mean())
    return {"inside": inside, "outside": outside, "ratio": inside / outside if outside > 0 else float("inf")}
