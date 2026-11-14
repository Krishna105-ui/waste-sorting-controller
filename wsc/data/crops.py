"""The object crops of the prepare stage, as NumPy arrays (no deep-learning library needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core import REPO, read_csv, read_json

CROP_DIR = REPO / "data" / "processed" / "sortwaste" / "crops"


def class_names(processed_root=None):
    root = Path(processed_root) if processed_root else REPO / "data" / "processed"
    return read_json(root / "manifest.json")["datasets"]["sortwaste"]["class_names"]


def load_split(split, crop_dir=None, limit=0, seed=0):
    """Crops of one split.

    Returns a dict with
      images  (N, S, S, 3) uint8 RGB, memory-mapped
      labels  (N,) class index
      objects (N,) "video:track" string: crops with the same value show the same physical object
    `limit` keeps a random subset of whole objects with about that many crops (smoke runs).
    """
    crop_dir = Path(crop_dir) if crop_dir else CROP_DIR
    rows = read_csv(crop_dir / f"crops_{split}.csv")
    images = np.load(crop_dir / f"crops_{split}.npy", mmap_mode="r")
    labels = np.array([int(r["class_id"]) for r in rows], dtype=np.int64)
    objects = np.array([f'{r["video"]}:{r["track_id"]}' for r in rows])
    if len(rows) != len(images):
        raise ValueError(f"{split}: {len(rows)} index rows but {len(images)} crops")
    keep = np.arange(len(rows))
    if limit and limit < len(rows):
        rng = np.random.default_rng(seed)
        unique = np.unique(objects)
        chosen = set(rng.permutation(unique)[:max(1, int(len(unique) * limit / len(rows)))])
        keep = np.array([i for i, o in enumerate(objects) if o in chosen])
    return {"images": images, "labels": labels[keep], "objects": objects[keep], "index": keep, "split": split}


def as_vectors(data, side, chunk=1024):
    """Crops downsampled to side x side by block averaging, scaled to [0, 1], one row per crop."""
    from ..tensor_math.sandbox import block_mean

    images, index = data["images"], data["index"]
    factor = images.shape[1] // side
    if images.shape[1] != side * factor:
        raise ValueError(f"crop size {images.shape[1]} is not a multiple of {side}")
    out = np.empty((len(index), side * side * 3), dtype=np.float32)
    for start in range(0, len(index), chunk):
        idx = index[start:start + chunk]
        block = np.asarray(images[idx], dtype=np.float32) / 255.0
        out[start:start + len(idx)] = block_mean(block, factor).reshape(len(idx), -1)
    return out
