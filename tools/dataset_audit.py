#!/usr/bin/env python3
"""Dataset audit for the Waste Sorting and Recycling Quality Controller.

Reads the raw datasets declared in configs/datasets.yaml and writes, under
reports/dataset_audit/:

    audit.json            every number in machine-readable form
    DATASET_AUDIT.md      the same facts as a readable report
    *.png / *.jpg         charts and annotated sample sheets

The tool is strictly read-only with respect to the raw data. It checks

  * file inventory (annotation <-> disk), decode errors, image sizes
  * class distribution, objects per image, box sizes, annotation defects
  * how frames from each source video are distributed over train/val/test
    (temporal adjacency across splits = leakage risk)
  * object-track overlap across splits where track ids exist
  * exact duplicates (MD5) and near duplicates (64-bit difference hash)
  * semantic masks: pixel values, class area share, agreement with polygons
  * consistency of the shipped YOLO label copy with the COCO annotations

Usage:
    python tools/dataset_audit.py                       # full audit
    python tools/dataset_audit.py --limit 200           # quick pass on a subset
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
SPLIT_ORDER = ["train", "val", "test"]


# --------------------------------------------------------------------------- #
# Per-file worker (runs in a process pool)
# --------------------------------------------------------------------------- #
def probe_file(task):
    """Read one file and return integrity + content fingerprints.

    mode "image": md5, decode, size, difference hash, brightness, sharpness
    mode "mask" : md5, decode, size, histogram of pixel values
    mode "hash" : md5 only
    """
    path, mode = task
    cv2.setNumThreads(1)
    rec = {"ok": False}
    try:
        with open(path, "rb") as f:
            buf = f.read()
    except OSError as exc:
        rec["error"] = f"read failed: {exc}"
        return rec
    rec["bytes"] = len(buf)
    rec["md5"] = hashlib.md5(buf).hexdigest()
    if mode == "hash":
        rec["ok"] = True
        return rec
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        rec["error"] = "decode failed"
        return rec
    rec["h"], rec["w"] = int(img.shape[0]), int(img.shape[1])
    rec["c"] = 1 if img.ndim == 2 else int(img.shape[2])
    rec["dtype"] = str(img.dtype)
    if mode == "mask":
        plane = img if img.ndim == 2 else img[..., 0]
        if img.ndim == 3:
            rec["channels_identical"] = bool(
                np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]))
        values, counts = np.unique(plane, return_counts=True)
        rec["values"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
    else:
        if img.ndim == 2:
            gray = img
        elif img.shape[2] == 4:
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (small[:, 1:] > small[:, :-1]).flatten()
        rec["dhash"] = "%016x" % int("".join("1" if b else "0" for b in bits), 2)
        rec["mean"] = round(float(gray.mean()), 3)
        half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        rec["sharp"] = round(float(cv2.Laplacian(half, cv2.CV_64F).var()), 3)
    rec["ok"] = True
    return rec


class ProbeCache:
    """Remembers probe results keyed by path, size and mtime so reruns are fast."""

    def __init__(self, path: Path):
        self.path = path
        self.data = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.data = {}
        self.dirty = False

    @staticmethod
    def key(path: Path, mode: str) -> str:
        st = path.stat()
        return f"{path}|{st.st_size}|{st.st_mtime_ns}|{mode}"

    def save(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
            self.dirty = False


def probe_many(paths, mode, cache: ProbeCache, workers: int, label: str):
    """Probe a list of files, using the cache where possible. Returns {path: record}."""
    results, todo, keys = {}, [], {}
    for p in paths:
        k = cache.key(p, mode)
        keys[p] = k
        if k in cache.data:
            results[p] = cache.data[k]
        else:
            todo.append(p)
    if todo:
        t0 = time.time()
        print(f"    {label}: reading {len(todo)} files ({len(paths) - len(todo)} cached) ...", flush=True)
        step = max(1, len(todo) // 10)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (p, rec) in enumerate(zip(todo, pool.map(probe_file, [(str(p), mode) for p in todo], chunksize=8))):
                results[p] = rec
                cache.data[keys[p]] = rec
                if (i + 1) % step == 0:
                    print(f"      {i + 1}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
        cache.dirty = True
        cache.save()
    else:
        print(f"    {label}: {len(paths)} files (all cached)", flush=True)
    return results


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def summarize(values):
    if not values:
        return {"n": 0}
    v = sorted(values)
    return {
        "n": len(v),
        "min": float(v[0]),
        "p05": float(v[int(0.05 * (len(v) - 1))]),
        "median": float(v[len(v) // 2]),
        "mean": round(float(sum(v) / len(v)), 3),
        "p95": float(v[int(0.95 * (len(v) - 1))]),
        "max": float(v[-1]),
    }


def box_iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def list_images(folder: Path):
    if not folder.is_dir():
        return {}
    return {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_dataset(key, cfg, limit):
    root = (REPO / cfg["root"]).resolve()
    pattern = re.compile(cfg["filename_pattern"])
    ds = {"key": key, "title": cfg.get("title", key), "root": root, "cfg": cfg, "splits": {}, "categories": None}
    for split in SPLIT_ORDER:
        if split not in cfg["splits"]:
            continue
        scfg = cfg["splits"][split]
        with open(root / scfg["coco"], "r", encoding="utf-8") as f:
            coco = json.load(f)
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        if ds["categories"] is None:
            ds["categories"] = cats
        elif ds["categories"] != cats:
            raise SystemExit(f"{key}: category list differs between splits ({split})")
        images = coco["images"]
        if limit:
            images = images[:limit]
        keep_ids = {im["id"] for im in images}
        anns_by_image = collections.defaultdict(list)
        orphan = 0
        for a in coco["annotations"]:
            if a["image_id"] in keep_ids:
                anns_by_image[a["image_id"]].append(a)
            elif not limit:
                orphan += 1
        unparsed = 0
        for im in images:
            m = pattern.match(im["file_name"])
            if m:
                im["_video"] = m.group("video")
                im["_frame"] = int(m.group("frame"))
                im["_suffix"] = m.groupdict().get("suffix")
            else:
                im["_video"], im["_frame"], im["_suffix"] = None, None, None
                unparsed += 1
        ds["splits"][split] = {
            "name": split,
            "images_dir": root / scfg["images"],
            "sem_seg_dir": (root / scfg["sem_seg"]) if scfg.get("sem_seg") else None,
            "coco_path": root / scfg["coco"],
            "images": images,
            "anns_by_image": anns_by_image,
            "n_images_json": len(coco["images"]),
            "n_annotations_json": len(coco["annotations"]),
            "orphan_annotations": orphan,
            "unparsed_names": unparsed,
            "info": coco.get("info"),
            "licenses": coco.get("licenses"),
        }
    return ds


# --------------------------------------------------------------------------- #
# Analyses
# --------------------------------------------------------------------------- #
def analyse_split(ds, split, probes, mask_probes, limited):
    sp = ds["splits"][split]
    cats = ds["categories"]
    on_disk = list_images(sp["images_dir"])
    names_json = [im["file_name"] for im in sp["images"]]
    name_counts = collections.Counter(names_json)
    missing = sorted(n for n in name_counts if n not in on_disk)
    extra = [] if limited else sorted(n for n in on_disk if n not in name_counts)

    out = {
        "images_in_annotation_file": sp["n_images_json"],
        "annotations_in_annotation_file": sp["n_annotations_json"],
        "images_audited": len(sp["images"]),
        "image_files_on_disk": len(on_disk),
        "missing_on_disk": {"count": len(missing), "examples": missing[:10]},
        "on_disk_but_not_annotated": {"count": len(extra), "examples": extra[:10]},
        "duplicate_file_names_in_json": sum(1 for c in name_counts.values() if c > 1),
        "orphan_annotations": sp["orphan_annotations"],
        "file_names_not_matching_pattern": sp["unparsed_names"],
    }

    # --- decode / size checks ------------------------------------------------
    decode_fail, size_mismatch, sizes, channels = [], [], collections.Counter(), collections.Counter()
    brightness, sharpness, total_bytes = [], [], 0
    for im in sp["images"]:
        p = on_disk.get(im["file_name"])
        if p is None:
            continue
        rec = probes.get(p)
        if rec is None:
            continue
        total_bytes += rec.get("bytes", 0)
        if not rec["ok"]:
            decode_fail.append(f'{im["file_name"]}: {rec.get("error")}')
            continue
        sizes[f'{rec["w"]}x{rec["h"]}'] += 1
        channels[rec["c"]] += 1
        if (rec["w"], rec["h"]) != (im.get("width"), im.get("height")):
            size_mismatch.append(im["file_name"])
        brightness.append(rec["mean"])
        sharpness.append(rec["sharp"])
    out["decode_failures"] = {"count": len(decode_fail), "examples": decode_fail[:10]}
    out["size_differs_from_annotation"] = {"count": len(size_mismatch), "examples": size_mismatch[:10]}
    out["image_sizes"] = dict(sizes)
    out["image_channels"] = {str(k): v for k, v in channels.items()}
    out["image_bytes_total"] = total_bytes
    out["brightness_mean_gray"] = summarize(brightness)
    out["sharpness_laplacian_var"] = summarize(sharpness)

    # --- annotations ---------------------------------------------------------
    class_instances = collections.Counter()
    class_images = collections.Counter()
    per_image_counts, sqrt_areas = [], []
    sqrt_area_by_class = collections.defaultdict(list)
    bad_wh, out_of_bounds, tiny, unknown_cat = 0, 0, 0, 0
    buckets_native = collections.Counter()
    buckets_640 = collections.Counter()
    ann_ids = collections.Counter()
    seg_kinds = collections.Counter()
    poly_parts_multi, poly_invalid, poly_iou, poly_low_iou, poly_low_iou_multi = 0, 0, [], 0, 0
    attr_counts = collections.Counter()
    has_tracks = False
    for im in sp["images"]:
        anns = sp["anns_by_image"].get(im["id"], [])
        per_image_counts.append(len(anns))
        w_img, h_img = im.get("width") or 0, im.get("height") or 0
        scale640 = 640.0 / w_img if w_img else 1.0
        seen = set()
        for a in anns:
            ann_ids[a["id"]] += 1
            name = cats.get(a["category_id"])
            if name is None:
                unknown_cat += 1
                continue
            class_instances[name] += 1
            seen.add(name)
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                bad_wh += 1
                continue
            if x < -1 or y < -1 or x + w > w_img + 1 or y + h > h_img + 1:
                out_of_bounds += 1
            if min(w, h) < 10:
                tiny += 1
            area = w * h
            sqrt_areas.append(area ** 0.5)
            sqrt_area_by_class[name].append(area ** 0.5)
            buckets_native["small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"] += 1
            a640 = area * scale640 * scale640
            buckets_640["small" if a640 < 32 ** 2 else "medium" if a640 < 96 ** 2 else "large"] += 1
            seg = a.get("segmentation")
            if isinstance(seg, dict):
                seg_kinds["rle"] += 1
            elif isinstance(seg, list) and seg:
                seg_kinds["polygon"] += 1
                if len(seg) > 1:
                    poly_parts_multi += 1
                xs, ys, valid = [], [], True
                for part in seg:
                    if len(part) < 6 or len(part) % 2:
                        valid = False
                        continue
                    xs.extend(part[0::2])
                    ys.extend(part[1::2])
                if not valid or not xs:
                    poly_invalid += 1
                if xs:
                    iou = box_iou((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), (x, y, w, h))
                    poly_iou.append(iou)
                    if iou < 0.9:
                        poly_low_iou += 1
                        if len(seg) > 1:
                            poly_low_iou_multi += 1
            else:
                seg_kinds["none"] += 1
            attrs = a.get("attributes")
            if isinstance(attrs, dict):
                if "track_id" in attrs:
                    has_tracks = True
                if attrs.get("occluded"):
                    attr_counts["occluded"] += 1
                if attrs.get("keyframe") is False:
                    attr_counts["interpolated_not_keyframe"] += 1
                if attrs.get("rotation"):
                    attr_counts["rotated_box"] += 1
            if a.get("iscrowd"):
                attr_counts["iscrowd"] += 1
        for name in seen:
            class_images[name] += 1

    total = sum(class_instances.values())
    out["classes"] = {
        name: {
            "instances": class_instances.get(name, 0),
            "share_pct": round(100.0 * class_instances.get(name, 0) / total, 2) if total else 0.0,
            "images_containing": class_images.get(name, 0),
            "median_sqrt_box_area_px": round(statistics.median(sqrt_area_by_class[name]), 1)
            if sqrt_area_by_class.get(name) else None,
        }
        for name in cats.values()
    }
    out["instances_total"] = total
    out["images_without_annotations"] = sum(1 for c in per_image_counts if c == 0)
    out["objects_per_image"] = summarize(per_image_counts)
    out["sqrt_box_area_px"] = summarize(sqrt_areas)
    out["box_size_buckets_native"] = dict(buckets_native)
    out["box_size_buckets_at_640px_width"] = dict(buckets_640)
    out["annotation_defects"] = {
        "non_positive_width_or_height": bad_wh,
        "box_outside_image_by_more_than_1px": out_of_bounds,
        "box_side_under_10px": tiny,
        "unknown_category_id": unknown_cat,
        "duplicate_annotation_ids": sum(1 for c in ann_ids.values() if c > 1),
    }
    out["segmentation_kinds"] = dict(seg_kinds)
    if poly_iou:
        out["polygons"] = {
            "instances_with_polygon": len(poly_iou),
            "multi_part_instances": poly_parts_multi,
            "invalid_polygons": poly_invalid,
            "bbox_vs_polygon_extent_iou": summarize(poly_iou),
            "instances_with_iou_below_0.9": poly_low_iou,
            "of_which_multi_part": poly_low_iou_multi,
        }
    out["attribute_counts"] = dict(attr_counts)
    out["has_track_ids"] = has_tracks
    out["_per_image_counts"] = per_image_counts
    out["_sqrt_areas"] = sqrt_areas

    # --- semantic masks ------------------------------------------------------
    if sp["sem_seg_dir"] is not None:
        mask_files = list_images(sp["sem_seg_dir"])
        m_missing = sorted(n for n in name_counts if n not in mask_files)
        value_pixels = collections.Counter()
        value_images = collections.Counter()
        m_fail, m_size, non_identical, dtypes = 0, 0, 0, collections.Counter()
        for im in sp["images"]:
            p = mask_files.get(im["file_name"])
            rec = mask_probes.get(p) if p is not None else None
            if rec is None:
                continue
            if not rec["ok"]:
                m_fail += 1
                continue
            dtypes[f'{rec["dtype"]}x{rec["c"]}'] += 1
            if (rec["w"], rec["h"]) != (im.get("width"), im.get("height")):
                m_size += 1
            if rec.get("channels_identical") is False:
                non_identical += 1
            for v, c in rec["values"].items():
                value_pixels[v] += c
                value_images[v] += 1
        px_total = sum(value_pixels.values())
        out["sem_seg"] = {
            "mask_files_on_disk": len(mask_files),
            "images_without_mask": {"count": len(m_missing), "examples": m_missing[:10]},
            "decode_failures": m_fail,
            "size_differs_from_image": m_size,
            "masks_with_differing_channels": non_identical,
            "pixel_format": dict(dtypes),
            "values": {
                v: {
                    "class": "background" if v == "0" else cats.get(int(v), "UNKNOWN"),
                    "pixels": value_pixels[v],
                    "pixel_share_pct": round(100.0 * value_pixels[v] / px_total, 3) if px_total else 0.0,
                    "masks_containing": value_images[v],
                }
                for v in sorted(value_pixels, key=int)
            },
        }
    return out


def polygon_mask_agreement(ds, split, rng, sample_n):
    """Rasterise instance polygons and compare with the shipped semantic mask."""
    sp = ds["splits"][split]
    if sp["sem_seg_dir"] is None:
        return None
    candidates = [im for im in sp["images"] if sp["anns_by_image"].get(im["id"])]
    rng.shuffle(candidates)
    agree, inter, union, used = [], collections.Counter(), collections.Counter(), 0
    for im in candidates[:sample_n]:
        mask = cv2.imread(str(sp["sem_seg_dir"] / im["file_name"]), cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        if mask.ndim == 3:
            mask = mask[..., 0]
        label = np.zeros(mask.shape[:2], np.uint8)
        for a in sp["anns_by_image"][im["id"]]:
            seg = a.get("segmentation")
            if not isinstance(seg, list):
                continue
            for part in seg:
                if len(part) >= 6:
                    pts = np.round(np.array(part, np.float32).reshape(-1, 2)).astype(np.int32)
                    cv2.fillPoly(label, [pts], int(a["category_id"]))
        agree.append(float((label == mask).mean()))
        for cid in ds["categories"]:
            a_, b_ = label == cid, mask == cid
            inter[cid] += int((a_ & b_).sum())
            union[cid] += int((a_ | b_).sum())
        used += 1
    if not used:
        return None
    return {
        "images_compared": used,
        "pixel_agreement": summarize(agree),
        "per_class_iou_rasterised_vs_mask": {
            ds["categories"][cid]: round(inter[cid] / union[cid], 4) if union[cid] else None for cid in ds["categories"]
        },
    }


PROXIMITY_FRAMES = (10, 50, 250)  # raw video-frame distances used to describe split leakage


def temporal_analysis(ds):
    """How do frames of each source video distribute over the splits?

    All distances are in raw video frames (the index in the file name), because
    the sampling interval is not constant inside a video.
    """
    by_video = collections.defaultdict(list)
    suffixes = collections.Counter()
    for split, sp in ds["splits"].items():
        for im in sp["images"]:
            if im["_video"] is None:
                continue
            by_video[im["_video"]].append((im["_frame"], split))
            if im["_suffix"] is not None:
                suffixes[im["_suffix"]] += 1
    videos, segments_plot = {}, {}
    dist_all = collections.defaultdict(list)
    for video in sorted(by_video):
        frames = sorted(by_video[video])
        idx = [f for f, _ in frames]
        diffs = [b - a for a, b in zip(idx, idx[1:])]
        step_hist = collections.Counter(d for d in diffs if d > 0)
        step = step_hist.most_common(1)[0][0] if step_hist else 1
        dup_frames = sum(1 for d in diffs if d == 0)
        runs, transition_gaps = 1, []
        for prev, cur in zip(frames, frames[1:]):
            if cur[1] != prev[1]:
                runs += 1
                transition_gaps.append(cur[0] - prev[0])
        per_split = collections.Counter(s for _, s in frames)
        train_frames = np.array(sorted(f for f, s in frames if s == "train"), dtype=np.int64)
        nearest = {}
        for split in ("val", "test"):
            own = np.array([f for f, s in frames if s == split], dtype=np.int64)
            if not len(own):
                continue
            if not len(train_frames):
                nearest[split] = {"frames": int(len(own)), "train_frames_in_same_video": 0}
                dist_all[split].extend([None] * len(own))
                continue
            pos = np.searchsorted(train_frames, own)
            left = np.abs(own - train_frames[np.clip(pos - 1, 0, len(train_frames) - 1)])
            right = np.abs(train_frames[np.clip(pos, 0, len(train_frames) - 1)] - own)
            dist = np.minimum(left, right)
            dist_all[split].extend(dist.tolist())
            nearest[split] = {
                "frames": int(len(own)),
                "train_frames_in_same_video": int(len(train_frames)),
                **{f"within_{k}_frames": int((dist <= k).sum()) for k in PROXIMITY_FRAMES},
                "median_frames_to_nearest_train_frame": float(np.median(dist)),
            }
        videos[video] = {
            "frames": len(frames),
            "first_frame": idx[0],
            "last_frame": idx[-1],
            "frame_step": step,
            "sampling_intervals_top3": {str(k): v for k, v in step_hist.most_common(3)},
            "repeated_frame_indices": dup_frames,
            "frames_per_split": dict(per_split),
            "split_runs": runs,
            "split_transitions": len(transition_gaps),
            "smallest_frame_gap_at_a_split_transition": min(transition_gaps) if transition_gaps else None,
            "transitions_with_gap_up_to_50_frames": sum(1 for g in transition_gaps if g <= 50),
            "val_test_distance_to_train": nearest,
        }
        segments_plot[video] = frames
    overall = {}
    for split, dists in dist_all.items():
        n = len(dists)
        real = [d for d in dists if d is not None]
        overall[split] = {
            "frames": n,
            "from_videos_absent_in_train": n - len(real),
            **{f"within_{k}_frames_of_a_train_frame": sum(1 for d in real if d <= k) for k in PROXIMITY_FRAMES},
        }
    split_sets = {s: {im["_video"] for im in sp["images"] if im["_video"]} for s, sp in ds["splits"].items()}
    shared = {
        "train_and_val": sorted(split_sets.get("train", set()) & split_sets.get("val", set())),
        "train_and_test": sorted(split_sets.get("train", set()) & split_sets.get("test", set())),
        "val_and_test": sorted(split_sets.get("val", set()) & split_sets.get("test", set())),
    }
    return {
        "videos": videos,
        "video_count": len(videos),
        "videos_shared_between_splits": shared,
        "filename_suffix_values": dict(suffixes),
        "val_test_proximity_to_train": overall,
        "_plot": segments_plot,
    }


def track_analysis(ds):
    """Object tracks (same physical object followed over frames) and their split membership."""
    tracks = {}
    ids_by_video = collections.defaultdict(set)
    for split, sp in ds["splits"].items():
        for im in sp["images"]:
            for a in sp["anns_by_image"].get(im["id"], []):
                attrs = a.get("attributes") or {}
                if "track_id" not in attrs:
                    continue
                key = (im["_video"], attrs["track_id"])
                ids_by_video[im["_video"]].add(attrs["track_id"])
                t = tracks.setdefault(key, {"cats": collections.Counter(), "splits": collections.Counter(),
                                            "frames": [], "train_frames": []})
                t["cats"][a["category_id"]] += 1
                t["splits"][split] += 1
                t["frames"].append(im["_frame"])
                if split == "train":
                    t["train_frames"].append((im["_video"], im["_frame"]))
    if not tracks:
        return None
    cats = ds["categories"]
    lengths = [len(t["frames"]) for t in tracks.values()]
    spans = [max(t["frames"]) - min(t["frames"]) + 1 for t in tracks.values()]
    multi_cat = sum(1 for t in tracks.values() if len(t["cats"]) > 1)
    with_gaps = sum(1 for t, s in zip(tracks.values(), spans) if s != len(set(t["frames"])))
    per_class = collections.Counter()
    per_class_split = {s: collections.Counter() for s in ds["splits"]}
    for t in tracks.values():
        name = cats[t["cats"].most_common(1)[0][0]]
        per_class[name] += 1
        for s in t["splits"]:
            per_class_split[s][name] += 1
    multi_split = [t for t in tracks.values() if len(t["splits"]) > 1]
    # Training frames that show an object which is also visible in val or test.
    shared_train_frames = set()
    for t in multi_split:
        if "train" in t["splits"]:
            shared_train_frames.update(t["train_frames"])
    boxes = {s: 0 for s in ds["splits"]}
    boxes_shared_with_train = {s: 0 for s in ds["splits"]}
    tracks_per_split = collections.Counter()
    tracks_shared_with_train = collections.Counter()
    for t in tracks.values():
        for s, n in t["splits"].items():
            boxes[s] += n
            tracks_per_split[s] += 1
            if s != "train" and "train" in t["splits"]:
                boxes_shared_with_train[s] += n
                tracks_shared_with_train[s] += 1
    vids = sorted(ids_by_video)
    reuse = {}
    for i, a in enumerate(vids):
        for b in vids[i + 1:]:
            reuse[f"{a}&{b}"] = len(ids_by_video[a] & ids_by_video[b])
    return {
        "unique_tracks": len(tracks),
        "unique_tracks_per_class": {name: per_class.get(name, 0) for name in cats.values()},
        "unique_tracks_per_class_per_split": {
            s: {name: c.get(name, 0) for name in cats.values()} for s, c in per_class_split.items()},
        "boxes_per_track": summarize(lengths),
        "track_span_frames": summarize(spans),
        "tracks_with_more_than_one_class": multi_cat,
        "tracks_with_missing_frames_inside_span": with_gaps,
        "track_ids_reused_between_videos": reuse,
        "tracks_per_split": dict(tracks_per_split),
        "tracks_present_in_more_than_one_split": len(multi_split),
        "train_frames_showing_an_object_also_in_val_or_test": len(shared_train_frames),
        "tracks_shared_with_train": dict(tracks_shared_with_train),
        "boxes_per_split": boxes,
        "boxes_whose_track_also_appears_in_train": {s: n for s, n in boxes_shared_with_train.items() if s != "train"},
        "_lengths": lengths,
    }


def duplicate_analysis(ds, probes_by_split, steps):
    """Exact duplicates by MD5 and near duplicates by 64-bit difference hash."""
    recs = []
    for split, sp in ds["splits"].items():
        on_disk = list_images(sp["images_dir"])
        for im in sp["images"]:
            p = on_disk.get(im["file_name"])
            rec = probes_by_split[split].get(p) if p is not None else None
            if rec and rec["ok"]:
                recs.append((im["file_name"], split, im["_video"], im["_frame"], rec["md5"], int(rec["dhash"], 16)))
    by_md5 = collections.defaultdict(list)
    for name, split, *_rest in recs:
        by_md5[_rest[2]].append((name, split))
    groups = [g for g in by_md5.values() if len(g) > 1]
    exact = {
        "duplicate_groups": len(groups),
        "files_in_duplicate_groups": sum(len(g) for g in groups),
        "groups_spanning_splits": sum(1 for g in groups if len({s for _, s in g}) > 1),
        "examples": [[f"{s}/{n}" for n, s in g] for g in groups[:5]],
    }
    n = len(recs)
    out = {"exact_md5": exact, "images_hashed": n}
    if n < 2:
        return out
    hashes = np.array([r[5] for r in recs], dtype=np.uint64)
    bits = ((hashes[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(np.float32)
    inv = 1.0 - bits
    split_idx = np.array([SPLIT_ORDER.index(r[1]) for r in recs])
    vid_names = sorted({r[2] for r in recs if r[2] is not None})
    vid_idx = np.array([vid_names.index(r[2]) if r[2] is not None else -1 for r in recs])
    frame = np.array([r[3] if r[3] is not None else -10 ** 9 for r in recs], dtype=np.int64)
    step_arr = np.array([steps.get(r[2], 1) for r in recs], dtype=np.int64)
    thresholds = [0, 2, 4]
    counts = {t: collections.Counter() for t in thresholds}
    leaked = {t: {s: set() for s in ("val", "test")} for t in thresholds}
    examples = []
    chunk = 512
    for s0 in range(0, n, chunk):
        b = bits[s0:s0 + chunk]
        d = b @ inv.T + (1.0 - b) @ bits.T
        ii, jj = np.nonzero(d <= thresholds[-1] + 0.5)
        ii_abs = ii + s0
        keep = jj > ii_abs
        ii_abs, jj, dv = ii_abs[keep], jj[keep], d[ii[keep], jj[keep]]
        if not len(ii_abs):
            continue
        cross = split_idx[ii_abs] != split_idx[jj]
        adjacent = (vid_idx[ii_abs] == vid_idx[jj]) & (np.abs(frame[ii_abs] - frame[jj]) <= 50)
        for t in thresholds:
            m = dv <= t + 0.5
            counts[t]["pairs"] += int(m.sum())
            counts[t]["cross_split_pairs"] += int((m & cross).sum())
            counts[t]["cross_split_pairs_temporally_adjacent"] += int((m & cross & adjacent).sum())
            counts[t]["within_split_pairs"] += int((m & ~cross).sum())
            for a, c in zip(ii_abs[m & cross], jj[m & cross]):
                sa, sc = SPLIT_ORDER[split_idx[a]], SPLIT_ORDER[split_idx[c]]
                if sa == "train" and sc != "train":
                    leaked[t][sc].add(int(c))
                elif sc == "train" and sa != "train":
                    leaked[t][sa].add(int(a))
        if len(examples) < 8:
            for a, c, dist in zip(ii_abs[cross], jj[cross], dv[cross]):
                examples.append({"a": f"{recs[a][1]}/{recs[a][0]}", "b": f"{recs[c][1]}/{recs[c][0]}",
                                 "hamming": int(round(float(dist)))})
                if len(examples) >= 8:
                    break
    out["near_duplicates_dhash64"] = {
        f"hamming_le_{t}": {
            **{k: int(v) for k, v in counts[t].items()},
            "val_images_with_a_near_duplicate_in_train": len(leaked[t]["val"]),
            "test_images_with_a_near_duplicate_in_train": len(leaked[t]["test"]),
        }
        for t in thresholds
    }
    out["near_duplicate_cross_split_examples"] = examples
    return out


def yolo_mirror_check(ds, cache, workers, probes_by_split, rng, sample_n):
    cfg = ds["cfg"].get("yolo_mirror")
    if not cfg:
        return None
    root = (REPO / cfg["root"]).resolve()
    cat_ids = sorted(ds["categories"])
    out = {"root_exists": root.is_dir(), "splits": {}}
    yaml_path = root / "data.yaml"
    if yaml_path.exists():
        try:
            out["data_yaml_names"] = yaml.safe_load(yaml_path.read_text(encoding="utf-8")).get("names")
        except (yaml.YAMLError, OSError) as exc:
            out["data_yaml_error"] = str(exc)
    for split, scfg in cfg["splits"].items():
        if split not in ds["splits"]:
            continue
        sp = ds["splits"][split]
        ldir = root / scfg["labels"]
        label_files = {p.stem: p for p in ldir.iterdir() if p.suffix == ".txt"} if ldir.is_dir() else {}
        stems = {Path(im["file_name"]).stem: im for im in sp["images"]}
        res = {
            "label_files": len(label_files),
            "images_without_label_file": sum(1 for s in stems if s not in label_files),
        }
        sample = [s for s in stems if s in label_files]
        rng.shuffle(sample)
        count_mismatch, class_mismatch, max_err, compared = 0, 0, 0.0, 0
        for stem in sample[:sample_n]:
            im = stems[stem]
            rows = [ln.split() for ln in label_files[stem].read_text(encoding="utf-8").splitlines() if ln.strip()]
            anns = sp["anns_by_image"].get(im["id"], [])
            compared += 1
            if len(rows) != len(anns):
                count_mismatch += 1
                continue
            want = sorted(
                (cat_ids.index(a["category_id"]),
                 (a["bbox"][0] + a["bbox"][2] / 2) / im["width"], (a["bbox"][1] + a["bbox"][3] / 2) / im["height"],
                 a["bbox"][2] / im["width"], a["bbox"][3] / im["height"]) for a in anns)
            got = sorted((int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in rows)
            for w_, g_ in zip(want, got):
                if w_[0] != g_[0]:
                    class_mismatch += 1
                    break
                max_err = max(max_err, max(abs(a - b) for a, b in zip(w_[1:], g_[1:])))
        res["label_files_compared_with_coco"] = compared
        res["object_count_mismatches"] = count_mismatch
        res["class_index_mismatches"] = class_mismatch
        res["max_normalised_coordinate_difference"] = round(max_err, 6)
        if scfg.get("images"):
            mirror = list_images(root / scfg["images"])
            res["mirror_image_files"] = len(mirror)
            if mirror:
                mprobe = probe_many(sorted(mirror.values()), "hash", cache, workers, f"{ds['key']}/{split} YOLO image copy")
                on_disk = list_images(sp["images_dir"])
                same = differ = unmatched = 0
                nbytes = 0
                for name, p in mirror.items():
                    nbytes += mprobe[p].get("bytes", 0)
                    orig = probes_by_split[split].get(on_disk.get(name))
                    if orig is None:
                        unmatched += 1
                    elif orig.get("md5") == mprobe[p].get("md5"):
                        same += 1
                    else:
                        differ += 1
                res["mirror_images_byte_identical_to_coco_copy"] = same
                res["mirror_images_differing"] = differ
                res["mirror_images_unmatched"] = unmatched
                res["mirror_image_bytes_total"] = nbytes
        out["splits"][split] = res
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def make_charts(ds, result, out_dir):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import matplotlib.pyplot as plt
    import plot_style as ps

    ps.apply_style()
    key, title = ds["key"], ds["title"]
    names = list(ds["categories"].values())
    splits = [s for s in SPLIT_ORDER if s in result["splits"]]
    figures = {}

    # 1. class share per split ------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(names) + 1.5))
    bar_h, pitch = 0.22, 0.25
    for k, split in enumerate(splits):
        shares = [result["splits"][split]["classes"][n]["share_pct"] for n in names]
        ys = [i + (k - (len(splits) - 1) / 2) * pitch for i in range(len(names))]
        ax.barh(ys, shares, height=bar_h, color=ps.SPLIT_COLORS[split], label=split, linewidth=0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of annotated objects in the split (%)")
    ax.set_title(f"{title}: class share per split")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(splits), borderaxespad=0.2)
    figures["class_share"] = f"class_share_{key}.png"
    ps.save(fig, out_dir / figures["class_share"])

    # 2. where each video's frames went --------------------------------------
    plot = result["temporal"]["_plot"]
    videos = sorted(plot)
    if videos:
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(videos) + 1.6))
        offsets = {"train": -0.25, "val": 0.0, "test": 0.25}
        for split in splits:
            xs, ys = [], []
            for row, video in enumerate(videos):
                fr = [f for f, s in plot[video] if s == split]
                xs.extend(fr)
                ys.extend([row + offsets[split]] * len(fr))
            ax.scatter(xs, ys, marker="|", s=38, linewidths=0.9, color=ps.SPLIT_COLORS[split], label=split)
        ax.set_yticks(range(len(videos)))
        ax.set_yticklabels([f"video {v}" for v in videos])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("frame index inside the source video")
        ax.set_title(f"{title}: which split each video frame was assigned to")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(splits), borderaxespad=0.2,
                  markerscale=2.2)
        figures["split_timeline"] = f"split_timeline_{key}.png"
        ps.save(fig, out_dir / figures["split_timeline"])

    # 3. objects per image ----------------------------------------------------
    counts = [c for s in splits for c in result["splits"][s]["_per_image_counts"]]
    if counts:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        hi = max(counts)
        ax.hist(counts, bins=np.arange(-0.5, hi + 1.5, 1), color=ps.CATEGORICAL[0], rwidth=0.82, linewidth=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("annotated objects in one image")
        ax.set_ylabel("images")
        ax.set_title(f"{title}: objects per image (all splits, median {int(statistics.median(counts))})")
        figures["objects_per_image"] = f"objects_per_image_{key}.png"
        ps.save(fig, out_dir / figures["objects_per_image"])

    # 4. box size -------------------------------------------------------------
    sizes = [v for s in splits for v in result["splits"][s]["_sqrt_areas"]]
    if sizes:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.hist(sizes, bins=60, color=ps.CATEGORICAL[0], rwidth=0.86, linewidth=0)
        # COCO size classes after resizing the 1920-px-wide frame to 640 px: 32 px -> 96, 96 px -> 288.
        for limit in (96, 288):
            ax.axvline(limit, color=ps.MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.text(0.995, 0.97, "dashed lines, after resizing frames to 640 px wide:\n"
                             "left of the first = 'small', right of the second = 'large'",
                transform=ax.transAxes, ha="right", va="top", color=ps.INK_SECONDARY, fontsize=8.5,
                linespacing=1.4)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("square root of box area (pixels, native 1920x1080 frame)")
        ax.set_ylabel("objects")
        ax.set_title(f"{title}: object size distribution")
        figures["box_size"] = f"box_size_{key}.png"
        ps.save(fig, out_dir / figures["box_size"])

    # 5. track length ---------------------------------------------------------
    tracks = result.get("tracks")
    if tracks:
        lengths = tracks["_lengths"]
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.hist(lengths, bins=min(60, max(lengths)), color=ps.CATEGORICAL[0], rwidth=0.86, linewidth=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("frames in which the same physical object is annotated")
        ax.set_ylabel("object tracks")
        ax.set_title(f"{title}: each object is seen many times (median {int(statistics.median(lengths))} frames)")
        figures["track_length"] = f"track_length_{key}.png"
        ps.save(fig, out_dir / figures["track_length"])
    return figures


def make_sample_sheets(ds, out_dir, rng):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plot_style as ps

    colors = {cid: ps.hex_to_bgr(ps.CATEGORICAL[i % len(ps.CATEGORICAL)]) for i, cid in enumerate(sorted(ds["categories"]))}
    figures = {}
    sp = ds["splits"].get("train") or next(iter(ds["splits"].values()))
    pool = [im for im in sp["images"] if len(sp["anns_by_image"].get(im["id"], [])) >= 3]
    rng.shuffle(pool)
    tile_w, tile_h = 960, 540

    def legend_strip(width):
        strip = np.full((44, width, 3), 252, np.uint8)
        x = 14
        for cid in sorted(ds["categories"]):
            cv2.rectangle(strip, (x, 13), (x + 18, 31), colors[cid], -1)
            name = ds["categories"][cid]
            cv2.putText(strip, name, (x + 26, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (11, 11, 11), 1, cv2.LINE_AA)
            x += 26 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)[0][0] + 26
        return strip

    tiles = []
    for im in pool[:6]:
        img = cv2.imread(str(sp["images_dir"] / im["file_name"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        overlay = img.copy()
        anns = sp["anns_by_image"][im["id"]]
        for a in anns:
            seg = a.get("segmentation")
            if isinstance(seg, list):
                for part in seg:
                    if len(part) >= 6:
                        pts = np.round(np.array(part, np.float32).reshape(-1, 2)).astype(np.int32)
                        cv2.fillPoly(overlay, [pts], colors[a["category_id"]])
        img = cv2.addWeighted(overlay, 0.38, img, 0.62, 0)
        for a in anns:
            x, y, w, h = (int(round(v)) for v in a["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), colors[a["category_id"]], 3)
            text = ds["categories"][a["category_id"]]
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(y, th + 8)
            cv2.rectangle(img, (x, ty - th - 8), (x + tw + 8, ty), (252, 252, 251), -1)
            cv2.putText(img, text, (x + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (11, 11, 11), 2, cv2.LINE_AA)
        tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, im["file_name"], (10, tile_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) >= 2:
        if len(tiles) % 2:
            tiles = tiles[:-1]
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        sheet = np.vstack([legend_strip(tile_w * 2)] + rows)
        figures["samples"] = f"samples_{ds['key']}.jpg"
        cv2.imwrite(str(out_dir / figures["samples"]), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])

    if sp["sem_seg_dir"] is not None:
        rows = []
        for im in pool[6:9]:
            img = cv2.imread(str(sp["images_dir"] / im["file_name"]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(sp["sem_seg_dir"] / im["file_name"]), cv2.IMREAD_UNCHANGED)
            if img is None or mask is None:
                continue
            if mask.ndim == 3:
                mask = mask[..., 0]
            colour = img.copy()
            for cid, bgr in colors.items():
                colour[mask == cid] = bgr
            blend = cv2.addWeighted(colour, 0.55, img, 0.45, 0)
            rows.append(np.hstack([cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
                                   cv2.resize(blend, (tile_w, tile_h), interpolation=cv2.INTER_AREA)]))
        if rows:
            sheet = np.vstack([legend_strip(tile_w * 2)] + rows)
            figures["sem_seg"] = f"semseg_{ds['key']}.jpg"
            cv2.imwrite(str(out_dir / figures["sem_seg"]), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return figures


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def fmt(n):
    return f"{n:,}" if isinstance(n, int) else str(n)


def write_markdown(audit, path):
    L = []
    L.append("# Dataset Audit")
    L.append("")
    L.append(f"Generated by `tools/dataset_audit.py` on {audit['generated']}"
             f"{' (SUBSET RUN, --limit %d: numbers are not the full dataset)' % audit['limit'] if audit['limit'] else ''}.")
    L.append("Every number below was measured from the files on disk; nothing is copied from the dataset papers.")
    L.append("")
    for key, r in audit["datasets"].items():
        splits = [s for s in SPLIT_ORDER if s in r["splits"]]
        L.append(f"## {r['title']}")
        L.append("")
        L.append(f"Root: `{r['root']}`  ")
        L.append(f"Annotation type: `{r['annotation_type']}`  ")
        L.append(f"Classes ({len(r['categories'])}): " + ", ".join(f"`{n}`" for n in r["categories"].values()))
        L.append("")
        L.append("### Size and integrity")
        L.append("")
        rows = []
        for s in splits:
            x = r["splits"][s]
            rows.append([s, fmt(x["images_audited"]), fmt(x["instances_total"]), fmt(x["images_without_annotations"]),
                         ", ".join(f"{k} ({v})" for k, v in x["image_sizes"].items()),
                         f"{x['image_bytes_total'] / 2 ** 30:.2f} GB",
                         x["missing_on_disk"]["count"], x["on_disk_but_not_annotated"]["count"],
                         x["decode_failures"]["count"], x["size_differs_from_annotation"]["count"]])
        L.append(md_table(["split", "images", "objects", "images with no object", "image size", "bytes",
                           "listed but missing", "on disk, not listed", "decode failures", "size != annotation"], rows))
        L.append("")
        L.append("### Class distribution")
        L.append("")
        rows = []
        for name in r["categories"].values():
            row = [f"`{name}`"]
            for s in splits:
                c = r["splits"][s]["classes"][name]
                row.append(f"{c['instances']:,} ({c['share_pct']}%)")
            tr = r["splits"][splits[0]]["classes"][name]
            row.append(fmt(tr["images_containing"]))
            row.append(tr["median_sqrt_box_area_px"])
            rows.append(row)
        L.append(md_table(["class"] + [f"{s} objects (share)" for s in splits]
                          + [f"{splits[0]} images containing", f"{splits[0]} median sqrt(box area) px"], rows))
        tr = r["splits"][splits[0]]["classes"]
        counts = [c["instances"] for c in tr.values() if c["instances"]]
        if counts:
            L.append("")
            L.append(f"Imbalance in `{splits[0]}`: largest class is {max(counts) / min(counts):.1f}x the smallest.")
        if r["figures"].get("class_share"):
            L.append("")
            L.append(f"![class share]({r['figures']['class_share']})")
        L.append("")
        L.append("### Objects per image and object size")
        L.append("")
        rows = []
        for s in splits:
            x = r["splits"][s]
            o, b = x["objects_per_image"], x["sqrt_box_area_px"]
            n, m = x["box_size_buckets_native"], x["box_size_buckets_at_640px_width"]
            rows.append([s, f"{o['min']:.0f} / {o['median']:.0f} / {o['mean']} / {o['max']:.0f}",
                         f"{b['p05']:.0f} / {b['median']:.0f} / {b['p95']:.0f}",
                         f"{n.get('small', 0):,} / {n.get('medium', 0):,} / {n.get('large', 0):,}",
                         f"{m.get('small', 0):,} / {m.get('medium', 0):,} / {m.get('large', 0):,}"])
        L.append(md_table(["split", "objects per image (min / median / mean / max)",
                           "sqrt(box area) px (p5 / median / p95)", "small / medium / large at native size",
                           "small / medium / large at 640 px width"], rows))
        L.append("")
        L.append("Size buckets follow the COCO convention (small < 32x32 px, large >= 96x96 px).")
        for fig in ("objects_per_image", "box_size"):
            if r["figures"].get(fig):
                L.append("")
                L.append(f"![{fig}]({r['figures'][fig]})")
        L.append("")
        L.append("### Annotation defects")
        L.append("")
        rows = []
        for s in splits:
            d = r["splits"][s]["annotation_defects"]
            a = r["splits"][s]["attribute_counts"]
            rows.append([s, d["non_positive_width_or_height"], d["box_outside_image_by_more_than_1px"],
                         d["box_side_under_10px"], d["unknown_category_id"], d["duplicate_annotation_ids"],
                         r["splits"][s]["orphan_annotations"],
                         ", ".join(f"{k}: {v:,}" for k, v in r["splits"][s]["segmentation_kinds"].items()),
                         ", ".join(f"{k}: {v:,}" for k, v in a.items()) or "-"])
        L.append(md_table(["split", "w or h <= 0", "box outside image", "box side < 10 px", "unknown class id",
                           "duplicate ann ids", "orphan annotations", "mask annotation kind", "attributes"], rows))
        if any("polygons" in r["splits"][s] for s in splits):
            L.append("")
            rows = []
            for s in splits:
                p = r["splits"][s].get("polygons")
                if p:
                    i = p["bbox_vs_polygon_extent_iou"]
                    rows.append([s, fmt(p["instances_with_polygon"]), fmt(p["multi_part_instances"]), p["invalid_polygons"],
                                 f"{i['min']:.3f} / {i['mean']:.3f}", p["instances_with_iou_below_0.9"],
                                 p["of_which_multi_part"]])
            L.append(md_table(["split", "instances with polygon", "multi-part polygons", "invalid polygons",
                               "IoU of stored box vs polygon extent (min / mean)", "instances with IoU < 0.9",
                               "of which multi-part"], rows))
        L.append("")
        L.append("### Source videos and split leakage")
        L.append("")
        t = r["temporal"]
        L.append(f"Frames come from **{t['video_count']} source videos** (parsed from file names).")
        sh = t["videos_shared_between_splits"]
        L.append(f"Videos present in both train and val: {len(sh['train_and_val'])} ({', '.join(sh['train_and_val']) or 'none'}); "
                 f"train and test: {len(sh['train_and_test'])} ({', '.join(sh['train_and_test']) or 'none'}); "
                 f"val and test: {len(sh['val_and_test'])} ({', '.join(sh['val_and_test']) or 'none'}).")
        if t["filename_suffix_values"]:
            L.append(f"File-name suffix values: {t['filename_suffix_values']}.")
        L.append("")
        rows = []
        for v, x in t["videos"].items():
            fp = x["frames_per_split"]
            rows.append([v, x["frames"], f"{x['first_frame']}-{x['last_frame']}",
                         ", ".join(f"{k} ({n}x)" for k, n in x["sampling_intervals_top3"].items()),
                         " / ".join(str(fp.get(s, 0)) for s in splits), x["split_transitions"],
                         x["smallest_frame_gap_at_a_split_transition"] if x["split_transitions"] else "-",
                         x["transitions_with_gap_up_to_50_frames"]])
        L.append(md_table(["video", "frames", "frame range", "sampling interval in frames (count)",
                           " / ".join(splits) + " frames", "split changes along the video",
                           "smallest frame gap at a split change", "split changes with gap <= 50 frames"], rows))
        L.append("")
        L.append("How close (in raw video frames, same video) each val/test frame is to the nearest training frame:")
        L.append("")
        rows = []
        for s, x in t["val_test_proximity_to_train"].items():
            n = x["frames"] or 1
            row = [s, x["frames"], x["from_videos_absent_in_train"]]
            for k in PROXIMITY_FRAMES:
                c = x[f"within_{k}_frames_of_a_train_frame"]
                row.append(f"{c} ({100 * c / n:.1f}%)")
            rows.append(row)
        L.append(md_table(["split", "frames", "from a video with no train frames"]
                          + [f"<= {k} frames from a train frame" for k in PROXIMITY_FRAMES], rows))
        if r["figures"].get("split_timeline"):
            L.append("")
            L.append(f"![split timeline]({r['figures']['split_timeline']})")
        tr = r.get("tracks")
        if tr:
            L.append("")
            L.append("### Object tracks")
            L.append("")
            b, sp_ = tr["boxes_per_track"], tr["track_span_frames"]
            L.append(f"- Unique physical objects (tracks): **{tr['unique_tracks']:,}** behind "
                     f"{sum(tr['boxes_per_split'].values()):,} boxes.")
            L.append(f"- Boxes per track: median {b['median']:.0f}, mean {b['mean']}, max {b['max']:.0f}; "
                     f"track span in frames: median {sp_['median']:.0f}, max {sp_['max']:.0f}.")
            L.append(f"- Tracks whose class label changes: {tr['tracks_with_more_than_one_class']}; "
                     f"tracks with missing frames inside their span: {tr['tracks_with_missing_frames_inside_span']}.")
            L.append(f"- Track ids reused between videos: {tr['track_ids_reused_between_videos']}.")
            L.append(f"- Tracks present in more than one split: **{tr['tracks_present_in_more_than_one_split']:,}**.")
            L.append(f"- Training frames that show an object which is also visible in val or test: "
                     f"**{tr['train_frames_showing_an_object_also_in_val_or_test']:,}**.")
            L.append("")
            rows = []
            for s in splits:
                if s == "train":
                    continue
                nb = tr["boxes_per_split"].get(s, 0) or 1
                nt = tr["tracks_per_split"].get(s, 0) or 1
                sb = tr["boxes_whose_track_also_appears_in_train"].get(s, 0)
                st = tr["tracks_shared_with_train"].get(s, 0)
                rows.append([s, fmt(tr["tracks_per_split"].get(s, 0)), f"{st:,} ({100 * st / nt:.1f}%)",
                             fmt(tr["boxes_per_split"].get(s, 0)), f"{sb:,} ({100 * sb / nb:.1f}%)"])
            L.append(md_table(["split", "tracks", "tracks also seen in train", "boxes", "boxes of objects also seen in train"], rows))
            L.append("")
            L.append("Unique physical objects per class (an object crossing a split boundary is counted in each split it appears in):")
            L.append("")
            pcs = tr["unique_tracks_per_class_per_split"]
            L.append(md_table(["class", "all splits"] + splits,
                              [[f"`{k}`", fmt(v)] + [fmt(pcs[s][k]) for s in splits]
                               for k, v in tr["unique_tracks_per_class"].items()]))
            if r["figures"].get("track_length"):
                L.append("")
                L.append(f"![track length]({r['figures']['track_length']})")
        d = r["duplicates"]
        L.append("")
        L.append("### Duplicates")
        L.append("")
        e = d["exact_md5"]
        L.append(f"- Byte-identical images (MD5) among {d['images_hashed']:,} files: {e['duplicate_groups']} groups "
                 f"({e['files_in_duplicate_groups']} files), {e['groups_spanning_splits']} spanning different splits."
                 + (" Groups: " + "; ".join(" = ".join(f"`{n}`" for n in g) for g in e["examples"]) + "." if e["examples"] else ""))
        nd = d.get("near_duplicates_dhash64")
        if nd:
            L.append("- Near duplicates by 64-bit difference hash (Hamming distance between image fingerprints):")
            L.append("")
            rows = []
            for k, x in nd.items():
                rows.append([k.replace("hamming_le_", "<= "), fmt(x.get("pairs", 0)), fmt(x.get("within_split_pairs", 0)),
                             fmt(x.get("cross_split_pairs", 0)), fmt(x.get("cross_split_pairs_temporally_adjacent", 0)),
                             x["val_images_with_a_near_duplicate_in_train"], x["test_images_with_a_near_duplicate_in_train"]])
            L.append(md_table(["Hamming distance", "pairs", "within one split", "across splits",
                               "across splits and within 50 frames of each other", "val images with a twin in train",
                               "test images with a twin in train"], rows))
        ss = r["splits"][splits[0]].get("sem_seg")
        if ss:
            L.append("")
            L.append("### Semantic masks")
            L.append("")
            rows = []
            for s in splits:
                x = r["splits"][s]["sem_seg"]
                rows.append([s, x["mask_files_on_disk"], x["images_without_mask"]["count"], x["decode_failures"],
                             x["size_differs_from_image"], ", ".join(f"{k} ({v})" for k, v in x["pixel_format"].items())])
            L.append(md_table(["split", "mask files", "images without mask", "decode failures", "size != image", "pixel format"], rows))
            L.append("")
            vals = sorted({v for s in splits for v in r["splits"][s]["sem_seg"]["values"]}, key=int)
            rows = []
            for v in vals:
                first = next(r["splits"][s]["sem_seg"]["values"][v] for s in splits if v in r["splits"][s]["sem_seg"]["values"])
                row = [v, f"`{first['class']}`"]
                for s in splits:
                    x = r["splits"][s]["sem_seg"]["values"].get(v)
                    row.append(f"{x['pixel_share_pct']}%" if x else "-")
                rows.append(row)
            L.append(md_table(["pixel value", "meaning"] + [f"{s} pixel share" for s in splits], rows))
            ag = r.get("polygon_vs_mask")
            if ag:
                L.append("")
                rows = [[s, a["images_compared"], f"{100 * a['pixel_agreement']['mean']:.2f}%",
                         f"{100 * a['pixel_agreement']['min']:.2f}%",
                         ", ".join(f"{k} {v}" for k, v in a["per_class_iou_rasterised_vs_mask"].items())]
                        for s, a in ag.items() if a]
                L.append("Agreement between the semantic masks and the instance polygons rasterised by this tool:")
                L.append("")
                L.append(md_table(["split", "images compared", "mean pixel agreement", "worst image", "per-class IoU"], rows))
        ym = r.get("yolo_mirror")
        if ym:
            L.append("")
            L.append("### Shipped YOLO-format copy")
            L.append("")
            if ym.get("data_yaml_names"):
                L.append(f"`data.yaml` class names: {ym['data_yaml_names']}")
                L.append("")
            rows = []
            for s, x in ym["splits"].items():
                rows.append([s, x["label_files"], x["images_without_label_file"], x["label_files_compared_with_coco"],
                             x["object_count_mismatches"], x["class_index_mismatches"],
                             x["max_normalised_coordinate_difference"], x.get("mirror_image_files", 0),
                             x.get("mirror_images_byte_identical_to_coco_copy", "-")])
            L.append(md_table(["split", "label files", "images without label file", "files compared", "object-count mismatches",
                               "class-index mismatches", "max coordinate difference", "image copies",
                               "copies byte-identical to COCO images"], rows))
        for fig, caption in (("samples", "Random training images with their annotations"),
                             ("sem_seg", "Left: image. Right: semantic mask overlay")):
            if r["figures"].get(fig):
                L.append("")
                L.append(f"### {caption}")
                L.append("")
                L.append(f"![{fig}]({r['figures'][fig]})")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "datasets.yaml"))
    ap.add_argument("--out", default=str(REPO / "reports" / "dataset_audit"))
    ap.add_argument("--workers", type=int, default=max(2, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--limit", type=int, default=0, help="audit only the first N images of every split (smoke test)")
    ap.add_argument("--only", default="", help="comma-separated dataset keys")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    if args.limit:
        out_dir = out_dir.with_name(out_dir.name + "_subset")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ProbeCache(out_dir / "cache" / "file_probes.json")
    seed = int(cfg.get("seed", 0))
    audit = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "limit": args.limit, "datasets": {}}
    only = {k.strip() for k in args.only.split(",") if k.strip()}

    for key, dcfg in cfg["datasets"].items():
        if only and key not in only:
            continue
        root = (REPO / dcfg["root"]).resolve()
        print(f"[{key}] {root}", flush=True)
        if not root.is_dir():
            print("    NOT FOUND - skipped", flush=True)
            audit["datasets"][key] = {"title": dcfg.get("title", key), "root": str(root), "error": "root folder not found"}
            continue
        t0 = time.time()
        ds = load_dataset(key, dcfg, args.limit)
        result = {"title": ds["title"], "root": str(root), "annotation_type": dcfg.get("annotation_type"),
                  "categories": {str(k): v for k, v in ds["categories"].items()}, "splits": {}}
        probes_by_split = {}
        for split, sp in ds["splits"].items():
            on_disk = list_images(sp["images_dir"])
            wanted = sorted(on_disk[im["file_name"]] for im in sp["images"] if im["file_name"] in on_disk)
            probes = probe_many(wanted, "image", cache, args.workers, f"{key}/{split} images")
            mask_probes = {}
            if sp["sem_seg_dir"] is not None:
                masks = list_images(sp["sem_seg_dir"])
                wanted_m = sorted(masks[im["file_name"]] for im in sp["images"] if im["file_name"] in masks)
                mask_probes = probe_many(wanted_m, "mask", cache, args.workers, f"{key}/{split} masks")
            probes_by_split[split] = probes
            result["splits"][split] = analyse_split(ds, split, probes, mask_probes, bool(args.limit))
        result["temporal"] = temporal_analysis(ds)
        result["tracks"] = track_analysis(ds)
        steps = {v: x["frame_step"] for v, x in result["temporal"]["videos"].items()}
        result["duplicates"] = duplicate_analysis(ds, probes_by_split, steps)
        result["polygon_vs_mask"] = {s: polygon_mask_agreement(ds, s, random.Random(seed), 60) for s in ds["splits"]}
        if not any(result["polygon_vs_mask"].values()):
            result["polygon_vs_mask"] = None
        result["yolo_mirror"] = yolo_mirror_check(ds, cache, args.workers, probes_by_split, random.Random(seed), 300)
        result["figures"] = make_charts(ds, result, out_dir)
        result["figures"].update(make_sample_sheets(ds, out_dir, random.Random(seed)))
        result["audit_seconds"] = round(time.time() - t0, 1)
        audit["datasets"][key] = result
        print(f"    done in {result['audit_seconds']}s", flush=True)

    clean = strip_private(audit)
    (out_dir / "audit.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    write_markdown({**audit, "datasets": {k: v for k, v in audit["datasets"].items() if "error" not in v}},
                   out_dir / "DATASET_AUDIT.md")
    print(f"Wrote {out_dir / 'audit.json'}")
    print(f"Wrote {out_dir / 'DATASET_AUDIT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
