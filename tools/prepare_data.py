#!/usr/bin/env python3
"""Data preparation for the Waste Sorting and Recycling Quality Controller.

Turns the raw datasets (read-only) into the form every later stage trains on:

    data/processed/<dataset>/images/<split>/*.jpg     frames resized to 960x540
    data/processed/<dataset>/sem_seg/<split>/*.png    semantic masks, nearest-neighbour resized
    data/processed/<dataset>/<split>.json             cleaned COCO-style annotations
    data/processed/sortwaste/crops/crops_<split>.npy  object crops, uint8 RGB, (N, 128, 128, 3)
    data/processed/sortwaste/crops/crops_<split>.csv  one row per crop: class, track, frame, box
    data/processed/sortwaste/stream_frames.csv        per-frame object counts for the LSTM stage
    data/splits/<dataset>_<split>.txt                 frames kept, one per line
    data/splits/<dataset>_<split>_dropped.txt         frames removed, with the reason
    reports/prepare/                                  PREPARE_REPORT.md, prepare.json, check sheets

It applies the decisions of docs/DATASET_CARD.md:

  4.3  SortWaste training frames that show an object also visible in val or test are removed.
  4.4  A frame listed in two splits stays only in the later one of train < val < test;
       a frame stored twice inside one split (a "-2" copy) is used once.
  4.5  ZeroWaste-f boxes are recomputed from the polygon extents.

Nothing is invented: labels are the annotators' labels, boxes are the annotated boxes (clipped to
the image) or polygon extents, and no file is written outside data/ and reports/.

Usage:
    python tools/prepare_data.py                 # full run (about 5 minutes)
    python tools/prepare_data.py --limit 40      # smoke run on the first 40 images of every split;
                                                 # writes to data/processed_smoke, data/splits_smoke
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SPLIT_ORDER = ["train", "val", "test"]
SPLIT_RANK = {s: i for i, s in enumerate(SPLIT_ORDER)}


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested in tests/test_prepare_units.py)
# --------------------------------------------------------------------------- #
def valid_polygon_parts(segmentation):
    """The parts of a COCO polygon that have at least three points and an even coordinate count."""
    if not isinstance(segmentation, list):
        return []
    return [p for p in segmentation if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0]


def polygon_extent(parts):
    """Tightest box (x0, y0, x1, y1) around all parts of a polygon."""
    xs = [v for p in parts for v in p[0::2]]
    ys = [v for p in parts for v in p[1::2]]
    return (min(xs), min(ys), max(xs), max(ys))


def polygon_area(parts):
    """Sum of the shoelace areas of the parts."""
    total = 0.0
    for p in parts:
        x = np.asarray(p[0::2], dtype=np.float64)
        y = np.asarray(p[1::2], dtype=np.float64)
        total += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return total


def clip_box(box, width, height):
    """Clip (x0, y0, x1, y1) to the image rectangle [0, width] x [0, height]."""
    x0, y0, x1, y1 = box
    return (min(max(x0, 0.0), width), min(max(y0, 0.0), height),
            min(max(x1, 0.0), width), min(max(y1, 0.0), height))


def box_iou(a, b):
    """Intersection over union of two (x0, y0, x1, y1) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evenly_spaced(n, k):
    """Up to k indices spread over range(n): the midpoints of k equal segments.

    Midpoints rather than end points, because the first and last frames of a track are the ones
    where the object is entering or leaving the picture and is cut by the image border.
    """
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    return sorted({min(n - 1, int((i + 0.5) * n / k)) for i in range(k)})


def segment_runs(frames):
    """Run index of every frame number in a sorted list; a new run starts at every gap."""
    runs, current = [], 0
    for i, f in enumerate(frames):
        if i and f != frames[i - 1] + 1:
            current += 1
        runs.append(current)
    return runs


def square_crop(img, cx, cy, side, out_size):
    """Square window of `side` pixels centred on (cx, cy), resized to out_size x out_size.

    Parts of the window that fall outside the image repeat the nearest border pixel.
    """
    s = max(2, int(round(side)))
    x0 = int(round(cx - s / 2.0))
    y0 = int(round(cy - s / 2.0))
    x1, y1 = x0 + s, y0 + s
    h, w = img.shape[:2]
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    patch = img[iy0:iy1, ix0:ix1]
    if (ix0, iy0, ix1, iy1) != (x0, y0, x1, y1):
        patch = cv2.copyMakeBorder(patch, iy0 - y0, y1 - iy1, ix0 - x0, x1 - ix1, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if s > out_size else cv2.INTER_LINEAR
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def frames_listed_in_two_splits(frame_keys_by_split):
    """Decision 4.4. Input {split: iterable of (video, frame)}.

    Returns {split: {(video, frame): reason}} for the copies to drop; the copy in the later split
    of train < val < test is kept.
    """
    where = collections.defaultdict(set)
    for split, keys in frame_keys_by_split.items():
        for k in keys:
            where[k].add(split)
    drop = {s: {} for s in frame_keys_by_split}
    for k, splits in where.items():
        if len(splits) > 1:
            keep = max(splits, key=SPLIT_RANK.get)
            for s in splits - {keep}:
                drop[s][k] = f"same video frame is also listed in {keep}"
    return drop


def train_frames_sharing_a_track(tracks_by_frame_by_split):
    """Decision 4.3. Input {split: {(video, frame): set of track ids}}.

    A track is identified by (video, track id): CVAT restarts the ids in every video.
    Returns (shared_tracks, {train frame key: reason}).
    """
    splits_of = collections.defaultdict(set)
    for split, frames in tracks_by_frame_by_split.items():
        for (video, _frame), tracks in frames.items():
            for t in tracks:
                splits_of[(video, t)].add(split)
    shared = {k for k, v in splits_of.items() if len(v) > 1}
    drop = {}
    for (video, frame), tracks in tracks_by_frame_by_split.get("train", {}).items():
        hit = sorted(t for t in tracks if (video, t) in shared)
        if hit:
            others = sorted({s for t in hit for s in splits_of[(video, t)]} - {"train"}, key=SPLIT_RANK.get)
            drop[(video, frame)] = f"shows {len(hit)} object(s) also visible in {'/'.join(others)}"
    return shared, drop


# --------------------------------------------------------------------------- #
# Loading the raw annotations
# --------------------------------------------------------------------------- #
def load_raw(key, cfg, limit):
    root = (REPO / cfg["root"]).resolve()
    if not root.is_dir():
        raise SystemExit(f"[prepare] {key}: raw dataset folder not found: {root}")
    pattern = re.compile(cfg["filename_pattern"])
    ds = {"key": key, "title": cfg.get("title", key), "root": root, "categories": None,
          "annotation_type": cfg.get("annotation_type", ""), "splits": {}}
    for split in SPLIT_ORDER:
        scfg = cfg["splits"][split]
        with open(root / scfg["coco"], "r", encoding="utf-8") as f:
            coco = json.load(f)
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        if ds["categories"] is None:
            ds["categories"] = cats
        elif ds["categories"] != cats:
            raise SystemExit(f"[prepare] {key}: category list differs between splits ({split})")
        raw_images = coco["images"][:limit] if limit else coco["images"]
        images = []
        for im in raw_images:
            m = pattern.match(im["file_name"])
            if not m:
                raise SystemExit(f"[prepare] {key}/{split}: unexpected file name {im['file_name']}")
            images.append({"id": im["id"], "file_name": im["file_name"], "stem": Path(im["file_name"]).stem,
                           "width": int(im["width"]), "height": int(im["height"]),
                           "video": m.group("video"), "frame": int(m.group("frame")),
                           "copy": int(m.groupdict().get("copy") or 0)})
        ids = {im["id"] for im in images}
        anns = collections.defaultdict(list)
        for a in coco["annotations"]:
            if a["image_id"] in ids:
                anns[a["image_id"]].append(a)
        ds["splits"][split] = {
            "images": images, "anns": anns, "official_images": len(coco["images"]),
            "images_dir": root / scfg["images"],
            "sem_seg_dir": (root / scfg["sem_seg"]) if scfg.get("sem_seg") else None,
        }
    cat_ids = sorted(ds["categories"])
    ds["class_names"] = [ds["categories"][c] for c in cat_ids]
    ds["cls_of"] = {c: i for i, c in enumerate(cat_ids)}
    ds["has_polygons"] = "polygon" in ds["annotation_type"]
    return ds


def track_of(ann):
    attrs = ann.get("attributes")
    return attrs.get("track_id") if isinstance(attrs, dict) else None


# --------------------------------------------------------------------------- #
# Decisions and annotation conversion
# --------------------------------------------------------------------------- #
def decide_drops(ds, decisions):
    """Returns ({split: {file stem: reason}}, facts)."""
    drops = {s: {} for s in SPLIT_ORDER}
    facts = {"frames_listed_in_two_splits": 0, "repeated_copies_within_a_split": 0,
             "tracks_in_two_splits": 0, "tracks_shared_val_test": 0}
    if decisions.get("drop_frames_listed_in_two_splits", True):
        dup = frames_listed_in_two_splits(
            {s: [(im["video"], im["frame"]) for im in sp["images"]] for s, sp in ds["splits"].items()})
        facts["frames_listed_in_two_splits"] = len({k for d in dup.values() for k in d})
        for s, sp in ds["splits"].items():
            for im in sp["images"]:
                if (im["video"], im["frame"]) in dup[s]:
                    drops[s][im["stem"]] = dup[s][(im["video"], im["frame"])]
    if decisions.get("drop_repeated_copies_within_a_split", True):
        for s, sp in ds["splits"].items():
            copies = collections.defaultdict(list)
            for im in sp["images"]:
                if im["stem"] not in drops[s]:
                    copies[(im["video"], im["frame"])].append(im)
            for group in copies.values():
                group.sort(key=lambda im: (im["copy"], im["stem"]))
                for im in group[1:]:
                    drops[s][im["stem"]] = f"second copy of {group[0]['stem']} in the same split"
                    facts["repeated_copies_within_a_split"] += 1
    tracks = {}
    for s, sp in ds["splits"].items():
        per_frame = {}
        for im in sp["images"]:
            ids = {track_of(a) for a in sp["anns"].get(im["id"], [])} - {None}
            per_frame[(im["video"], im["frame"])] = ids
        tracks[s] = per_frame
    shared, drop_train = train_frames_sharing_a_track(tracks)
    facts["tracks_in_two_splits"] = len(shared)
    in_val = {(v, t) for (v, _f), ts in tracks["val"].items() for t in ts}
    in_test = {(v, t) for (v, _f), ts in tracks["test"].items() for t in ts}
    facts["tracks_shared_val_test"] = len(in_val & in_test)
    if decisions.get("drop_train_frames_sharing_a_track", True):
        for im in ds["splits"]["train"]["images"]:
            reason = drop_train.get((im["video"], im["frame"]))
            if reason:
                drops["train"].setdefault(im["stem"], reason)
    return drops, facts


def convert_image(ds, sp, im, sx, sy, out_w, out_h, stats):
    """Annotations of one image in output-pixel coordinates, plus the native boxes for cropping."""
    out, native = [], []
    w_img, h_img = im["width"], im["height"]
    for a in sp["anns"].get(im["id"], []):
        cls = ds["cls_of"].get(a["category_id"])
        if cls is None:
            stats["objects_with_unknown_category"] += 1
            continue
        x, y, w, h = a["bbox"]
        stored = (float(x), float(y), float(x + w), float(y + h))
        rec = {"id": a["id"], "image_id": im["id"], "category_id": cls, "iscrowd": 0}
        box, parts = stored, []
        if ds["has_polygons"]:
            parts = valid_polygon_parts(a.get("segmentation"))
            if parts:
                box = polygon_extent(parts)
                if box_iou(stored, box) < 0.9:
                    stats["stored_boxes_replaced_iou_below_0.9"] += 1
            else:
                stats["objects_without_valid_polygon"] += 1
        clipped = clip_box(box, w_img, h_img)
        if max(abs(c - b) for c, b in zip(clipped, box)) > 0.5:
            stats["boxes_clipped_to_image"] += 1
        bw, bh = clipped[2] - clipped[0], clipped[3] - clipped[1]
        if bw < 1.0 or bh < 1.0:
            stats["objects_dropped_degenerate_box"] += 1
            continue
        rec["bbox"] = [round(clipped[0] * sx, 2), round(clipped[1] * sy, 2), round(bw * sx, 2), round(bh * sy, 2)]
        if ds["has_polygons"]:
            rec["bbox_source"] = "polygon" if parts else "stored"
            rec["segmentation"] = [[round(v * (sx if i % 2 == 0 else sy), 1) for i, v in enumerate(p)] for p in parts]
            rec["area"] = round(polygon_area(parts) * sx * sy, 1) if parts else round(bw * sx * bh * sy, 1)
        else:
            rec["area"] = round(bw * sx * bh * sy, 1)
        track = track_of(a)
        if track is not None:
            attrs = a["attributes"]
            rec["track_id"] = int(track)
            rec["keyframe"] = bool(attrs.get("keyframe", True))
            rec["occluded"] = bool(attrs.get("occluded", False))
        out.append(rec)
        native.append({"cls": cls, "track": track, "box": clipped, "keyframe": rec.get("keyframe", True)})
        stats["objects"] += 1
    return out, native


def select_crops(ds, kept, crop_cfg):
    """Choose which boxes become crops: at most `max_per_track` per object, evenly spaced in time."""
    k, min_side = int(crop_cfg["max_per_track"]), float(crop_cfg["min_side_px"])
    per_track = collections.defaultdict(list)
    too_small = 0
    all_tracks = collections.defaultdict(set)
    for split in SPLIT_ORDER:
        for im, _anns, native in kept[split]:
            for o in native:
                if o["track"] is None:
                    continue
                all_tracks[split].add((im["video"], o["track"], o["cls"]))
                x0, y0, x1, y1 = o["box"]
                if min(x1 - x0, y1 - y0) < min_side:
                    too_small += 1
                    continue
                per_track[(split, im["video"], o["track"])].append((im["frame"], im, o))
    rows = {s: [] for s in SPLIT_ORDER}
    for key in sorted(per_track):
        split, video, track = key
        items = sorted(per_track[key], key=lambda t: t[0])
        for i in evenly_spaced(len(items), k):
            frame, im, o = items[i]
            x0, y0, x1, y1 = o["box"]
            rows[split].append({
                "crop_id": len(rows[split]), "split": split, "class_id": o["cls"],
                "class_name": ds["class_names"][o["cls"]], "video": video, "track_id": int(track),
                "frame": frame, "image": im["stem"], "keyframe": int(bool(o["keyframe"])),
                "x": round(x0, 2), "y": round(y0, 2), "w": round(x1 - x0, 2), "h": round(y1 - y0, 2),
            })
    facts = {"boxes_skipped_shorter_than_min_side": too_small, "tracks": {}, "tracks_without_any_crop": {}}
    for split in SPLIT_ORDER:
        with_crop = {(r["video"], r["track_id"]) for r in rows[split]}
        facts["tracks"][split] = len(all_tracks[split])
        facts["tracks_without_any_crop"][split] = len({(v, t) for v, t, _c in all_tracks[split]} - with_crop)
    return rows, facts


def stream_rows(ds, kept):
    """Per-frame object counts and newly appearing objects, in belt order, for the LSTM stage."""
    names = ds["class_names"]
    rows = []
    for split in SPLIT_ORDER:
        by_video = collections.defaultdict(list)
        for im, anns, _native in kept[split]:
            by_video[im["video"]].append((im["frame"], im, anns))
        for video in sorted(by_video):
            items = sorted(by_video[video], key=lambda t: t[0])
            runs = segment_runs([f for f, _im, _a in items])
            seen, prev_run, scene = set(), None, None
            for (frame, im, anns), run in zip(items, runs):
                if run != prev_run:
                    seen, prev_run, scene = set(), run, f"{video}-{frame:04d}"
                im["scene"] = scene
                counts, new = [0] * len(names), [0] * len(names)
                for a in anns:
                    counts[a["category_id"]] += 1
                    t = a.get("track_id")
                    if t is not None and t not in seen:
                        new[a["category_id"]] += 1
                        seen.add(t)
                row = {"split": split, "scene": scene, "video": video, "frame": frame, "image": im["stem"],
                       "scene_start": int(frame == int(scene.split("-")[1])), "objects": len(anns)}
                row.update({f"count_{n}": c for n, c in zip(names, counts)})
                row.update({f"new_{n}": c for n, c in zip(names, new)})
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Per-frame worker (runs in a process pool)
# --------------------------------------------------------------------------- #
def process_frame(task):
    """Resize one frame (and its mask), cut its crops. Returns crops as uint8 RGB."""
    cv2.setNumThreads(1)
    res = {"ok": False, "src": task["src"], "crops": None}
    img = cv2.imread(task["src"], cv2.IMREAD_COLOR)
    if img is None:
        res["error"] = "image could not be decoded"
        return res
    if (img.shape[1], img.shape[0]) != tuple(task["src_size"]):
        res["error"] = f"image is {img.shape[1]}x{img.shape[0]}, annotation says {task['src_size']}"
        return res
    out_w, out_h = task["out_size"]
    small = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(task["dst"], small, [cv2.IMWRITE_JPEG_QUALITY, task["jpeg_quality"]]):
        res["error"] = "could not write " + task["dst"]
        return res
    if task.get("mask_src"):
        mask = cv2.imread(task["mask_src"], cv2.IMREAD_UNCHANGED)
        if mask is None:
            res["error"] = "mask could not be decoded: " + task["mask_src"]
            return res
        if mask.ndim == 3:
            if not (np.array_equal(mask[..., 0], mask[..., 1]) and np.array_equal(mask[..., 1], mask[..., 2])):
                res["error"] = "mask channels differ: " + task["mask_src"]
                return res
            mask = mask[..., 0]
        if mask.shape[:2] != img.shape[:2]:
            res["error"] = "mask size differs from image: " + task["mask_src"]
            return res
        mask_small = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        if int(mask_small.max()) > task["mask_max_value"]:
            res["error"] = f"mask value {int(mask_small.max())} above the class count: {task['mask_src']}"
            return res
        if not cv2.imwrite(task["mask_dst"], mask_small):
            res["error"] = "could not write " + task["mask_dst"]
            return res
    if task["crops"]:
        size = task["crop_size"]
        out = np.zeros((len(task["crops"]), size, size, 3), np.uint8)
        for i, (_slot, cx, cy, side) in enumerate(task["crops"]):
            crop = square_crop(img, cx, cy, side, size)
            if crop is None:
                res["error"] = "crop window lies outside the image"
                return res
            out[i] = crop[..., ::-1]  # BGR -> RGB
        res["crops"] = out
    res["ok"] = True
    return res


# --------------------------------------------------------------------------- #
# Check sheets (drawn from the PROCESSED files, so they verify the conversion)
# --------------------------------------------------------------------------- #
def class_colors(n):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plot_style as ps
    return [ps.hex_to_bgr(ps.CATEGORICAL[i % len(ps.CATEGORICAL)]) for i in range(n)]


def legend_strip(width, names, colors):
    strip = np.full((40, width, 3), 252, np.uint8)
    x = 12
    for name, color in zip(names, colors):
        cv2.rectangle(strip, (x, 11), (x + 18, 29), color, -1)
        cv2.putText(strip, name, (x + 25, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (11, 11, 11), 1, cv2.LINE_AA)
        x += 25 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 24
    return strip


def draw_check_sheets(out_root, report_dir, key, names, rng):
    """Six processed training frames with their converted labels; for masks, image vs overlay."""
    figures = {}
    ds_dir = out_root / key
    data = json.loads((ds_dir / "train.json").read_text(encoding="utf-8"))
    by_image = collections.defaultdict(list)
    for a in data["annotations"]:
        by_image[a["image_id"]].append(a)
    pool = [im for im in data["images"] if len(by_image[im["id"]]) >= 3] or list(data["images"])
    rng.shuffle(pool)
    colors = class_colors(len(names))
    tiles = []
    for im in pool[:6]:
        img = cv2.imread(str(ds_dir / "images" / "train" / im["file_name"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        overlay = img.copy()
        for a in by_image[im["id"]]:
            for part in a.get("segmentation", []):
                pts = np.round(np.array(part, np.float32).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], colors[a["category_id"]])
        img = cv2.addWeighted(overlay, 0.38, img, 0.62, 0)
        for a in by_image[im["id"]]:
            x, y, w, h = (int(round(v)) for v in a["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), colors[a["category_id"]], 2)
        cv2.putText(img, im["file_name"], (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    tiles = tiles[:len(tiles) - len(tiles) % 2]
    if tiles:
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        sheet = np.vstack([legend_strip(rows[0].shape[1], names, colors)] + rows)
        figures["labels"] = f"check_labels_{key}.jpg"
        cv2.imwrite(str(report_dir / figures["labels"]), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if (ds_dir / "sem_seg").is_dir():
        rows = []
        for im in pool[6:9]:
            img = cv2.imread(str(ds_dir / "images" / "train" / im["file_name"]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(ds_dir / "sem_seg" / "train" / (Path(im["file_name"]).stem + ".png")),
                              cv2.IMREAD_UNCHANGED)
            if img is None or mask is None:
                continue
            colour = img.copy()
            for i, bgr in enumerate(colors):
                colour[mask == i + 1] = bgr
            rows.append(np.hstack([img, cv2.addWeighted(colour, 0.55, img, 0.45, 0)]))
        if rows:
            sheet = np.vstack([legend_strip(rows[0].shape[1], names, colors)] + rows)
            figures["sem_seg"] = f"check_semseg_{key}.jpg"
            cv2.imwrite(str(report_dir / figures["sem_seg"]), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return figures


def draw_crop_sheet(crop_dir, report_dir, key, names, rng, per_class=14, tile=96):
    """One row of training crops per class."""
    path = crop_dir / "crops_train.npy"
    if not path.exists():
        return {}
    crops = np.load(path, mmap_mode="r")
    with open(crop_dir / "crops_train.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    label_w = 210
    sheet_rows = []
    for cls, name in enumerate(names):
        ids = [int(r["crop_id"]) for r in rows if int(r["class_id"]) == cls]
        rng.shuffle(ids)
        row = np.full((tile, label_w + per_class * tile, 3), 252, np.uint8)
        cv2.putText(row, name, (8, tile // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (11, 11, 11), 1, cv2.LINE_AA)
        cv2.putText(row, f"{len(ids):,} crops", (8, tile // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (90, 90, 90), 1, cv2.LINE_AA)
        for j, cid in enumerate(ids[:per_class]):
            patch = cv2.resize(np.ascontiguousarray(crops[cid][..., ::-1]), (tile - 2, tile - 2),
                               interpolation=cv2.INTER_AREA)
            row[1:tile - 1, label_w + j * tile + 1:label_w + (j + 1) * tile - 1] = patch
        sheet_rows.append(row)
    name = f"check_crops_{key}.jpg"
    cv2.imwrite(str(report_dir / name), np.vstack(sheet_rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"crops": name}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(manifest, path):
    L = ["# Data Preparation Report", "",
         f"Generated by `tools/prepare_data.py` on {manifest['generated']}"
         + (f" (**SMOKE RUN, --limit {manifest['limit']}: not the full dataset**)" if manifest["limit"] else "") + ".",
         "Every number was counted while the files were written; nothing is copied from elsewhere.", "",
         f"Frames are stored at {manifest['frame_size'][0]}x{manifest['frame_size'][1]} "
         f"(JPEG quality {manifest['jpeg_quality']}). Seed: {manifest['seed']}. "
         f"Run time: {manifest['seconds']} s.", ""]
    for key, d in manifest["datasets"].items():
        L += [f"## {d['title']}", "", "Classes (index: name): "
              + ", ".join(f"{i}: `{n}`" for i, n in enumerate(d["class_names"])), ""]
        rows = []
        for s in SPLIT_ORDER:
            x = d["splits"][s]
            rows.append([s, f"{x['official_images']:,}", f"{x['frames_dropped']:,}", f"{x['frames_kept']:,}",
                         f"{x['objects']:,}", f"{x['boxes_clipped_to_image']:,}",
                         f"{x['objects_dropped_degenerate_box']:,}"])
        L += [md_table(["split", "frames in the official split", "frames dropped", "frames kept", "objects kept",
                        "boxes clipped to the image", "objects dropped (box under 1 px)"], rows), ""]
        f = d["decisions"]
        L += [f"- Frames listed in two splits: **{f['frames_listed_in_two_splits']}**. "
              f"Second copies of a frame inside one split: **{f['repeated_copies_within_a_split']}**.",
              f"- Objects (tracks) visible in two official splits: **{f['tracks_in_two_splits']}**"
              f" (between val and test: {f['tracks_shared_val_test']}).",
              f"- Objects shared between the kept training frames and val/test after the drop: "
              f"**{f['tracks_shared_with_train_after_drop']}**."]
        if d["has_polygons"]:
            n = sum(d["splits"][s]["stored_boxes_replaced_iou_below_0.9"] for s in SPLIT_ORDER)
            m = sum(d["splits"][s]["objects_without_valid_polygon"] for s in SPLIT_ORDER)
            L += [f"- Boxes are polygon extents. Stored boxes that disagreed with their polygon (IoU below 0.9): "
                  f"**{n}**. Objects without a usable polygon (stored box kept): **{m}**."]
        L.append("")
        dropped = [(s, e) for s in SPLIT_ORDER for e in d["splits"][s]["dropped_examples"]]
        if dropped:
            L += ["Dropped frames (first 5 per split):", ""]
            L += [md_table(["split", "frame", "reason"], [[s, f"`{n}`", r] for s, (n, r) in dropped]), ""]
        rows = []
        for i, name in enumerate(d["class_names"]):
            row = [f"`{name}`"] + [f"{d['splits'][s]['objects_per_class'][i]:,}" for s in SPLIT_ORDER]
            if d.get("crops"):
                row += [f"{d['splits'][s]['tracks_per_class'][i]:,}" for s in SPLIT_ORDER]
                row += [f"{d['crops']['per_class'][s][i]:,}" for s in SPLIT_ORDER]
            rows.append(row)
        header = ["class"] + [f"objects {s}" for s in SPLIT_ORDER]
        if d.get("crops"):
            header += [f"tracks {s}" for s in SPLIT_ORDER] + [f"crops {s}" for s in SPLIT_ORDER]
        L += [md_table(header, rows), ""]
        if d.get("crops"):
            c = d["crops"]
            L += [f"Crops: {c['size']}x{c['size']} RGB, margin {c['margin']}, at most {c['max_per_track']} per object, "
                  f"boxes with a side under {c['min_side_px']} px skipped "
                  f"({c['boxes_skipped_shorter_than_min_side']:,} boxes). Totals: "
                  + ", ".join(f"{s} {c['total'][s]:,}" for s in SPLIT_ORDER) + ". Objects with no crop at all: "
                  + ", ".join(f"{s} {c['tracks_without_any_crop'][s]}" for s in SPLIT_ORDER) + ".", ""]
        if d.get("stream"):
            st = d["stream"]
            L += [f"Stream table: {st['rows']:,} frames in {st['scenes']} scenes "
                  f"(frames per scene: min {st['scene_len_min']}, median {st['scene_len_median']}, "
                  f"max {st['scene_len_max']}); scenes per split: "
                  + ", ".join(f"{s} {st['scenes_per_split'][s]}" for s in SPLIT_ORDER) + ".", ""]
        captions = {"labels": "Processed training frames with their converted labels",
                    "sem_seg": "Processed frame (left) and resized semantic mask (right)",
                    "crops": "Training crops, one row per class"}
        for fig, caption in captions.items():
            if d["figures"].get(fig):
                L += [f"### {caption}", "", f"![{fig}]({d['figures'][fig]})", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=str(REPO / "configs" / "datasets.yaml"))
    ap.add_argument("--config", default=str(REPO / "configs" / "prepare.yaml"))
    ap.add_argument("--workers", type=int, default=max(2, min(6, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--limit", type=int, default=0, help="first N images of every split only (smoke run)")
    args = ap.parse_args()

    t_start = time.time()
    dcfg = yaml.safe_load(Path(args.datasets).read_text(encoding="utf-8"))
    pcfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(dcfg.get("seed", 0))
    out_w, out_h = (int(v) for v in pcfg["frames"]["size"])
    quality = int(pcfg["frames"]["jpeg_quality"])
    crop_cfg = pcfg["crops"]
    suffix = "_smoke" if args.limit else ""
    out_root = REPO / "data" / f"processed{suffix}"
    split_dir = REPO / "data" / f"splits{suffix}"
    report_dir = REPO / "reports" / f"prepare{suffix}"
    for d in (out_root, split_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "limit": args.limit,
                "frame_size": [out_w, out_h], "jpeg_quality": quality, "datasets": {}}
    tasks, task_meta, memmaps, plans = [], [], {}, {}

    for key, cfg in dcfg["datasets"].items():
        print(f"[prepare] {key}: reading annotations", flush=True)
        ds = load_raw(key, cfg, args.limit)
        ds_out = out_root / key
        # Generated folders are rebuilt from scratch so that no stale frame survives a rerun.
        for sub in ("images", "sem_seg", "crops"):
            if (ds_out / sub).is_dir():
                shutil.rmtree(ds_out / sub)
        drops, facts = decide_drops(ds, pcfg.get("decisions", {}))
        d = {"title": ds["title"], "class_names": ds["class_names"], "has_polygons": ds["has_polygons"],
             "decisions": facts, "splits": {}, "figures": {}}
        kept = {}
        for split in SPLIT_ORDER:
            sp = ds["splits"][split]
            stats = collections.Counter()
            kept[split], dropped = [], []
            for im in sp["images"]:
                reason = drops[split].get(im["stem"])
                if reason:
                    dropped.append((im["stem"], reason))
                    continue
                if (im["width"] * out_h) != (im["height"] * out_w):
                    raise SystemExit(f"[prepare] {key}: {im['file_name']} does not have the aspect ratio of "
                                     f"{out_w}x{out_h}; resizing would distort it")
                anns, native = convert_image(ds, sp, im, out_w / im["width"], out_h / im["height"], out_w, out_h, stats)
                kept[split].append((im, anns, native))
            per_class = [0] * len(ds["class_names"])
            tracks_per_class = [set() for _ in ds["class_names"]]
            for im, anns, _n in kept[split]:
                for a in anns:
                    per_class[a["category_id"]] += 1
                    if "track_id" in a:
                        tracks_per_class[a["category_id"]].add((im["video"], a["track_id"]))
            d["splits"][split] = {
                "official_images": sp["official_images"], "frames_kept": len(kept[split]),
                "frames_dropped": len(dropped), "dropped_examples": sorted(dropped)[:5],
                "objects": stats["objects"], "objects_per_class": per_class,
                "tracks_per_class": [len(t) for t in tracks_per_class],
                **{k: stats[k] for k in ("boxes_clipped_to_image", "objects_dropped_degenerate_box",
                                         "objects_with_unknown_category", "stored_boxes_replaced_iou_below_0.9",
                                         "objects_without_valid_polygon")},
            }
            (split_dir / f"{key}_{split}.txt").write_text(
                "".join(im["stem"] + "\n" for im, _a, _n in sorted(kept[split], key=lambda t: t[0]["stem"])),
                encoding="utf-8")
            drop_file = split_dir / f"{key}_{split}_dropped.txt"
            if dropped:
                drop_file.write_text("".join(f"{n}\t{r}\n" for n, r in sorted(dropped)), encoding="utf-8")
            elif drop_file.exists():
                drop_file.unlink()

        # After the drops, no object may be shared between training and val/test.
        train_tracks = {(im["video"], a["track_id"]) for im, anns, _n in kept["train"] for a in anns if "track_id" in a}
        held_out = {(im["video"], a["track_id"]) for s in ("val", "test") for im, anns, _n in kept[s]
                    for a in anns if "track_id" in a}
        facts["tracks_shared_with_train_after_drop"] = len(train_tracks & held_out)
        if facts["tracks_shared_with_train_after_drop"]:
            raise SystemExit(f"[prepare] {key}: objects are still shared between training and val/test")

        expected = (pcfg.get("decisions", {}).get("expected") or {}).get(key)
        if expected and not args.limit:
            got = {s: d["splits"][s]["frames_dropped"] for s in SPLIT_ORDER}
            if got != expected.get("frames_dropped", got):
                raise SystemExit(f"[prepare] {key}: dropped frames {got} differ from the expected "
                                 f"{expected['frames_dropped']} (configs/prepare.yaml). Re-run the audit.")
            want = expected.get("tracks_in_two_splits")
            if want is not None and want != facts["tracks_in_two_splits"]:
                raise SystemExit(f"[prepare] {key}: {facts['tracks_in_two_splits']} objects in two splits, "
                                 f"expected {want} (configs/prepare.yaml). Re-run the audit.")

        # Crops and the stream table.
        crop_rows = {s: [] for s in SPLIT_ORDER}
        if crop_cfg.get("dataset") == key:
            crop_rows, cfacts = select_crops(ds, kept, crop_cfg)
            crop_dir = ds_out / "crops"
            crop_dir.mkdir(parents=True, exist_ok=True)
            size = int(crop_cfg["size"])
            for split in SPLIT_ORDER:
                rows = crop_rows[split]
                with open(crop_dir / f"crops_{split}.csv", "w", newline="", encoding="utf-8") as f:
                    fields = ["crop_id", "split", "class_id", "class_name", "video", "track_id", "frame", "image",
                              "keyframe", "x", "y", "w", "h"]
                    wr = csv.DictWriter(f, fieldnames=fields)
                    wr.writeheader()
                    wr.writerows(rows)
                if rows:
                    memmaps[(key, split)] = np.lib.format.open_memmap(
                        crop_dir / f"crops_{split}.npy", mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3))
            d["crops"] = {
                "size": size, "margin": float(crop_cfg["margin"]), "max_per_track": int(crop_cfg["max_per_track"]),
                "min_side_px": int(crop_cfg["min_side_px"]), "channel_order": "RGB", **cfacts,
                "total": {s: len(crop_rows[s]) for s in SPLIT_ORDER},
                "per_class": {s: [sum(1 for r in crop_rows[s] if r["class_id"] == c)
                                  for c in range(len(ds["class_names"]))] for s in SPLIT_ORDER},
            }
        if any("track_id" in a for im, anns, _n in kept["train"] for a in anns):
            srows = stream_rows(ds, kept)  # also sets im["scene"]
            with open(ds_out / "stream_frames.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
                wr.writeheader()
                wr.writerows(srows)
            lens = collections.Counter((r["split"], r["scene"]) for r in srows)
            values = sorted(lens.values())
            d["stream"] = {"rows": len(srows), "scenes": len(lens), "scene_len_min": values[0],
                           "scene_len_median": values[len(values) // 2], "scene_len_max": values[-1],
                           "scenes_per_split": {s: sum(1 for (sp_, _sc) in lens if sp_ == s) for s in SPLIT_ORDER}}

        # Annotation files and the work list.
        crops_by_image = collections.defaultdict(list)
        margin = float(crop_cfg["margin"])
        for split in SPLIT_ORDER:
            for r in crop_rows[split]:
                side = max(r["w"], r["h"]) * (1.0 + 2.0 * margin)
                crops_by_image[(split, r["image"])].append((r["crop_id"], r["x"] + r["w"] / 2, r["y"] + r["h"] / 2, side))
        for split in SPLIT_ORDER:
            sp = ds["splits"][split]
            (ds_out / "images" / split).mkdir(parents=True, exist_ok=True)
            if sp["sem_seg_dir"] is not None:
                (ds_out / "sem_seg" / split).mkdir(parents=True, exist_ok=True)
            images_json, anns_json = [], []
            for im, anns, _native in kept[split]:
                rec = {"id": im["id"], "file_name": im["stem"] + ".jpg", "width": out_w, "height": out_h,
                       "video": im["video"], "frame": im["frame"], "source_file": im["file_name"],
                       "source_width": im["width"], "source_height": im["height"]}
                if "scene" in im:
                    rec["scene"] = im["scene"]
                images_json.append(rec)
                anns_json.extend(anns)
                task = {"src": str(sp["images_dir"] / im["file_name"]), "src_size": [im["width"], im["height"]],
                        "dst": str(ds_out / "images" / split / (im["stem"] + ".jpg")), "out_size": [out_w, out_h],
                        "jpeg_quality": quality, "crops": crops_by_image.get((split, im["stem"]), []),
                        "crop_size": int(crop_cfg["size"])}
                if sp["sem_seg_dir"] is not None:
                    task["mask_src"] = str(sp["sem_seg_dir"] / im["file_name"])
                    task["mask_dst"] = str(ds_out / "sem_seg" / split / (im["stem"] + ".png"))
                    task["mask_max_value"] = len(ds["class_names"])
                tasks.append(task)
                task_meta.append((key, split))
            (ds_out / f"{split}.json").write_text(json.dumps({
                "info": {"dataset": ds["title"], "split": split, "generated_by": "tools/prepare_data.py",
                         "box_format": "x, y, width, height in pixels of the resized frame"},
                "categories": [{"id": i, "name": n} for i, n in enumerate(ds["class_names"])],
                "images": images_json, "annotations": anns_json}, separators=(",", ":")), encoding="utf-8")
        manifest["datasets"][key] = d
        plans[key] = ds["class_names"]
        print(f"[prepare] {key}: kept " + ", ".join(f"{s} {d['splits'][s]['frames_kept']}" for s in SPLIT_ORDER)
              + "; dropped " + ", ".join(f"{s} {d['splits'][s]['frames_dropped']}" for s in SPLIT_ORDER), flush=True)

    # Resize frames and cut crops.
    print(f"[prepare] writing {len(tasks)} frames with {args.workers} worker processes", flush=True)
    failures, t0, step = [], time.time(), max(1, len(tasks) // 10)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(process_frame, tasks, chunksize=4)):
            if not res["ok"]:
                failures.append(f"{res['src']}: {res.get('error')}")
            elif res["crops"] is not None:
                target = memmaps[task_meta[i]]
                for (slot, *_rest), crop in zip(tasks[i]["crops"], res["crops"]):
                    target[slot] = crop
            if (i + 1) % step == 0:
                print(f"    {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    for mm in memmaps.values():
        mm.flush()
    memmaps.clear()
    if failures:
        print(f"[prepare] FAILED on {len(failures)} file(s):", flush=True)
        for line in failures[:20]:
            print("    " + line, flush=True)
        return 1

    # Check sheets, manifest, report.
    for key, names in plans.items():
        figs = draw_check_sheets(out_root, report_dir, key, names, random.Random(seed))
        if manifest["datasets"][key].get("crops"):
            figs.update(draw_crop_sheet(out_root / key / "crops", report_dir, key, names, random.Random(seed)))
        manifest["datasets"][key]["figures"] = figs
    manifest["seconds"] = round(time.time() - t_start, 1)
    text = json.dumps(manifest, indent=2)
    (out_root / "manifest.json").write_text(text, encoding="utf-8")
    (report_dir / "prepare.json").write_text(text, encoding="utf-8")
    write_report(manifest, report_dir / "PREPARE_REPORT.md")
    print(f"[prepare] wrote {out_root}", flush=True)
    print(f"[prepare] wrote {report_dir / 'PREPARE_REPORT.md'}  ({manifest['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
