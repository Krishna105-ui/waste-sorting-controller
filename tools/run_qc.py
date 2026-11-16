#!/usr/bin/env python3
"""Stage "qc": week 7. The quality-control settings of the application, chosen on the validation scenes.

Candidates (a) to (c) of PROJECT_PROGRESS.md, approved by the student on 2026-11-16 (experiment log Q-01):

    1. The selected detector's detections on every SortWaste frame (train, val, test), computed once by the
       application's own detector code (`wsc/app/pipeline.py`) down to a low score, and cached
    2. (b) Per-class score thresholds: per class, the threshold with the best validation F1. The application
       uses them only if `thresholds.use` is "rule" and the rule adopts them; the student set it to "single"
       on 2026-11-16 (Q-02: they raise fewer of the due alerts)
    3. (a, e) Tracker: where the over-count comes from (the tracker on the annotated boxes as a control,
       duplicate boxes of one object under two classes, broken tracks), how far one shift per frame explains
       the belt's motion, then the settings with the lowest validation error by `tracker.criterion` (Q-02:
       broken tracks + tracks on nothing + missed objects), with motion off, per track or by the belt's shift
    4. (c) The stage-"lstm" LSTM retrained on features built from the detections by the chosen thresholds and
       tracker (targets from the annotations), against the annotation-trained LSTM and persistence

Every choice uses the validation scenes (rules in configs/qc.yaml); the test scenes are scored once, after
all choices (experiment log Q-01, Q-02). Writes models/qc/selected.json (read by the application and the stage "evaluate"),
models/lstm_det/, experiments/lstm_det/, reports/qc/QC_REPORT.md and results.json.

    python tools/run_qc.py           # about 5 minutes (GPU for the detections, CPU for the rest)
    python tools/run_qc.py --smoke   # 2 scenes per split, the smoke-run detector, 3 epochs
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsc.app.pipeline import Detector  # noqa: E402
from wsc.core import read_json, write_csv, write_json  # noqa: E402
from wsc.data.stream import Standardizer, forecast_scores, load_scenes, make_windows  # noqa: E402
from wsc.models.sequence import StreamForecaster  # noqa: E402
from wsc.quality_control import purity as qc  # noqa: E402
from wsc.quality_control.filtering import select_detections  # noqa: E402
from wsc.quality_control.tracker import SHIFT_SUPPORT, IoUTracker, _iou, motion_text  # noqa: E402
from wsc.train.sequence import forecast, train_forecaster  # noqa: E402

PROCESSED = REPO / "data" / "processed" / "sortwaste"
SPLITS = ("train", "val", "test")


def log(message):
    print(f"[qc] {message}", flush=True)


# --------------------------------------------------------------------------- #
# data and cached detections
# --------------------------------------------------------------------------- #
def load_split(split, max_scenes=0):
    """Frames of a split in (scene, frame) order with their annotated boxes (x1, y1, x2, y2), classes, track ids."""
    coco = read_json(PROCESSED / f"{split}.json")
    images = sorted(coco["images"], key=lambda im: (im["scene"], im["frame"]))
    if max_scenes:
        keep = sorted({im["scene"] for im in images})[:max_scenes]
        images = [im for im in images if im["scene"] in keep]
    by_image = {im["id"]: [] for im in images}
    for a in coco["annotations"]:
        if a["image_id"] in by_image:
            by_image[a["image_id"]].append(a)
    gts = []
    for im in images:
        anns = by_image[im["id"]]
        b = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
                     np.float64).reshape(-1, 4)
        gts.append({"boxes": b, "classes": np.array([a["category_id"] for a in anns], np.int64),
                    "tracks": np.array([a["track_id"] for a in anns], np.int64)})
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    return images, gts, names


def cached_detections(split, images, detector, path, key):
    """Per frame (boxes, scores, classes) of the detector, from the cache if it was made by the same detector."""
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) == key and len(z["offsets"]) == len(images) + 1:
            log(f"{split}: detections from the cache ({len(images)} frames)")
            o = z["offsets"]
            return [(z["boxes"][o[i]:o[i + 1]], z["scores"][o[i]:o[i + 1]], z["classes"][o[i]:o[i + 1]]) for i in range(len(images))]
    t0 = time.time()
    out = []
    for im in images:
        b, s, c = detector(cv2.imread(str(PROCESSED / "images" / split / im["file_name"])))
        out.append((b.astype(np.float64), s.astype(np.float64), c.astype(np.int64)))
    offsets = np.cumsum([0] + [len(d[1]) for d in out])
    np.savez_compressed(path, key=key, offsets=offsets, boxes=np.concatenate([d[0] for d in out]).reshape(-1, 4),
                        scores=np.concatenate([d[1] for d in out]), classes=np.concatenate([d[2] for d in out]))
    log(f"{split}: {len(images)} frames detected in {time.time() - t0:.0f} s")
    return out


# --------------------------------------------------------------------------- #
# (b) thresholds
# --------------------------------------------------------------------------- #
def true_positive_flags(dets, gts, nc, match_iou):
    """Per frame, per class, greedy matching by score: a detection is right if it overlaps a not yet matched
    annotated box of its class by IoU >= match_iou. Greedy by score means a detection's flag does not depend on
    lower-scoring detections, so one pass serves every threshold."""
    flags = []
    for (b, s, c), g in zip(dets, gts):
        tp = np.zeros(len(s), bool)
        for k in range(nc):
            di, gi = np.flatnonzero(c == k), np.flatnonzero(g["classes"] == k)
            if not len(di) or not len(gi):
                continue
            di = di[np.argsort(-s[di], kind="stable")]
            iou = _iou(b[di], g["boxes"][gi])
            used = np.zeros(len(gi), bool)
            for r, d in enumerate(di):
                cand = np.where(used, -1.0, iou[r])
                j = int(np.argmax(cand))
                if cand[j] >= match_iou:
                    used[j], tp[d] = True, True
        flags.append(tp)
    return flags


def f1_by_threshold(dets, flags, gts, nc, grid):
    """(nc, len(grid), 3): precision, recall, F1 of every class at every threshold."""
    s = np.concatenate([d[1] for d in dets]) if dets else np.zeros(0)
    c = np.concatenate([d[2] for d in dets]) if dets else np.zeros(0, np.int64)
    tp = np.concatenate(flags) if flags else np.zeros(0, bool)
    n_gt = np.bincount(np.concatenate([g["classes"] for g in gts]), minlength=nc)
    out = np.zeros((nc, len(grid), 3))
    for k in range(nc):
        for j, t in enumerate(grid):
            sel = (c == k) & (s >= t)
            hit = int((tp & sel).sum())
            p = hit / sel.sum() if sel.sum() else 0.0
            r = hit / n_gt[k] if n_gt[k] else 0.0
            out[k, j] = p, r, (2 * p * r / (p + r) if p + r else 0.0)
    return out


def pooled_f1(dets, flags, gts, thresholds):
    hit = fp = 0
    for (b, s, c), tp in zip(dets, flags):
        sel = s >= np.asarray(thresholds)[c]
        hit += int((tp & sel).sum())
        fp += int((~tp & sel).sum())
    n = sum(len(g["classes"]) for g in gts)
    p, r = (hit / (hit + fp) if hit + fp else 0.0), hit / n if n else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def window_purity_scores(images, dets, gts, thresholds, target_ids, streams):
    scenes, frames = [im["scene"] for im in images], [im["frame"] for im in images]
    win = qc.windows(scenes, frames, int(streams["window_frames"]))
    true = qc.window_purity(qc.frame_counts([g["classes"] for g in gts], target_ids), win)
    kept = [select_detections(b, s, c, thresholds)[2] for b, s, c in dets]
    pred = qc.window_purity(qc.frame_counts(kept, target_ids), win)
    return qc.compare(pred, true, float(streams["alert_contaminant_share"]))


# --------------------------------------------------------------------------- #
# (a) tracker
# --------------------------------------------------------------------------- #
def scene_slices(images):
    out, start = [], 0
    for k in range(1, len(images) + 1):
        if k == len(images) or images[k]["scene"] != images[start]["scene"]:
            out.append((images[start]["scene"], start, k))
            start = k
    return out


def track_scene(dets, thresholds, setting, nc, gts=None, match_iou=0.5):
    """Runs the tracker over one scene. Returns the tracker and, with gts, the breakdown of the count error."""
    tr = IoUTracker(nc, iou_match=setting["iou_match"], max_age=setting["max_age"], min_hits=setting["min_hits"],
                    motion=setting["motion"])
    matched = {}                                 # tracker id -> annotated track ids it covered, frame by frame
    for k, (b, s, c) in enumerate(dets):
        b, s, c = select_detections(b, s, c, thresholds, setting["agnostic_iou"])
        ids = tr.update(b, s, c)
        if gts is not None and len(b) and len(gts[k]["boxes"]):
            iou = _iou(b, gts[k]["boxes"])
            for d, tid in enumerate(ids):
                j = int(np.argmax(iou[d]))
                if iou[d, j] >= match_iou:
                    matched.setdefault(int(tid), []).append(int(gts[k]["tracks"][j]))
    if gts is None:
        return tr, None
    annotated = {int(t) for g in gts for t in g["tracks"]}
    covered, fragments, false = set(), 0, 0
    for t in tr.confirmed():
        hits = matched.get(t["id"])
        if not hits:
            false += 1
            continue
        top = max(set(hits), key=hits.count)
        fragments += top in covered
        covered.add(top)
    return tr, {"annotated": len(annotated), "counted": int(tr.counts().sum()), "broken_tracks": fragments,
                "tracks_on_nothing": false, "objects_missed": len(annotated - covered)}


def annotated_counts(gts, nc):
    tracks = {}
    for g in gts:
        for t, c in zip(g["tracks"], g["classes"]):
            tracks[int(t)] = int(c)
    return np.bincount(np.array(list(tracks.values()), np.int64), minlength=nc)


def count_split(images, dets, gts, thresholds, setting, nc, breakdown=False):
    rows = []
    for scene, a, b in scene_slices(images):
        tr, bd = track_scene(dets[a:b], thresholds, setting, nc, gts[a:b] if breakdown else None)
        true = annotated_counts(gts[a:b], nc)
        counted = tr.counts()
        rows.append({"scene": scene, "annotated": int(true.sum()), "counted": int(counted.sum()),
                     "annotated_per_class": true.tolist(), "counted_per_class": counted.tolist(), **({"breakdown": bd} if bd else {})})
    return rows


def val_errors(images, dets, gts, thresholds, setting, nc):
    """Count errors of one setting over the scenes: the total count error and the errors that cannot cancel."""
    rows = count_split(images, dets, gts, thresholds, setting, nc, breakdown=True)
    tot = {k: sum(r["breakdown"][k] for r in rows) for k in ("annotated", "counted", "broken_tracks", "tracks_on_nothing",
                                                             "objects_missed")}
    return {**tot, "count": sum(abs(r["counted"] - r["annotated"]) for r in rows),
            "uncancelled": tot["broken_tracks"] + tot["tracks_on_nothing"] + tot["objects_missed"]}


def belt_fit(images, gts):
    """Per frame (index into images), the median displacement of the annotated objects since the previous frame
    of the scene, and every object's distance from it relative to the object's size."""
    shifts, residual = {}, []
    for k in range(1, len(images)):
        if images[k]["scene"] != images[k - 1]["scene"]:
            continue
        a, b = gts[k - 1], gts[k]
        ia = {int(t): i for i, t in enumerate(a["tracks"])}
        common = [(ia[int(t)], j) for j, t in enumerate(b["tracks"]) if int(t) in ia]
        if not common:
            continue
        pa, pb = a["boxes"][[i for i, _ in common]], b["boxes"][[j for _, j in common]]
        d = ((pb[:, :2] + pb[:, 2:]) - (pa[:, :2] + pa[:, 2:])) / 2
        med = np.median(d, 0)
        size = np.sqrt(np.clip((pa[:, 2] - pa[:, 0]) * (pa[:, 3] - pa[:, 1]), 1e-9, None))
        shifts[k] = med
        residual.extend(np.linalg.norm(d - med, axis=1) / size)
    return shifts, np.asarray(residual)


def belt_stats(images, dets, gts, thresholds, agnostic_iou, nc):
    """How well one shift per frame explains the annotated motion, and how close the belt tracker's estimate from
    the detections comes to the annotations' shift."""
    ann, residual = belt_fit(images, gts)
    est = {}
    for _, a, b in scene_slices(images):
        tr = IoUTracker(nc, motion="belt")
        for k in range(a, b):
            tr.update(*select_detections(*dets[k], thresholds, agnostic_iou))
        for i, s in enumerate(tr.shifts):
            est[a + i] = s
    common = sorted(set(ann) & set(est))
    shifts = np.array([ann[k] for k in common]).reshape(-1, 2)
    err = np.array([np.linalg.norm(np.array(est[k][:2]) - ann[k]) for k in common])
    kept = np.array([est[k][2] < SHIFT_SUPPORT for k in common], bool)
    mag = np.linalg.norm(shifts, axis=1)
    return {"frames": len(common),
            "median_shift_px": np.median(shifts, 0).tolist() if len(shifts) else [0.0, 0.0],
            "shift_iqr_px": float(np.subtract(*np.percentile(mag, [75, 25]))) if len(mag) else 0.0,
            "residual_median": float(np.median(residual)) if len(residual) else None,
            "residual_p90": float(np.percentile(residual, 90)) if len(residual) else None,
            "residual_below_quarter": float(np.mean(residual < 0.25)) if len(residual) else None,
            "estimate_median_error_px": float(np.median(err)) if len(err) else None,
            "estimate_within_10px": float(np.mean(err <= 10)) if len(err) else None,
            "estimate_kept_last_shift": float(np.mean(kept)) if len(kept) else None}


def duplicate_share(dets, thresholds, iou=0.7):
    """Share of the counted boxes that overlap a higher-scoring counted box of another class by more than `iou`."""
    dup = total = 0
    for b, s, c in dets:
        b, s, c = select_detections(b, s, c, thresholds)
        total += len(s)
        if len(s) > 1:
            m = _iou(b, b)
            for i in range(1, len(s)):
                dup += bool(np.any((m[i, :i] > iou) & (c[:i] != c[i])))
    return dup / total if total else 0.0


# --------------------------------------------------------------------------- #
# (c) forecaster on detector features
# --------------------------------------------------------------------------- #
def detector_scenes(images, dets, thresholds, setting, nc, gt_scenes):
    """The same per-frame features as the application's stream monitor (objects per class, new objects per class),
    in the frame order of the annotation scenes."""
    index = {(im["scene"], im["frame"]): k for k, im in enumerate(images)}
    out = []
    for g in gt_scenes:
        tr = IoUTracker(nc, iou_match=setting["iou_match"], max_age=setting["max_age"], min_hits=setting["min_hits"],
                        motion=setting["motion"])
        counts, new = [], []
        for f in g["frames"]:
            b, s, c = dets[index[(g["scene"], int(f))]]
            b, s, c = select_detections(b, s, c, thresholds, setting["agnostic_iou"])
            before = tr.next_id
            ids = tr.update(b, s, c)
            counts.append(np.bincount(c, minlength=nc))
            new.append(np.bincount(c[ids >= before], minlength=nc))
        out.append({"scene": g["scene"], "frames": g["frames"], "counts": np.array(counts, np.float64).reshape(-1, nc),
                    "new": np.array(new, np.float64).reshape(-1, nc)})
    return out


def load_forecaster(model_dir):
    sel = read_json(model_dir / "selected.json")
    a = sel["architecture"]
    model = StreamForecaster(sel["n_features"], len(sel["class_names"]), a["hidden"], a["layers"], a["dropout"], a["cell"])
    model.load_state_dict(torch.load(model_dir / sel["weights"], map_location="cpu", weights_only=True))
    st = np.load(model_dir / sel["standardizer"])
    scaler = Standardizer.__new__(Standardizer)
    scaler.n, scaler.mean, scaler.std = int(st["n_scaled"]), st["mean"], st["std"]
    return model.eval(), scaler


# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f2(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def setting_text(s):
    return (f"duplicates {'kept' if s['agnostic_iou'] is None else 'dropped above IoU ' + str(s['agnostic_iou'])}, "
            f"motion {motion_text(s['motion'])}, max_age {s['max_age']}, iou_match {s['iou_match']}, "
            f"min_hits {s['min_hits']}")


def alert_text(p):
    """'2 of the 3 due alerts (1 false)' from the comparison of purity windows."""
    return f"{p['alerts_found']} of the {p['true_alerts']} due alerts ({p['false_alerts']} false)"


FAMILY = {False: "off", True: "per_track", "belt": "belt"}      # results.json keys of the three motion options
CRITERION_TEXT = {"uncancelled": "broken tracks + tracks on nothing + missed objects (errors that cannot cancel)",
                  "count": "total count error"}


def write_report(path, R):
    names = R["class_names"]
    L = []
    add = L.append
    add("# Quality-control settings chosen on validation (week 7)")
    add("")
    add(f"Generated by `tools/run_qc.py` on {R['generated']}" + (" (**SMOKE RUN: the numbers mean nothing**)" if R["smoke"] else "")
        + f". Detector `{R['detector']}`; its detections on every SortWaste frame are computed once by the application's "
        f"detector code down to score {R['cache_score']}. Every choice below uses the {R['scenes']['val']} validation scenes "
        f"only (rules in `configs/qc.yaml`, fixed before the run); the {R['scenes']['test']} test scenes are scored once, "
        f"afterwards. Stage time {R['seconds'] / 60:.1f} minutes.")
    add("")
    b = R["thresholds"]
    add("## 1. Score thresholds (candidate b)")
    add("")
    add(f"Per class, the threshold with the best validation F1 (IoU {b['match_iou']}), against the single threshold "
        f"{b['single']} of the stage \"detect\":")
    add("")
    add(md_table(["class", "chosen threshold", "val F1 at it", "val F1 at the single threshold", "val recall at it",
                  "val recall at the single threshold"],
                 [[n, b["per_class"][i], f2(b["val_at_chosen"][i]["f1"]), f2(b["val_at_single"][i]["f1"]),
                   f2(b["val_at_chosen"][i]["recall"]), f2(b["val_at_single"][i]["recall"])] for i, n in enumerate(names)]))
    add("")
    rows = []
    for label, key in (("single threshold", "single"), ("per-class thresholds", "per_class")):
        v, t = b["purity"]["val"][key], b["purity"]["test"][key]
        rows.append([label, f2(v["mae_points"]), f"{v['alerts_found']} of {v['true_alerts']}, {v['false_alerts']} false",
                     f2(t["mae_points"]), f2(t["bias_points"]), f"{t['alerts_found']} of {t['true_alerts']}, {t['false_alerts']} false"])
    add(md_table(["thresholds", "val purity error (points)", "val alerts: due found, false", "test purity error", "test bias",
                  "test alerts: due found, false"], rows))
    add("")
    add(f"**Decision.** {b['decision']}")
    add("")
    a = R["tracker"]
    add("## 2. The tracker: why it over-counts, the belt's motion, and its settings (candidates a and e)")
    add("")
    add("Validation scenes, with the thresholds of section 1. A counted object is a track confirmed in at least "
        "`min_hits` frames; each confirmed track is assigned to the annotated object it overlaps most often (IoU 0.5). "
        "Counted - annotated = broken tracks + tracks on nothing - objects missed.")
    add("")
    add(md_table(["input to the tracker", "settings", "annotated", "counted", "broken tracks (extra counts)",
                  "tracks on nothing", "objects missed"],
                 [[r["input"], r["settings"], r["annotated"], r["counted"], r["broken_tracks"], r["tracks_on_nothing"],
                   r["objects_missed"]] for r in a["diagnosis"]]))
    add("")
    add(f"Counted boxes that overlap a higher-scoring box of another class by IoU > 0.7: {100 * a['duplicate_share_val']:.1f}% "
        "(the detector's NMS runs per class, so one object can keep two boxes).")
    add("")
    m = a["belt"]
    if not m["frames"]:
        add("**The belt's motion**: no pair of consecutive validation frames shares an annotated object.")
    else:
        add(f"**The belt's motion** (validation, {m['frames']} pairs of consecutive frames). The annotated objects move by a "
            f"median ({m['median_shift_px'][0]:.1f}, {m['median_shift_px'][1]:.1f}) px per frame (interquartile range of the "
            f"per-frame shift {m['shift_iqr_px']:.1f} px). After removing each frame's median shift, an object's own "
            f"displacement is {100 * m['residual_median']:.0f}% of its size at the median and {100 * m['residual_p90']:.0f}% "
            f"at the 90th percentile; {100 * m['residual_below_quarter']:.0f}% of the objects are within a quarter of their "
            f"size. The belt tracker's shift, estimated from the detections alone, is within 10 px of the annotations' in "
            f"{100 * m['estimate_within_10px']:.0f}% of the frames (median error {m['estimate_median_error_px']:.1f} px); in "
            f"{100 * m['estimate_kept_last_shift']:.0f}% of the frames fewer than {SHIFT_SUPPORT} boxes supported a shift "
            "and the last one was kept.")
    add("")
    add(f"{len(a['grid'])} combinations were run on validation. Rule: the lowest {CRITERION_TEXT[a['criterion']]}, ties to "
        "the fewest settings changed from the default. The best setting of each motion option:")
    add("")
    fam_label = {"off": "off", "per_track": "per track", "belt": "belt shift"}
    add(md_table(["motion", "best settings", "val errors that cannot cancel", "val count error",
                  f"counted ({a['default_val']['annotated']} annotated)", "broken tracks", "tracks on nothing", "objects missed"],
                 [[fam_label[k] + (" (**chosen**)" if f["setting"] == a["chosen"] else ""), setting_text(f["setting"]),
                   f["val"]["uncancelled"], f["val"]["count"], f["val"]["counted"], f["val"]["broken_tracks"],
                   f["val"]["tracks_on_nothing"], f["val"]["objects_missed"]] for k, f in a["families"].items()]))
    add("")
    add(f"Chosen ({a['chosen_val_error']} against {a['default_val_error']} with the default): **{setting_text(a['chosen'])}**.")
    add("")
    add("Test scenes, scored once after the choice:")
    add("")
    keys = [("default", "default")] + [(f"best, motion {fam_label[k]}", f"best_{k}") for k in a["families"]]
    add(md_table(["settings", "test: annotated", "counted", "count error", "broken tracks", "tracks on nothing", "objects missed"],
                 [[label + (" (**chosen**)" if a["test"][key]["setting"] == a["chosen"] and key != "default" else ""),
                   a["test"][key]["annotated"], a["test"][key]["counted"],
                   f"{a['test'][key]['counted'] - a['test'][key]['annotated']:+d}", a["test"][key]["broken_tracks"],
                   a["test"][key]["tracks_on_nothing"], a["test"][key]["objects_missed"]] for label, key in keys]))
    add("")
    add("Test objects per class (annotated; counted with the default and with the best setting of each motion option):")
    add("")
    add(md_table(["class", "annotated"] + [label for label, _ in keys],
                 [[n, a["test"]["default"]["annotated_per_class"][i]] + [a["test"][key]["counted_per_class"][i] for _, key in keys]
                  for i, n in enumerate(names)]))
    add("")
    c = R["forecaster"]
    add("## 3. The forecaster on detector features (candidate c)")
    add("")
    add(f"The LSTM of the stage \"lstm\" (same architecture, windows and training settings, {c['seeds']} seeds, seed "
        "chosen on validation) trained on features built from the detections with the settings of sections 1 and 2; "
        "the target is always the composition of the next 2 s in the annotations.")
    add("")
    add(md_table(["input features", "forecaster", "val purity error", "test composition error", "test purity error",
                  "test alert F1"],
                 [[r["features"], r["model"], f2(r["val"]["purity_mae_points"]), f2(r["test"]["composition_mae_points"]),
                   f2(r["test"]["purity_mae_points"]), f2(r["test"]["alert_f1"])] for r in c["rows"]]))
    add("")
    g = c["detection_f1"]
    add(f"Caveat: the detector was trained on the training frames, so its detections there are better than on new "
        f"frames (pooled F1 at the chosen thresholds: train {g['train']['f1']:.2f}, val {g['val']['f1']:.2f}, test "
        f"{g['test']['f1']:.2f}). The forecaster learns from cleaner inputs than it will see.")
    add("")
    add(f"**Decision.** {c['decision']}")
    add("")
    add("## 4. What the application uses")
    add("")
    sel_thr = R["selected"]["thresholds"]
    thr_text = (f"score threshold {sel_thr[0]:g} for every class" if len(set(sel_thr)) == 1 else
                "score thresholds per class " + ", ".join(f"{n} {t:g}" for n, t in zip(names, sel_thr)))
    add(f"`models/qc/selected.json`: {thr_text}; tracker {setting_text(R['selected']['tracker'])}; "
        f"forecaster `{R['selected']['forecaster_dir']}`. The application (`run.bat`) and the stage \"evaluate\" read it.")
    add("")
    add("## 5. Limits")
    add("")
    add(f"- Four validation scenes choose 8 thresholds and the tracker settings; the rare classes have few validation "
        f"objects ({', '.join(f'{n} {k}' for n, k in zip(names, R['val_objects']) if k < 40)}), so their thresholds are "
        "uncertain.")
    add("- The test split has 4 scenes; differences of a few counted objects or a few tenths of a point are not evidence.")
    add("- The belt shift is estimated from boxes only, as one translation per frame: a belt seen in perspective, or "
        f"frames with fewer than {SHIFT_SUPPORT} objects matched, fall back to the last shift. In every training and "
        "validation scene the belt carries the objects about 60 px per frame to the left, so other belt speeds and "
        "camera views are untested.")
    if R["tracker"]["criterion"] == "uncancelled":
        add("- The tracker rule changed between Q-01 (total count error) and Q-02 (errors that cannot cancel), on the "
            "validation diagnosis of Q-01; the test scenes played no part in the change.")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    sfx = "_smoke" if args.smoke else ""
    cfg = yaml.safe_load((REPO / "configs" / "qc.yaml").read_text(encoding="utf-8"))
    lcfg = yaml.safe_load((REPO / "configs" / "lstm.yaml").read_text(encoding="utf-8"))
    streams = yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    detect_dir = REPO / "models" / f"detect{sfx}"
    lstm_dir = REPO / "models" / f"lstm{sfx}"
    out_models, det_lstm_dir = REPO / "models" / f"qc{sfx}", REPO / "models" / f"lstm_det{sfx}"
    report_dir, exp_dir = REPO / "reports" / f"qc{sfx}", REPO / "experiments" / f"lstm_det{sfx}"
    for p in (out_models, det_lstm_dir, report_dir, exp_dir):
        p.mkdir(parents=True, exist_ok=True)
    for need in (detect_dir, lstm_dir):
        if not (need / "selected.json").exists():
            log(f"ERROR: {need / 'selected.json'} is missing: run the stages detect and lstm first")
            return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    sel = read_json(detect_dir / "selected.json")
    detector = Detector(device, detect_dir, score_threshold=float(cfg["cache_score"]))
    weights = detect_dir / sel["weights"]
    key = json.dumps({"run": sel["run"], "weights_bytes": weights.stat().st_size, "weights_mtime": int(weights.stat().st_mtime),
                      "score": float(cfg["cache_score"]), "precision": "fp16"})

    data = {}
    for split in SPLITS:
        images, gts, names = load_split(split, 2 if args.smoke else 0)
        dets = cached_detections(split, images, detector, out_models / f"detections_{split}.npz", key)
        data[split] = {"images": images, "gts": gts, "dets": dets}
    del detector
    if device.type == "cuda":
        torch.cuda.empty_cache()
    nc = len(names)
    target = streams["default_target"]["sortwaste"]
    target_ids = qc.stream_class_ids(streams["streams"]["sortwaste"], names, target)
    match_iou = float(cfg["thresholds"]["match_iou"])
    for split in SPLITS:
        data[split]["flags"] = true_positive_flags(data[split]["dets"], data[split]["gts"], nc, match_iou)
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": args.smoke, "class_names": names, "detector": sel["run"],
         "cache_score": float(cfg["cache_score"]), "target": target, "config": cfg,
         "scenes": {s: len(scene_slices(data[s]["images"])) for s in SPLITS},
         "val_objects": annotated_counts(data["val"]["gts"], nc).tolist()}

    # (b) per-class thresholds, chosen on validation
    grid = [float(t) for t in cfg["thresholds"]["grid"]]
    single = [float(sel["score_threshold"])] * nc
    table = f1_by_threshold(data["val"]["dets"], data["val"]["flags"], data["val"]["gts"], nc, grid)
    per_class = [grid[len(grid) - 1 - int(np.argmax(table[k, ::-1, 2]))] for k in range(nc)]   # ties: higher threshold

    def at(thr):
        t = f1_by_threshold(data["val"]["dets"], data["val"]["flags"], data["val"]["gts"], nc, sorted(set(thr)))
        idx = {v: j for j, v in enumerate(sorted(set(thr)))}
        return [{"precision": t[k, idx[thr[k]], 0], "recall": t[k, idx[thr[k]], 1], "f1": t[k, idx[thr[k]], 2]} for k in range(nc)]

    purity = {"val": {}, "test": {}}
    for split in ("val", "test"):
        for label, thr in (("single", single), ("per_class", per_class)):
            if split == "test":                  # scored after the decision below is fixed
                continue
            purity[split][label] = window_purity_scores(data[split]["images"], data[split]["dets"], data[split]["gts"], thr,
                                                        target_ids, streams)
    use = cfg["thresholds"].get("use", "rule")
    if use not in ("rule", "single"):
        log(f"ERROR: thresholds.use must be 'rule' or 'single', not {use!r} (configs/qc.yaml)")
        return 1
    pv, sv = purity["val"]["per_class"], purity["val"]["single"]
    rule_b = pv["mae_points"] <= sv["mae_points"]
    adopt_b = rule_b and use == "rule"
    thresholds = per_class if adopt_b else single
    if use == "single":
        decision_b = (f"Single threshold {single[0]:g} used: the student's decision of 2026-11-16 (experiment log Q-02). "
                      + ("The rule of Q-01 would adopt the per-class thresholds (validation purity error "
                         f"{pv['mae_points']:.2f} points against {sv['mae_points']:.2f})" if rule_b else
                         "The rule of Q-01 would keep it too (validation purity error with per-class thresholds "
                         f"{pv['mae_points']:.2f} points against {sv['mae_points']:.2f})")
                      + f", but on validation they raise {alert_text(pv)}, against {alert_text(sv)} with the single "
                      "threshold: raising the due alerts is the controller's purpose.")
    elif adopt_b:
        decision_b = ("Per-class thresholds adopted: validation purity error "
                      f"{pv['mae_points']:.2f} points against {sv['mae_points']:.2f} with the single threshold.")
    else:
        decision_b = ("Single threshold kept: with per-class thresholds the validation purity error is higher "
                      f"({pv['mae_points']:.2f} against {sv['mae_points']:.2f} points).")
    log(decision_b)

    # (a, e) tracker: diagnosis and settings, on validation
    tcfg = cfg["tracker"]
    criterion = tcfg.get("criterion", "count")
    if criterion not in CRITERION_TEXT:
        log(f"ERROR: tracker.criterion must be one of {list(CRITERION_TEXT)}, not {criterion!r} (configs/qc.yaml)")
        return 1
    default = dict(tcfg["default"])
    combos = [dict(zip(tcfg["grid"], v)) for v in itertools.product(*tcfg["grid"].values())]
    val = data["val"]
    t0 = time.time()
    scored = [val_errors(val["images"], val["dets"], val["gts"], thresholds, s, nc) for s in combos]
    errors = [e[criterion] for e in scored]
    changed = [sum(s[k] != default[k] for k in default) for s in combos]

    def rank(i):
        return errors[i], changed[i], i

    best = min(range(len(combos)), key=rank)
    chosen = combos[best]
    default_scored = val_errors(val["images"], val["dets"], val["gts"], thresholds, default, nc)
    families = {}
    for m in tcfg["grid"]["motion"]:
        idx = [i for i, s in enumerate(combos) if s["motion"] == m and type(s["motion"]) is type(m)]
        families[FAMILY[m]] = {"setting": combos[min(idx, key=rank)], "val": scored[min(idx, key=rank)]}
    log(f"tracker: {len(combos)} settings in {time.time() - t0:.0f} s; chosen {setting_text(chosen)} (validation "
        f"{criterion} error {errors[best]}, default {default_scored[criterion]})")

    gt_dets = [(g["boxes"], np.ones(len(g["classes"])), g["classes"]) for g in val["gts"]]
    zero = [0.0] * nc
    diagnosis = [{"input": "annotated boxes (control)", "settings": "default", **val_errors(val["images"], gt_dets, val["gts"], zero, default, nc)},
                 {"input": "annotated boxes (control)", "settings": "default, motion belt shift",
                  **val_errors(val["images"], gt_dets, val["gts"], zero, {**default, "motion": "belt"}, nc)},
                 {"input": "detections", "settings": "default", **default_scored},
                 {"input": "detections", "settings": "chosen", **scored[best]}]
    belt = belt_stats(val["images"], val["dets"], val["gts"], thresholds, chosen["agnostic_iou"], nc)

    # (c) forecaster on detector features
    w = lcfg["windows"]
    gt_scenes = load_scenes(PROCESSED / "stream_frames.csv", names)
    for split in SPLITS:
        keep = {im["scene"] for im in data[split]["images"]}
        gt_scenes[split] = [g for g in gt_scenes[split] if g["scene"] in keep]
    det_scenes = {s: detector_scenes(data[s]["images"], data[s]["dets"], thresholds, chosen, nc, gt_scenes[s]) for s in SPLITS}
    win = {s: make_windows(det_scenes[s], int(w["input_len"]), int(w["horizon"]), int(w["stride"]), target_scenes=gt_scenes[s])
           for s in SPLITS}
    win_gt = {s: make_windows(gt_scenes[s], int(w["input_len"]), int(w["horizon"]), int(w["stride"])) for s in ("val", "test")}
    scaler = Standardizer(win["train"][0], 2 * nc)
    share = float(streams["alert_contaminant_share"])

    def alert_of(comp):
        return ((1 - comp[:, target_ids].sum(1)) > share).astype(np.float32)

    train_data = {s: (scaler(win[s][0]), win[s][1].astype(np.float32), alert_of(win[s][1])) for s in ("train", "val")}
    mcfg = lcfg["models"][cfg["forecaster"]["model"]]
    trcfg = dict(lcfg["train"])
    n_seeds = 1 if args.smoke else int(trcfg["seeds"])
    if args.smoke:
        trcfg["epochs"] = 3
    cpu = torch.device("cpu")
    runs = []
    for k in range(n_seeds):
        run_seed = seed + k
        torch.manual_seed(run_seed)
        model = StreamForecaster(int(win["train"][0].shape[-1]), nc, int(mcfg["hidden"]), int(mcfg["layers"]),
                                 float(mcfg["dropout"]), mcfg["cell"]).to(cpu)
        model, history, summary = train_forecaster(model, train_data, {**trcfg, "seed": run_seed, "name": f"lstm_det seed {run_seed}"},
                                                   cpu, log)
        write_csv(exp_dir / f"lstm_seed{run_seed}.csv", history)
        torch.save(model.state_dict(), det_lstm_dir / f"lstm_seed{run_seed}.pt")
        comp, _ = forecast(model, scaler(win["val"][0]), cpu)
        runs.append({"seed": run_seed, "model": model, "summary": summary,
                     "val": forecast_scores(comp, win["val"][1], target_ids, share)})
    best_run = min(runs, key=lambda r: r["val"]["composition_mae_points"])
    np.savez(det_lstm_dir / "standardizer.npz", mean=scaler.mean, std=scaler.std, n_scaled=scaler.n)
    write_json(det_lstm_dir / "selected.json", {
        "model": "lstm", "weights": f"lstm_seed{best_run['seed']}.pt", "architecture": mcfg, "n_features": int(win["train"][0].shape[-1]),
        "class_names": names, "windows": w, "target": target, "standardizer": "standardizer.npz", "features": "detections",
        "chosen_by": "lowest validation composition error over the seeds (stage qc)"})
    ann_model, ann_scaler = load_forecaster(lstm_dir)
    ann_val = forecast_scores(forecast(ann_model, ann_scaler(win["val"][0]), cpu)[0], win["val"][1], target_ids, share)
    adopt_c = best_run["val"]["purity_mae_points"] < ann_val["purity_mae_points"]
    decision_c = (f"The LSTM trained on detector features is used: validation purity error {best_run['val']['purity_mae_points']:.2f} "
                  f"points against {ann_val['purity_mae_points']:.2f} for the annotation-trained LSTM on the same features."
                  if adopt_c else
                  f"The annotation-trained LSTM is kept: on detector features its validation purity error is "
                  f"{ann_val['purity_mae_points']:.2f} points against {best_run['val']['purity_mae_points']:.2f} for the "
                  "LSTM trained on them.")
    log(decision_c)
    forecaster_dir = det_lstm_dir if adopt_c else lstm_dir

    selected = {"detector_run": sel["run"], "thresholds": thresholds, "threshold_source": "per class" if adopt_b else "single",
                "tracker": chosen, "forecaster_dir": str(forecaster_dir.relative_to(REPO)).replace("\\", "/"),
                "chosen_by": "validation scenes only, rules in configs/qc.yaml (experiment log Q-01, Q-02)"
                             + ("; single threshold by the student's decision (Q-02)" if use == "single" else "")}
    write_json(out_models / "selected.json", selected)

    # ---- test, once, after every choice is fixed ----
    for label, thr in (("single", single), ("per_class", per_class)):
        purity["test"][label] = window_purity_scores(data["test"]["images"], data["test"]["dets"], data["test"]["gts"], thr,
                                                     target_ids, streams)
    test_counts = {}
    for label, s in (("default", default), ("chosen", chosen), *((f"best_{k}", f["setting"]) for k, f in families.items())):
        rows = count_split(data["test"]["images"], data["test"]["dets"], data["test"]["gts"], thresholds, s, nc, breakdown=True)
        tot = {k: sum(r["breakdown"][k] for r in rows) for k in ("broken_tracks", "tracks_on_nothing", "objects_missed")}
        test_counts[label] = {"setting": s, "annotated": sum(r["annotated"] for r in rows), "counted": sum(r["counted"] for r in rows),
                              "annotated_per_class": np.sum([r["annotated_per_class"] for r in rows], 0).tolist(),
                              "counted_per_class": np.sum([r["counted_per_class"] for r in rows], 0).tolist(), **tot,
                              "uncancelled": sum(tot.values()), "scenes": rows}
    det_test = forecast_scores(forecast(best_run["model"], scaler(win["test"][0]), cpu)[0], win["test"][1], target_ids, share)
    ann_test = forecast_scores(forecast(ann_model, ann_scaler(win["test"][0]), cpu)[0], win["test"][1], target_ids, share)
    gt_rows = {s: forecast_scores(forecast(ann_model, ann_scaler(win_gt[s][0]), cpu)[0], win_gt[s][1], target_ids, share)
               for s in ("val", "test")}
    pers = {s: forecast_scores(win[s][2], win[s][1], target_ids, share) for s in ("val", "test")}
    R["thresholds"] = {"grid": grid, "match_iou": match_iou, "single": single[0], "per_class": per_class,
                       "val_f1_table": table.tolist(), "val_at_chosen": at(per_class), "val_at_single": at(single),
                       "purity": purity, "use": use, "rule_prefers_per_class": rule_b, "adopted": adopt_b,
                       "decision": decision_b}
    R["tracker"] = {"criterion": criterion, "default": default, "chosen": chosen,
                    "grid": [{**s, "val_error": e, "val_count_error": v["count"], "val_uncancelled_error": v["uncancelled"]}
                             for s, e, v in zip(combos, errors, scored)],
                    "chosen_val_error": errors[best], "default_val_error": default_scored[criterion], "chosen_val": scored[best],
                    "default_val": default_scored, "families": families, "diagnosis": diagnosis, "belt": belt,
                    "duplicate_share_val": duplicate_share(val["dets"], thresholds), "test": test_counts}
    R["forecaster"] = {"seeds": n_seeds, "chosen_seed": best_run["seed"], "adopted": adopt_c, "decision": decision_c,
                       "runs": [{"seed": r["seed"], **r["summary"], "val": r["val"]} for r in runs],
                       "detection_f1": {s: pooled_f1(data[s]["dets"], data[s]["flags"], data[s]["gts"], thresholds) for s in SPLITS},
                       "rows": [{"features": "annotations", "model": "LSTM trained on annotations", "val": gt_rows["val"], "test": gt_rows["test"]},
                                {"features": "detections", "model": "LSTM trained on annotations", "val": ann_val, "test": ann_test},
                                {"features": "detections", "model": "LSTM trained on detections", "val": best_run["val"], "test": det_test},
                                {"features": "detections", "model": "persistence", "val": pers["val"], "test": pers["test"]}]}
    R["selected"] = selected
    R["seconds"] = round(time.time() - t_start, 1)
    write_json(report_dir / "results.json", R)
    write_report(report_dir / "QC_REPORT.md", R)
    log(f"test: purity error {purity['test']['single']['mae_points']:.2f} (single) / {purity['test']['per_class']['mae_points']:.2f} "
        f"(per class); objects counted {test_counts['default']['counted']} (default) / {test_counts['chosen']['counted']} (chosen, "
        f"motion {motion_text(chosen['motion'])}) "
        f"of {test_counts['chosen']['annotated']}; forecaster purity error on detections {ann_test['purity_mae_points']:.2f} "
        f"(annotation LSTM) / {det_test['purity_mae_points']:.2f} (detection LSTM) / {pers['test']['purity_mae_points']:.2f} (persistence)")
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
