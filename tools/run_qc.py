#!/usr/bin/env python3
"""Stage "qc": week 7. The quality-control settings of the application, chosen on the validation scenes.

Candidates (a) to (c) of PROJECT_PROGRESS.md, approved by the student on 2026-11-16 (experiment log Q-01):

    1. The selected detector's detections on every SortWaste frame (train, val, test), computed once by the
       application's own detector code (`wsc/app/pipeline.py`) down to a low score, and cached
    2. (b) Per-class score thresholds: per class, the threshold with the best validation F1
    3. (a) Tracker: where the over-count comes from (the tracker on the annotated boxes as a control, duplicate
       boxes of one object under two classes, broken tracks), then the settings with the lowest validation
       count error
    4. (c) The stage-"lstm" LSTM retrained on features built from the detections by the chosen thresholds and
       tracker (targets from the annotations), against the annotation-trained LSTM and persistence

Every choice uses the validation scenes (rules in configs/qc.yaml); the test scenes are scored once, after
all choices. Writes models/qc/selected.json (read by the application and the stage "evaluate"),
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
from wsc.quality_control.tracker import IoUTracker, _iou  # noqa: E402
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
            f"motion {'on' if s['motion'] else 'off'}, max_age {s['max_age']}, iou_match {s['iou_match']}, "
            f"min_hits {s['min_hits']}")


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
    add("## 1. Per-class score thresholds (candidate b)")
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
        rows.append([label, f2(v["mae_points"]), f2(t["mae_points"]), f2(t["bias_points"]), f"{t['raised_alerts']} / {t['true_alerts']}",
                     f2(t["alert_precision"]), f2(t["alert_recall"])])
    add(md_table(["thresholds", "val purity error (points)", "test purity error", "test bias", "test alerts raised / due",
                  "alert precision", "alert recall"], rows))
    add("")
    add(f"**Decision.** {b['decision']}")
    add("")
    a = R["tracker"]
    add("## 2. Why the tracker over-counts, and its settings (candidate a)")
    add("")
    add("Validation scenes, with the thresholds of section 1. A counted object is a track confirmed in at least "
        "`min_hits` frames; each confirmed track is assigned to the annotated object it overlaps most often (IoU 0.5).")
    add("")
    add(md_table(["input to the tracker", "settings", "annotated", "counted", "broken tracks (extra counts)",
                  "tracks on nothing", "objects missed"],
                 [[r["input"], r["settings"], r["annotated"], r["counted"], r["broken_tracks"], r["tracks_on_nothing"],
                   r["objects_missed"]] for r in a["diagnosis"]]))
    add("")
    add(f"Counted boxes that overlap a higher-scoring box of another class by IoU > 0.7: {100 * a['duplicate_share_val']:.1f}% "
        "(the detector's NMS runs per class, so one object can keep two boxes).")
    add("")
    add(f"{len(a['grid'])} combinations were run on validation. Chosen (lowest validation count error, "
        f"{a['chosen_val_error']}, against {a['default_val_error']} with the default): **{setting_text(a['chosen'])}**.")
    add("")
    add(md_table(["settings", "val count error", "test: annotated", "test: counted", "test count error"],
                 [[label, a[key + "_val_error"], a["test"][key]["annotated"], a["test"][key]["counted"],
                   f"{a['test'][key]['counted'] - a['test'][key]['annotated']:+d}"]
                  for label, key in (("default", "default"), ("chosen", "chosen"))]))
    add("")
    add("Test objects per class (annotated, counted with the default, counted with the chosen settings):")
    add("")
    add(md_table(["class", "annotated", "default", "chosen"],
                 [[n, a["test"]["default"]["annotated_per_class"][i], a["test"]["default"]["counted_per_class"][i],
                   a["test"]["chosen"]["counted_per_class"][i]] for i, n in enumerate(names)]))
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
    add(f"`models/qc/selected.json`: thresholds {R['selected']['threshold_source']}, tracker {setting_text(R['selected']['tracker'])}, "
        f"forecaster `{R['selected']['forecaster_dir']}`. The application (`run.bat`) and the stage \"evaluate\" read it.")
    add("")
    add("## 5. Limits")
    add("")
    add(f"- Four validation scenes choose 8 thresholds and the tracker settings; the rare classes have few validation "
        f"objects ({', '.join(f'{n} {k}' for n, k in zip(names, R['val_objects']) if k < 40)}), so their thresholds are "
        "uncertain.")
    add("- The test split has 4 scenes; differences of a few counted objects or a few tenths of a point are not evidence.")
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
    adopt_b = purity["val"]["per_class"]["mae_points"] <= purity["val"]["single"]["mae_points"]
    thresholds = per_class if adopt_b else single
    decision_b = ("Per-class thresholds adopted: validation purity error "
                  f"{purity['val']['per_class']['mae_points']:.2f} points against {purity['val']['single']['mae_points']:.2f} "
                  "with the single threshold." if adopt_b else
                  "Single threshold kept: with per-class thresholds the validation purity error is higher "
                  f"({purity['val']['per_class']['mae_points']:.2f} against {purity['val']['single']['mae_points']:.2f} points).")
    log(decision_b)

    # (a) tracker: diagnosis and settings, on validation
    tcfg = cfg["tracker"]
    default = dict(tcfg["default"])
    combos = [dict(zip(tcfg["grid"], v)) for v in itertools.product(*tcfg["grid"].values())]
    val = data["val"]
    errors = []
    for s in combos:
        rows = count_split(val["images"], val["dets"], val["gts"], thresholds, s, nc)
        errors.append(sum(abs(r["counted"] - r["annotated"]) for r in rows))
    changed = [sum(s[k] != default[k] for k in default) for s in combos]
    best = min(range(len(combos)), key=lambda i: (errors[i], changed[i], i))
    chosen = combos[best]
    default_error = sum(abs(r["counted"] - r["annotated"])
                        for r in count_split(val["images"], val["dets"], val["gts"], thresholds, default, nc))
    log(f"tracker: chosen {setting_text(chosen)} (validation count error {errors[best]}, default {default_error})")

    def breakdown_row(label, dets, setting, thr):
        rows = count_split(val["images"], dets, val["gts"], thr, setting, nc, breakdown=True)
        tot = {k: sum(r["breakdown"][k] for r in rows) for k in rows[0]["breakdown"]}
        return {"input": label, "settings": "default" if setting == default else "chosen", **tot}

    gt_dets = [(g["boxes"], np.ones(len(g["classes"])), g["classes"]) for g in val["gts"]]
    diagnosis = [breakdown_row("annotated boxes (control)", gt_dets, default, [0.0] * nc),
                 breakdown_row("detections", val["dets"], default, thresholds),
                 breakdown_row("detections", val["dets"], chosen, thresholds)]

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
                "chosen_by": "validation scenes only, rules in configs/qc.yaml (experiment log Q-01)"}
    write_json(out_models / "selected.json", selected)

    # ---- test, once, after every choice is fixed ----
    for label, thr in (("single", single), ("per_class", per_class)):
        purity["test"][label] = window_purity_scores(data["test"]["images"], data["test"]["dets"], data["test"]["gts"], thr,
                                                     target_ids, streams)
    test_counts = {}
    for label, s in (("default", default), ("chosen", chosen)):
        rows = count_split(data["test"]["images"], data["test"]["dets"], data["test"]["gts"], thresholds, s, nc)
        test_counts[label] = {"annotated": sum(r["annotated"] for r in rows), "counted": sum(r["counted"] for r in rows),
                              "annotated_per_class": np.sum([r["annotated_per_class"] for r in rows], 0).tolist(),
                              "counted_per_class": np.sum([r["counted_per_class"] for r in rows], 0).tolist(), "scenes": rows}
    det_test = forecast_scores(forecast(best_run["model"], scaler(win["test"][0]), cpu)[0], win["test"][1], target_ids, share)
    ann_test = forecast_scores(forecast(ann_model, ann_scaler(win["test"][0]), cpu)[0], win["test"][1], target_ids, share)
    gt_rows = {s: forecast_scores(forecast(ann_model, ann_scaler(win_gt[s][0]), cpu)[0], win_gt[s][1], target_ids, share)
               for s in ("val", "test")}
    pers = {s: forecast_scores(win[s][2], win[s][1], target_ids, share) for s in ("val", "test")}
    R["thresholds"] = {"grid": grid, "match_iou": match_iou, "single": single[0], "per_class": per_class,
                       "val_f1_table": table.tolist(), "val_at_chosen": at(per_class), "val_at_single": at(single),
                       "purity": purity, "adopted": adopt_b, "decision": decision_b}
    R["tracker"] = {"default": default, "chosen": chosen, "grid": [{**s, "val_error": e} for s, e in zip(combos, errors)],
                    "chosen_val_error": errors[best], "default_val_error": default_error, "diagnosis": diagnosis,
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
        f"(per class); objects counted {test_counts['default']['counted']} (default) / {test_counts['chosen']['counted']} (chosen) "
        f"of {test_counts['chosen']['annotated']}; forecaster purity error on detections {ann_test['purity_mae_points']:.2f} "
        f"(annotation LSTM) / {det_test['purity_mae_points']:.2f} (detection LSTM) / {pers['test']['purity_mae_points']:.2f} (persistence)")
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
