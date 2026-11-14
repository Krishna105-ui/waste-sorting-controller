#!/usr/bin/env python3
"""Stage "detect": week 5, PyTorch on the GPU. SortWaste, 8 classes.

    1. Train WasteYOLO-R18 (anchor-free, task-aligned assignment, CIoU + DFL + BCE) and
       RetinaNet-R18 (anchors, focal loss), both from an ImageNet-initialised ResNet-18
    2. Evaluate the kept epoch of each on validation, then once on test: COCO-style mAP, per-class AP,
       precision and recall at the best-F1 operating point
    3. Time both networks frame by frame (float32 and float16, network alone and with decoding)
    4. Quality control: count purity per 5-second window and contamination alerts from the
       detections, against the same rule on the annotations (score threshold chosen on validation)
    5. Draw a few test frames with the annotations and both detectors' boxes

Runs are resumable: an interrupted stage continues with the unfinished run (from its last epoch).
Writes reports/detect/DETECT_REPORT.md, results.json, data/*; experiments/detect/<run>/;
models/detect/<run>/best.pt and models/detect/selected.json. Figures: tools/plot_detect.py.

Usage:
    python tools/run_detect.py            # about 4 to 5 hours on the RTX 3050
    python tools/run_detect.py --smoke    # 64 training frames, 2 epochs; writes to *_smoke folders
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import download_weights  # noqa: E402
import plot_style as ps  # noqa: E402
from wsc.core import read_json, to_jsonable, write_json  # noqa: E402
from wsc.data.detection import DetectionAugment, DetectionSet  # noqa: E402
from wsc.evaluation.detection import evaluate_detections  # noqa: E402
from wsc.models.classifiers import count_parameters, load_imagenet_weights  # noqa: E402
from wsc.models.detection import RetinaNet, WasteYOLO, decode_retina, decode_yolo, retina_anchors  # noqa: E402
from wsc.quality_control import purity as qc  # noqa: E402
from wsc.train.detector import ground_truth, predict, train_detector  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402

TITLE = {"wasteyolo_r18": "WasteYOLO-R18", "retinanet_r18": "RetinaNet-R18",
         "wasteyolo_r18_e60": "WasteYOLO-R18, 60 epochs"}
PROCESSED = REPO / "data" / "processed" / "sortwaste"


def log(message):
    print(f"[detect] {message}", flush=True)


def build(kind, nc, pretrained=True):
    model = WasteYOLO(nc) if kind == "yolo" else RetinaNet(nc)
    info = load_imagenet_weights(model.backbone, download_weights.weight_path("resnet18")) if pretrained else None
    return model, info


def train_run(name, rc, data, dirs, device):
    run_dir, ckpt_dir = dirs["exp"] / name, dirs["models"] / name
    cfg_path = run_dir / "config.json"
    if cfg_path.exists() and read_json(cfg_path) != to_jsonable(rc):
        log(f"{name}: configuration changed since the last attempt; starting this run again")
        shutil.rmtree(run_dir)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    if (run_dir / "run.json").exists() and (ckpt_dir / "best.pt").exists():
        summary = read_json(run_dir / "run.json")
        if summary.get("status") == "finished":
            log(f"{name}: finished earlier, not trained again")
            return summary
    write_json(cfg_path, rc)
    seed_everything(int(rc["seed"]))
    model, info = build(rc["kind"], rc["num_classes"])
    model = model.to(device)
    log(f"{name}: {count_parameters(model):,} parameters, ImageNet backbone ({info['tensors_copied']} tensors), "
        f"{len(data['train'])} training frames, batch {rc['batch_size']}, {rc['epochs']} epochs")
    summary = train_detector(model, rc["kind"], data, rc, run_dir, ckpt_dir, device, log=lambda m: log(f"{name}: {m}"))
    summary["imagenet_backbone"] = info
    write_json(run_dir / "run.json", summary)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def load_best(name, rc, dirs, device):
    model, _ = build(rc["kind"], rc["num_classes"], pretrained=False)
    state = torch.load(dirs["models"] / name / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def strip_curves(metrics):
    """The precision-recall curves go to an .npz file, not into results.json."""
    return {k: v for k, v in metrics.items() if k != "curves"}


@torch.no_grad()
def speed(model, kind, ds, device, n_frames):
    """Milliseconds per frame, one frame at a time: network alone, and network + decoding + NMS."""
    aug = DetectionAugment(None)
    frames = [torch.from_numpy(ds.read(i))[None] for i in range(min(len(ds), n_frames + 10))]
    out = {}
    anchors = None
    for precision in ("fp32", "fp16"):
        use_amp = precision == "fp16" and device.type == "cuda"
        net_ms, full_ms = [], []
        for k, f in enumerate(frames):
            x, _, _ = aug(f.to(device), [np.zeros((0, 4))], [np.zeros(0)], ds, None, train=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                o = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if kind == "yolo":
                decode_yolo(o, model.nc, model.reg_max, conf=0.25, iou=0.6)
            else:
                anchors = anchors if anchors is not None else retina_anchors(o["shapes"], device=device)
                decode_retina(o, anchors, conf=0.25, iou=0.5)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            if k >= 10:
                net_ms.append(1000 * (t1 - t0))
                full_ms.append(1000 * (t2 - t0))
        out[precision] = {"network_ms_median": float(np.median(net_ms)), "network_ms_p95": float(np.percentile(net_ms, 95)),
                          "with_decoding_ms_median": float(np.median(full_ms)),
                          "with_decoding_ms_p95": float(np.percentile(full_ms, 95)),
                          "fps_with_decoding": float(1000 / np.median(full_ms))}
    return out


def quality_control(preds, ds, streams_cfg, target, thresholds):
    """Window purity from detections at each score threshold, compared with the annotations."""
    names = ds.class_names
    target_ids = qc.stream_class_ids(streams_cfg["streams"]["sortwaste"], names, target)
    scenes = [im["scene"] for im in ds.images]
    frames = [im["frame"] for im in ds.images]
    win = qc.windows(scenes, frames, int(streams_cfg["window_frames"]))
    true_counts = qc.frame_counts(ds.classes, target_ids)
    true_purity = qc.window_purity(true_counts, win)
    rows = []
    for thr in thresholds:
        classes = [p["classes"][p["scores"] >= thr] for p in preds]
        pred_purity = qc.window_purity(qc.frame_counts(classes, target_ids), win)
        count_error = float(np.mean([abs(len(c) - len(g)) for c, g in zip(classes, ds.classes)]))
        rows.append({"score_threshold": thr, **qc.compare(pred_purity, true_purity, float(streams_cfg["alert_contaminant_share"])),
                     "mean_abs_count_error_per_frame": count_error, "pred_purity": pred_purity.tolist()})
    return {"target": target, "target_classes": [names[i] for i in target_ids], "windows": len(win),
            "true_purity": true_purity.tolist(), "rows": rows,
            "window_scenes": [scenes[w[0]] for w in win]}


def draw_samples(ds, preds_by_model, out_dir, n, seed, threshold):
    """A few test frames: annotations in grey, each detector's boxes (score >= threshold) in its colour."""
    rng = np.random.default_rng(seed)
    picks = sorted(rng.choice(len(ds), min(n, len(ds)), replace=False).tolist())
    colours = {"wasteyolo_r18": ps.hex_to_bgr(ps.CATEGORICAL[2]), "retinanet_r18": ps.hex_to_bgr(ps.CATEGORICAL[1]),
               "wasteyolo_r18_e60": ps.hex_to_bgr(ps.CATEGORICAL[0])}
    files = []
    for i in picks:
        img = cv2.imread(str(ds.image_dir / ds.images[i]["file_name"]))
        panels = []
        for name, preds in [("annotations", None)] + list(preds_by_model.items()):
            canvas = img.copy()
            if preds is None:
                for b, c in zip(ds.frame_boxes[i], ds.classes[i]):
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (235, 235, 235), 2)
                    cv2.putText(canvas, ds.class_names[c], (x1 + 2, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
            else:
                p = preds[i]
                for b, s, c in zip(p["boxes"], p["scores"], p["classes"]):
                    if s < threshold:
                        continue
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), colours[name], 2)
                    cv2.putText(canvas, f"{ds.class_names[c]} {s:.2f}", (x1 + 2, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, colours[name], 1)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (30, 30, 30), -1)
            label = name if preds is None else f"{TITLE[name]} (score >= {threshold:g})"
            cv2.putText(canvas, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            panels.append(canvas)
        path = out_dir / f"sample_{ds.images[i]['file_name']}"
        cv2.imwrite(str(path), np.concatenate(panels, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        files.append(path.name)
    return files


# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f3(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_report(path, R, cfg, smoke):
    names = R["class_names"]
    L = []
    add = L.append
    add("# Object detection with PyTorch (week 5)")
    add("")
    add(f"Generated by `tools/run_detect.py` on {R['generated']}, seed {R['seed']}, {R['device'].get('device', 'cpu')}"
        + (" (**SMOKE RUN on a small subset: the numbers mean nothing**)" if smoke else "")
        + f". Stage time {R['seconds'] / 60:.1f} minutes. Figures: `tools/plot_detect.py`.")
    add("")
    add("Both architectures are defined in `wsc/models/detection.py`; assignment and losses are in "
        "`wsc/train/detection_losses.py`, the trainer in `wsc/train/detector.py`, the COCO-style evaluator in "
        "`wsc/evaluation/detection.py`. No detection library is used. The kept epoch of each run is chosen on the "
        "validation frames; the test frames are evaluated once, at the end.")
    add("")
    d = R["data"]
    add("## 1. Data and protocol")
    add("")
    add(md_table(["split", "frames", "boxes", "objects (tracks)"] + names,
                 [[s, d[s]["frames"], d[s]["boxes"], d[s]["objects"]] + d[s]["objects_per_class"] for s in ("train", "val", "test")]))
    add("")
    c = cfg["common"]
    add(f"The per-class columns count objects (tracks), not boxes. Frames are shrunk from 960x540 to 640x360 and "
        f"placed in a 640x384 canvas. Training augmentation on the GPU: zoom 1 +- {c['augmentation']['scale']}, shift "
        f"up to {c['augmentation']['translate']} of the canvas, horizontal and vertical flips, brightness, contrast and "
        f"saturation +- 0.2. SGD with Nesterov momentum, {c['warmup_epochs']} warm-up epochs then a cosine schedule to "
        f"{c['final_lr_fraction']} of the starting rate, float16 autocast, gradient clipping at norm "
        f"{c['clip_grad_norm']}, exponential moving average of the weights (the averaged copy is evaluated and kept). "
        f"Evaluation keeps up to {c['max_det']} detections per frame above score {c['conf']}.")
    add("")
    add("41% of SortWaste boxes were interpolated by the annotation tool between hand-drawn keyframes (dataset card "
        "4.2), so they are less exact than hand-drawn boxes; this caps the AP that any detector can reach at strict "
        "IoU thresholds, and mAP@0.5 is the more trustworthy headline number.")
    add("")
    add("## 2. Training")
    add("")
    rows = []
    for name, s in R["runs"].items():
        rows.append([TITLE[name], f"{s['parameters']:,}", s["config"]["batch_size"], s["config"]["lr"],
                     f"{s['epochs_run']} of {s['config']['epochs']}" + (" (early stop)" if s["stopped_early"] else ""),
                     s["best"]["epoch"], f3(s["best"]["map50"]), f3(s["best"]["map50_95"]), s["train_minutes"],
                     s["images_per_second_mean"], s["peak_gpu_memory_reserved_mib"]])
    add(md_table(["model", "parameters", "batch", "lr", "epochs run", "epoch kept", "val mAP@0.5", "val mAP@0.5:0.95",
                  "train min", "img/s", "peak GPU MiB"], rows))
    add("")
    first, rerun = R["runs"].get("wasteyolo_r18"), R["runs"].get("wasteyolo_r18_e60")
    if first and rerun and not smoke:
        why = (f"stopped early after epoch {first['epochs_run']} of {first['config']['epochs']}, with the learning rate "
               f"still at {first['last']['lr_end']:.4f} (start {first['config']['lr']})" if first["stopped_early"]
               else "ran its full schedule")
        better = rerun["best"]["map50_95"] > first["best"]["map50_95"]
        add(f"{TITLE['wasteyolo_r18_e60']} is the same network with the same settings, trained again (experiment log "
            f"D-02): the first run {why}. In the rerun the cosine schedule spans "
            f"{rerun['config']['epochs']} epochs and early stopping is off, so the rate decays fully. Its best validation "
            f"mAP@0.5:0.95 is {rerun['best']['map50_95']:.3f} against {first['best']['map50_95']:.3f} for the first run "
            + ("(higher)." if better else "(not higher).")
            + " The detector is chosen among all runs on validation.")
        add("")
    add("![training curves](detect_curves.png)")
    add("")
    add("## 3. Benchmark on the test frames")
    add("")
    rows = []
    for name, e in R["evaluation"].items():
        t = e["test"]
        rows.append([TITLE[name], f3(e["val"]["map50"]), f3(t["map50"]), f3(t["map75"]), f3(t["map50_95"])])
    add(md_table(["model", "val mAP@0.5", "test mAP@0.5", "test mAP@0.75", "test mAP@0.5:0.95"], rows))
    add("")
    sel = R["selected"]
    target = 0.45
    st = R["evaluation"][sel]["test"]
    add(f"**Selected on validation: {TITLE[sel]}.** Test mAP@0.5 {st['map50']:.3f}; the provisional acceptance target "
        f"of {target:.2f} (`docs/DESIGN.md` section 8) is " + ("**met**." if st["map50"] >= target else "**not met**."))
    add("")
    add("Per-class AP@0.5 on the test frames (objects = physical objects in the test split):")
    add("")
    rows = []
    for ci, n in enumerate(names):
        rows.append([n, d["test"]["objects_per_class"][ci], d["test"]["boxes_per_class"][ci]]
                    + [f3(R["evaluation"][m]["test"]["ap50_per_class"][ci]) for m in R["evaluation"]]
                    + [f3(R["evaluation"][m]["test"]["ap50_95_per_class"][ci]) for m in R["evaluation"]])
    add(md_table(["class", "objects", "boxes"] + [f"AP@0.5 {TITLE[m]}" for m in R["evaluation"]]
                 + [f"AP@0.5:0.95 {TITLE[m]}" for m in R["evaluation"]], rows))
    add("")
    bf = {b["class"]: b for b in R["evaluation"][sel]["test"]["best_f1"]}
    add(f"Operating point of {TITLE[sel]} per class (IoU 0.5, the score threshold with the best F1 on test, shown to "
        "describe the precision-recall trade-off, not to choose anything):")
    add("")
    add(md_table(["class", "precision", "recall", "F1", "score threshold"],
                 [[names[ci], f3(bf[ci]["precision"]), f3(bf[ci]["recall"]), f3(bf[ci]["f1"]),
                   f3(bf[ci]["score_threshold"])] for ci in sorted(bf)]))
    add("")
    test_objects = d["test"]["objects_per_class"]
    rare = ", ".join(f"{names[i]} {test_objects[i]}" for i in sorted(range(len(names)), key=lambda i: test_objects[i])[:3])
    add(f"The rarest classes have few test objects ({rare}): "
        "a single missed object moves their AP by several points, so their values are much less certain than those "
        "of the frequent classes.")
    add("")
    add("![per-class AP](detect_per_class_ap.png)")
    add("")
    add("![precision-recall curves](detect_pr_curves.png)")
    add("")
    add("## 4. Speed on this laptop")
    add("")
    rows = []
    for name, sp in R["speed"].items():
        for prec in ("fp32", "fp16"):
            v = sp[prec]
            rows.append([TITLE[name], prec, f"{v['network_ms_median']:.1f}", f"{v['with_decoding_ms_median']:.1f}",
                         f"{v['with_decoding_ms_p95']:.1f}", f"{v['fps_with_decoding']:.0f}"])
    add(md_table(["model", "precision", "network ms (median)", "with decoding + NMS ms (median)", "same, 95th percentile",
                  "frames per second"], rows))
    add("")
    add(f"One 640x384 frame at a time, {cfg['speed']['frames']} validation frames after 10 warm-up frames, score "
        "threshold 0.25. Frame decoding from disk, tracking and drawing are not included; the end-to-end application "
        "benchmark is part of week 7.")
    add("")
    q = R["quality_control"]
    add("## 5. Quality control: purity and contamination alerts")
    add("")
    add(f"Target stream **{q['target']}** ({', '.join(q['target_classes'])}); everything else counts as a contaminant. "
        f"Count purity per window of {R['streams']['window_frames']} frames (5 s) inside each test scene "
        f"({q['windows']} windows), from the detections with score at least the threshold, against the same rule "
        f"applied to the annotations. Alert rule: contaminant share above {R['streams']['alert_contaminant_share']:.0%}. "
        "The score threshold was chosen per detector on the validation scenes (lowest purity error).")
    add("")
    rows = []
    for name, b in q["models"].items():
        t = b["test"]
        rows.append([TITLE[name], b["chosen_threshold"], f"{b['val_mae_points']:.1f}", f"{t['mae_points']:.1f}",
                     f"{t['max_error_points']:.1f}", f"{t['bias_points']:+.1f}", f"{t['raised_alerts']} / {t['true_alerts']}",
                     f3(t["alert_precision"]), f3(t["alert_recall"]), f"{t['mean_abs_count_error_per_frame']:.2f}"])
    add(md_table(["model", "score threshold (val)", "val purity error (points)", "test purity error (points)",
                  "largest test error", "bias", "alerts raised / due", "alert precision", "alert recall",
                  "count error per frame"], rows))
    add("")
    mae = q["models"][sel]["test"]["mae_points"]
    add(f"The provisional target for purity (`docs/DESIGN.md` section 8: 8 percentage points or less per 5 s window) is "
        + (f"**met** by the selected detector, {TITLE[sel]} ({mae:.1f} points)." if mae <= 8
           else f"**not met** by the selected detector, {TITLE[sel]} ({mae:.1f} points).")
        + " Objects are counted once per frame they are visible in; counting each physical object once needs the "
        "tracker of week 7. This is count purity, an image-based proxy: it says nothing about mass purity.")
    add("")
    add("![purity over time](detect_purity.png)")
    add("")
    add("## 6. Examples")
    add("")
    add("Test frames: annotations, then each detector's boxes with score at least its quality-control threshold.")
    add("")
    for f in R["samples"]:
        add(f"![{f}]({f})")
        add("")
    add("## 7. Limits")
    add("")
    add("- One facility, two videos: the test scenes come from the same belt, lighting and camera as the training "
        "scenes. Nothing here says how the detectors would do on another line.")
    add("- 13 objects appear in both the validation and the test split (dataset card 4.3); validation is used only "
        "to pick the epoch, the detector and the quality-control threshold.")
    add("- No confidence intervals for mAP: the test split holds only "
        f"{d['test']['scenes']} scenes, too few to resample. The per-class object counts show where the numbers are fragile.")
    add("- GPU training is not bit-for-bit repeatable; one run per setting. Choosing among several runs on "
        "validation favours whichever run fits the validation scenes best by chance; the test numbers are not used "
        "for the choice and show whether it holds.")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def data_summary(ds, coco_path):
    """Frames, boxes and physical objects (video, track id) per class of the frames in `ds`."""
    coco = read_json(coco_path)
    video_of = {im["id"]: im["video"] for im in ds.images}
    tracks = [set() for _ in ds.class_names]
    boxes = np.zeros(len(ds.class_names), dtype=int)
    for a in coco["annotations"]:
        if a["image_id"] in video_of:
            tracks[a["category_id"]].add((video_of[a["image_id"]], a.get("track_id")))
            boxes[a["category_id"]] += 1
    return {"frames": len(ds), "boxes": int(boxes.sum()), "boxes_per_class": boxes.tolist(),
            "objects": int(sum(len(t) for t in tracks)), "objects_per_class": [len(t) for t in tracks],
            "scenes": len({im["scene"] for im in ds.images})}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "detect.yaml"))
    ap.add_argument("--smoke", action="store_true", help="64 training frames, 2 epochs; writes to *_smoke folders")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    streams_cfg = yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    dirs = {"report": REPO / "reports" / f"detect{suffix}", "exp": REPO / "experiments" / f"detect{suffix}",
            "models": REPO / "models" / f"detect{suffix}"}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    data_dir = dirs["report"] / "data"
    data_dir.mkdir(exist_ok=True)

    device, device_info = setup_cuda()
    if device.type != "cuda" and not args.smoke:
        log("ERROR: no CUDA GPU available; the full stage would take weeks on the CPU. Run with --smoke to test the code.")
        return 1
    log(f"device: {device_info}")
    if not download_weights.weight_path("resnet18").exists():
        log("ERROR: ImageNet weights missing; run tools/download_weights.py")
        return 1

    limits = {"train": 64, "val": 32, "test": 32} if args.smoke else {"train": 0, "val": 0, "test": 0}
    width = int(cfg["data"]["width"])
    sets = {s: DetectionSet(PROCESSED / f"{s}.json", PROCESSED / "images" / s, width, limits[s], seed)
            for s in ("train", "val")}                       # test is loaded only after every decision
    names = sets["train"].class_names
    nc = len(names)

    runs = {}
    for name, m in cfg["models"].items():
        rc = {**cfg["common"], **m, "seed": seed, "num_classes": nc, "threads": int(cfg["data"]["threads"])}
        if args.smoke:
            rc.update({"epochs": 2, "eval_every": 1, "eval_last": 2, "warmup_epochs": 1, "patience": 99})
        runs[name] = rc
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "streams": streams_cfg, "device": device_info, "class_names": names, "runs": {}}
    for i, (name, rc) in enumerate(runs.items()):
        log(f"--- run {i + 1}/{len(runs)}: {name}")
        R["runs"][name] = train_run(name, rc, sets, dirs, device)

    # Selection: each run's epoch was chosen on validation; the detector with the better validation
    # mAP@0.5:0.95 is the selected one.
    R["selected"] = max(R["runs"], key=lambda n: R["runs"][n]["best"]["map50_95"])
    log(f"selected on validation: {R['selected']}")

    sets["test"] = DetectionSet(PROCESSED / "test.json", PROCESSED / "images" / "test", width, limits["test"], seed)
    R["data"] = {s: data_summary(ds, PROCESSED / f"{s}.json") for s, ds in sets.items()}
    R["evaluation"], R["speed"], preds_all = {}, {}, {}
    curves = {}
    for name, rc in runs.items():
        model = load_best(name, rc, dirs, device)
        ev = {}
        for split in ("val", "test"):
            preds = predict(model, rc["kind"], sets[split], device, rc)
            preds_all[(name, split)] = preds
            m = evaluate_detections(preds, ground_truth(sets[split]), nc, max_detections=int(rc["max_det"]))
            ev[split] = strip_curves(m)
            if split == "test":
                for c, cv in m["curves"].items():
                    curves[f"{name}__{c}__recall"] = cv["recall"]
                    curves[f"{name}__{c}__precision"] = cv["precision"]
        R["evaluation"][name] = ev
        log(f"   {name}: val mAP@0.5 {ev['val']['map50']:.3f}, test mAP@0.5 {ev['test']['map50']:.3f}, "
            f"mAP@0.5:0.95 {ev['test']['map50_95']:.3f}")
        R["speed"][name] = speed(model, rc["kind"], sets["val"], device, int(cfg["speed"]["frames"]))
        log(f"   {name}: {R['speed'][name]['fp16']['with_decoding_ms_median']:.1f} ms per frame with decoding (fp16)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    np.savez_compressed(data_dir / "pr_curves_test.npz", **curves)

    # Quality control: threshold chosen on validation, then applied to test
    target = streams_cfg["default_target"]["sortwaste"]
    thresholds = cfg["quality_control"]["score_thresholds"]
    R["quality_control"] = {"target": target, "models": {}}
    for name in runs:
        val_q = quality_control(preds_all[(name, "val")], sets["val"], streams_cfg, target, thresholds)
        best = min(val_q["rows"], key=lambda r: (np.inf if np.isnan(r["mae_points"]) else r["mae_points"]))
        test_q = quality_control(preds_all[(name, "test")], sets["test"], streams_cfg, target, [best["score_threshold"]])
        R["quality_control"]["models"][name] = {
            "chosen_threshold": best["score_threshold"], "val_mae_points": best["mae_points"],
            "val_rows": [{k: v for k, v in r.items() if k != "pred_purity"} for r in val_q["rows"]],
            "test": {k: v for k, v in test_q["rows"][0].items() if k != "pred_purity"},
            "test_pred_purity": test_q["rows"][0]["pred_purity"]}
        R["quality_control"].update({"target_classes": test_q["target_classes"], "windows": test_q["windows"],
                                     "true_purity": test_q["true_purity"], "window_scenes": test_q["window_scenes"]})
        log(f"   quality control {name}: threshold {best['score_threshold']} (val error {best['mae_points']:.1f} points), "
            f"test purity error {test_q['rows'][0]['mae_points']:.1f} points")

    sample_threshold = R["quality_control"]["models"][R["selected"]]["chosen_threshold"]
    R["samples"] = draw_samples(sets["test"], {n: preds_all[(n, "test")] for n in runs}, dirs["report"],
                                int(cfg["samples"]), seed, sample_threshold)
    write_json(dirs["models"] / "selected.json", {
        "run": R["selected"], "kind": runs[R["selected"]]["kind"], "weights": f"{R['selected']}/best.pt",
        "config": runs[R["selected"]], "class_names": names, "canvas": list(sets["val"].canvas),
        "frame_size": list(sets["val"].frame_size), "score_threshold": sample_threshold,
        "val_map50_95": R["runs"][R["selected"]]["best"]["map50_95"],
        "chosen_by": "best validation mAP@0.5:0.95; score threshold: lowest validation purity error"})
    R["seconds"] = round(time.time() - t_start, 1)
    write_json(dirs["report"] / "results.json", R)
    write_report(dirs["report"] / "DETECT_REPORT.md", R, cfg, args.smoke)
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {dirs['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
