#!/usr/bin/env python3
"""Stage "segment": week 5, PyTorch on the GPU. ZeroWaste-f, 4 classes.

    1. Train the multi-task WasteYOLO-R18 (boxes + instance masks + semantic map) from an
       ImageNet-initialised ResNet-18 backbone
    2. Evaluate the kept epoch on validation, then once on test: box AP, mask AP, per-class IoU,
       mIoU, Dice
    3. Area purity per frame from the semantic map against the annotated masks
    4. Speed (one frame at a time, all three heads), and a few drawn test frames

Resumable like the other stages. Writes reports/segment/SEGMENT_REPORT.md, results.json;
experiments/segment/<run>/; models/segment/<run>/best.pt and selected.json.
Figures: tools/plot_segment.py.

Usage:
    python tools/run_segment.py            # about 2 to 2.5 hours on the RTX 3050
    python tools/run_segment.py --smoke    # 64 training frames, 2 epochs; writes to *_smoke folders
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
from wsc.data.segmentation import SegmentationAugment, SegmentationSet  # noqa: E402
from wsc.models.classifiers import count_parameters, load_imagenet_weights  # noqa: E402
from wsc.models.detection import WasteYOLO, decode_yolo  # noqa: E402
from wsc.quality_control.purity import stream_class_ids  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402
from wsc.train.segmenter import evaluate_segmentation, predict_segmentation, train_segmenter  # noqa: E402

PROCESSED = REPO / "data" / "processed" / "zerowaste_f"
RUN = "wasteyolo_r18_multitask"


def log(message):
    print(f"[segment] {message}", flush=True)


def build(nc, pretrained=True):
    model = WasteYOLO(nc, instance_masks=True, semantic=True)
    info = load_imagenet_weights(model.backbone, download_weights.weight_path("resnet18")) if pretrained else None
    return model, info


def strip(m):
    return {k: v for k, v in m.items() if k != "curves"}


@torch.no_grad()
def speed(model, ds, device, n_frames):
    aug = SegmentationAugment(None)
    out = {}
    for precision in ("fp32", "fp16"):
        use_amp = precision == "fp16" and device.type == "cuda"
        ms = []
        for k in range(min(len(ds), n_frames + 10)):
            frame = torch.from_numpy(ds.read(k))[None].to(device)
            sem, inst = ds.read_extras(k)
            x, _, _, _, _ = aug(frame, [np.zeros((0, 4))], [np.zeros(0)], [(sem, inst[:0])], ds, None, train=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                o = model(x)
            decode_yolo(o, model.nc, model.reg_max, conf=0.25, iou=0.6)
            o["semantic"].argmax(1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if k >= 10:
                ms.append(1000 * (time.perf_counter() - t0))
        out[precision] = {"ms_median": float(np.median(ms)), "ms_p95": float(np.percentile(ms, 95)),
                          "fps": float(1000 / np.median(ms))}
    return out


def draw_samples(ds, kept, out_dir, threshold):
    """Annotated semantic mask, predicted semantic map, predicted instance masks with score >= threshold."""
    colours = [(0, 0, 0)] + [ps.hex_to_bgr(c) for c in ps.CATEGORICAL[:len(ds.class_names)]]
    files = []
    for i, k in sorted(kept.items()):
        frame = cv2.resize(cv2.imread(str(ds.image_dir / ds.images[i]["file_name"])), (ds.width, ds.height))

        def overlay(label_map):
            colour = np.array(colours, dtype=np.uint8)[np.minimum(label_map, len(colours) - 1)]
            blend = frame.copy()
            sel = (label_map > 0) & (label_map != 255)
            blend[sel] = (0.45 * frame[sel] + 0.55 * colour[sel]).astype(np.uint8)
            return blend

        gt = overlay(ds.semantic(i, (ds.width, ds.height)))
        sem = overlay(k["semantic"])
        inst = frame.copy()
        for m, s, c, b in zip(k["masks"], k["scores"], k["classes"], k["boxes"]):
            if s < threshold:
                continue
            col = np.array(colours[int(c) + 1], dtype=np.float64)
            inst[m] = (0.45 * inst[m] + 0.55 * col).astype(np.uint8)
            x1, y1, x2, y2 = (np.asarray(b) * ds.scale).astype(int)
            cv2.rectangle(inst, (x1, y1), (x2, y2), tuple(int(v) for v in col), 1)
        panels = []
        for img, label in ((gt, "annotated mask"), (sem, "semantic head"), (inst, f"instance masks (score >= {threshold:g})")):
            img = img.copy()
            cv2.rectangle(img, (0, 0), (img.shape[1], 24), (30, 30, 30), -1)
            cv2.putText(img, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            panels.append(img)
        legend = np.full((26, ds.width, 3), 252, np.uint8)
        x = 8
        for ci, n in enumerate(ds.class_names):
            cv2.rectangle(legend, (x, 7), (x + 14, 21), colours[ci + 1], -1)
            cv2.putText(legend, n, (x + 20, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
            x += 30 + 10 * len(n)
        path = out_dir / f"sample_{ds.images[i]['file_name']}"
        cv2.imwrite(str(path), np.concatenate(panels + [legend], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 88])
        files.append(path.name)
    return files


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f3(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_report(path, R, cfg, smoke):
    names = R["class_names"]
    s, ev = R["run"], R["evaluation"]
    L = []
    add = L.append
    add("# Instance and semantic segmentation (week 5)")
    add("")
    add(f"Generated by `tools/run_segment.py` on {R['generated']}, seed {R['seed']}, {R['device'].get('device', 'cpu')}"
        + (" (**SMOKE RUN on a small subset: the numbers mean nothing**)" if smoke else "")
        + f". Stage time {R['seconds'] / 60:.1f} minutes. Figures: `tools/plot_segment.py`.")
    add("")
    add("One network, the multi-task WasteYOLO-R18 (`wsc/models/detection.py`): the detector of week 5 plus a "
        "prototype branch (32 prototype masks at a quarter of the input; an object's mask is the sigmoid of its "
        "coefficients times the prototypes, cut to its box) and a semantic head (background + 4 classes per pixel). "
        "Losses in `wsc/train/detection_losses.py` (`SegmentationLoss`), trainer in `wsc/train/segmenter.py`. "
        "The kept epoch maximises the mean of validation mask mAP@0.5:0.95 and mIoU; the test frames are evaluated once.")
    add("")
    d = R["data"]
    add("## 1. Data")
    add("")
    add(md_table(["split", "frames", "objects"] + names,
                 [[sp, d[sp]["frames"], d[sp]["objects"]] + d[sp]["objects_per_class"] for sp in ("train", "val", "test")]))
    add("")
    add("ZeroWaste-f frames (960x540 after preparation), shrunk to 640x360 in a 640x384 canvas; masks are compared "
        "at 640x360. Boxes were recomputed from the polygons by the preparation stage (dataset card 4.5). Training "
        "augmentation as for the detectors, applied to frames, boxes and both kinds of masks with the same map.")
    add("")
    add("## 2. Training")
    add("")
    add(md_table(["parameters", "batch", "lr", "epochs run", "epoch kept", "val mask mAP@0.5:0.95", "val mIoU",
                  "train min", "img/s", "peak GPU MiB"],
                 [[f"{s['parameters']:,}", s["config"]["batch_size"], s["config"]["lr"],
                   f"{s['epochs_run']} of {s['config']['epochs']}" + (" (early stop)" if s["stopped_early"] else ""),
                   s["best"]["epoch"], f3(s["best"]["mask_map50_95"]), f3(s["best"]["miou"]), s["train_minutes"],
                   s["images_per_second_mean"], s["peak_gpu_memory_reserved_mib"]]]))
    add("")
    add("![training curves](segment_curves.png)")
    add("")
    add("## 3. Results")
    add("")
    rows = []
    for sp in ("val", "test"):
        e = ev[sp]
        rows.append([sp, f3(e["box"]["map50"]), f3(e["box"]["map50_95"]), f3(e["mask"]["map50"]), f3(e["mask"]["map50_95"]),
                     f3(e["semantic"]["miou_classes"]), f3(e["semantic"]["miou_with_background"]),
                     f3(e["semantic"]["mdice_classes"]), f3(e["semantic"]["pixel_accuracy"])])
    add(md_table(["split", "box mAP@0.5", "box mAP@0.5:0.95", "mask mAP@0.5", "mask mAP@0.5:0.95",
                  "mIoU (4 classes)", "mIoU (with background)", "mean Dice (4 classes)", "pixel accuracy"], rows))
    add("")
    t = ev["test"]
    add("Per class, test:")
    add("")
    add(md_table(["class", "test objects", "box AP@0.5", "mask AP@0.5", "mask AP@0.5:0.95", "IoU", "Dice"],
                 [[n, d["test"]["objects_per_class"][c], f3(t["box"]["ap50_per_class"][c]), f3(t["mask"]["ap50_per_class"][c]),
                   f3(t["mask"]["ap50_95_per_class"][c]), f3(t["semantic"]["iou"][c + 1]), f3(t["semantic"]["dice"][c + 1])]
                  for c, n in enumerate(names)] + [["background", "", "", "", "", f3(t["semantic"]["iou"][0]),
                                                    f3(t["semantic"]["dice"][0])]]))
    add("")
    add("There is no published reference for this model on this split at hand, so `docs/DESIGN.md` section 8 set "
        "no target for mIoU before this run; these numbers are the reference for later work.")
    add("")
    add("![per-class IoU and AP](segment_per_class.png)")
    add("")
    add("![semantic confusion](segment_confusion.png)")
    add("")
    p = R["area_purity"]
    add("## 4. Area purity")
    add("")
    add(f"Target stream **{p['target']}** ({', '.join(p['target_classes'])}). Per test frame: target pixels / object "
        f"pixels of the semantic map, against the same formula on the annotated mask, over the {p['frames']} frames "
        f"that contain objects in both. Mean absolute error **{p['mae_points']:.1f} percentage points** "
        f"(median {p['median_points']:.1f}, 95th percentile {p['p95_points']:.1f}, bias {p['bias_points']:+.1f}).")
    add("")
    add("Area purity counts pixels, so a large flat piece of cardboard outweighs many small items; like count purity "
        "it is an image-based proxy and says nothing about the mass of the stream.")
    add("")
    add("![area purity](segment_purity.png)")
    add("")
    add("## 5. Speed")
    add("")
    add(md_table(["precision", "ms per frame (median)", "95th percentile", "frames per second"],
                 [[k, f"{v['ms_median']:.1f}", f"{v['ms_p95']:.1f}", f"{v['fps']:.0f}"] for k, v in R["speed"].items()]))
    add("")
    add("All three heads plus box decoding and the semantic argmax, one 640x384 frame at a time (mask assembly for "
        "the detections not included).")
    add("")
    add("## 6. Examples")
    add("")
    for f in R["samples"]:
        add(f"![{f}]({f})")
        add("")
    add("## 7. Limits")
    add("")
    add("- One paper-sorting line; the test frames come from the same place as the training frames.")
    counts = d["test"]["objects_per_class"]
    rarest, commonest = int(np.argmin(counts)), int(np.argmax(counts))
    add(f"- `{names[rarest]}` has {counts[rarest]} test object{'' if counts[rarest] == 1 else 's'}; its AP and IoU "
        f"are far less certain than those of `{names[commonest]}` ({counts[commonest]}).")
    add("- One training run; GPU training is not bit-for-bit repeatable.")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "segment.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    streams = yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    dirs = {"report": REPO / "reports" / f"segment{suffix}", "exp": REPO / "experiments" / f"segment{suffix}",
            "models": REPO / "models" / f"segment{suffix}"}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    device, device_info = setup_cuda()
    if device.type != "cuda" and not args.smoke:
        log("ERROR: no CUDA GPU available. Run with --smoke to test the code.")
        return 1
    log(f"device: {device_info}")
    limits = {"train": 64, "val": 24, "test": 24} if args.smoke else {"train": 0, "val": 0, "test": 0}
    width = int(cfg["data"]["width"])

    def load(split):
        return SegmentationSet(PROCESSED / f"{split}.json", PROCESSED / "images" / split, PROCESSED / "sem_seg" / split,
                               width, limits[split], seed)

    sets = {"train": load("train"), "val": load("val")}
    names = sets["train"].class_names
    nc = len(names)
    rc = {**cfg["model"], "seed": seed, "num_classes": nc, "threads": int(cfg["data"]["threads"])}
    if args.smoke:
        rc.update({"epochs": 2, "eval_every": 1, "eval_last": 2, "warmup_epochs": 1, "patience": 99})

    run_dir, ckpt_dir = dirs["exp"] / RUN, dirs["models"] / RUN
    if (run_dir / "config.json").exists() and read_json(run_dir / "config.json") != to_jsonable(rc):
        log("configuration changed since the last attempt; starting the run again")
        shutil.rmtree(run_dir)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    if (run_dir / "run.json").exists() and (ckpt_dir / "best.pt").exists():
        summary = read_json(run_dir / "run.json")
        log("finished earlier, not trained again")
    else:
        write_json(run_dir / "config.json", rc)
        seed_everything(seed)
        model, info = build(nc)
        model = model.to(device)
        log(f"{RUN}: {count_parameters(model):,} parameters, ImageNet backbone ({info['tensors_copied']} tensors), "
            f"{len(sets['train'])} training frames")
        summary = train_segmenter(model, sets, rc, run_dir, ckpt_dir, device, log=lambda m: log(f"{RUN}: {m}"))
        summary["imagenet_backbone"] = info
        write_json(run_dir / "run.json", summary)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sets["test"] = load("test")
    model, _ = build(nc, pretrained=False)
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    target = streams["default_target"]["zerowaste_f"]
    target_labels = [c + 1 for c in stream_class_ids(streams["streams"]["zerowaste_f"], names, target)]
    rng = np.random.default_rng(seed)
    keep = tuple(sorted(rng.choice(len(sets["test"]), min(int(cfg["samples"]), len(sets["test"])), replace=False).tolist()))
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "device": device_info, "class_names": names, "run": summary, "evaluation": {}}
    for split in ("val", "test"):
        res = predict_segmentation(model, sets[split], device, rc, target_labels=target_labels,
                                   keep=keep if split == "test" else ())
        m = evaluate_segmentation(res, sets[split], nc, int(rc["max_det"]))
        R["evaluation"][split] = {"box": strip(m["box"]), "mask": strip(m["mask"]), "semantic": m["semantic"],
                                  "confusion": res["confusion"].tolist()}
        log(f"   {split}: box mAP@0.5 {m['box']['map50']:.3f}, mask mAP@0.5 {m['mask']['map50']:.3f}, "
            f"mask mAP@0.5:0.95 {m['mask']['map50_95']:.3f}, mIoU {m['semantic']['miou_classes']:.3f}")
        if split == "test":
            pur = np.array([p for p in res["purity"] if not (np.isnan(p[0]) or np.isnan(p[1]))]).reshape(-1, 2)
            err = 100 * np.abs(pur[:, 0] - pur[:, 1]) if len(pur) else np.array([np.nan])
            R["area_purity"] = {"target": target, "target_classes": streams["streams"]["zerowaste_f"][target],
                                "frames": int(len(pur)), "mae_points": float(np.mean(err)),
                                "median_points": float(np.median(err)), "p95_points": float(np.percentile(err, 95)),
                                "bias_points": float(100 * np.mean(pur[:, 0] - pur[:, 1])) if len(pur) else float("nan"),
                                "pairs": pur.tolist()}
            R["samples"] = draw_samples(sets["test"], res["kept"], dirs["report"], 0.4)
    R["speed"] = speed(model, sets["val"], device, int(cfg["speed"]["frames"]))
    R["data"] = {}
    for split, ds in sets.items():
        counts = np.bincount(np.concatenate(ds.classes) if len(ds.classes) else np.zeros(0, int), minlength=nc)
        R["data"][split] = {"frames": len(ds), "objects": int(counts.sum()), "objects_per_class": counts.tolist()}
    write_json(dirs["models"] / "selected.json", {
        "run": RUN, "weights": f"{RUN}/best.pt", "config": rc, "class_names": names, "canvas": list(sets["val"].canvas),
        "frame_size": list(sets["val"].frame_size), "val": summary["best"],
        "chosen_by": "best validation mean of mask mAP@0.5:0.95 and mIoU"})
    R["seconds"] = round(time.time() - t_start, 1)
    write_json(dirs["report"] / "results.json", R)
    write_report(dirs["report"] / "SEGMENT_REPORT.md", R, cfg, args.smoke)
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {dirs['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
