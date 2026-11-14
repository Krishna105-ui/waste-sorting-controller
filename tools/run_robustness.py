#!/usr/bin/env python3
"""Stage "robustness": week 8. How the selected models hold up outside clean test conditions.

    1. The selected detector on the SortWaste test frames, clean and under eight corruptions
       (brightness, blur, noise, JPEG; configs/robustness.yaml): mAP@0.5 and mAP@0.5:0.95
    2. The selected classifier on the SortWaste test crops under the same corruptions: macro-F1
    3. Cross-dataset: the SortWaste detector on the ZeroWaste-f test frames (another plant, another
       line), classes folded into the coarse streams both datasets share (dataset card 5.6), against
       the same folding on its own test frames
    4. Error analysis of the detector on the clean test frames, at the score threshold the stage
       "detect" chose on validation: recall by object size, which class each object is taken for,
       detections on nothing, and drawings of the frames with the most missed objects

Test splits only; nothing is chosen or tuned here. Needs the stages detect and classify.

    python tools/run_robustness.py           # about 10 minutes on the GPU
    python tools/run_robustness.py --smoke   # a few frames and crops, the smoke-run models
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_detect  # noqa: E402
from wsc.core import read_json, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.data.detection import DetectionSet  # noqa: E402
from wsc.evaluation.classification import evaluate  # noqa: E402
from wsc.evaluation.detection import evaluate_detections  # noqa: E402
from wsc.evaluation.robustness import (SIZE_NAMES, corrupt, location_confusion, match_frame,  # noqa: E402
                                       recall_by_size)
from wsc.models.classifiers import build_classifier  # noqa: E402
from wsc.train.classifier import predict_logits  # noqa: E402
from wsc.train.detector import ground_truth, predict  # noqa: E402
from wsc.train.device import setup_cuda  # noqa: E402

SORTWASTE = REPO / "data" / "processed" / "sortwaste"
ZEROWASTE = REPO / "data" / "processed" / "zerowaste_f"
CONDITION_TITLE = {"brightness": "brightness x{}", "blur": "blur sigma {}", "noise": "noise sigma {}", "jpeg": "JPEG quality {}"}


def log(message):
    print(f"[robustness] {message}", flush=True)


class CorruptedSet(DetectionSet):
    """A DetectionSet whose frames are corrupted at full resolution, before they are shrunk."""

    def __init__(self, base, kind, level, seed):
        self.__dict__.update(base.__dict__)
        self.kind, self.level, self.seed = kind, level, seed

    def read(self, i):
        path = self.image_dir / self.images[i]["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        bgr = corrupt(bgr, self.kind, self.level, np.random.default_rng([self.seed, i]))
        if bgr.shape[1] != self.width:
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def conditions(cfg):
    out = [("none", 0, "clean")]
    for kind, levels in cfg["corruptions"].items():
        out += [(kind, level, CONDITION_TITLE[kind].format(level)) for level in levels]
    return out


def fold(items, mapping):
    """Map class ids through `mapping` (id -> coarse id or -1) and drop the -1s."""
    out = []
    for it in items:
        cls = np.asarray(it["classes"]).astype(int)
        new = np.array([mapping.get(int(c), -1) for c in cls], dtype=int)
        keep = new >= 0
        d = {"boxes": np.asarray(it["boxes"]).reshape(-1, 4)[keep], "classes": new[keep]}
        if "scores" in it:
            d["scores"] = np.asarray(it["scores"])[keep]
        out.append(d)
    return out


def coarse_maps(streams_cfg, names_sw, names_zw, wanted):
    sw = {names_sw.index(n): k for k, s in enumerate(wanted) for n in streams_cfg["streams"]["sortwaste"][s]}
    zw = {names_zw.index(n): k for k, s in enumerate(wanted) for n in streams_cfg["streams"]["zerowaste_f"][s]}
    return sw, zw


def draw_failures(ds, preds, gts, threshold, iou, n, out_dir):
    """The n test frames with the most missed objects: found objects green, missed red, detections
    on nothing (or of the wrong class) orange."""
    missed = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        found, _, _, _ = match_frame(p, g, threshold, iou)
        missed.append(int((~found).sum()))
    order = np.argsort(-np.asarray(missed), kind="stable")[:n]
    files = []
    for i in sorted(order.tolist()):
        found, db, dc, matched = match_frame(preds[i], gts[i], threshold, iou)
        img = cv2.imread(str(ds.image_dir / ds.images[i]["file_name"]), cv2.IMREAD_COLOR)
        for b, ok, c in zip(np.asarray(gts[i]["boxes"]).reshape(-1, 4), found, gts[i]["classes"]):
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (60, 170, 60) if ok else (40, 40, 220), 2)
            if not ok:
                cv2.putText(img, ds.class_names[int(c)], (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (40, 40, 220), 1, cv2.LINE_AA)
        for b, ok, c in zip(db, matched, dc):
            if ok:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 150, 255), 1)
            cv2.putText(img, ds.class_names[int(c)], (x1 + 2, min(img.shape[0] - 4, y2 + 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 150, 255), 1, cv2.LINE_AA)
        bar = np.full((26, img.shape[1], 3), 250, np.uint8)
        cv2.putText(bar, f"{ds.images[i]['file_name']}: green found, red missed ({missed[i]}), orange detection "
                         f"on nothing or wrong class (score >= {threshold})", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (40, 40, 40), 1, cv2.LINE_AA)
        name = f"failure_{Path(ds.images[i]['file_name']).stem}.jpg"
        cv2.imwrite(str(out_dir / name), np.vstack([bar, img]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        files.append({"file": name, "frame": ds.images[i]["file_name"], "missed": missed[i],
                      "objects": int(len(found))})
    return files


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f3(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_report(path, R, smoke):
    names = R["class_names"]
    L = []
    add = L.append
    add("# Robustness and error analysis (week 8)")
    add("")
    add(f"Generated by `tools/run_robustness.py` on {R['generated']}, seed {R['seed']}, {R['device']}"
        + (" (**SMOKE RUN: the numbers mean nothing**)" if smoke else "") + f". Stage time {R['seconds'] / 60:.1f} minutes. "
        "Figures: `tools/plot_robustness.py`.")
    add("")
    add(f"Models: the detector `{R['detector']['run']}` and the classifier `{R['classifier']['run']}`, both selected on "
        "validation by their stages. Everything here uses test splits only, and nothing is chosen from it.")
    add("")
    d = R["detector"]
    clean = d["conditions"][0]
    add("## 1. Detector under image corruptions")
    add("")
    add(f"SortWaste test frames ({d['frames']}). Each corruption is applied to the full 960x540 frame before it "
        "is shrunk for the detector; noise is drawn anew for every frame from a fixed seed.")
    add("")
    add(md_table(["condition", "mAP@0.5", "change", "mAP@0.5:0.95", "change"],
                 [[c["title"], f3(c["map50"]), f"{c['map50'] - clean['map50']:+.3f}", f3(c["map50_95"]),
                   f"{c['map50_95'] - clean['map50_95']:+.3f}"] for c in d["conditions"]]))
    add("")
    worst = min(d["conditions"][1:], key=lambda c: c["map50"])
    add(f"Largest loss: {worst['title']}, mAP@0.5 {clean['map50']:.3f} to {worst['map50']:.3f} "
        f"({100 * (worst['map50'] - clean['map50']) / max(clean['map50'], 1e-9):+.0f}%).")
    add("")
    c = R["classifier"]
    cclean = c["conditions"][0]
    add("## 2. Classifier under the same corruptions")
    add("")
    add(f"SortWaste test crops ({c['crops']}), corrupted at their own 128x128 resolution (so a blur of a given "
        "sigma is stronger here, relative to the object, than on the full frame).")
    add("")
    add(md_table(["condition", "macro-F1", "change", "accuracy"],
                 [[k["title"], f3(k["macro_f1"]), f"{k['macro_f1'] - cclean['macro_f1']:+.3f}", f3(k["accuracy"])]
                  for k in c["conditions"]]))
    add("")
    cworst = min(c["conditions"][1:], key=lambda k: k["macro_f1"])
    add(f"Largest loss: {cworst['title']}, macro-F1 {cclean['macro_f1']:.3f} to {cworst['macro_f1']:.3f}.")
    add("")
    add("![robustness](robustness_conditions.png)")
    add("")
    x = R["cross_dataset"]
    add("## 3. Another plant: the SortWaste detector on ZeroWaste-f")
    add("")
    add(f"The detector was trained on SortWaste only. Its 8 classes and ZeroWaste-f's 4 are folded into the coarse "
        f"streams both datasets share ({', '.join(x['streams'])}; dataset card 5.6); `ecal` has no ZeroWaste-f "
        "counterpart, so its detections and objects are left out. The same folding on SortWaste test frames gives "
        "the reference.")
    add("")
    add(md_table(["test frames", "frames", "coarse mAP@0.5", "coarse mAP@0.5:0.95"]
                 + [f"AP@0.5 {s}" for s in x["streams"]],
                 [[r["dataset"], r["frames"], f3(r["map50"]), f3(r["map50_95"])] + [f3(v) for v in r["ap50_per_stream"]]
                  for r in (x["sortwaste"], x["zerowaste_f"])]))
    add("")
    own, other = x["sortwaste"]["map50"], x["zerowaste_f"]["map50"]
    add("ZeroWaste-f films a paper-sorting line: different belt, camera, lighting and object mix. "
        + (f"The drop from {own:.3f} to {other:.3f} is what moving the detector to another line without new training "
           "data would cost, measured on one pair of plants." if other < own else
           f"The coarse mAP@0.5 does not drop ({own:.3f} on its own plant, {other:.3f} on the other); with three "
           "coarse classes and this many objects, that says little about other plants."))
    add("")
    e = R["errors"]
    add("## 4. Error analysis of the detector (clean test frames)")
    add("")
    add(f"At the score threshold the stage \"detect\" chose on validation for quality control ({e['score_threshold']}), "
        f"IoU {e['iou']}. An object counts as found when a detection of its class overlaps it.")
    add("")
    rs = e["recall_by_size"]
    add(md_table(["object size (frame pixels)", "objects", "found", "recall"],
                 [[f"{b} ({'< 32x32' if b == 'small' else '32x32 to 96x96' if b == 'medium' else '>= 96x96'})",
                   rs["objects"][k], rs["found"][k], f3(rs["recall"][k])] for k, b in enumerate(rs["buckets"])]))
    add("")
    cm = np.asarray(e["confusion"]["matrix"])
    add("Which class each annotated object is taken for (row: annotated class; columns: the class of the "
        "highest-scoring detection overlapping it, or missed), in % of the row:")
    add("")
    rows = []
    for i, n in enumerate(names):
        tot = max(1, cm[i].sum())
        rows.append([f"{n} ({cm[i].sum()})"] + [f"{100 * v / tot:.0f}" if v else "" for v in cm[i]])
    add(md_table(["annotated"] + names + ["missed"], rows))
    add("")
    fp = e["confusion"]["false_positives_per_class"]
    add("Detections that overlap no annotated object: " + ", ".join(f"{n} {fp[i]}" for i, n in enumerate(names))
        + f" ({sum(fp)} in {d['frames']} frames).")
    add("")
    add("Frames with the most missed objects (green: found; red: missed; orange: a detection on nothing or of the "
        "wrong class):")
    add("")
    for f in e["failure_frames"]:
        add(f"![{f['frame']}: {f['missed']} of {f['objects']} missed]({f['file']})")
        add("")
    add("## 5. Limits")
    add("")
    add("- The corruptions are synthetic and uniform over the frame; real faults (a dirty lens, glare on wet "
        "plastic, motion blur along the belt) are patchier.")
    add("- One cross-dataset pair, folded into three coarse classes; the result says how far one plant's detector "
        "carries to one other plant, not to plants in general.")
    add("- 13 objects appear in both the validation and the test split of SortWaste (dataset card 4.3).")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "robustness.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    streams_cfg = yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    out = REPO / "reports" / f"robustness{suffix}"
    (out / "data").mkdir(parents=True, exist_ok=True)
    detect_dir, classify_dir = REPO / "models" / f"detect{suffix}", REPO / "models" / f"classify{suffix}"
    for d, stage in ((detect_dir, "detect"), (classify_dir, "classify")):
        if not (d / "selected.json").exists():
            log(f"ERROR: no selected model in {d}: run 'train.bat {stage}' first")
            return 1
    device, device_info = setup_cuda()
    if device.type != "cuda" and not args.smoke:
        log("ERROR: no CUDA GPU available. Run with --smoke to test the code.")
        return 1
    limit = {"frames": 24, "crops": 300} if args.smoke else {"frames": 0, "crops": 0}
    conds = conditions(cfg)
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "device": device_info.get("device", device.type)}

    # 1 detector
    sel = read_json(detect_dir / "selected.json")
    rc = sel["config"]
    model = run_detect.load_best(sel["run"], rc, {"models": detect_dir}, device)
    base = DetectionSet(SORTWASTE / "test.json", SORTWASTE / "images" / "test", 640, limit["frames"], seed)
    names = base.class_names
    R["class_names"] = names
    gts = ground_truth(base)
    R["detector"] = {"run": sel["run"], "frames": len(base), "conditions": []}
    clean_preds = None
    for kind, level, title in conds:
        ds = base if kind == "none" else CorruptedSet(base, kind, level, seed)
        preds = predict(model, rc["kind"], ds, device, rc)
        m = evaluate_detections(preds, gts, len(names), max_detections=int(rc["max_det"]))
        R["detector"]["conditions"].append({"kind": kind, "level": level, "title": title, "map50": m["map50"],
                                            "map50_95": m["map50_95"], "ap50_per_class": m["ap50_per_class"]})
        if kind == "none":
            clean_preds = preds
        log(f"detector, {title}: mAP@0.5 {m['map50']:.3f}, mAP@0.5:0.95 {m['map50_95']:.3f}")

    # 3 cross-dataset (same detector)
    zw = DetectionSet(ZEROWASTE / "test.json", ZEROWASTE / "images" / "test", 640, limit["frames"], seed)
    wanted = list(cfg["cross_dataset_streams"])
    sw_map, zw_map = coarse_maps(streams_cfg, names, zw.class_names, wanted)
    zw_preds = predict(model, rc["kind"], zw, device, rc)
    R["cross_dataset"] = {"streams": wanted}
    for key, label, preds, ds, gmap in (("sortwaste", "SortWaste (own plant)", clean_preds, base, sw_map),
                                        ("zerowaste_f", "ZeroWaste-f (other plant)", zw_preds, zw, zw_map)):
        m = evaluate_detections(fold(preds, sw_map), fold(ground_truth(ds), gmap), len(wanted),
                                max_detections=int(rc["max_det"]))
        R["cross_dataset"][key] = {"dataset": label, "frames": len(ds), "map50": m["map50"], "map50_95": m["map50_95"],
                                   "ap50_per_stream": m["ap50_per_class"], "objects_per_stream": m["n_gt"]}
        log(f"cross-dataset, {label}: coarse mAP@0.5 {m['map50']:.3f}")

    # 4 error analysis on the clean frames
    thr, iou = float(sel["score_threshold"]), float(cfg["iou"])
    R["errors"] = {"score_threshold": thr, "iou": iou,
                   "recall_by_size": recall_by_size(clean_preds, gts, thr, iou),
                   "confusion": location_confusion(clean_preds, gts, len(names), thr, iou),
                   "failure_frames": draw_failures(base, clean_preds, gts, thr, iou, int(cfg["failure_frames"]), out)}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2 classifier
    csel = read_json(classify_dir / "selected.json")
    ccfg = read_json(REPO / "experiments" / f"classify{suffix}" / csel["run"] / "config.json")
    clf = build_classifier(ccfg["arch"], ccfg["num_classes"], pretrained=ccfg["pretrained"],
                           batch_norm=ccfg.get("batch_norm", True), dropout=ccfg.get("dropout"), init=ccfg.get("init", "he"))
    clf.load_state_dict(torch.load(classify_dir / csel["run"] / "best.pt", map_location="cpu", weights_only=True)["model"])
    clf = clf.to(device).eval()
    test = crop_data.load_split("test", limit=limit["crops"], seed=seed)
    x = test["images"] if len(test["index"]) == len(test["images"]) else np.ascontiguousarray(test["images"][test["index"]])
    R["classifier"] = {"run": csel["run"], "crops": int(len(x)), "conditions": []}
    for kind, level, title in conds:
        rng = np.random.default_rng([seed, 1])
        xs = x if kind == "none" else np.stack([corrupt(img, kind, level, rng) for img in x])
        pred = predict_logits(clf, xs, int(ccfg["input_size"]), device).argmax(1)
        ev = evaluate(test["labels"], pred, int(ccfg["num_classes"]))
        R["classifier"]["conditions"].append({"kind": kind, "level": level, "title": title, "macro_f1": ev["macro_f1"],
                                              "accuracy": ev["accuracy"], "f1_per_class": ev["f1"]})
        log(f"classifier, {title}: macro-F1 {ev['macro_f1']:.3f}")

    R["seconds"] = round(time.time() - t_start, 1)
    write_json(out / "results.json", R)
    write_report(out / "ROBUSTNESS_REPORT.md", R, args.smoke)
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
