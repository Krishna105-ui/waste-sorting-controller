#!/usr/bin/env python3
"""Stage "active": what corrected crops of the detector's uncertain detections are worth (experiment A-01).

    python tools/run_active.py            # full run (about 20 min on the GPU)
    python tools/run_active.py --smoke    # smoke models, 60 pool frames, 1 epoch; *_smoke folders

1. The pool: the validation scenes (the detector never trained on them), without the objects shared with test.
   The deployed detector runs on every pool frame at the queue's low score (configs/active.yaml). An UNCERTAIN
   detection scores at least that but below its class threshold: the ones the review queue would save.
2. The operator is SIMULATED by the annotations: a detection overlapping an annotated object (IoU >= 0.5) gets that
   object's class. No real operator labelled anything here, and every output says so.
3. Conditions, each a fine-tuning of the selected GoogLeNet (stage "classify") for the same epochs, the last epoch kept:
     A  training crops only                         (the effect of the extra training itself)
     B  + one crop per uncertain object, corrected  (active learning)
     C  + as many objects drawn at random           (the same budget without the detector's uncertainty)
     D  + the operator's own crops in data/verified (only when there are enough, never from a test scene)
   Two seeds each. Test macro-F1 per crop with 95% intervals over whole objects; paired differences B - A, B - C.
"""
from __future__ import annotations

import argparse
import json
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

from wsc.app.pipeline import Detector  # noqa: E402
from wsc.core import read_json, to_jsonable, write_json  # noqa: E402
from wsc.dashboard.explain import object_crops  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.evaluation.classification import evaluate_probabilities, paired_bootstrap_by_group  # noqa: E402
from wsc.explain.gradcam import classifier_spec, load_classifier  # noqa: E402
from wsc.quality_control import review as RV  # noqa: E402
from wsc.train.classifier import predict_logits, softmax, train_classifier  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402

PROCESSED = REPO / "data" / "processed" / "sortwaste"
T0 = time.time()


def log(message):
    print(f"[active {(time.time() - T0) / 60:5.1f} min] {message}", flush=True)


class Joined:
    """Rows of a memory-mapped array followed by extra in-memory rows, indexable like one array (sorted indices)."""

    def __init__(self, base, keep, extra):
        self.base, self.keep, self.extra = base, np.asarray(keep), extra

    def __len__(self):
        return len(self.keep) + len(self.extra)

    def __getitem__(self, idx):
        idx = np.arange(len(self))[idx] if isinstance(idx, slice) else np.asarray(idx)
        n = len(self.keep)
        parts = [np.asarray(self.base[self.keep[idx[idx < n]]])] if np.any(idx < n) else []
        if np.any(idx >= n):
            parts.append(self.extra[idx[idx >= n] - n])
        return np.concatenate(parts) if len(parts) > 1 else parts[0]


def iou_matrix(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


# --------------------------------------------------------------------------- #
# 1-2. Pool detections, labelled by the annotations
# --------------------------------------------------------------------------- #
def pool_detections(cfg, names, device, suffix, smoke, seed):
    exp = cfg["experiment"]
    val, test = read_json(PROCESSED / "val.json"), read_json(PROCESSED / "test.json")
    cat = {c["id"]: names.index(c["name"]) for c in val["categories"]}
    vid = {im["id"]: im["video"] for im in test["images"]}
    test_objects = {f"{vid[a['image_id']]}:{a['track_id']}" for a in test["annotations"]}
    by_image = {}
    for a in val["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    images = val["images"]
    if smoke:
        images = sorted(np.random.default_rng(seed).permutation(len(images))[:60].tolist())
        images = [val["images"][i] for i in images]
    detect_dir = REPO / "models" / f"detect{suffix}"
    if smoke and (REPO / "models" / "detect" / "selected.json").exists():
        # the smoke detector (40 training images) finds nothing, which would leave the pool code untested
        detect_dir, suffix = REPO / "models" / "detect", ""
    low = float(cfg["queue"]["low"])
    det = Detector(device, detect_dir, precision="fp32", score_threshold=low)
    qc = REPO / "models" / f"qc{suffix}" / "selected.json"
    thr = (np.asarray(read_json(qc)["thresholds"], np.float64) if qc.exists()
           else np.full(len(names), float(read_json(detect_dir / "selected.json")["score_threshold"])))
    rows, shared = [], 0
    for im in images:
        frame = cv2.imread(str(PROCESSED / "images" / "val" / im["file_name"]))
        boxes, scores, classes = det(frame)
        gts = by_image.get(im["id"], [])
        gt_boxes = np.array([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in gts)], np.float64).reshape(-1, 4)
        iou = iou_matrix(np.asarray(boxes, np.float64), gt_boxes) if len(boxes) and len(gt_boxes) else np.zeros((len(boxes), 0))
        for j in range(len(boxes)):
            m = int(iou[j].argmax()) if iou.shape[1] else -1
            matched = m >= 0 and iou[j, m] >= float(exp["match_iou"])
            obj = f"{im['video']}:{gts[m]['track_id']}" if matched else None
            if obj in test_objects:
                shared += 1
                continue
            rows.append({"file": im["file_name"], "box": boxes[j].tolist(), "score": float(scores[j]),
                         "detector_class": int(classes[j]), "uncertain": bool(scores[j] < thr[int(classes[j])]),
                         "object": obj, "label": cat[gts[m]["category_id"]] if matched else None})
    return rows, {"frames": len(images), "detections": len(rows), "dropped_shared_with_test": shared, "low": low,
                  "thresholds": thr.tolist()}


def choose(rows, seed):
    """B: one crop per uncertain matched object, its lowest score. C: as many objects at random, a random detection."""
    unc = {}
    for i, r in enumerate(rows):
        if r["uncertain"] and r["object"] is not None and (r["object"] not in unc or r["score"] < rows[unc[r["object"]]]["score"]):
            unc[r["object"]] = i
    by_obj = {}
    for i, r in enumerate(rows):
        if r["object"] is not None:
            by_obj.setdefault(r["object"], []).append(i)
    rng = np.random.default_rng(seed)
    objs = sorted(by_obj)
    pick = rng.permutation(len(objs))[:len(unc)]
    rand = [int(rng.choice(by_obj[objs[k]])) for k in sorted(pick)]
    return sorted(unc.values()), rand


def cut(rows, index, size=128):
    if not index:
        return np.zeros((0, size, size, 3), np.uint8), np.zeros(0, np.int64)
    crops = []
    for file in sorted({rows[i]["file"] for i in index}):
        frame = cv2.imread(str(PROCESSED / "images" / "val" / file))
        mine = [i for i in index if rows[i]["file"] == file]
        c, kept = object_crops(frame, [rows[i]["box"] for i in mine])
        if len(kept) != len(mine):
            raise RuntimeError(f"{file}: a pool box gave no crop")
        crops += [(i, x) for i, x in zip(mine, c)]
    crops.sort(key=lambda t: index.index(t[0]))
    return np.stack([x for _i, x in crops]), np.array([rows[i]["label"] for i in index], np.int64)


# --------------------------------------------------------------------------- #
# 3. Fine-tuning
# --------------------------------------------------------------------------- #
def fine_tune(name, spec, train, val, extra, cfg, seed, dirs, device, smoke):
    run_dir, ckpt_dir = dirs["exp"] / name, dirs["models"] / name
    ft = cfg["experiment"]["fine_tune"]
    rc = dict(spec["config"])
    rc.update(lr=float(ft["lr"]), epochs=int(cfg["experiment"]["smoke_epochs"] if smoke else ft["epochs"]),
              warmup_epochs=float(ft["warmup_epochs"]), seed=int(seed), extra_crops=int(len(extra[1])))
    final = ckpt_dir / "final.pt"
    if final.exists() and (run_dir / "config.json").exists() and read_json(run_dir / "config.json") == to_jsonable(rc):
        log(f"{name}: trained earlier, not trained again")
    else:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        write_json(run_dir / "config.json", rc)
        seed_everything(int(seed))
        model = load_classifier(spec, device)                       # the selected weights, not ImageNet
        x = Joined(train["images"], train["index"], extra[0])
        y = np.concatenate([train["labels"], extra[1]])
        probe = np.sort(np.random.default_rng(seed).choice(len(y), min(300 if smoke else 3384, len(y)), replace=False))
        data = {"train": (x, y), "val": (val["x"], val["labels"]), "probe": probe}
        log(f"{name}: {len(train['labels']):,} training crops + {len(extra[1])} added, {rc['epochs']} epochs at lr {rc['lr']}")
        summary = train_classifier(model, data, rc, run_dir, ckpt_dir, device, log=lambda m: log(f"{name}: {m}"))
        torch.save({"model": model.state_dict(), "epoch": rc["epochs"]}, final)   # the LAST epoch (see the docstring)
        (ckpt_dir / "best.pt").unlink(missing_ok=True)              # chosen on a validation split that is now training data
        write_json(run_dir / "run.json", summary)
        del model
    model = load_classifier({**spec, "weights": final}, device)
    return model


def probabilities(model, test, size, device):
    return softmax(predict_logits(model, test["x"], size, device).astype(np.float64))


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def f3(v):
    return "n/a" if v is None else f"{v:+.3f}" if isinstance(v, float) and v < 0 else f"{v:.3f}"


def write_report(path, R):
    P, add = R["pool"], []
    add.append("# Active learning (stage `active`, A-01)\n")
    add.append("Generated by `tools/run_active.py` from `configs/active.yaml`" + (" (**smoke run**)" if R["smoke"] else "") + ".\n")
    add.append("> **The operator is simulated.** No person labelled these crops: an uncertain detection takes the class of the "
               "annotated object it overlaps (IoU >= 0.5). Real operator labels from the dashboard's Review page are a "
               "separate condition (D) and are used only when there are enough of them.\n")
    add.append("## 1. The review queue on the validation scenes\n")
    add.append(f"The deployed detector on {P['frames']} validation frames, decoding down to a score of {P['low']}: "
               f"{P['detections']:,} detections ({P['dropped_shared_with_test']} on objects shared with test were removed). "
               f"{P['uncertain']:,} are uncertain (below the counting threshold); {P['uncertain_unmatched']:,} of them overlap no "
               f"annotated object (an operator would mark them \"not waste\"). Of the uncertain detections that do, the "
               f"detector's class is wrong for {100 * P['uncertain_wrong_class']:.1f}% (counted detections: "
               f"{100 * P['counted_wrong_class']:.1f}%). One crop per object: **{R['budget']} objects** for condition B, as "
               "many drawn at random for C.\n")
    add.append(md_table(["class", "B: uncertain objects", "C: random objects"],
                        [[f"`{n}`", b, c] for n, b, c in zip(R["class_names"], R["added_per_class"]["B"], R["added_per_class"]["C"])]) + "\n")
    add.append("## 2. Test macro-F1 after fine-tuning\n")
    add.append(f"Each condition fine-tunes the selected GoogLeNet ({R['classifier_run']}) for "
               f"{R['epochs']} epochs at lr {R['lr']} and keeps the last epoch; {R['seeds']} seeds. The test split is the "
               "same for all; 95% intervals resample whole objects.\n")
    rows = [["before (the selected model)", "", f"{R['before']['per_crop']['macro_f1']:.3f}",
             f"{R['before']['per_crop']['ci95']['macro_f1'][0]:.3f} to {R['before']['per_crop']['ci95']['macro_f1'][1]:.3f}"]]
    for c in R["conditions"]:
        for s, res in zip(R["seed_values"], R["results"][c]):
            ci = res["per_crop"]["ci95"]["macro_f1"]
            rows.append([R["condition_text"][c], s, f"{res['per_crop']['macro_f1']:.3f}", f"{ci[0]:.3f} to {ci[1]:.3f}"])
    add.append(md_table(["condition", "seed", "test macro-F1", "95% interval"], rows) + "\n")
    rows = []
    for key, text in (("B_minus_A", "B - A (corrected uncertain crops vs no crops)"), ("B_minus_C", "B - C (uncertain vs random, same budget)"),
                      ("C_minus_A", "C - A (random crops vs no crops)"), ("D_minus_A", "D - A (operator crops vs no crops)")):
        for s, d in zip(R["seed_values"], R["paired"].get(key, [])):
            rows.append([text, s, f"{d['macro_f1']['difference']:+.3f}", f"{d['macro_f1']['ci'][0]:+.3f} to {d['macro_f1']['ci'][1]:+.3f}"])
    add.append(md_table(["paired difference", "seed", "macro-F1", "95% interval"], rows) + "\n")
    add.append(md_table(["class"] + [R["condition_text"][c].split(":")[0] for c in R["conditions"]] + ["before"],
                        [[f"`{n}`"] + [f"{R['recall_mean'][c][k]:.3f}" for c in R["conditions"]] + [f"{R['before']['per_crop']['recall'][k]:.3f}"]
                         for k, n in enumerate(R["class_names"])]) + "\n")
    add.append("Recall per class on the test crops (mean over the seeds).\n")
    add.append("## 3. Reading\n")
    add.extend(R["reading"])
    if R["operator"]["refused"]:
        add.append(f"\n{R['operator']['refused']} operator crops were refused (from a test scene, or their file was missing).")
    path.write_text("\n".join(add) + "\n", encoding="utf-8")


def readings(R):
    out = []
    for key, text in (("B_minus_A", "the corrected uncertain crops against no added crops"),
                      ("B_minus_C", "uncertain against random crops of the same budget")):
        ds = R["paired"][key]
        above = all(d["macro_f1"]["ci"][0] > 0 for d in ds)
        below = all(d["macro_f1"]["ci"][1] < 0 for d in ds)
        verdict = ("better in every seed (every interval above zero)" if above else
                   "worse in every seed (every interval below zero)" if below else "not distinguishable (an interval includes zero)")
        out.append(f"- {text[0].upper() + text[1:]}: " + ", ".join(f"{d['macro_f1']['difference']:+.3f}" for d in ds) + f" - {verdict}.")
    out.append("- Simulated operator: the labels are the annotations, so this measures what perfectly corrected crops are worth. "
               "A real operator makes mistakes and labels fewer crops; condition D measures that once the Review page has been used.")
    out.append("- The learner is the crop classifier (behind the unknown-object check and the explanations), not the detector: "
               "a corrected crop is a class label, while retraining the detector needs boxes on whole frames.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="smoke models, 60 pool frames, 1 epoch")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    cfg = yaml.safe_load((REPO / "configs" / "active.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    dirs = {"exp": REPO / "experiments" / f"active{suffix}", "models": REPO / "models" / f"active{suffix}",
            "report": REPO / "reports" / f"active{suffix}"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    device, device_info = setup_cuda()
    spec = classifier_spec("googlenet_imagenet", suffix)
    names, size = spec["class_names"], int(spec["input_size"])

    rows, pool = pool_detections(cfg, names, device, suffix, args.smoke, seed)
    unc = [r for r in rows if r["uncertain"]]
    counted = [r for r in rows if not r["uncertain"] and r["label"] is not None]
    pool.update(uncertain=len(unc), uncertain_unmatched=sum(r["label"] is None for r in unc),
                uncertain_wrong_class=float(np.mean([r["detector_class"] != r["label"] for r in unc if r["label"] is not None]) if unc else 0.0),
                counted_wrong_class=float(np.mean([r["detector_class"] != r["label"] for r in counted])) if counted else 0.0)
    b_idx, c_idx = choose(rows, seed)
    log(f"pool: {pool['detections']:,} detections, {pool['uncertain']:,} uncertain; budget {len(b_idx)} objects")
    extra = {"A": (np.zeros((0, size, size, 3), np.uint8), np.zeros(0, np.int64)), "B": cut(rows, b_idx), "C": cut(rows, c_idx)}
    op_crops, op_labels, op_rows, op_refused = RV.load_verified(names)
    conditions = ["A", "B", "C"]
    if len(op_labels) >= int(cfg["experiment"]["min_operator_crops"]):
        extra["D"] = (op_crops, op_labels)
        conditions.append("D")
    limits = {"train": 1200, "val": 400, "test": 400} if args.smoke else {"train": 0, "val": 0, "test": 0}
    split = {s: crop_data.load_split(s, limit=limits[s], seed=seed) for s in ("train", "val", "test")}
    for s in ("val", "test"):
        d = split[s]
        d["x"] = d["images"] if len(d["index"]) == len(d["images"]) else np.ascontiguousarray(d["images"][d["index"]])
    test = split["test"]
    n_cls, n_boot = len(names), int(cfg["experiment"]["bootstrap"])

    before = load_classifier(spec, device)
    p_before = probabilities(before, test, size, device)
    del before
    seeds = [seed + k for k in range(int(cfg["experiment"]["seeds"]))]
    probs = {c: [] for c in conditions}
    for c in conditions:
        for s in seeds:
            model = fine_tune(f"{c}_seed{s}", spec, split["train"], split["val"], extra[c], cfg, s, dirs, device, args.smoke)
            probs[c].append(probabilities(model, test, size, device))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    y, groups = test["labels"], test["objects"]
    results = {c: [evaluate_probabilities(p, y, groups, n_cls, n_boot, seed) for p in probs[c]] for c in conditions}
    paired = {}
    for a, b in (("B", "A"), ("B", "C"), ("C", "A"), ("D", "A")):
        if a in probs and b in probs:
            paired[f"{a}_minus_{b}"] = [paired_bootstrap_by_group(y, pa.argmax(1), pb.argmax(1), groups, n_cls, n_boot, seed)
                                        for pa, pb in zip(probs[a], probs[b])]
    ft = cfg["experiment"]["fine_tune"]
    R = {"smoke": args.smoke, "config": cfg, "class_names": names, "device": device_info, "classifier_run": spec["run"],
         "simulated_operator": True, "pool": pool, "budget": len(b_idx), "conditions": conditions,
         "condition_text": {"A": "A: training crops only", "B": "B: + uncertain, corrected", "C": "C: + random, same budget",
                            "D": "D: + operator crops"},
         "added_per_class": {k: np.bincount(extra[k][1], minlength=n_cls).tolist() for k in ("B", "C")},
         "epochs": int(cfg["experiment"]["smoke_epochs"] if args.smoke else ft["epochs"]), "lr": float(ft["lr"]),
         "seeds": len(seeds), "seed_values": seeds, "before": evaluate_probabilities(p_before, y, groups, n_cls, n_boot, seed),
         "results": results, "paired": paired,
         "recall_mean": {c: np.mean([r["per_crop"]["recall"] for r in results[c]], axis=0).tolist() for c in conditions},
         "operator": {"usable": int(len(op_labels)), "refused": len(op_refused), "used": "D" in conditions},
         "minutes": round((time.time() - T0) / 60, 1)}
    R["reading"] = readings(R)
    write_json(dirs["report"] / "results.json", to_jsonable(R))
    (dirs["exp"] / "pool_rows.json").write_text(json.dumps({"rows": rows, "B": b_idx, "C": c_idx}), encoding="utf-8")
    write_report(dirs["report"] / "ACTIVE_REPORT.md", R)
    log(f"done in {R['minutes']} min -> {dirs['report'] / 'ACTIVE_REPORT.md'}")


if __name__ == "__main__":
    main()
