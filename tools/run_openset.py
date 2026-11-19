#!/usr/bin/env python3
"""Stage "openset": an unknown-object check for the detector's boxes, and how far it can be trusted.

    python tools/run_openset.py            # full run (about 90 min on the GPU, most of it the 8 trainings)
    python tools/run_openset.py --smoke    # smoke classifiers, 2 left-out classes, 1 epoch; *_smoke folders

1. (d) Leave one class out: GoogLeNet trained 8 times, each without one SortWaste class (settings of the selected
   run). Four unknown scores (msp, energy, mahalanobis, knn) on its validation and test crops.
2. The score of the application: the best mean VALIDATION AUROC of step 1 (configs/openset.yaml).
3. The full classifier (the one "classify" selected): threshold at 5% false rejection of the known validation
   crops; false rejection on the test crops and on whole test objects (the application averages over a track).
4. TACO, test only: (a) SortWaste test against TACO unknowns, (b) TACO objects of known classes against TACO
   unknowns (same background), (c) SortWaste test against TACO known classes (background only). Whether the
   detector boxes the TACO objects at all.
5. The time the check adds per frame. models/openset/selected.json + stats.npz for the application; the report.
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(REPO / "tools"))

import download_weights  # noqa: E402
from wsc.core import read_json, to_jsonable, write_json  # noqa: E402
from wsc.dashboard.explain import object_crops  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.explain.gradcam import classifier_spec, load_classifier  # noqa: E402
from wsc.models.classifiers import build_classifier, load_imagenet_weights  # noqa: E402
from wsc.quality_control import openset as O  # noqa: E402
from wsc.train.classifier import train_classifier  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402


T0 = time.time()


def log(message):
    print(f"[openset {(time.time() - T0) / 60:5.1f} min] {message}", flush=True)


class Rows:
    """Rows `keep` of an array (a memory map stays on disk): what the trainer and the predictor index."""

    def __init__(self, array, keep):
        self.array, self.keep = array, np.asarray(keep)

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, idx):
        return self.array[self.keep[idx]]


def score_all(feats, logits, stats, k):
    return {kind: O.score(kind, feats, logits, stats, k) for kind in O.SCORES}


def evaluate_split(known, unknown, known_groups, unknown_groups, val_known, frr, n_boot, seed):
    """AUROC with its interval, and the rates at the validation threshold, for one score."""
    thr = O.threshold_for(val_known, frr)
    return {"auroc": O.auroc(known, unknown),
            "auroc_ci": O.bootstrap_auroc(known, unknown, known_groups, unknown_groups, n_boot, seed),
            "threshold": thr, "false_rejection": float(np.mean(known > thr)), "unknown_flagged": float(np.mean(unknown > thr)),
            "n_known": int(len(known)), "n_unknown": int(len(unknown))}


# --------------------------------------------------------------------------- #
# 1. Leave one class out
# --------------------------------------------------------------------------- #
def leave_one_out(c, spec, splits, cfg, dirs, device, seed, smoke):
    names = spec["class_names"]
    name = f"without_{names[c]}"
    run_dir, ckpt_dir = dirs["exp"] / name, dirs["models"] / "loco" / name
    keep_classes = [i for i in range(len(names)) if i != c]
    remap = np.full(len(names), -1)
    remap[keep_classes] = np.arange(len(keep_classes))
    tr, va = splits["train"], splits["val"]
    tr_keep, va_keep = np.flatnonzero(tr["labels"] != c), np.flatnonzero(va["labels"] != c)
    train_x, train_y = Rows(tr["images"], tr["index"][tr_keep]), remap[tr["labels"][tr_keep]]
    rc = dict(spec["config"])
    rc.update(num_classes=len(keep_classes), epochs=int(cfg["leave_one_out"]["smoke_epochs" if smoke else "epochs"]))
    done = (run_dir / "run.json").exists() and (ckpt_dir / "best.pt").exists() and read_json(run_dir / "run.json").get("status") == "finished"
    if done and read_json(run_dir / "config.json") == to_jsonable(rc):
        log(f"{name}: trained earlier, not trained again")
        summary = read_json(run_dir / "run.json")
    else:
        write_json(run_dir / "config.json", rc)
        seed_everything(int(rc["seed"]))
        model = build_classifier(rc["arch"], rc["num_classes"], pretrained=rc["pretrained"])
        load_imagenet_weights(model, download_weights.weight_path(rc["arch"]))
        model = model.to(device)
        rng = np.random.default_rng(seed)
        probe = np.sort(rng.choice(len(train_y), min(300 if smoke else 3384, len(train_y)), replace=False))
        data = {"train": (train_x, train_y), "val": (Rows(va["images"], va["index"][va_keep]), remap[va["labels"][va_keep]]),
                "probe": probe}
        log(f"{name}: GoogLeNet on {len(keep_classes)} classes, {len(train_y):,} training crops")
        summary = train_classifier(model, data, rc, run_dir, ckpt_dir, device, log=lambda m: log(f"{name}: {m}"))
        write_json(run_dir / "run.json", summary)
        del model
    model = build_classifier(rc["arch"], rc["num_classes"], pretrained=rc["pretrained"])
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    size = int(rc["input_size"])
    f_tr, _ = O.features_and_logits(model, Rows(tr["images"], tr["index"][tr_keep]), size, device)
    stats = O.fit(f_tr, train_y, len(keep_classes), float(cfg["ridge"]))
    out = {"held_out": names[c], "kept_epoch": summary.get("best", {}).get("epoch"),
           "val_macro_f1_known": summary.get("best", {}).get("val_macro_f1"), "scores": {}}
    saved = {}
    for split in ("val", "test"):
        d = splits[split]
        f, z = O.features_and_logits(model, Rows(d["images"], d["index"]), size, device)
        saved[split] = score_all(f, z, stats, int(cfg["knn_k"]))
    del model, stats, f_tr
    if device.type == "cuda":
        torch.cuda.empty_cache()
    va_unk, te = splits["val"]["labels"] == c, splits["test"]
    te_unk = te["labels"] == c
    for kind in O.SCORES:
        v, t = saved["val"][kind], saved["test"][kind]
        res = evaluate_split(t[~te_unk], t[te_unk], te["objects"][~te_unk], te["objects"][te_unk], v[~va_unk],
                             float(cfg["selection"]["false_rejection"]), int(cfg["bootstrap"]), seed + c)
        res["val_auroc"] = O.auroc(v[~va_unk], v[va_unk])
        out["scores"][kind] = res
    np.savez_compressed(run_dir / "scores.npz", **{f"{s}_{k}": saved[s][k] for s in saved for k in O.SCORES})
    log(f"{name}: val AUROC " + ", ".join(f"{k} {out['scores'][k]['val_auroc']:.3f}" for k in O.SCORES))
    return out


# --------------------------------------------------------------------------- #
# 4. TACO
# --------------------------------------------------------------------------- #
def taco_crops(cfg, names, smoke, seed, device, suffix):
    """Crops of the chosen TACO categories, cut as "prepare" cut the SortWaste crops, the photos they come from, and
    whether the detector boxes each object (any class, IoU >= cfg iou) at the application's threshold and at a lower
    one. The detector sees each photo as the application sees a frame (shrunk to 640 x 384). One photo in memory at a
    time: they are up to 24 MB each."""
    from wsc.app.pipeline import Detector
    t = cfg["taco"]
    root = (REPO / t["root"]).resolve()
    ann = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in ann["categories"]}
    wanted = {n: ("unknown", None) for n in t["unknown"]}
    wanted.update({n: ("known", names.index(k)) for n, k in t["known"].items()})
    per_image = {}
    for a in ann["annotations"]:
        name = cat[a["category_id"]]
        if name in wanted and min(a["bbox"][2], a["bbox"][3]) >= int(t["min_box_side"]):
            per_image.setdefault(a["image_id"], []).append((name, a["bbox"]))
    images = {im["id"]: im for im in ann["images"]}
    ids = sorted(per_image)
    if smoke:
        ids = sorted(np.random.default_rng(seed).permutation(ids)[:int(t["smoke_images"])].tolist())
    detect_dir = REPO / "models" / f"detect{suffix}"
    det = Detector(device, detect_dir, precision="fp32", score_threshold=float(cfg["coverage"]["low_threshold"]))
    qc = REPO / "models" / f"qc{suffix}" / "selected.json"
    app_thr = float(np.min(read_json(qc)["thresholds"])) if qc.exists() else float(read_json(detect_dir / "selected.json")["score_threshold"])
    need = float(cfg["coverage"]["iou"])
    rows, crops, used, skipped = [], [], 0, []
    for i in ids:
        im = images[i]
        img = cv2.imread(str(root / im["file_name"]))          # applies the EXIF orientation, as TACO's own loader does
        if img is None or img.shape[:2] != (im["height"], im["width"]):
            skipped.append(im["file_name"])
            continue
        used += 1
        boxes = [[x, y, x + w, y + h] for _n, (x, y, w, h) in per_image[i]]
        dboxes, dscores, _ = det(img)
        iou = box_iou(np.asarray(boxes, np.float64), dboxes) if len(dboxes) else np.zeros((len(boxes), 0))
        cut, kept = object_crops(img, boxes)
        for j, crop in zip(kept, cut):
            name = per_image[i][j][0]
            rows.append({"image": i, "category": name, "side": wanted[name][0], "class": wanted[name][1], "box": boxes[j],
                         "boxed_low": bool(iou.shape[1] and iou[j].max() >= need),
                         "boxed_app": bool(np.any(iou[j][dscores >= app_thr] >= need)) if iou.shape[1] else False})
            crops.append(crop)
    return rows, (np.stack(crops) if crops else np.zeros((0, 128, 128, 3), np.uint8)), used, skipped, app_thr


def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


# --------------------------------------------------------------------------- #
# 5. Time per frame
# --------------------------------------------------------------------------- #
def speed(device, model_dir, suffix, n_frames=100):
    """Milliseconds the check adds per frame on prepared test frames (detector boxes at the application's settings)."""
    from wsc.app.pipeline import Pipeline
    test = read_json(REPO / "data" / "processed" / "sortwaste" / "test.json")["images"][:n_frames]
    pipe = Pipeline(device, detect_dir=REPO / "models" / f"detect{suffix}", precision="fp32")
    check = O.UnknownCheck(device, model_dir)
    ms, objects = [], []
    for k, im in enumerate(test):
        frame = cv2.imread(str(REPO / "data" / "processed" / "sortwaste" / "images" / "test" / im["file_name"]))
        res = pipe.process(frame)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        crops, _ = object_crops(frame, res["boxes"])
        check.scores(crops)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if k >= 5:                                                  # the first frames include cuDNN's set-up
            ms.append(1000 * (time.perf_counter() - t0))
            objects.append(len(res["boxes"]))
    return {"frames": len(ms), "ms_median": float(np.median(ms)), "ms_p95": float(np.percentile(ms, 95)),
            "objects_per_frame_median": float(np.median(objects)), "device": device.type}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def f3(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def ci(r):
    return f"{f3(r['auroc'])} ({f3(r['auroc_ci'][0])} to {f3(r['auroc_ci'][1])})"


def write_report(path, R):
    sel, full, taco = R["selection"], R["full"], R["taco"]
    best = sel["score"]
    add = []
    add.append("# Unknown-object check (stage `openset`, O-01)\n")
    add.append("Generated by `tools/run_openset.py` from `configs/openset.yaml`" + (" (**smoke run**)" if R["smoke"] else "") + ".\n")
    add.append("The detector knows the 8 SortWaste classes and puts every box into one of them. The check cuts each box out "
               "as the training crops were cut, passes it through the GoogLeNet crop classifier and scores how unlike the "
               "training crops it is. **Flag only**: a flagged object is shown, counted and logged for inspection; purity "
               "and the alert rule do not change. Higher score = more unknown.\n")
    add.append("## 1. Held-out SortWaste classes (leave one class out, in-domain)\n")
    add.append("GoogLeNet trained 8 times with the selected run's settings, each time without one class. Its crops are the "
               "unknowns; the crops of the other 7 classes are the knowns. Same belt, same camera: no background shift. "
               "AUROC on the test crops, 95% interval from resampling whole objects.\n")
    rows = []
    for L in R["loco"]:
        rows.append([f"`{L['held_out']}`", f3(L["val_macro_f1_known"])] + [ci(L["scores"][k]) for k in O.SCORES])
    add.append(md_table(["left out", "val macro-F1 (7 known)"] + [f"{k} test AUROC" for k in O.SCORES], rows) + "\n")
    rows = [[k, f3(sel["mean_val_auroc"][k]), f3(sel["mean_test_auroc"][k]), f3(sel["mean_test_flagged"][k]),
             f3(sel["mean_test_false_rejection"][k])] for k in O.SCORES]
    add.append(md_table(["score", "mean val AUROC", "mean test AUROC", "left-out test crops flagged",
                         "known test crops rejected"], rows) + "\n")
    add.append(f"Rates at each run's own threshold (5% of its known validation crops rejected). **Chosen on validation: "
               f"`{best}`** (the rule of `configs/openset.yaml`; test and TACO took no part).\n")
    add.append("## 2. The application's check\n")
    add.append(f"The classifier selected by `classify` (all 8 classes), score `{best}`, threshold {full['threshold']:.4g} "
               f"(5% of the known validation crops above it). On the test split: {100 * full['test_false_rejection_crops']:.1f}% "
               f"of {full['test_crops']:,} crops and {100 * full['test_false_rejection_objects']:.1f}% of {full['test_objects']:,} "
               "objects (mean score over the object's crops, as the application averages over a track) are wrongly "
               "flagged. Per class:\n")
    add.append(md_table(["class", "test crops", "crops flagged", "objects", "objects flagged"],
                        [[f"`{c['class']}`", c["crops"], f"{100 * c['crops_flagged']:.1f}%", c["objects"],
                          f"{100 * c['objects_flagged']:.1f}%"] for c in full["per_class"]]) + "\n")
    add.append("## 3. TACO (outdoor litter photos, test only)\n")
    add.append(f"{taco['images_used']} photos, {taco['n_unknown']} objects of categories SortWaste does not have and "
               f"{taco['n_known']} of categories it has (crops from the annotated boxes; "
               f"{taco['images_skipped']} photos skipped because their size did not match the annotation). TACO shows litter "
               "on the ground, not on a belt, so (a) alone cannot tell a new object from a new background; (b) and (c) separate them.\n")
    rows = [[k, ci(taco["auroc"][k]["a"]), ci(taco["auroc"][k]["b"]), ci(taco["auroc"][k]["c"])] for k in O.SCORES]
    add.append(md_table(["score", "(a) SortWaste test vs TACO unknown", "(b) TACO known vs TACO unknown",
                         "(c) SortWaste test vs TACO known (background only)"], rows) + "\n")
    t = taco["at_threshold"]
    add.append(f"At the application's threshold (`{best}`): TACO unknowns flagged {100 * t['unknown']:.1f}%, TACO objects "
               f"of known classes flagged {100 * t['known']:.1f}%, SortWaste test crops {100 * full['test_false_rejection_crops']:.1f}%.\n")
    add.append(md_table(["TACO category", "side", "objects", "flagged", "boxed by the detector (app threshold)",
                         f"boxed (score >= {R['config']['coverage']['low_threshold']})"],
                        [[c["category"], c["side"], c["n"], f"{100 * c['flagged']:.0f}%", f"{100 * c['boxed_app']:.0f}%",
                          f"{100 * c['boxed_low']:.0f}%"] for c in taco["per_category"]]) + "\n")
    add.append("An object the detector does not box cannot be flagged: the pathway catches only unknown objects that the "
               "detector mistakes for a known class.\n")
    add.append("## 4. Cost\n")
    s = R["speed"]
    add.append(f"The check adds {s['ms_median']:.1f} ms per frame (median; 95th percentile {s['ms_p95']:.1f} ms) on "
               f"{s['frames']} test frames with a median of {s['objects_per_frame_median']:.0f} objects, on the {'GPU' if s['device'] == 'cuda' else 'CPU'}. "
               "E-01 measured the chain without it.\n")
    add.append("## 5. Reading\n")
    add.extend(R["reading"])
    path.write_text("\n".join(add), encoding="utf-8")


def readings(R):
    """Sentences generated from the numbers, so the report cannot claim more than they show."""
    sel, taco, best = R["selection"], R["taco"], R["selection"]["score"]
    out = []
    m = sel["mean_test_auroc"]
    out.append(f"- In-domain, the left-out classes are told apart from the known ones with a mean test AUROC of "
               f"{m[best]:.3f} by `{best}` and {m['msp']:.3f} by low confidence (`msp`)" +
               (": low confidence alone is the weaker unknown detector here." if m[best] > m["msp"] else "."))
    a, b, c = (taco["auroc"][best][x]["auroc"] for x in "abc")
    out.append(f"- On TACO the chosen score separates SortWaste from TACO unknowns at {a:.3f}, but SortWaste from TACO "
               f"objects of KNOWN classes at {c:.3f}: " + ("most of (a) is the change of background, not the new object."
                                                            if c >= a - 0.05 else "the background explains only part of (a)."))
    out.append(f"- With the background held fixed, (b) TACO known against TACO unknown is {b:.3f}" +
               (" - close to chance: on outdoor photos the check does not recognise the new materials as new."
                if b < 0.6 else " - the check also responds to the object itself."))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="smoke classifiers, 2 left-out classes, 1 epoch")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    cfg = yaml.safe_load((REPO / "configs" / "openset.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"]) + int(cfg["seed_offset"])
    dirs = {"exp": REPO / "experiments" / f"openset{suffix}", "models": REPO / "models" / f"openset{suffix}",
            "report": REPO / "reports" / f"openset{suffix}"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    device, device_info = setup_cuda()
    t_start = time.time()
    spec = classifier_spec(cfg["classifier_group"], suffix)
    names = spec["class_names"]
    limits = {"train": 1200, "val": 400, "test": 400} if args.smoke else {"train": 0, "val": 0, "test": 0}
    splits = {s: crop_data.load_split(s, limit=limits[s], seed=seed) for s in ("train", "val", "test")}
    log(f"crops: " + ", ".join(f"{s} {len(d['labels']):,}" for s, d in splits.items()) + f"; device {device.type}")

    # 1. leave one class out
    classes = range(int(cfg["leave_one_out"]["smoke_classes"])) if args.smoke else range(len(names))
    loco = [leave_one_out(c, spec, splits, cfg, dirs, device, seed, args.smoke) for c in classes]

    # 2. the score, on validation only
    mean = lambda key: {k: float(np.nanmean([L["scores"][k][key] for L in loco])) for k in O.SCORES}  # noqa: E731
    sel = {"mean_val_auroc": mean("val_auroc"), "mean_test_auroc": mean("auroc"), "mean_test_flagged": mean("unknown_flagged"),
           "mean_test_false_rejection": mean("false_rejection")}
    sel["score"] = max(O.SCORES, key=lambda k: sel["mean_val_auroc"][k])
    best = sel["score"]
    log(f"chosen on validation: {best} (mean val AUROC {sel['mean_val_auroc'][best]:.3f})")

    # 3. the full classifier
    model, size = load_classifier(spec, device), int(spec["input_size"])
    feats = {s: O.features_and_logits(model, Rows(d["images"], d["index"]), size, device) for s, d in splits.items()}
    stats = O.fit(feats["train"][0], splits["train"]["labels"], len(names), float(cfg["ridge"]), knn_bank=best == "knn")
    k = int(cfg["knn_k"])
    sc = {s: O.score(best, *feats[s], stats, k) for s in ("val", "test")}
    thr = O.threshold_for(sc["val"], float(cfg["selection"]["false_rejection"]))
    te = splits["test"]
    obj_mean, obj_keys = O.group_means(sc["test"], te["objects"])
    obj_label = np.array([te["labels"][te["objects"] == o][0] for o in obj_keys])
    full = {"threshold": thr, "test_crops": int(len(sc["test"])), "test_objects": int(len(obj_keys)),
            "test_false_rejection_crops": float(np.mean(sc["test"] > thr)),
            "test_false_rejection_objects": float(np.mean(obj_mean > thr)),
            "val_false_rejection_crops": float(np.mean(sc["val"] > thr)),
            "per_class": [{"class": n, "crops": int(np.sum(te["labels"] == c)), "crops_flagged": float(np.mean(sc["test"][te["labels"] == c] > thr)),
                           "objects": int(np.sum(obj_label == c)), "objects_flagged": float(np.mean(obj_mean[obj_label == c] > thr))}
                          for c, n in enumerate(names) if np.any(te["labels"] == c)]}
    np.savez_compressed(dirs["models"] / "stats.npz", **stats)
    write_json(dirs["models"] / "selected.json", {
        "classifier_group": cfg["classifier_group"], "classifier_run": spec["run"], "score": best, "threshold": thr,
        "knn_k": k, "stats": "stats.npz", "suffix": suffix, "false_rejection_val": float(cfg["selection"]["false_rejection"]),
        "made": time.strftime("%Y-%m-%d %H:%M"), "smoke": args.smoke,
        "rule": "score with the best mean validation AUROC over the leave-one-class-out runs; threshold at 5% false rejection of the known validation crops"})
    np.savez_compressed(dirs["exp"] / "full_scores.npz", val=sc["val"], test=sc["test"], test_labels=te["labels"],
                        test_objects=te["objects"])
    log(f"threshold {thr:.4g}; test false rejection {100 * full['test_false_rejection_crops']:.1f}% of crops, "
        f"{100 * full['test_false_rejection_objects']:.1f}% of objects")

    # 4. TACO, test only
    rows, crops, used, skipped, app_thr = taco_crops(cfg, names, args.smoke, seed, device, suffix)
    f_t, z_t = O.features_and_logits(model, crops, size, device)
    del model
    stats_all = O.fit(feats["train"][0], splits["train"]["labels"], len(names), float(cfg["ridge"]))
    s_taco = score_all(f_t, z_t, stats_all, k)
    s_test = score_all(*feats["test"], stats_all, k)
    s_val = score_all(*feats["val"], stats_all, k)
    unk = np.array([r["side"] == "unknown" for r in rows])
    img = np.array([r["image"] for r in rows])
    taco = {"images_used": used, "images_skipped": len(skipped), "skipped": skipped,
            "n_unknown": int(unk.sum()), "n_known": int((~unk).sum()), "auroc": {}}
    frr, nb = float(cfg["selection"]["false_rejection"]), int(cfg["bootstrap"])
    for j, kind in enumerate(O.SCORES):
        t, s = s_taco[kind], s_test[kind]
        taco["auroc"][kind] = {
            "a": evaluate_split(s, t[unk], te["objects"], img[unk], s_val[kind], frr, nb, seed + 10 + j),
            "b": evaluate_split(t[~unk], t[unk], img[~unk], img[unk], s_val[kind], frr, nb, seed + 20 + j),
            "c": evaluate_split(s, t[~unk], te["objects"], img[~unk], s_val[kind], frr, nb, seed + 30 + j)}
    flagged = s_taco[best] > thr
    taco["at_threshold"] = {"unknown": float(flagged[unk].mean()) if unk.any() else None,
                            "known": float(flagged[~unk].mean()) if (~unk).any() else None}
    taco["detector_app_threshold"] = app_thr
    cats = list(cfg["taco"]["unknown"]) + list(cfg["taco"]["known"])
    taco["per_category"] = []
    for name in cats:
        m = np.array([r["category"] == name for r in rows])
        if m.any():
            taco["per_category"].append({"category": name, "side": rows[int(np.flatnonzero(m)[0])]["side"], "n": int(m.sum()),
                                         "flagged": float(flagged[m].mean()),
                                         "boxed_app": float(np.mean([rows[i]["boxed_app"] for i in np.flatnonzero(m)])),
                                         "boxed_low": float(np.mean([rows[i]["boxed_low"] for i in np.flatnonzero(m)]))})
    np.savez_compressed(dirs["exp"] / "taco_scores.npz", unknown=unk, image=img, **{k_: s_taco[k_] for k_ in O.SCORES})
    log(f"TACO: {taco['n_unknown']} unknown and {taco['n_known']} known objects from {taco['images_used']} photos; "
        f"(a) {taco['auroc'][best]['a']['auroc']:.3f} (b) {taco['auroc'][best]['b']['auroc']:.3f} (c) {taco['auroc'][best]['c']['auroc']:.3f}")

    # 5. time per frame, then the report
    R = {"smoke": args.smoke, "config": cfg, "class_names": names, "device": device_info, "classifier_run": spec["run"],
         "loco": loco, "selection": sel, "full": full, "taco": taco,
         "speed": speed(device, dirs["models"], suffix, n_frames=20 if args.smoke else 100),
         "minutes": None}
    R["reading"] = readings(R)
    R["minutes"] = round((time.time() - t_start) / 60, 1)
    write_json(dirs["report"] / "results.json", to_jsonable(R))
    write_report(dirs["report"] / "OPENSET_REPORT.md", R)
    log(f"done in {R['minutes']} min -> {dirs['report'] / 'OPENSET_REPORT.md'}")


if __name__ == "__main__":
    main()
