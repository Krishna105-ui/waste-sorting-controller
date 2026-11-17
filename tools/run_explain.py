#!/usr/bin/env python3
"""Stage "explain": Grad-CAM for the fine-tuned crop classifiers, and a check that it can be trusted.

    python tools/run_explain.py            # the classifiers selected by "classify", all val and test crops
    python tools/run_explain.py --smoke    # the smoke-run classifiers on a small subset; *_smoke folders

1. Deletion and keep tests on the validation and the test crops, for the heatmaps of two stages of
   each network, against a random region of the same area (configs/explain.yaml).
2. The stage the dashboard shows first, chosen on validation.
3. One row per test crop (probabilities, what the masking did): reports/explain/data/test_cases.npz.
4. The case bank for the dashboard's "Explainable AI" page: models/explain/case_bank.npz.
5. The crops and heatmaps of the report's figures (drawn by tools/plot_explain.py), and the report.

Nothing is trained here. The masked crops exist only in memory.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsc.core import read_csv, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.explain.gradcam import STAGES, Explainer, classifier_spec, enlarge, pixel_ranks, top_fraction_mask  # noqa: E402
from wsc.models.classifiers import IMAGENET_MEAN  # noqa: E402
from wsc.train.device import setup_cuda  # noqa: E402

FILL = np.uint8(np.round(255 * np.array(IMAGENET_MEAN)))          # the masking colour, RGB
TAG_BITS = {"confident_error": 1, "uncertain": 2, "correct_reference": 4}
STAGE_TEXT = {"last": "last stage", "previous": "stage before it"}


def log(message):
    print(f"[explain] {message}", flush=True)


def fill_pixels(crops, mask):
    """A copy of the crops (N, S, S, 3) with the pixels where `mask` (N, S, S) is True set to the fill colour."""
    out = crops.copy()
    out[mask] = FILL
    return out


def masking_run(ex, images, index, stage, fractions, rng, batch_size):
    """Deletion and keep tests of one classifier and one stage on images[index]. One row per crop."""
    n, k = len(index), len(fractions)
    res = {"probabilities": np.zeros((n, len(ex.class_names)), np.float32), "grid": None,
           "no_positive_evidence": np.zeros(n, bool)}
    for kind in ("delete", "keep"):
        for source in ("cam", "random"):
            res[f"{kind}_{source}"] = np.zeros((n, k), np.float32)        # probability of the predicted class after masking
            res[f"{kind}_{source}_same_class"] = np.zeros((n, k), bool)   # the prediction did not change
    for start in range(0, n, batch_size):
        rows = np.arange(start, min(n, start + batch_size))
        crops = np.ascontiguousarray(images[index[rows]])
        out = ex.explain(crops, stage=stage)
        cls, b = out["classes"], np.arange(len(rows))
        res["probabilities"][rows] = out["probabilities"]
        res["grid"] = list(out["raw"].shape[1:])
        res["no_positive_evidence"][rows] = out["raw"].reshape(len(rows), -1).max(1) <= 0
        random_map = enlarge(rng.random(out["raw"].shape, dtype=np.float32), crops.shape[1])
        for source, heat in (("cam", out["cam"]), ("random", random_map)):
            ranks = pixel_ranks(heat)
            for j, fraction in enumerate(fractions):
                mask = top_fraction_mask(heat, fraction, ranks)
                for kind, m in (("delete", mask), ("keep", ~mask)):
                    p = ex.probabilities(fill_pixels(crops, m))
                    res[f"{kind}_{source}"][rows, j] = p[b, cls]
                    res[f"{kind}_{source}_same_class"][rows, j] = p.argmax(1) == cls
    return res


def object_bootstrap(values, objects, n_boot, seed):
    """Mean of `values` and its 95% interval when whole objects are resampled (crops of one object are
    not independent)."""
    values = np.asarray(values, dtype=np.float64)
    _keys, inverse = np.unique(objects, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return float(values.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarise(res, objects, fractions, n_boot, seed):
    p0 = res["probabilities"].max(1).astype(np.float64)
    out = {"n": int(len(p0)), "objects": int(len(np.unique(objects))), "grid": res["grid"],
           "maps_without_positive_evidence": int(res["no_positive_evidence"].sum()),
           "mean_confidence": float(p0.mean()), "fractions": list(fractions), "delete": {}, "keep": {}}
    d, k = out["delete"], out["keep"]
    for key in ("drop_cam", "drop_random", "difference", "interval", "changed_cam", "changed_random"):
        d[key] = []
    for key in ("retained_cam", "retained_random", "difference", "interval", "same_class_cam", "same_class_random"):
        k[key] = []
    for j in range(len(fractions)):
        drop_cam, drop_random = p0 - res["delete_cam"][:, j], p0 - res["delete_random"][:, j]
        diff, interval = object_bootstrap(drop_cam - drop_random, objects, n_boot, seed + j)
        d["drop_cam"].append(float(drop_cam.mean()))
        d["drop_random"].append(float(drop_random.mean()))
        d["difference"].append(diff)
        d["interval"].append(interval)
        d["changed_cam"].append(float(1 - res["delete_cam_same_class"][:, j].mean()))
        d["changed_random"].append(float(1 - res["delete_random_same_class"][:, j].mean()))
        keep_cam, keep_random = res["keep_cam"][:, j].astype(np.float64), res["keep_random"][:, j].astype(np.float64)
        diff, interval = object_bootstrap(keep_cam - keep_random, objects, n_boot, seed + 100 + j)
        k["retained_cam"].append(float(keep_cam.mean()))
        k["retained_random"].append(float(keep_random.mean()))
        k["difference"].append(diff)
        k["interval"].append(interval)
        k["same_class_cam"].append(float(res["keep_cam_same_class"][:, j].mean()))
        k["same_class_random"].append(float(res["keep_random_same_class"][:, j].mean()))
    return out


def choose_stage(deletion, groups, stages, split, j):
    """The stage with the larger mean (over the classifiers) advantage of the heatmap over the random region."""
    values = {s: float(np.mean([deletion[g][s][split]["delete"]["difference"][j] for g in groups])) for s in stages}
    return max(stages, key=lambda s: values[s]), values


def one_per_object(order, objects, k):
    """The first k entries of `order` that show different objects."""
    seen, out = set(), []
    for i in order:
        if objects[i] not in seen:
            seen.add(objects[i])
            out.append(int(i))
            if len(out) == k:
                break
    return out


def pick_cases(probabilities, labels, objects, cfg):
    """Row numbers of the difficult and the reference cases of one classifier (configs/explain.yaml, `cases`)."""
    pred, conf = probabilities.argmax(1), probabilities.max(1)
    by_confidence = np.argsort(-conf, kind="stable")
    wrong = [i for i in by_confidence if pred[i] != labels[i]]
    picked = {"confident_error": one_per_object(wrong, objects, int(cfg["confident_errors"])),
              "uncertain": one_per_object(np.argsort(conf, kind="stable"), objects, int(cfg["uncertain"])),
              "correct_reference": []}
    for c in range(probabilities.shape[1]):
        right = [i for i in by_confidence if pred[i] == labels[i] == c]
        picked["correct_reference"] += one_per_object(right, objects, int(cfg["correct_per_class"]))
    return picked


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def verdict(interval):
    lo, hi = interval
    if lo > 0:
        return "above"
    if hi < 0:
        return "below"
    return "zero"


def deletion_reading(title, stage, block, j):
    d = block["delete"]
    f, (lo, hi) = block["fractions"][j], d["interval"][j]
    base = (f"{title}, {STAGE_TEXT[stage]}: replacing the {100 * f:.0f}% of the crop the heatmap ranks highest lowers the "
            f"probability of the predicted class by {d['drop_cam'][j]:.3f} on average, a random region of the same area by "
            f"{d['drop_random'][j]:.3f} (difference {d['difference'][j]:+.3f}, 95% interval {lo:+.3f} to {hi:+.3f})")
    return base + {"above": ": the heatmap points at pixels the network relies on more than at others.",
                   "below": ": a random region hurts MORE, so this heatmap does not point at what the network relies on.",
                   "zero": ": the interval includes zero, so the heatmap is not shown to be better than chance."}[verdict((lo, hi))]


def write_report(path, R):
    cfg, names, groups, stages = R["config"], R["class_names"], R["groups"], R["stages"]
    sel, rep = cfg["selection"]["split"], cfg["selection"]["report_split"]
    j = R["headline_index"]
    f = cfg["deletion"]["fractions"][j]
    L = []
    add = L.append
    add("# Explainable AI: Grad-CAM for the crop classifiers")
    add("")
    add(f"Generated by `tools/run_explain.py` on {R['generated']}, {R['device'].get('device', 'cpu')}"
        + (" (**SMOKE RUN on a small subset with the smoke-run classifiers: the numbers mean nothing**)" if R["smoke"] else "")
        + f". Stage time {R['seconds'] / 60:.1f} minutes. Nothing is trained in this stage. Figures: `tools/plot_explain.py`. "
        "Settings: `configs/explain.yaml`, fixed before the run.")
    add("")
    add("## 1. What is explained")
    add("")
    add(md_table(["classifier", "run", "input", "crops: validation", "crops: test"],
                 [[R["models"][g]["title"], f"`{R['models'][g]['run']}`", f"{R['models'][g]['input_size']} px",
                   f"{R['splits']['val']['n']:,} of {R['splits']['val']['objects']:,} objects",
                   f"{R['splits']['test']['n']:,} of {R['splits']['test']['objects']:,} objects"] for g in groups]))
    add("")
    add("These are the two fine-tuned classifiers of week 4 (`reports/classify/`). They label single object crops. "
        "The application labels objects with the detector, not with these classifiers, so the heatmaps below explain "
        "the classifiers and are a second opinion on an object, not an explanation of the detector.")
    add("")
    add("## 2. Method")
    add("")
    add("Grad-CAM (`wsc/explain/gradcam.py`): for a class, each feature map of a stage is weighted by the mean gradient "
        "of the class score with respect to it; the weighted maps are added and negative values dropped. The map has the "
        "stage's resolution and is enlarged to the crop for display. Two stages are used:")
    add("")
    add(md_table(["classifier", "stage", "layer", "map"],
                 [[R["models"][g]["title"], STAGE_TEXT[s], f"`{R['models'][g]['layers'][s]}`",
                   " x ".join(str(v) for v in R["deletion"][g][s][rep]["grid"])] for g in groups for s in stages]))
    add("")
    add("Both networks end in global average pooling and one linear layer. For the last stage Grad-CAM is then exactly "
        "the class activation map, and the map before the ReLU adds up to the class score minus its bias: "
        "`tests/test_gradcam.py` checks both on the three architectures and works a two-map example by hand. For the "
        "stage before it Grad-CAM is an approximation; section 3 measures what it is worth.")
    add("")
    add("## 3. Do the heatmaps point at what the networks use? (deletion test)")
    add("")
    add(f"For every crop the pixels the heatmap of the predicted class ranks highest are replaced by the ImageNet mean "
        f"colour (RGB {', '.join(str(int(v)) for v in FILL)}; zero after the input normalisation) and the probability "
        "of that class is read again. The control replaces a region of the same area, placed by a random map on the "
        "same grid and enlarged the same way. Both put the same amount of grey into the crop, so their difference is due "
        "to where the heatmap points. Intervals: 95%, whole objects resampled "
        f"{cfg['deletion']['bootstrap']:,} times.")
    add("")
    for split in (sel, rep):
        add(f"**{'Validation' if split == 'val' else 'Test'} crops, {100 * f:.0f}% of the crop replaced:**")
        add("")
        rows = []
        for g in groups:
            for s in stages:
                b = R["deletion"][g][s][split]
                d = b["delete"]
                rows.append([R["models"][g]["title"], STAGE_TEXT[s], f"{b['mean_confidence']:.3f}", f"{d['drop_cam'][j]:.3f}",
                             f"{d['drop_random'][j]:.3f}",
                             f"{d['difference'][j]:+.3f} ({d['interval'][j][0]:+.3f} to {d['interval'][j][1]:+.3f})",
                             f"{100 * d['changed_cam'][j]:.0f}% / {100 * d['changed_random'][j]:.0f}%"])
        add(md_table(["classifier", "heatmap of", "mean probability before", "drop: heatmap region", "drop: random region",
                      "difference (95% interval)", "prediction changed: heatmap / random"], rows))
        add("")
    add("![Probability lost against the share of the crop replaced](deletion.png)")
    add("")
    add("Readings on the test crops:")
    add("")
    for g in groups:
        for s in stages:
            add("- " + deletion_reading(R["models"][g]["title"], s, R["deletion"][g][s][rep], j))
    add("")
    add("All replaced shares, test crops (drop of the predicted class's probability: heatmap region / random region):")
    add("")
    fr = cfg["deletion"]["fractions"]
    add(md_table(["classifier", "heatmap of"] + [f"{100 * x:.0f}%" for x in fr],
                 [[R["models"][g]["title"], STAGE_TEXT[s]]
                  + [f"{R['deletion'][g][s][rep]['delete']['drop_cam'][i]:.3f} / "
                     f"{R['deletion'][g][s][rep]['delete']['drop_random'][i]:.3f}" for i in range(len(fr))]
                  for g in groups for s in stages]))
    add("")
    add("## 4. Is the marked region enough? (keep test)")
    add("")
    add(f"The mirror image: only the {100 * f:.0f}% of the crop the heatmap ranks highest is kept and everything else "
        "replaced. Test crops:")
    add("")
    rows = []
    for g in groups:
        for s in stages:
            k = R["deletion"][g][s][rep]["keep"]
            rows.append([R["models"][g]["title"], STAGE_TEXT[s], f"{k['retained_cam'][j]:.3f}", f"{k['retained_random'][j]:.3f}",
                         f"{k['difference'][j]:+.3f} ({k['interval'][j][0]:+.3f} to {k['interval'][j][1]:+.3f})",
                         f"{100 * k['same_class_cam'][j]:.0f}% / {100 * k['same_class_random'][j]:.0f}%"])
    add(md_table(["classifier", "heatmap of", "probability left: heatmap region kept", "probability left: random region kept",
                  "difference (95% interval)", "same prediction: heatmap / random"], rows))
    add("")
    worst = min(R["deletion"][g][s][rep]["keep"]["same_class_cam"][j] for g in groups for s in stages)
    add(f"With {100 * (1 - f):.0f}% of the crop grey the networks see an image unlike any they were trained on, so the "
        f"absolute numbers say little; the comparison between the two regions is what counts. In the least favourable "
        f"row the prediction survives on the heatmap's region alone in {100 * worst:.0f}% of the crops.")
    add("")
    add("## 5. The stage shown first")
    add("")
    S = R["selection"]
    add(f"Rule (fixed before the run): the stage whose heatmap beats its random control by more on the "
        f"{'validation' if sel == 'val' else sel} crops at {100 * f:.0f}%, averaged over the classifiers. "
        + ", ".join(f"{STAGE_TEXT[s]} {S['validation_difference'][s]:+.3f}" for s in stages)
        + f". **Chosen: the {STAGE_TEXT[S['default_stage']]}** (`models/explain/selected.json`). The dashboard offers both.")
    add("")
    zero = {(g, s): R["deletion"][g][s][rep]["maps_without_positive_evidence"] for g in groups for s in stages}
    add("Maps without any positive evidence for the predicted class (all zero after the ReLU; the masked region is then "
        "arbitrary), test crops: " + ", ".join(f"{R['models'][g]['title']} {STAGE_TEXT[s]} {v}" for (g, s), v in zero.items()) + ".")
    add("")
    add("## 6. Examples and difficult cases")
    add("")
    add("One test crop per class that both classifiers label correctly (the one with the highest lower confidence of "
        "the two), with the heatmaps of both stages"
        + (f". No test crop of {', '.join(names[c] for c in R['figures']['examples_missing'])} is labelled correctly by both:"
           if R["figures"]["examples_missing"] else ":"))
    add("")
    if R["figures"]["examples"]:
        add("![Grad-CAM on one correctly classified crop per class](gradcam_examples.png)")
        add("")
    first = groups[0]
    add(f"The {len(R['figures']['difficult'])} test crops that {R['models'][first]['title']} gets wrong with the highest "
        f"confidence (one per object), each with the heatmap for the class it predicted and for the true class "
        f"({STAGE_TEXT[S['default_stage']]}):")
    add("")
    if R["figures"]["difficult"]:
        add("![Confident errors with the heatmaps for the predicted and the true class](gradcam_difficult.png)")
        add("")
    add(md_table(["crop", "object (video:track)", "true class", "predicted", "confidence", "probability of the true class"],
                 [[c["crop_id"], c["object"], names[c["label"]], names[c["predicted"]], f"{c['confidence']:.2f}",
                   f"{c['p_true']:.2f}"] for c in R["figures"]["difficult"]]))
    add("")
    add("## 7. The case bank")
    add("")
    cb = R["case_bank"]
    add(f"`models/explain/case_bank.npz` holds {cb['n']} test crops for the dashboard's \"Explainable AI\" page, so that "
        "the page also works where the prepared data are absent. Per classifier, one crop per object:")
    add("")
    add(md_table(["classifier", "confident errors", "uncertain", "correct, for reference", "test errors in total"],
                 [[R["models"][g]["title"], cb["per_model"][g]["confident_error"], cb["per_model"][g]["uncertain"],
                   cb["per_model"][g]["correct_reference"], f"{cb['per_model'][g]['errors_total']:,} of {R['splits']['test']['n']:,}"]
                  for g in groups]))
    add("")
    add("Where the prepared test crops are present the page offers all of them; every heatmap is computed when a crop "
        "is opened, with the stored weights.")
    add("")
    add("## 8. Limits")
    add("")
    add("- A heatmap shows where a network found evidence for a class, not that the evidence is right: a confident "
        "error has a confident heatmap.")
    add("- The maps are 4 x 4 or 8 x 8 values enlarged to 128 x 128 pixels. They can say \"this part of the crop\", not "
        "\"this pixel\" or \"this edge\".")
    add("- The deletion test replaces pixels by grey, which the networks never saw in training. The random control "
        "carries the same flaw, so the difference stands; the absolute drops do not transfer to real occlusions.")
    add("- The test compares with chance, the weakest reference. It does not show that the heatmap is the best "
        "possible explanation.")
    add("- The heatmaps explain the crop classifiers. The detector that labels objects in the application has no "
        "Grad-CAM here.")
    add("")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "explain.yaml"))
    ap.add_argument("--smoke", action="store_true", help="smoke-run classifiers, 300 crops per split; *_smoke folders")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    report_dir, model_dir = REPO / "reports" / f"explain{suffix}", REPO / "models" / f"explain{suffix}"
    data_dir = report_dir / "data"
    for p in (report_dir, model_dir, data_dir):
        p.mkdir(parents=True, exist_ok=True)

    groups, stages = list(cfg["models"]), list(cfg["stages"])
    fractions = [float(x) for x in cfg["deletion"]["fractions"]]
    j = fractions.index(float(cfg["deletion"]["headline_fraction"]))
    n_boot = 200 if args.smoke else int(cfg["deletion"]["bootstrap"])
    batch_size = int(cfg["batch_size"])
    sel_split, rep_split = cfg["selection"]["split"], cfg["selection"]["report_split"]

    for g in groups:
        try:
            spec = classifier_spec(g, suffix)
        except (FileNotFoundError, KeyError):
            log(f"ERROR: the stage 'classify' has no selected run for {g}: run 'train.bat classify' first")
            return 1
        if not Path(spec["weights"]).exists():
            log(f"ERROR: {spec['weights']} is missing: run 'train.bat classify' first")
            return 1
    if not (crop_data.CROP_DIR / f"crops_{rep_split}.npy").exists():
        log("ERROR: the prepared crops are missing: run 'train.bat prepare' first")
        return 1

    device, device_info = setup_cuda()
    log(f"device: {device_info}")
    names = crop_data.class_names()
    limit = 300 if args.smoke else 0
    data = {}
    for split in (sel_split, rep_split):
        d = crop_data.load_split(split, limit=limit, seed=seed)
        rows = read_csv(crop_data.CROP_DIR / f"crops_{split}.csv")
        d["rows"] = [rows[i] for i in d["index"]]
        data[split] = d
        log(f"{split}: {len(d['index']):,} crops of {len(np.unique(d['objects'])):,} objects")

    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "device": device_info, "class_names": names, "groups": groups, "stages": stages, "headline_index": j,
         "fill_rgb": FILL.tolist(), "models": {}, "deletion": {},
         "splits": {s: {"n": int(len(d["index"])), "objects": int(len(np.unique(d["objects"])))} for s, d in data.items()}}

    explainers, per_crop = {}, {}
    for gi, g in enumerate(groups):
        ex = Explainer(g, device, suffix)
        explainers[g] = ex
        R["models"][g] = {"title": ex.spec["title"], "run": ex.spec["run"], "arch": ex.arch, "input_size": ex.size,
                          "layers": {s: STAGES[ex.arch][s] for s in stages}}
        R["deletion"][g] = {}
        for si, s in enumerate(stages):
            R["deletion"][g][s] = {}
            for pi, split in enumerate((sel_split, rep_split)):
                t0 = time.time()
                rng = np.random.default_rng(seed + int(cfg["deletion"]["seed_offset"]) + 100 * gi + 10 * si + pi)
                d = data[split]
                res = masking_run(ex, d["images"], d["index"], s, fractions, rng, batch_size)
                block = summarise(res, d["objects"], fractions, n_boot, seed + 1000 * gi + 100 * si + 10 * pi)
                R["deletion"][g][s][split] = block
                per_crop[(g, s, split)] = res
                dl = block["delete"]
                log(f"{ex.spec['title']}, {s}, {split}: drop {dl['drop_cam'][j]:.3f} (heatmap) against "
                    f"{dl['drop_random'][j]:.3f} (random) at {100 * fractions[j]:.0f}%, difference {dl['difference'][j]:+.3f} "
                    f"({dl['interval'][j][0]:+.3f} to {dl['interval'][j][1]:+.3f}); {time.time() - t0:.0f} s")

    default_stage, values = choose_stage(R["deletion"], groups, stages, sel_split, j)
    R["selection"] = {"default_stage": default_stage, "validation_difference": values,
                      "rule": f"largest mean advantage over the random region on {sel_split} at {fractions[j]:g}"}
    log(f"stage shown first: {default_stage} ({', '.join(f'{s} {v:+.3f}' for s, v in values.items())} on {sel_split})")
    write_json(model_dir / "selected.json", {
        "default_stage": default_stage, "rule": R["selection"]["rule"], "validation_difference": values,
        "headline_fraction": fractions[j], "fill_rgb": FILL.tolist(), "stages": stages,
        "models": {g: {"run": R["models"][g]["run"], "title": R["models"][g]["title"]} for g in groups},
        "class_names": names, "generated": R["generated"]})

    # One row per test crop, and the case bank.
    test = data[rep_split]
    labels, objects = test["labels"], test["objects"]
    table = {"crop_id": np.array([int(r["crop_id"]) for r in test["rows"]], dtype=np.int64), "label": labels.astype(np.int64),
             "object": objects, "frame": np.array([r["frame"] for r in test["rows"]]),
             "image": np.array([r["image"] for r in test["rows"]])}
    bank_rows, case_counts = set(), {}
    for g in groups:
        probs = per_crop[(g, stages[0], rep_split)]["probabilities"]
        table[f"probs_{g}"] = probs
        picked = pick_cases(probs, labels, objects, cfg["cases"])
        tags = np.zeros(len(labels), np.uint8)
        for tag, rows in picked.items():
            tags[rows] |= TAG_BITS[tag]
            bank_rows.update(rows)
        table[f"tags_{g}"] = tags
        case_counts[g] = {tag: len(rows) for tag, rows in picked.items()}
        case_counts[g]["errors_total"] = int((probs.argmax(1) != labels).sum())
        for s in stages:
            res = per_crop[(g, s, rep_split)]
            table[f"delete_cam_{g}_{s}"] = res["delete_cam"][:, j]
            table[f"delete_random_{g}_{s}"] = res["delete_random"][:, j]
    np.savez_compressed(data_dir / "test_cases.npz", **table)
    bank_rows = np.array(sorted(bank_rows), dtype=np.int64)
    bank = {k: v[bank_rows] for k, v in table.items()}
    bank["row"] = bank_rows
    bank["images"] = np.ascontiguousarray(test["images"][test["index"][bank_rows]])
    np.savez_compressed(model_dir / "case_bank.npz", **bank)
    R["case_bank"] = {"n": int(len(bank_rows)), "per_model": case_counts,
                      "mib": round((model_dir / "case_bank.npz").stat().st_size / 2**20, 2)}
    log(f"case bank: {len(bank_rows)} crops, {R['case_bank']['mib']} MiB")

    # Crops and heatmaps of the figures.
    fig = {}
    conf = np.min([table[f"probs_{g}"].max(1) for g in groups], axis=0)
    right = np.all([table[f"probs_{g}"].argmax(1) == labels for g in groups], axis=0)
    example_rows = []
    for c in range(len(names)):
        cand = np.flatnonzero(right & (labels == c))
        if len(cand):
            example_rows.append(int(cand[np.argmax(conf[cand])]))
    if example_rows:
        ex_crops = np.ascontiguousarray(test["images"][test["index"][np.array(example_rows, dtype=np.int64)]])
        fig["example_images"], fig["example_labels"] = ex_crops, labels[example_rows]
        for g in groups:
            fig[f"example_p_{g}"] = table[f"probs_{g}"].max(1)[example_rows]
            for s in stages:
                fig[f"example_cam_{g}_{s}"] = explainers[g].explain(ex_crops, stage=s)["cam"].astype(np.float32)
    g0 = groups[0]
    p0 = table[f"probs_{g0}"]
    wrong_sorted = [i for i in np.argsort(-p0.max(1), kind="stable") if p0[i].argmax() != labels[i]]
    hard_rows = one_per_object(wrong_sorted, objects, int(cfg["figures"]["difficult"]))
    difficult = []
    if hard_rows:
        hard_crops = np.ascontiguousarray(test["images"][test["index"][np.array(hard_rows, dtype=np.int64)]])
        pred = p0[hard_rows].argmax(1)
        fig["difficult_images"], fig["difficult_labels"], fig["difficult_predicted"] = hard_crops, labels[hard_rows], pred
        fig["difficult_cam_predicted"] = explainers[g0].explain(hard_crops, pred, default_stage)["cam"].astype(np.float32)
        fig["difficult_cam_true"] = explainers[g0].explain(hard_crops, labels[hard_rows], default_stage)["cam"].astype(np.float32)
        fig["difficult_confidence"] = p0[hard_rows].max(1)
        fig["difficult_p_true"] = p0[hard_rows, labels[hard_rows]]
        difficult = [{"crop_id": int(table["crop_id"][r]), "object": str(objects[r]), "label": int(labels[r]),
                      "predicted": int(p0[r].argmax()), "confidence": float(p0[r].max()), "p_true": float(p0[r, labels[r]])}
                     for r in hard_rows]
    np.savez_compressed(data_dir / "figures.npz", **fig)
    R["figures"] = {"examples": [{"crop_id": int(table["crop_id"][r]), "label": int(labels[r])} for r in example_rows],
                    "examples_missing": [c for c in range(len(names)) if c not in set(labels[example_rows].tolist())],
                    "difficult": difficult, "difficult_model": g0}

    R["seconds"] = round(time.time() - t_start, 1)
    write_json(report_dir / "results.json", R)
    write_report(report_dir / "EXPLAIN_REPORT.md", R)
    if device.type == "cuda":
        log(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    log(f"done in {R['seconds'] / 60:.1f} minutes: {report_dir / 'EXPLAIN_REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
