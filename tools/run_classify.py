#!/usr/bin/env python3
"""Stage "classify": week 4, PyTorch on the GPU.

    1. Check that the ImageNet weights load (top ImageNet labels of a few crops)
    2. Train WasteCNN from scratch: a reference, extra seeds of it, one-factor ablations
    3. Fine-tune ResNet-18 and GoogLeNet from ImageNet weights (learning rate chosen on validation)
    4. Train ResNet-18 from random weights (the control for transfer learning)
    5. Select one run per architecture on validation; evaluate it once on test, per crop and per
       object, with bootstrap intervals over objects; paired comparisons, also with the baseline MLP
    6. 2D convolution: feature maps and filters of the trained networks
    7. 3D convolution with fixed kernels over consecutive belt frames

Every training run is resumable: an interrupted stage continues with the unfinished run, and a
finished run is not trained again unless its configuration changed.

Writes reports/classify/CLASSIFY_REPORT.md, results.json and data/*.npz; experiments/classify/<run>/
(metrics.csv, run.json, config.json); models/classify/<run>/best.pt and models/classify/selected.json.
The figures are drawn afterwards by tools/plot_classify.py.

Usage:
    python tools/run_classify.py            # about 2 to 3 hours on the RTX 3050
    python tools/run_classify.py --smoke    # small subset, 2 epochs; writes to *_smoke folders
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
from wsc.core import read_csv, read_json, to_jsonable, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.data.augment import eval_transform  # noqa: E402
from wsc.evaluation.classification import evaluate, evaluate_probabilities, paired_bootstrap_by_group  # noqa: E402
from wsc.fundamentals.mlp import MLP  # noqa: E402
from wsc.models import convolution  # noqa: E402
from wsc.models.classifiers import GoogLeNet, ResNet18, build_classifier, count_parameters, load_imagenet_weights  # noqa: E402
from wsc.tensor_math.svd import PCA  # noqa: E402
from wsc.train.classifier import predict_logits, softmax, train_classifier  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402

ARCH_TITLE = {"wastecnn": "WasteCNN", "resnet18": "ResNet-18", "googlenet": "GoogLeNet"}
GROUP_TITLE = {"wastecnn": "WasteCNN (from scratch)", "resnet18_imagenet": "ResNet-18 (ImageNet, fine-tuned)",
               "googlenet_imagenet": "GoogLeNet (ImageNet, fine-tuned)", "resnet18_scratch": "ResNet-18 (from scratch)"}
BENCHMARK_GROUPS = ["wastecnn", "resnet18_scratch", "resnet18_imagenet", "googlenet_imagenet"]


def log(message):
    print(f"[classify] {message}", flush=True)


# --------------------------------------------------------------------------- #
# Run plan
# --------------------------------------------------------------------------- #
def describe_change(change):
    """{"batch_norm": False, "lr": 0.2} -> "batch norm off, lr 0.2" """
    def value(v):
        if isinstance(v, bool):
            return "on" if v else "off"
        return f"{v:g}" if isinstance(v, float) else str(v)
    return ", ".join(f"{k.replace('_', ' ')} {value(v)}" for k, v in change.items())


def plan_runs(cfg, seed, n_classes, smoke):
    """Every training run of the stage, in the order they are trained (most important first)."""
    common = {k: v for k, v in cfg["common"].items() if k != "probe_crops"}
    base = {**common, "seed": seed, "num_classes": n_classes, "pretrained": False}
    if smoke:
        base["epochs"] = 2
    ref = {**base, **cfg["wastecnn"]["reference"], "arch": "wastecnn"}
    runs = [{"name": "wastecnn_reference", "group": "wastecnn", "role": "reference", "change": "reference", "cfg": ref}]
    for arch, p in cfg["pretrained"].items():
        grid = p["lr_grid"][:1] if smoke else p["lr_grid"]
        for lr in grid:
            rc = {**base, "arch": arch, "pretrained": True, "input_size": p["input_size"],
                  "epochs": base["epochs"] if smoke else p["epochs"], "weight_decay": p["weight_decay"], "lr": lr}
            runs.append({"name": f"{arch}_imagenet_lr{lr:g}", "group": f"{arch}_imagenet", "role": "lr_grid",
                         "change": f"lr {lr:g}", "cfg": rc})
    for arch, p in cfg["scratch"].items():
        rc = {**base, "arch": arch, "input_size": p["input_size"], "epochs": base["epochs"] if smoke else p["epochs"],
              "weight_decay": p["weight_decay"], "lr": p["lr"]}
        runs.append({"name": f"{arch}_scratch", "group": f"{arch}_scratch", "role": "control",
                     "change": f"lr {p['lr']:g}", "cfg": rc})
    for i in range(1 if smoke else int(cfg["wastecnn"]["repeat_seeds"])):
        runs.append({"name": f"wastecnn_reference_seed{i + 2}", "group": "wastecnn_seeds", "role": "seed",
                     "change": f"seed {seed + i + 1}", "cfg": {**ref, "seed": seed + i + 1}})
    ablations = list(cfg["wastecnn"]["ablations"].items())
    for name, change in (ablations[:2] if smoke else ablations):
        runs.append({"name": f"wastecnn_{name}", "group": "wastecnn", "role": "ablation",
                     "change": describe_change(change), "cfg": {**ref, **change}})
    return runs


def build(rc):
    return build_classifier(rc["arch"], rc["num_classes"], pretrained=rc["pretrained"],
                            batch_norm=rc.get("batch_norm", True), dropout=rc.get("dropout"), init=rc.get("init", "he"))


def pretrained_path(arch):
    return download_weights.weight_path(arch)


def train_run(run, data, dirs, device):
    name, rc = run["name"], run["cfg"]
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
    model = build(rc)
    weights = load_imagenet_weights(model, pretrained_path(rc["arch"])) if rc["pretrained"] else None
    model = model.to(device)
    log(f"{name}: {ARCH_TITLE[rc['arch']]}, {count_parameters(model):,} parameters, {run['change']}"
        + (f", ImageNet weights: {weights['tensors_copied']} tensors" if weights else ""))
    summary = train_classifier(model, data, rc, run_dir, ckpt_dir, device, log=lambda m: log(f"{name}: {m}"))
    summary["imagenet_weights"] = weights
    write_json(run_dir / "run.json", summary)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def load_trained(run, dirs, device):
    model = build(run["cfg"])
    state = torch.load(dirs["models"] / run["name"] / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #
def imagenet_check(val, n_crops, device, seed):
    """Top-3 ImageNet labels of a few validation crops, with the released 1,000-class networks.

    Three numbers separate correctly loaded weights from wrong ones, each compared with the same
    networks with random weights: how confident the answers are, how many different answers the
    crops get (an input-independent network gives the same one to all), and how often the two
    independently trained networks agree (top-1 of one inside the top-5 of the other)."""
    names_file = download_weights.TARGET / "imagenet_classes.txt"
    names = names_file.read_text(encoding="utf-8").splitlines() if names_file.exists() else [str(i) for i in range(1000)]
    rng = np.random.default_rng(seed)
    labels, objects = val["labels"], val["objects"]
    picks = []
    for c in rng.permutation(np.unique(labels)):
        candidates = np.flatnonzero(labels == c)
        picks.append(int(rng.choice(candidates)))
        if len(picks) == n_crops:
            break
    picks = sorted(picks)
    x = torch.from_numpy(np.ascontiguousarray(val["x"][picks])).to(device)
    out = {"crops": picks, "class_ids": labels[picks].tolist(), "objects": objects[picks].tolist(), "networks": {}}
    proba = {}
    for arch in ("resnet18", "googlenet"):
        def make():
            return ResNet18(1000) if arch == "resnet18" else GoogLeNet(1000, transform_input=True)
        net = make()
        torch.manual_seed(seed + (1 if arch == "resnet18" else 2))     # the random networks are repeatable
        random_net = make()
        report = load_imagenet_weights(net, pretrained_path(arch), ignore_prefixes=("aux1.", "aux2."))
        with torch.no_grad():
            p = torch.softmax(net.to(device).eval()(eval_transform(x, 224)).float(), 1).cpu().numpy()
            p_random = torch.softmax(random_net.to(device).eval()(eval_transform(x, 224)).float(), 1).cpu().numpy()
        proba[arch] = {"imagenet": p, "random": p_random}
        top = np.argsort(-p, axis=1)[:, :3]
        out["networks"][arch] = {
            "load_report": report,
            "top3": [[{"label": names[j], "p": float(p[i, j])} for j in top[i]] for i in range(len(picks))],
            "mean_top_probability": float(p.max(1).mean()),
            "mean_top_probability_random_weights": float(p_random.max(1).mean()),
            "distinct_top1": int(len(np.unique(p.argmax(1)))),
            "distinct_top1_random_weights": int(len(np.unique(p_random.argmax(1)))),
        }
        del net, random_net

    def agreement(pa, pb):
        top5_b = np.argsort(-pb, axis=1)[:, :5]
        return float(np.mean([pa[i].argmax() in top5_b[i] for i in range(len(pa))]))

    for kind in ("imagenet", "random"):
        a, b = proba["resnet18"][kind], proba["googlenet"][kind]
        out[f"agreement_{kind}"] = (agreement(a, b) + agreement(b, a)) / 2.0
    return out


def baseline_predictions(test):
    """Predictions of the week-2 MLP on the same test crops (stored PCA basis and weights)."""
    fres = read_json(REPO / "reports" / "fundamentals" / "results.json")
    features = fres["config"]["features"]
    k = int(features["components"])
    pca = PCA.load(REPO / "models" / "fundamentals" / f"pca_k{k}.npz")
    x = pca.transform(crop_data.as_vectors(test, int(features["crop_side"])), k,
                      whiten=bool(features["whiten"])).astype(np.float64)
    reported = fres["baseline"]["selected"]["mlp"]["test"]["per_crop"]["macro_f1"]
    return MLP.load(REPO / "models" / "fundamentals" / "mlp_baseline.npz").predict(x), reported


def feature_maps(model, val, cfg, seed):
    """Stage outputs of the trained WasteCNN for a few validation crops of different classes."""
    rng = np.random.default_rng(seed + 1)
    labels = val["labels"]
    classes = rng.permutation(np.unique(labels))[:int(cfg["crops"])]
    picks = sorted(int(rng.choice(np.flatnonzero(labels == c))) for c in classes)
    device = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(val["x"][picks])).to(device)
    with torch.no_grad():
        maps = [m.float().cpu().numpy() for m in model.feature_maps(eval_transform(x, 64))]
    keep = int(cfg["channels_per_stage"])
    arrays = {"crops": np.asarray(val["x"][picks]), "class_ids": labels[picks]}
    summary = {"crops": picks, "class_ids": labels[picks].tolist(), "stages": []}
    for s, m in enumerate(maps):
        strongest = np.argsort(-m.mean(axis=(0, 2, 3)))[:keep]
        arrays[f"stage{s + 1}"] = m[:, strongest]
        summary["stages"].append({"stage": s + 1, "channels": int(m.shape[1]), "size": list(m.shape[2:]),
                                  "shown_channels": strongest.tolist(),
                                  "share_of_channels_never_active": float(np.mean(m.max(axis=(0, 2, 3)) <= 0))})
    return arrays, summary


def weight_change(fine_tuned, arch):
    """Relative change ||W - W_imagenet|| / ||W_imagenet|| of every convolution kernel after fine-tuning."""
    original = {k: v.detach() for k, v in torch.load(pretrained_path(arch), map_location="cpu", weights_only=True).items()}
    rows = []
    for name, p in fine_tuned.named_parameters():
        if p.ndim == 4 and name in original:
            w0 = original[name].float()
            rows.append({"layer": name, "relative_change": float((p.detach().float().cpu() - w0).norm() / w0.norm())})
    return rows, original["conv1.weight"].numpy()


def conv3d_demo(processed, split, cfg):
    """Fixed 3D kernels over consecutive frames of the first scene of `split` with enough consecutive frames."""
    coco = read_json(processed / f"{split}.json")
    frames = {}
    for im in coco["images"]:
        frames.setdefault(im["scene"], []).append(im)
    n = int(cfg["frames"])
    chosen = None
    for scene in sorted(frames):
        ims = sorted(frames[scene], key=lambda im: im["frame"])
        for start in range(len(ims) - n + 1):
            window = ims[start:start + n]
            if all(b["frame"] - a["frame"] == 1 for a, b in zip(window, window[1:])):
                chosen = window
                break
        if chosen:
            break
    if chosen is None:
        raise RuntimeError(f"no {n} consecutive frames found in {split}")
    factor = int(cfg["downsample"])
    volume = []
    for im in chosen:
        grey = cv2.imread(str(processed / "images" / split / im["file_name"]), cv2.IMREAD_GRAYSCALE)
        if grey is None:
            raise FileNotFoundError(im["file_name"])
        volume.append(cv2.resize(grey, (grey.shape[1] // factor, grey.shape[0] // factor),
                                 interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0)
    volume = np.stack(volume)
    kernels = convolution.fixed_kernels()
    responses = convolution.conv3d_torch(volume, kernels)
    # torch's conv3d against the definition, on a patch (the loop is slow on whole frames)
    patch = volume[:, 40:72, 100:140]
    patch_torch = convolution.conv3d_torch(patch, kernels)
    max_error = max(float(np.abs(patch_torch[k] - convolution.conv3d_reference(patch, kernels[k])).max())
                    for k in kernels)
    if max_error > 1e-12:
        raise AssertionError(f"conv3d differs from its definition by {max_error}")
    # 2D convolution of every frame with the Sobel kernel = the 3D "spatial_edge" kernel
    frame_by_frame = np.stack([convolution.conv2d_torch(volume[t], convolution.SOBEL_X) for t in range(1, n - 1)])
    edge_2d_error = float(np.abs(frame_by_frame - responses["spatial_edge"]).max())
    ids = {im["id"]: i for i, im in enumerate(chosen)}
    boxes = [[] for _ in chosen]
    for a in coco["annotations"]:
        if a["image_id"] in ids:
            boxes[ids[a["image_id"]]].append(a["bbox"])
    t_mid = n // 2                                   # output frame t corresponds to input frame t + 1
    mask = convolution.box_mask(volume.shape[1:], boxes[t_mid + 1], factor)
    contrast = {k: convolution.inside_outside(responses[k][t_mid], mask) for k in kernels}
    arrays = {"volume": volume.astype(np.float32), "mask": mask, "shown_output_frame": t_mid,
              **{f"response_{k}": v.astype(np.float32) for k, v in responses.items()},
              **{f"kernel_{k}": v for k, v in kernels.items()}}
    summary = {"split": split, "scene": chosen[0]["scene"], "frames": [im["frame"] for im in chosen],
               "images": [im["file_name"] for im in chosen], "size": list(volume.shape[1:]), "downsample": factor,
               "objects_in_shown_frame": len(boxes[t_mid + 1]), "box_area_share": float(mask.mean()),
               "max_error_against_definition": max_error, "spatial_kernel_vs_2d_max_error": edge_2d_error,
               "inside_outside": contrast}
    return arrays, summary


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f3(v):
    return f"{v:.3f}"


def ci(block, key="macro_f1"):
    lo, hi = block["ci95"][key]
    return f"{block[key]:.3f} ({lo:.3f} to {hi:.3f})"


def diff_text(c):
    d, (lo, hi) = c["macro_f1"]["difference"], c["macro_f1"]["ci"]
    verdict = ("the whole interval is above zero" if lo > 0 else "the whole interval is below zero" if hi < 0
               else "the interval includes zero, so the test set does not separate the two")
    return f"{d:+.3f} (95% interval {lo:+.3f} to {hi:+.3f}; {verdict})"


def write_report(path, R, cfg, smoke):
    names = R["class_names"]
    L = []
    add = L.append
    add("# Classification with PyTorch (week 4)")
    add("")
    add(f"Generated by `tools/run_classify.py` on {R['generated']}, seed {R['seed']}, "
        f"{R['device'].get('device', 'cpu')}" + (" (**SMOKE RUN on a small subset: the numbers mean nothing**)" if smoke else "")
        + f". Training of the {len(R['runs'])} runs took {sum(r['train_minutes'] for r in R['runs']):.0f} minutes in total "
        f"(sum of the run records; runs that had finished before are not trained again); this pass of the stage took "
        f"{R['seconds'] / 60:.1f} minutes. Figures: `tools/plot_classify.py`.")
    add("")
    add("Every network here is defined in `wsc/models/classifiers.py` and trained by `wsc/train/classifier.py`. "
        "Runs are chosen on the validation split only. The test split is read once, at the end, for the "
        "selected run of each architecture.")
    add("")

    # 1 data and protocol
    d = R["data"]
    add("## 1. Data and protocol")
    add("")
    add(md_table(["split", "crops", "objects"] + names,
                 [[s, d[s]["crops"], d[s]["objects"]] + d[s]["class_counts"] for s in ("train", "val", "test")]))
    add("")
    c = cfg["common"]
    add(f"SortWaste object crops (128x128, at most four per object). Training: SGD with Nesterov momentum "
        f"{c['momentum']}, batch {c['batch_size']}, {c['warmup_epochs']} warm-up epochs then a cosine schedule to zero, "
        f"label smoothing {c['label_smoothing']}, loss weighted {c['class_weighting']} by class, float16 autocast with "
        f"gradient scaling, no weight decay on biases and batch-norm parameters. Augmentation on the GPU, training "
        f"only: random zoom window, any rotation, mirror flip, brightness, contrast and saturation (no hue change). "
        f"After every epoch the model is scored without augmentation on the validation crops and on a fixed sample "
        f"of {R['probe_crops']:,} training crops; the epoch with the best validation macro-F1 is kept.")
    add("")
    add("Because the crops of one object are not independent, intervals are 95% bootstrap intervals that resample "
        "whole objects. *Per object* means the class probabilities of an object's crops are averaged first.")
    add("")

    # 2 imagenet
    ic = R["imagenet_check"]
    add("## 2. ImageNet weights")
    add("")
    n_crops = len(ic["crops"])
    rows = []
    for arch, b in ic["networks"].items():
        rows.append([ARCH_TITLE[arch], b["load_report"]["tensors_copied"], f"{b['load_report']['parameter_values_copied']:,}",
                     ", ".join(b["load_report"]["ignored"]) or "none",
                     f"{f3(b['mean_top_probability'])} / {f3(b['mean_top_probability_random_weights'])}",
                     f"{b['distinct_top1']} / {b['distinct_top1_random_weights']}"])
    add(md_table(["network", "tensors copied", "parameters copied", "left out",
                  "mean top probability: ImageNet / random weights",
                  f"different top-1 labels for {n_crops} crops: ImageNet / random"], rows))
    add("")
    add("Every layer of the released files matched a layer of the networks defined here, by name and shape "
        "(`load_imagenet_weights` raises otherwise). The 1,000-class networks were then shown "
        f"{n_crops} validation crops, one per class, at 224x224. The two networks were trained independently; with "
        f"the ImageNet weights the top-1 label of one is among the top five of the other for "
        f"{100 * ic['agreement_imagenet']:.0f}% of the crops, with random weights for {100 * ic['agreement_random']:.0f}%. "
        "Their top three ImageNet labels:")
    add("")
    rows = []
    for i, cid in enumerate(ic["class_ids"]):
        rows.append([names[cid]] + ["; ".join(f"{t['label']} {t['p']:.2f}" for t in ic["networks"][a]["top3"][i])
                                    for a in ic["networks"]])
    add(md_table(["true class"] + [ARCH_TITLE[a] for a in ic["networks"]], rows))
    add("")
    nets = ic["networks"]
    most_confident = max(nets, key=lambda a: nets[a]["mean_top_probability_random_weights"])
    def span(values):
        values = sorted(values)
        return str(values[0]) if values[0] == values[-1] else f"{values[0]} to {values[-1]}"
    random_distinct = span(nets[a]["distinct_top1_random_weights"] for a in nets)
    trained_distinct = span(nets[a]["distinct_top1"] for a in nets)
    add("ImageNet has no waste-material classes, so the labels can at best be near misses (bottles, bags, cartons). "
        "The test is whether they are objects of a plausible kind, different for different crops and shared by the "
        "two networks. A confident answer alone proves nothing: with random weights "
        f"{ARCH_TITLE[most_confident]} is confident too (mean top probability "
        f"{nets[most_confident]['mean_top_probability_random_weights']:.3f}), but the random networks give the "
        f"{n_crops} crops {random_distinct} different answers (ImageNet weights: {trained_distinct}) and agree with "
        f"each other on "
        f"{100 * ic['agreement_random']:.0f}% of them.")
    add("")

    # 3 benchmark
    add("## 3. Architecture benchmark")
    add("")
    add("One row per architecture: the run with the best validation macro-F1 of its group. The baseline is the "
        "NumPy MLP of week 2 on 64 SVD features, evaluated on the same test crops.")
    add("")
    wb = next((b for b in R["benchmark"] if b["group"] == "wastecnn"), None)
    if wb is not None and wb["run"] != "wastecnn_reference":
        wr = next(r for r in R["runs"] if r["name"] == wb["run"])
        add(f"The WasteCNN group contains the reference, its seed repeats and the one-factor runs of section 5; the "
            f"best of them on validation is `{wb['run']}`, the reference with {wr['change']}. The other networks keep "
            f"the common settings (loss weighted {c['class_weighting']} by class); whether that change would help them "
            "too was not tested (section 8).")
        add("")
    rows = []
    for b in R["benchmark"]:
        rows.append([GROUP_TITLE[b["group"]], b["run"], f"{b['parameters']:,}", b["input_size"], b["best_epoch"],
                     f3(b["val"]["per_crop"]["macro_f1"]), ci(b["test"]["per_crop"]), ci(b["test"]["per_object"]),
                     f3(b["test"]["per_crop"]["accuracy"]), b["train_minutes"], b["peak_gpu_memory_reserved_mib"]])
    bl = R["baseline"]
    rows.append(["Baseline MLP (NumPy, week 2)", "mlp_baseline", "17,096", "32 (SVD 64)", "", "",
                 ci(bl["test"]["per_crop"]), ci(bl["test"]["per_object"]), f3(bl["test"]["per_crop"]["accuracy"]), "", ""])
    add(md_table(["model", "selected run", "parameters", "input", "epoch kept", "val macro-F1", "test macro-F1 per crop",
                  "test macro-F1 per object", "test accuracy", "train min", "peak GPU MiB"], rows))
    add("")
    for g in R["benchmark_missing"]:
        add(f"**{GROUP_TITLE[g]} is missing: every run of it diverged** (non-finite loss); see the run table below.")
        add("")
    best = R["selected_overall"]
    bb = next(b for b in R["benchmark"] if b["group"] == best)
    target = 0.40
    add(f"**Selected on validation: {GROUP_TITLE[best]}** (`{bb['run']}`), test macro-F1 "
        f"{bb['test']['per_crop']['macro_f1']:.3f} per crop. The provisional acceptance target of {target:.2f} "
        f"(`docs/DESIGN.md` section 8) is " + ("**met**." if bb["test"]["per_crop"]["macro_f1"] >= target else "**not met**."))
    add("")
    add("Paired differences on the test crops (model A minus model B, both scored on the same resample of objects "
        "in every bootstrap round):")
    add("")
    for comp in R["comparisons"]:
        add(f"- {comp['title']}: macro-F1 {diff_text(comp)}.")
    add("")
    if bl["week2_reported_macro_f1"] is not None:
        add(f"The baseline predictions were recomputed from the stored PCA basis and weights: macro-F1 "
            f"{bl['test']['per_crop']['macro_f1']:.3f}, the week-2 report says {bl['week2_reported_macro_f1']:.3f}.")
        add("")
    add("Learning-rate grids (validation macro-F1 of the epoch kept):")
    add("")
    rows = [[r["name"], r["change"], f3(r["best_val_macro_f1"]), r["best_epoch"], r["epochs"]]
            for r in R["runs"] if r["role"] in ("lr_grid", "control")]
    add(md_table(["run", "setting", "val macro-F1", "epoch kept", "epochs"], rows))
    add("")
    add("![training curves of the benchmark runs](benchmark_curves.png)")
    add("")
    add("![test macro-F1 with intervals](benchmark_test_f1.png)")
    add("")

    # 4 per class
    add("## 4. Per-class results of the selected model (test)")
    add("")
    pc = bb["test"]["per_crop"]
    blc = bl["test"]["per_crop"]
    rows = [[n, pc["support"][i], f3(pc["precision"][i]), f3(pc["recall"][i]), f3(pc["f1"][i]), f3(blc["f1"][i])]
            for i, n in enumerate(names)]
    add(md_table(["class", "test crops", "precision", "recall", "F1", "F1 of the baseline"], rows))
    add("")
    add("![confusion matrix](confusion_matrix.png)")
    add("")
    add("![per-class F1 of every benchmark model](per_class_f1.png)")
    add("")

    # 5 ablations
    s = R["seeds"]
    add("## 5. Controlled experiments on WasteCNN")
    add("")
    add(f"Each run changes one setting of the reference and keeps everything else, including the seed. "
        f"The reference itself, trained with {len(s['values'])} different seeds, reaches validation macro-F1 "
        f"{', '.join(f3(v) for v in s['values'])} (spread {s['spread']:.3f}): a difference smaller than that "
        f"spread is not read as an effect of the change.")
    add("")
    rows = []
    for a in R["ablations"]:
        rows.append([a["name"], a["change"], f3(a["best_val_macro_f1"]), f"{a['difference']:+.3f}",
                     "yes" if a["beyond_seed_spread"] else "no", a["best_epoch"], f3(a["train_macro_f1_last"]),
                     f3(a["val_macro_f1_last"]), f"{a['gap_last']:+.3f}", f"{a['val_loss_rise']:.3f}",
                     "yes" if a["diverged"] else ""])
    add(md_table(["run", "change", "val macro-F1", "vs reference", "beyond seed spread", "epoch kept",
                  "train F1 (last epoch)", "val F1 (last epoch)", "train - val", "val loss rise", "diverged"], rows))
    add("")
    add("*train F1* is measured on unaugmented training crops; *val loss rise* is the validation loss of the last "
        "epoch minus its lowest value (overfitting shows as a rise while the training score keeps improving).")
    add("")
    for a in R["ablations"]:
        if a["role"] == "reference":
            continue
        add(f"- **{a['name']}** ({a['change']}): " + a["reading"])
    add("")
    add("![ablation results](ablations.png)")
    add("")
    add("![overfitting and generalization](overfitting_curves.png)")
    add("")

    # 6 feature maps
    fm = R["feature_maps"]
    add("## 6. 2D convolution: what the trained networks compute")
    add("")
    add(f"Outputs of the four stages of the selected WasteCNN (`{fm['run']}`) for three validation crops; per stage "
        f"the {cfg['feature_maps']['channels_per_stage']} channels with the highest mean activation.")
    add("")
    add(md_table(["stage", "channels", "map size", "channels never active on these crops"],
                 [[st["stage"], st["channels"], "x".join(map(str, st["size"])), f"{100 * st['share_of_channels_never_active']:.0f}%"]
                  for st in fm["stages"]]))
    add("")
    add("![feature maps](feature_maps.png)")
    add("")
    wc = R["weight_change"]
    first = [r for r in wc["rows"] if r["layer"].startswith(("conv1", "layer1"))]
    last = [r for r in wc["rows"] if r["layer"].startswith("layer4")]
    add(f"First-layer filters: WasteCNN (learned from the crops alone) and ResNet-18 before and after fine-tuning "
        f"(`{wc['run']}`). Fine-tuning moved the kernels of the first stage by {100 * np.mean([r['relative_change'] for r in first]):.1f}% "
        f"of their norm on average and those of the last stage by {100 * np.mean([r['relative_change'] for r in last]):.1f}%: "
        + ("the early, generic filters change least." if np.mean([r['relative_change'] for r in first]) < np.mean([r['relative_change'] for r in last])
           else "here the early filters changed at least as much as the late ones."))
    add("")
    add("![first-layer filters](filters.png)")
    add("")
    add("![weight change per layer after fine-tuning](weight_change.png)")
    add("")

    # 7 conv3d
    c3 = R["conv3d"]
    add("## 7. 3D convolution over consecutive frames")
    add("")
    add(f"{len(c3['frames'])} consecutive frames (frames {c3['frames'][0]} to {c3['frames'][-1]}, 5 per second) of "
        f"validation scene {c3['scene']}, grey, {c3['size'][1]}x{c3['size'][0]}. Four hand-set 3x3x3 kernels, applied "
        f"with `torch.nn.functional.conv3d`; on a patch the result equals the definition written as a loop "
        f"(largest difference {c3['max_error_against_definition']:.1e}). The kernel that is non-zero only on the middle "
        f"frame reproduces a 2D convolution of each frame (difference {c3['spatial_kernel_vs_2d_max_error']:.1e}).")
    add("")
    rows = []
    for k, v in c3["inside_outside"].items():
        rows.append([k, f"{v['inside']:.4f}", f"{v['outside']:.4f}", f"{v['ratio']:.2f}"])
    add(md_table(["kernel", "mean |response| on objects", "elsewhere", "ratio"], rows))
    add("")
    io = c3["inside_outside"]
    sp, td = io["spatial_edge"]["ratio"], io["temporal_difference"]["ratio"]
    add(f"Object boxes cover {100 * c3['box_area_share']:.0f}% of the shown frame ({c3['objects_in_shown_frame']} objects). "
        "What each kernel shows:")
    add("")
    add(f"- *spatial edge* (a 2D kernel): object outlines in a single frame; on the objects {sp:.1f} times stronger "
        "than elsewhere. The vertical lines at the left and right border are an artefact of the zero padding: the "
        "kernel sees a step from the image to the zeros outside it.")
    add(f"- *temporal difference*: (frame t+1 - frame t-1) / 2, zero wherever nothing changes. Red where the picture "
        f"became brighter (a light object has arrived on the dark belt), blue where it became darker (one has left). "
        f"The two frames are 0.4 s apart and the objects move far in that time, so the colour often fills whole "
        f"objects rather than only their front and back edges. On the objects {td:.1f} times stronger than elsewhere.")
    add("- *temporal mean*: the objects smeared along the direction of travel, the still parts of the scene sharp.")
    add("- *moving edge*: only the edges that move.")
    add("")
    add("No single frame contains the direction or the speed of travel; the three temporal kernels show both, and a "
        "2D kernel cannot, whatever its weights. "
        + (f"On this footage, however, motion does not single out the objects better than edges do ({td:.1f} against "
           f"{sp:.1f}): everything on the belt moves together, so the temporal kernels respond wherever anything "
           "moves, labelled object or not, while a uniform belt surface gives no edges at all."
           if td <= sp else
           f"On this footage the time difference also singles out the objects better than the edges do ({td:.1f} "
           f"against {sp:.1f})."))
    add("")
    add("![3D convolution](conv3d.png)")
    add("")

    # 8 limits
    add("## 8. Limits")
    add("")
    add("- One dataset (two videos of one facility). The scores say how well the networks separate these eight "
        "classes on this belt, not how they would do elsewhere.")
    test_objects = d["test"]["class_objects"]
    rare = ", ".join(f"{names[i]} {test_objects[i]}" for i in np.argsort(test_objects)[:3])
    add(f"- The rare classes have few test objects ({rare}), "
        "so their F1 values are uncertain; the macro-F1 intervals include that uncertainty.")
    add("- One training run per setting, apart from the reference seeds: differences inside the seed spread are noise.")
    add("- GPU computation is not bit-for-bit repeatable (cuDNN chooses its algorithms at run time, float16 sums are "
        "ordered differently): evaluating the same weights twice can change the third decimal. Retraining with the "
        "same seed was not measured; differences inside the seed spread are not read as effects.")
    if wb is not None and wb["run"] != "wastecnn_reference":
        wa = next((a for a in R["ablations"] if a["name"] == wb["run"]), None)
        if wa is not None and wa["beyond_seed_spread"] and wa["difference"] > 0:
            add(f"- On WasteCNN, {wa['change']} raised validation macro-F1 by {wa['difference']:.3f}, beyond the seed "
                "spread. ResNet-18 and GoogLeNet were trained only with the common setting, so their scores may be "
                "below what the same networks reach with this change.")
            if "class weighting" in wa["change"]:
                add("- They were not retrained without class weighting, by design (the student's decision of "
                    "2026-11-15, experiment log C-04): without it WasteCNN finds far fewer of the rare contaminants "
                    "(validation recall of `metal` and `cardboard`), and catching contaminants is the purpose of the "
                    "controller. Macro-F1 weights every class equally and so prefers the unweighted trade; the "
                    "benchmark is still chosen on it, as designed.")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def ablation_reading(a, ref, spread):
    """One sentence per ablation, derived from the numbers (no claim the numbers do not support)."""
    d = a["best_val_macro_f1"] - ref["best_val_macro_f1"]
    if a["diverged"]:
        return "training diverged (non-finite loss)."
    if abs(d) <= spread:
        effect = f"validation macro-F1 changed by {d:+.3f}, inside the seed spread: no measurable effect."
    else:
        effect = f"validation macro-F1 {'rose' if d > 0 else 'fell'} by {abs(d):.3f}, more than the seed spread."
    gap_d = a["gap_last"] - ref["gap_last"]
    if gap_d > 0.05:
        effect += f" The train-validation gap at the last epoch grew from {ref['gap_last']:.3f} to {a['gap_last']:.3f} (more overfitting)."
    elif gap_d < -0.05:
        effect += f" The train-validation gap at the last epoch shrank from {ref['gap_last']:.3f} to {a['gap_last']:.3f}."
    return effect


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "classify.yaml"))
    ap.add_argument("--smoke", action="store_true", help="small subset and 2 epochs; writes to *_smoke folders")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    dirs = {"report": REPO / "reports" / f"classify{suffix}", "exp": REPO / "experiments" / f"classify{suffix}",
            "models": REPO / "models" / f"classify{suffix}"}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    data_dir = dirs["report"] / "data"
    data_dir.mkdir(exist_ok=True)

    device, device_info = setup_cuda()
    if device.type != "cuda" and not args.smoke:
        log("ERROR: no CUDA GPU available; the full stage would take days on the CPU. Run with --smoke to test the code.")
        return 1
    log(f"device: {device_info}")
    for arch in cfg["pretrained"]:
        if not pretrained_path(arch).exists():
            log(f"ERROR: {pretrained_path(arch)} is missing; run tools/download_weights.py")
            return 1

    names = crop_data.class_names()
    n_classes = len(names)
    limits = {"train": 1200, "val": 400, "test": 400} if args.smoke else {"train": 0, "val": 0, "test": 0}
    splits = {}
    for split in ("train", "val"):                     # the test split is loaded only after every decision
        d = crop_data.load_split(split, limit=limits[split], seed=seed)
        d["x"] = d["images"] if len(d["index"]) == len(d["images"]) else np.ascontiguousarray(d["images"][d["index"]])
        splits[split] = d
    rng = np.random.default_rng(seed)
    n_probe = min(int(cfg["common"]["probe_crops"]), len(splits["train"]["labels"]))
    if args.smoke:
        n_probe = min(n_probe, 300)
    probe = np.sort(rng.choice(len(splits["train"]["labels"]), n_probe, replace=False))
    data = {"train": (splits["train"]["x"], splits["train"]["labels"]),
            "val": (splits["val"]["x"], splits["val"]["labels"]), "probe": probe}
    log(f"crops: train {len(probe)} probe of {len(data['train'][1]):,}, val {len(data['val'][1]):,}")

    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "device": device_info, "class_names": names, "probe_crops": int(n_probe)}

    log("1. ImageNet weights")
    R["imagenet_check"] = imagenet_check(splits["val"], int(cfg["evaluation"]["imagenet_check_crops"]), device, seed)
    ic = R["imagenet_check"]
    for arch, b in ic["networks"].items():
        log(f"   {arch}: mean top probability {b['mean_top_probability']:.3f} (random weights "
            f"{b['mean_top_probability_random_weights']:.3f}), {b['distinct_top1']} different top-1 labels "
            f"(random {b['distinct_top1_random_weights']}); first crop: {b['top3'][0][0]['label']}")
    log(f"   agreement of the two networks: {ic['agreement_imagenet']:.2f} (random weights {ic['agreement_random']:.2f})")

    runs = plan_runs(cfg, seed, n_classes, args.smoke)
    log(f"2-4. {len(runs)} training runs")
    for i, run in enumerate(runs):
        log(f"--- run {i + 1}/{len(runs)}: {run['name']}")
        run["summary"] = train_run(run, data, dirs, device)

    def row(run):
        s = run["summary"]
        hist = read_csv(dirs["exp"] / run["name"] / "metrics.csv")
        val_loss = [float(h["val_loss"]) for h in hist]
        return {"name": run["name"], "group": run["group"], "role": run["role"], "change": run["change"],
                "arch": run["cfg"]["arch"], "pretrained": run["cfg"]["pretrained"], "lr": run["cfg"]["lr"],
                "epochs": int(run["cfg"]["epochs"]), "parameters": s["parameters"],
                "best_val_macro_f1": s["best"]["val_macro_f1"], "best_epoch": s["best"]["epoch"],
                "train_macro_f1_at_best": s["best"]["train_macro_f1"],
                "train_macro_f1_last": s["last"]["train_macro_f1"], "val_macro_f1_last": s["last"]["val_macro_f1"],
                "gap_last": s["last"]["train_macro_f1"] - s["last"]["val_macro_f1"],
                "val_loss_min": min(val_loss), "val_loss_last": val_loss[-1], "val_loss_rise": val_loss[-1] - min(val_loss),
                "train_minutes": s["train_minutes"], "images_per_second": s["images_per_second_mean"],
                "peak_gpu_memory_reserved_mib": s["peak_gpu_memory_reserved_mib"], "diverged": s["diverged"]}

    R["runs"] = [row(r) for r in runs]
    by_name = {r["name"]: r for r in R["runs"]}

    # Selection on validation
    selection = {}
    for g in BENCHMARK_GROUPS:
        members = [r for r in R["runs"] if r["group"] == g and not r["diverged"]]
        if members:
            selection[g] = max(members, key=lambda r: r["best_val_macro_f1"])["name"]
    R["selection"] = selection
    R["benchmark_missing"] = [g for g in BENCHMARK_GROUPS if g not in selection]
    for g in R["benchmark_missing"]:
        log(f"WARNING: every run of {g} diverged; it is left out of the benchmark")
    R["selected_overall"] = max(selection, key=lambda g: by_name[selection[g]]["best_val_macro_f1"])
    log(f"selected on validation: {selection}; overall: {R['selected_overall']}")

    ref = by_name["wastecnn_reference"]
    seed_values = [ref["best_val_macro_f1"]] + [r["best_val_macro_f1"] for r in R["runs"] if r["role"] == "seed"]
    spread = float(max(seed_values) - min(seed_values))
    R["seeds"] = {"values": seed_values, "mean": float(np.mean(seed_values)), "std": float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else 0.0,
                  "spread": spread}
    R["ablations"] = []
    for r in R["runs"]:
        if r["group"] == "wastecnn":
            a = {**r, "difference": r["best_val_macro_f1"] - ref["best_val_macro_f1"],
                 "beyond_seed_spread": bool(abs(r["best_val_macro_f1"] - ref["best_val_macro_f1"]) > spread)}
            a["reading"] = ablation_reading(r, ref, spread) if r["role"] != "reference" else ""
            R["ablations"].append(a)

    # Evaluation of the selected runs: validation, then (only now) test
    log("5. evaluation of the selected runs")
    test = crop_data.load_split("test", limit=limits["test"], seed=seed)
    test["x"] = test["images"] if len(test["index"]) == len(test["images"]) else np.ascontiguousarray(test["images"][test["index"]])
    n_boot = 200 if args.smoke else int(cfg["evaluation"]["bootstrap"])
    run_of = {r["name"]: r for r in runs}
    preds, R["benchmark"] = {}, []
    for g in BENCHMARK_GROUPS:
        if g not in selection:
            continue
        run = run_of[selection[g]]
        model = load_trained(run, dirs, device)
        size = int(run["cfg"]["input_size"])
        # an untimed pass first: cuDNN searches its algorithms once per new input shape (the last, partial
        # batch is a shape of its own), and that search must not be part of the timing
        predict_logits(model, splits["val"]["x"], size, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_val = softmax(predict_logits(model, splits["val"]["x"], size, device).astype(np.float64))
        if device.type == "cuda":
            torch.cuda.synchronize()
        speed = len(p_val) / (time.perf_counter() - t0)
        p_test = softmax(predict_logits(model, test["x"], size, device).astype(np.float64))
        preds[g] = {"val": p_val, "test": p_test}
        entry = {"group": g, "run": run["name"], "arch": run["cfg"]["arch"], "input_size": size,
                 "parameters": by_name[run["name"]]["parameters"], "best_epoch": by_name[run["name"]]["best_epoch"],
                 "train_minutes": by_name[run["name"]]["train_minutes"],
                 "peak_gpu_memory_reserved_mib": by_name[run["name"]]["peak_gpu_memory_reserved_mib"],
                 "val_macro_f1_during_training": by_name[run["name"]]["best_val_macro_f1"],
                 "inference_crops_per_second_batch256": round(speed, 1),
                 "val": evaluate_probabilities(p_val, splits["val"]["labels"], splits["val"]["objects"], n_classes, n_boot, seed),
                 "test": evaluate_probabilities(p_test, test["labels"], test["objects"], n_classes, n_boot, seed)}
        R["benchmark"].append(entry)
        np.savez_compressed(data_dir / f"predictions_{g}.npz", val=p_val.astype(np.float32), test=p_test.astype(np.float32))
        log(f"   {g}: val {entry['val']['per_crop']['macro_f1']:.3f}, test {entry['test']['per_crop']['macro_f1']:.3f} per crop, "
            f"{entry['test']['per_object']['macro_f1']:.3f} per object")
        if g == "wastecnn":
            fm_arrays, fm_summary = feature_maps(model, splits["val"], cfg["feature_maps"], seed)
            fm_summary["run"] = run["name"]
            np.savez_compressed(data_dir / "feature_maps.npz", **fm_arrays,
                                wastecnn_conv1=model.stages[0][0].weight.detach().float().cpu().numpy())
            R["feature_maps"] = fm_summary
        if g == "resnet18_imagenet":
            rows, conv1_imagenet = weight_change(model, "resnet18")
            R["weight_change"] = {"run": run["name"], "rows": rows}
            np.savez_compressed(data_dir / "filters_resnet18.npz", imagenet=conv1_imagenet,
                                fine_tuned=model.conv1.weight.detach().float().cpu().numpy())
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    np.savez_compressed(data_dir / "labels.npz", val=splits["val"]["labels"], test=test["labels"],
                        val_objects=splits["val"]["objects"], test_objects=test["objects"])

    base_pred, reported = baseline_predictions(test)
    base_proba = np.eye(n_classes)[base_pred]
    R["baseline"] = {"test": evaluate_probabilities(base_proba, test["labels"], test["objects"], n_classes, n_boot, seed),
                     "week2_reported_macro_f1": None if args.smoke else reported,
                     "note": "the MLP gives a class, not probabilities: per object, the majority of its crops' answers decides"}
    np.savez_compressed(data_dir / "predictions_baseline.npz", test=base_proba.astype(np.float32))

    comparisons = []
    test_pred = {g: p["test"].argmax(1) for g, p in preds.items()}
    pairs = [(R["selected_overall"], "baseline", f"{GROUP_TITLE[R['selected_overall']]} minus the baseline MLP"),
             ("resnet18_imagenet", "googlenet_imagenet", "ResNet-18 minus GoogLeNet (both fine-tuned from ImageNet)"),
             ("resnet18_imagenet", "resnet18_scratch", "ResNet-18 from ImageNet weights minus ResNet-18 from random weights (transfer learning)"),
             ("wastecnn", "baseline", "WasteCNN minus the baseline MLP")]
    for a, b, title in pairs:
        pa = test_pred.get(a)
        pb = base_pred if b == "baseline" else test_pred.get(b)
        if pa is None or pb is None:
            continue
        comp = paired_bootstrap_by_group(test["labels"], pa, pb, test["objects"], n_classes, n_boot, seed)
        comparisons.append({"a": a, "b": b, "title": title, **comp})
    R["comparisons"] = comparisons

    log("7. 3D convolution")
    c3_arrays, R["conv3d"] = conv3d_demo(REPO / "data" / "processed" / "sortwaste", "val", cfg["conv3d"])
    np.savez_compressed(data_dir / "conv3d.npz", **c3_arrays)

    d = {}
    for split, sd in (("train", splits["train"]), ("val", splits["val"]), ("test", test)):
        objs, first = np.unique(sd["objects"], return_index=True)
        d[split] = {"crops": int(len(sd["labels"])), "objects": int(len(objs)),
                    "class_counts": np.bincount(sd["labels"], minlength=n_classes).tolist(),
                    "class_objects": np.bincount(sd["labels"][first], minlength=n_classes).tolist()}
    R["data"] = d
    selected = by_name[selection[R["selected_overall"]]]
    write_json(dirs["models"] / "selected.json", {
        "group": R["selected_overall"], "run": selected["name"], "weights": f"{selected['name']}/best.pt",
        "config": run_of[selected["name"]]["cfg"], "class_names": names,
        "val_macro_f1": selected["best_val_macro_f1"], "chosen_by": "best validation macro-F1 among the benchmark groups"})
    R["seconds"] = round(time.time() - t_start, 1)
    write_json(dirs["report"] / "results.json", R)
    write_report(dirs["report"] / "CLASSIFY_REPORT.md", R, cfg, args.smoke)
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {dirs['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
