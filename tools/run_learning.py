#!/usr/bin/env python3
"""Stage "learning": week 3, on the CPU, with NumPy only.

    1. Optimizers: GD, SGD, Momentum, Nesterov on a 2-D ravine and on the baseline task
    2. Activation study: step, sigmoid, tanh, ReLU in a five-hidden-layer MLP
    3. Initialization study: zeros, small normal, Xavier, He in the same network
    4. Hebb's rule and Oja's rule against the SVD of week 2
    5. Winner-take-all competitive learning on colour features
    6. Error-correction learning: perceptron and delta rule (recognition)
    7. Restricted Boltzmann machine trained by contrastive divergence
    8. Hopfield associative memory (association)
    9. Function approximation with the MLP

Writes reports/learning/LEARNING_REPORT.md, results.json, data/*.csv|npz; the figures are drawn
afterwards by tools/plot_learning.py. Needs the outputs of the stage "fundamentals".

Usage:
    python tools/run_learning.py            # about 2 minutes
    python tools/run_learning.py --smoke    # small subset, few steps; writes to reports/learning_smoke
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsc.core import read_json, write_csv, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.evaluation.classification import evaluate  # noqa: E402
from wsc.fundamentals.activations import log_softmax  # noqa: E402
from wsc.fundamentals.mlp import MLP  # noqa: E402
from wsc.fundamentals.optimizers import Momentum, make_optimizer, stability_limit  # noqa: E402
from wsc.fundamentals.training import (balanced_class_weights, fit, fit_regression,  # noqa: E402
                                       layer_statistics)
from wsc.learning_rules.associative import Hopfield, corrupt, overlap  # noqa: E402
from wsc.learning_rules.competitive import (WinnerTakeAll, contingency, normalized_mutual_information,  # noqa: E402
                                            purity)
from wsc.learning_rules.delta_rule import DeltaRuleNeuron, Perceptron, least_squares  # noqa: E402
from wsc.learning_rules.hebbian import train_linear_neuron  # noqa: E402
from wsc.learning_rules.rbm import RBM  # noqa: E402
from wsc.tensor_math.sandbox import block_mean  # noqa: E402
from wsc.tensor_math.svd import PCA  # noqa: E402


def log(message):
    print(f"[learning] {message}", flush=True)


def train_classifier(model, optimizer, feats, labels, n_classes, epochs, batch_size, seed, class_weights=None,
                     weight_decay=0.0):
    """Train and record, after every epoch, loss and macro-F1 on the training and validation splits."""
    def on_epoch(epoch, row):
        for split in ("train", "val"):
            logits = model.forward(feats[split])
            scores = evaluate(labels[split], logits.argmax(axis=1), n_classes)
            row[f"{split}_loss"] = float(-log_softmax(logits)[np.arange(len(logits)), labels[split]].mean())
            row[f"{split}_macro_f1"] = scores["macro_f1"]
            row[f"{split}_accuracy"] = scores["accuracy"]
    t0 = time.time()
    history = fit(model, feats["train"], labels["train"], optimizer, epochs, batch_size, seed, class_weights,
                  weight_decay, on_epoch)
    return history, round(time.time() - t0, 1)


# --------------------------------------------------------------------------- #
# 1. Optimizers
# --------------------------------------------------------------------------- #
def part_optimizers(data_dir, exp_dir, feats, labels, n_classes, cfg, baseline, seed):
    out = {}
    q = cfg["quadratic"]
    a, start = np.array(q["curvatures"], float), np.array(q["start"], float)
    paths, rows = {}, []
    for name in ("gd", "sgd", "momentum", "nesterov"):
        rng = np.random.default_rng(seed)
        w = [start.copy()]
        opt = make_optimizer(name, q["lr"], q["momentum"])
        path = [start.copy()]
        for _ in range(int(q["steps"])):
            grad = a * w[0]
            if name == "sgd":                    # stochastic gradient: the true gradient plus noise
                grad = grad + rng.normal(0.0, q["gradient_noise"], 2)
            opt.step(w, [grad])
            path.append(w[0].copy())
        path = np.array(path)
        f = 0.5 * (a * path ** 2).sum(axis=1)
        paths[name] = path
        below = np.flatnonzero(f < 0.01)
        rows.append({"optimizer": name, "f_start": float(f[0]), "f_after_10_steps": float(f[10]),
                     "f_after_40_steps": float(f[min(40, len(f) - 1)]), "f_last": float(f[-1]),
                     "first_step_with_f_below_0.01": int(below[0]) if len(below) else None})
    np.savez(data_dir / "optimizer_paths.npz", curvatures=a, **paths)
    out["quadratic"] = {"settings": q, "rows": rows, "steepest_curvature": float(a.max()),
                        "largest_stable_lr": {n: stability_limit(n, q["momentum"]) / float(a.max())
                                              for n in ("gd", "momentum", "nesterov")}}

    t = cfg["task"]
    hp = baseline["hyperparameters"]
    weights = balanced_class_weights(labels["train"], n_classes) if hp["class_weighting"] == "balanced" else None
    out["task"] = {"layer_sizes": hp["layer_sizes"], "lr": hp["learning_rate"], "weight_decay": hp["weight_decay"],
                   "class_weighting": hp["class_weighting"], "epochs": t["epochs"], "batch_size": t["batch_size"],
                   "updates_per_epoch": {"gd": 1, "minibatch": int(np.ceil(len(labels["train"]) / t["batch_size"]))},
                   "rows": []}
    curves = {}
    for name in t["compared"]:
        model = MLP(hp["layer_sizes"], hp["hidden_activation"], init=hp["initializer"], seed=seed)
        batch = len(labels["train"]) if name == "gd" else t["batch_size"]
        history, seconds = train_classifier(model, make_optimizer(name, hp["learning_rate"], t["momentum"]), feats,
                                            labels, n_classes, t["epochs"], batch, seed, weights, hp["weight_decay"])
        curves[name] = history
        write_csv(exp_dir / f"optimizer_{name}" / "metrics.csv", history)
        best = max(history, key=lambda h: h["val_macro_f1"])
        out["task"]["rows"].append({
            "optimizer": name, "train_loss_epoch_1": history[0]["train_loss"],
            "train_loss_epoch_10": history[min(9, len(history) - 1)]["train_loss"],
            "train_loss_last": history[-1]["train_loss"], "best_val_macro_f1": best["val_macro_f1"],
            "best_epoch": best["epoch"], "seconds": seconds})
    write_csv(data_dir / "optimizer_curves.csv", [
        {"epoch": e + 1, **{f"{n}_{k}": h[e][k] for n, h in curves.items() for k in ("train_loss", "val_macro_f1")}}
        for e in range(t["epochs"])])
    return out


# --------------------------------------------------------------------------- #
# 2 and 3. Activation and initialization studies
# --------------------------------------------------------------------------- #
def part_study(data_dir, exp_dir, feats, labels, n_classes, cfg, seed, factor):
    """factor = "activation" (Xavier init for all) or "initializer" (ReLU for all)."""
    sizes = [feats["train"].shape[1]] + list(cfg["hidden"]) + [n_classes]
    values = cfg["activations"] if factor == "activation" else cfg["initializers"]
    probe_x, probe_y = feats["train"][:cfg["probe_batch"]], labels["train"][:cfg["probe_batch"]]
    rows, layer_rows, curves = [], [], {}
    for value in values:
        activation, init = (value, "xavier") if factor == "activation" else ("relu", value)
        model = MLP(sizes, activation, init=init, seed=seed)
        before = layer_statistics(model, probe_x, probe_y)
        history, seconds = train_classifier(model, Momentum(cfg["lr"], cfg["momentum"]), feats, labels, n_classes,
                                            cfg["epochs"], cfg["batch_size"], seed)
        after = layer_statistics(model, probe_x, probe_y)
        curves[value] = history
        write_csv(exp_dir / f"{factor}_{value}" / "metrics.csv", history)
        for b, a_ in zip(before, after):
            layer_rows.append({factor: value, "layer": b["layer"], "output_std_at_start": b["output_std"],
                               "gradient_at_start": b["mean_abs_weight_gradient"],
                               "output_std_after_training": a_["output_std"],
                               "gradient_after_training": a_["mean_abs_weight_gradient"]})
        best = max(history, key=lambda h: h["val_macro_f1"])
        first, last_hidden = before[0]["mean_abs_weight_gradient"], before[-2]["mean_abs_weight_gradient"]
        rows.append({factor: value, "train_loss_epoch_1": history[0]["train_loss"],
                     "train_loss_last": history[-1]["train_loss"], "train_macro_f1_last": history[-1]["train_macro_f1"],
                     "best_val_macro_f1": best["val_macro_f1"], "best_epoch": best["epoch"],
                     "gradient_first_layer_at_start": first, "gradient_last_hidden_layer_at_start": last_hidden,
                     "gradient_ratio_first_to_last_hidden": first / last_hidden if last_hidden > 0 else None,
                     "output_std_last_hidden_at_start": before[-2]["output_std"], "seconds": seconds})
    write_csv(data_dir / f"{factor}_layers.csv", layer_rows)
    write_csv(data_dir / f"{factor}_curves.csv", [
        {"epoch": e + 1, **{f"{v}_{k}": h[e][k] for v, h in curves.items() for k in ("train_loss", "val_macro_f1")}}
        for e in range(cfg["epochs"])])
    return {"layer_sizes": sizes, "fixed": "Xavier initialization" if factor == "activation" else "ReLU activation",
            "rows": rows, "layers": layer_rows, "uniform_loss": float(np.log(n_classes))}


# --------------------------------------------------------------------------- #
# 4. Hebb and Oja
# --------------------------------------------------------------------------- #
def part_hebbian(data_dir, vectors, pca, cfg, seed, side):
    centred = vectors - pca.mean
    v1 = pca.components[0].astype(np.float64)
    out = {"inputs": int(centred.shape[1]), "samples": int(centred.shape[0]), "lr": cfg["lr"], "steps": cfg["steps"],
           "first_eigenvalue": float(pca.singular_values[0] ** 2 / (pca.n_samples - 1))}
    histories, weights = {}, {}
    for rule in ("hebb", "oja"):
        w, history = train_linear_neuron(centred, rule, cfg["lr"], int(cfg["steps"]), seed, reference=v1)
        histories[rule], weights[rule] = history, w
        out[rule] = {"final_norm": history[-1]["norm"], "final_abs_cosine_to_svd": history[-1]["abs_cosine"],
                     "start_abs_cosine_to_svd": history[0]["abs_cosine"]}
    projection = centred.astype(np.float64) @ (weights["oja"] / np.linalg.norm(weights["oja"]))
    out["oja"]["variance_of_output"] = float(projection.var(ddof=1))
    reached = next((h["step"] for h in histories["oja"] if h["abs_cosine"] >= 0.99), None)
    out["oja"]["first_step_with_abs_cosine_0.99"] = reached
    write_csv(data_dir / "hebbian.csv", [
        {"step": a["step"], "hebb_norm": a["norm"], "hebb_abs_cosine": a["abs_cosine"], "oja_norm": b["norm"],
         "oja_abs_cosine": b["abs_cosine"]} for a, b in zip(histories["hebb"], histories["oja"])])
    sign = 1.0 if weights["oja"] @ v1 >= 0 else -1.0
    np.savez(data_dir / "hebbian_vectors.npz", svd=v1.reshape(side, side, 3),
             oja=(sign * weights["oja"] / np.linalg.norm(weights["oja"])).reshape(side, side, 3))
    return out


# --------------------------------------------------------------------------- #
# 5. Competitive learning
# --------------------------------------------------------------------------- #
def colour_features(vectors, side):
    """Mean and standard deviation of each colour channel over the central half of the crop."""
    images = vectors.reshape(-1, side, side, 3).astype(np.float64)
    q = side // 4
    centre = images[:, q:side - q, q:side - q, :].reshape(len(images), -1, 3)
    return np.hstack([centre.mean(axis=1), centre.std(axis=1)])


def part_competitive(data_dir, vec, labels, names, cfg, seed, side):
    raw = {s: colour_features(vec[s], side) for s in ("train", "val")}
    mean, std = raw["train"].mean(axis=0), raw["train"].std(axis=0)
    x = {s: (raw[s] - mean) / std for s in raw}
    net = WinnerTakeAll(cfg["units"], cfg["lr"], seed)
    history = net.fit(x["train"], int(cfg["epochs"]))
    out = {"units": cfg["units"], "features": "mean and standard deviation of R, G, B over the crop centre (6 numbers)",
           "quantization_error": [h["quantization_error"] for h in history], "wins_train": history[-1]["wins"]}
    rng = np.random.default_rng(seed)
    for split in ("train", "val"):
        clusters = net.winners(x[split])
        table = contingency(clusters, labels[split], cfg["units"], len(names))
        shuffled = contingency(clusters, rng.permutation(labels[split]), cfg["units"], len(names))
        out[split] = {"purity": purity(table), "nmi": normalized_mutual_information(table),
                      "largest_class_share": float(np.bincount(labels[split]).max() / len(labels[split])),
                      "nmi_with_shuffled_labels": normalized_mutual_information(shuffled),
                      "purity_with_shuffled_labels": purity(shuffled), "contingency": table.tolist()}
    prototypes_rgb = np.clip(net.prototypes[:, :3] * std[:3] + mean[:3], 0.0, 1.0)
    np.savez(data_dir / "competitive.npz", contingency_val=np.array(out["val"]["contingency"]),
             prototypes_rgb=prototypes_rgb, wins=np.array(history[-1]["wins"]),
             quantization_error=np.array(out["quantization_error"]))
    out["prototype_mean_rgb"] = prototypes_rgb.tolist()
    return out


# --------------------------------------------------------------------------- #
# 6. Error-correction learning
# --------------------------------------------------------------------------- #
def part_error_correction(data_dir, feats, labels, names, cfg, seed):
    out = {}
    gates = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    toy = {}
    for gate, target in (("AND", [0, 0, 0, 1]), ("XOR", [0, 1, 1, 0])):
        p = Perceptron(2)
        mistakes = p.fit(gates, np.array(target), epochs=25, seed=seed)
        toy[gate] = mistakes + [0] * (25 - len(mistakes))
        out[f"perceptron_{gate}"] = {"epochs_run": len(mistakes), "converged": mistakes[-1] == 0,
                                     "mistakes_in_total": int(sum(mistakes)),
                                     "correct_of_4": int((p.predict(gates) == np.array(target)).sum())}

    a, b = (names.index(c) for c in cfg["classes"])
    data = {}
    for split in ("train", "val"):
        keep = np.isin(labels[split], [a, b])
        data[split] = (feats[split][keep], (labels[split][keep] == a).astype(np.int64))
    (xtr, ttr), (xva, tva) = data["train"], data["val"]
    out["task"] = {"positive": cfg["classes"][0], "negative": cfg["classes"][1], "train_crops": int(len(ttr)),
                   "val_crops": int(len(tva)), "majority_share_val": float(max(tva.mean(), 1 - tva.mean()))}
    curve = []
    perceptron = Perceptron(xtr.shape[1])
    perceptron.fit(xtr, ttr, int(cfg["epochs"]), seed=seed, on_epoch=lambda e, m: curve.append({
        "epoch": e, "perceptron_mistakes": m,
        "perceptron_train_accuracy": float((perceptron.predict(xtr) == ttr).mean()),
        "perceptron_val_accuracy": float((perceptron.predict(xva) == tva).mean())}))
    neuron = DeltaRuleNeuron(xtr.shape[1])
    extra = []
    neuron.fit(xtr, ttr, int(cfg["epochs"]), cfg["delta_lr"], seed=seed, on_epoch=lambda e, mse: extra.append({
        "delta_train_mse": mse, "delta_train_accuracy": float(((neuron.output(xtr) >= 0.5) == ttr).mean()),
        "delta_val_accuracy": float(((neuron.output(xva) >= 0.5) == tva).mean())}))
    w, bias = least_squares(xtr, ttr)
    best_mse = float(np.mean((xtr @ w + bias - ttr) ** 2))
    rows = [{**c, **e, "least_squares_mse": best_mse} for c, e in zip(curve, extra)]
    for i, r in enumerate(rows):
        r["toy_AND_mistakes"], r["toy_XOR_mistakes"] = (toy["AND"][i], toy["XOR"][i]) if i < 25 else ("", "")
    write_csv(data_dir / "error_correction.csv", rows)
    val_acc = [r["perceptron_val_accuracy"] for r in rows]
    out["perceptron"] = {"mistakes_first_epoch": rows[0]["perceptron_mistakes"],
                         "mistakes_last_epoch": rows[-1]["perceptron_mistakes"],
                         "fewest_mistakes_in_an_epoch": min(r["perceptron_mistakes"] for r in rows),
                         "val_accuracy_last": val_acc[-1], "val_accuracy_min": min(val_acc), "val_accuracy_max": max(val_acc),
                         "train_accuracy_last": rows[-1]["perceptron_train_accuracy"]}
    out["delta_rule"] = {"train_mse_first_epoch": rows[0]["delta_train_mse"], "train_mse_last": rows[-1]["delta_train_mse"],
                         "least_squares_mse": best_mse, "val_accuracy_last": rows[-1]["delta_val_accuracy"],
                         "train_accuracy_last": rows[-1]["delta_train_accuracy"],
                         "max_weight_difference_to_least_squares": float(np.max(np.abs(neuron.w - w)))}
    out["least_squares"] = {"val_accuracy": float(((xva @ w + bias >= 0.5) == tva).mean()),
                            "train_accuracy": float(((xtr @ w + bias >= 0.5) == ttr).mean())}
    return out


# --------------------------------------------------------------------------- #
# 7 and 8. Binary patterns: RBM and Hopfield
# --------------------------------------------------------------------------- #
def binary_patterns(vectors, side_in, side_out):
    """Grey-scale crops at side_out x side_out, each thresholded at its own mean: 1 = brighter than average."""
    images = vectors.reshape(-1, side_in, side_in, 3)
    grey = block_mean(images, side_in // side_out).mean(axis=3).reshape(len(images), -1).astype(np.float64)
    return (grey > grey.mean(axis=1, keepdims=True)).astype(np.float64)


def part_rbm(data_dir, patterns, cfg, seed):
    train, val = patterns["train"], patterns["val"]
    rng = np.random.default_rng(seed)
    # Control patterns: every pixel keeps its own on-probability, but each pixel column is shuffled
    # across the crops, which destroys the spatial structure of the individual pattern.
    scrambled = np.column_stack([rng.permutation(val[:, j]) for j in range(val.shape[1])])
    probe = train[:len(val)]
    rbm = RBM(train.shape[1], cfg["hidden"], seed=seed, visible_mean=train.mean(axis=0))
    rows = []

    def measure(epoch):
        row = {"epoch": epoch}
        for name, data in (("train", probe), ("val", val)):
            recon = rbm.reconstruct(data)
            row[f"{name}_reconstruction_mse"] = float(np.mean((recon - data) ** 2))
            row[f"{name}_wrong_pixels"] = float(np.mean((recon >= 0.5) != (data >= 0.5)))
            row[f"{name}_free_energy"] = float(rbm.free_energy(data).mean())
        row["scrambled_free_energy"] = float(rbm.free_energy(scrambled).mean())
        row["free_energy_gap_scrambled_minus_val"] = row["scrambled_free_energy"] - row["val_free_energy"]
        rows.append(row)

    measure(0)
    t0 = time.time()
    rbm.fit(train, int(cfg["epochs"]), cfg["lr"], cfg["batch_size"], cfg["cd_steps"], on_epoch=measure)
    seconds = round(time.time() - t0, 1)
    write_csv(data_dir / "rbm.csv", rows)
    mean_pixel = train.mean(axis=0)
    side = int(cfg["side"])
    show = val[:: max(1, len(val) // 10)][:10]
    np.savez(data_dir / "rbm_images.npz", originals=show.reshape(-1, side, side),
             reconstructions=rbm.reconstruct(show).reshape(-1, side, side),
             filters=rbm.W.T[:32].reshape(-1, side, side))
    return {"visible": int(train.shape[1]), "hidden": cfg["hidden"], "parameters": int(rbm.W.size + rbm.a.size + rbm.b.size),
            "epochs": cfg["epochs"], "seconds": seconds, "pixels_on_share": float(train.mean()),
            "baseline_wrong_pixels_using_pixel_means": float(np.mean((mean_pixel >= 0.5)[None, :] != (val >= 0.5))),
            "start": rows[0], "end": rows[-1]}


def part_hopfield(data_dir, crop_patterns, cfg, seed):
    n = crop_patterns.shape[1]
    rng = np.random.default_rng(seed)
    sources = {"random": rng.choice([-1.0, 1.0], size=(max(cfg["loads"]), n)),
               "crops": 2.0 * crop_patterns[rng.choice(len(crop_patterns), max(cfg["loads"]), replace=False)] - 1.0}
    rows, example = [], {}
    for load in cfg["loads"]:
        row = {"patterns": load, "load": load / n}
        for kind, bank in sources.items():
            stored = bank[:load]
            net = Hopfield(n).store(stored)
            exact, overlaps, sweeps = 0, [], []
            for p in stored[:cfg["cues"]]:
                cue = corrupt(p, cfg["flip_fraction"], rng)
                recalled, energies = net.recall(cue, rng)
                exact += int(np.array_equal(recalled, p))
                overlaps.append(overlap(recalled, p))
                sweeps.append(len(energies) - 1)
                if kind == "crops" and load == cfg["loads"][1] and not example:
                    example = {"stored": p, "cue": cue, "recalled": recalled, "energies": np.array(energies)}
            tested = min(load, cfg["cues"])
            row[f"{kind}_recalled_exactly"] = exact / tested
            row[f"{kind}_mean_overlap"] = float(np.mean(overlaps))
            row[f"{kind}_mean_sweeps"] = float(np.mean(sweeps))
        rows.append(row)
    write_csv(data_dir / "hopfield.csv", rows)
    side = int(cfg["side"])
    np.savez(data_dir / "hopfield_example.npz", **{k: (v.reshape(side, side) if v.size == n else v)
                                                  for k, v in example.items()})
    pair_overlap = {}
    for kind, bank in sources.items():
        g = bank[:40] @ bank[:40].T / n
        pair_overlap[kind] = float(np.abs(g[np.triu_indices(len(g), 1)]).mean())

    def largest_ok(kind):
        ok = [r["patterns"] for r in rows if r[f"{kind}_recalled_exactly"] == 1.0]
        return max(ok) if ok else 0
    return {"units": n, "flip_fraction": cfg["flip_fraction"], "theoretical_capacity_random": round(0.138 * n, 1),
            "rows": rows, "mean_abs_overlap_between_patterns": pair_overlap,
            "largest_load_with_all_cues_recalled": {k: largest_ok(k) for k in sources},
            "example_energy_start_end": [float(example["energies"][0]), float(example["energies"][-1])],
            "example_patterns_stored": cfg["loads"][1]}


# --------------------------------------------------------------------------- #
# 9. Function approximation
# --------------------------------------------------------------------------- #
def part_approximation(data_dir, cfg, seed):
    def target(x):
        return np.sin(2.0 * np.pi * x) + 0.3 * x

    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (cfg["train_points"], 1))
    t = target(x) + rng.normal(0.0, cfg["noise"], x.shape)
    grid = np.linspace(-1.0, 1.0, 400)[:, None]
    model = MLP([1] + list(cfg["hidden"]) + [1], "tanh", "identity", init="xavier", seed=seed)
    losses = fit_regression(model, x, t, Momentum(cfg["lr"], 0.9), int(cfg["epochs"]), cfg["batch_size"], seed)
    prediction = model.forward(grid)
    w, b = least_squares(x, t[:, 0])
    line = grid @ w[:, None] + b
    np.savez(data_dir / "approximation.npz", x=x[:, 0], t=t[:, 0], grid=grid[:, 0], truth=target(grid)[:, 0],
             mlp=prediction[:, 0], line=line[:, 0], losses=np.array(losses))
    return {"function": "sin(2 pi x) + 0.3 x on [-1, 1]", "train_points": cfg["train_points"], "noise_std": cfg["noise"],
            "layer_sizes": model.sizes, "parameters": model.n_parameters(),
            "rmse_mlp_against_true_function": float(np.sqrt(np.mean((prediction - target(grid)) ** 2))),
            "rmse_straight_line_against_true_function": float(np.sqrt(np.mean((line - target(grid)) ** 2))),
            "train_mse_first_epoch": losses[0], "train_mse_last": losses[-1]}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def sci(v):
    if v is None:
        return "-"
    return "0" if v == 0 else (f"{v:.1e}" if (abs(v) < 1e-3 or abs(v) >= 1e4) else f"{v:.4f}")


def write_report(path, R, cfg, smoke):
    o, act, ini, heb, comp, err, rbm, hop, apx = (R[k] for k in (
        "optimizers", "activations", "initializers", "hebbian", "competitive", "error_correction", "rbm", "hopfield",
        "approximation"))
    L = ["# Learning Rules and Training Studies", "",
         f"Generated by `tools/run_learning.py` on {R['generated']}"
         + (" (**SMOKE RUN on a small subset: the numbers mean nothing**)" if smoke else "") + ".",
         "NumPy on the CPU, code in `wsc/fundamentals/` and `wsc/learning_rules/`; no deep-learning library.",
         "Every number was produced by this run. Only the training and validation splits are used.",
         f"Seed {R['seed']}. Run time {R['seconds']} s.", ""]

    # ---- 1
    q = o["quadratic"]
    L += ["## 1. Optimizers", "", "### 1.1 On a two-dimensional ravine", "",
          f"f(w) = 1/2 ({q['settings']['curvatures'][0]:g} w1^2 + {q['settings']['curvatures'][1]:g} w2^2), start "
          f"{q['settings']['start']}, learning rate {q['settings']['lr']} for all, momentum {q['settings']['momentum']}. "
          f"SGD is imitated by adding noise of standard deviation {q['settings']['gradient_noise']} to the gradient.", ""]
    L += md_table(["optimizer", "f at the start", "after 10 steps", "after 40 steps", f"after {q['settings']['steps']} steps",
                   "first step with f below 0.01"],
                  [[r["optimizer"], sci(r["f_start"]), sci(r["f_after_10_steps"]), sci(r["f_after_40_steps"]), sci(r["f_last"]),
                    r["first_step_with_f_below_0.01"] if r["first_step_with_f_below_0.01"] is not None else "never"]
                   for r in q["rows"]])
    lim = q["largest_stable_lr"]
    L += ["", f"Largest learning rate at which each method still converges in the steep direction (curvature "
              f"{q['steepest_curvature']:g}; formulas and a test in `wsc/fundamentals/optimizers.py`): gradient descent "
              f"{lim['gd']:.4f}, momentum {lim['momentum']:.4f}, Nesterov {lim['nesterov']:.4f}. Momentum widens the "
              "usable range; Nesterov's look-ahead narrows it."]
    t = o["task"]
    L += ["", "![paths](optimizer_paths.png)", "", "### 1.2 On the baseline classification task", "",
          f"The week-2 baseline MLP ({'-'.join(map(str, t['layer_sizes']))}, weight decay {t['weight_decay']:g}, "
          f"class weighting {t['class_weighting']}), learning rate {t['lr']:g} for all, the same initial weights. "
          f"GD takes {t['updates_per_epoch']['gd']} step per epoch (the whole training set), the minibatch methods "
          f"{t['updates_per_epoch']['minibatch']} steps per epoch (batches of {t['batch_size']}, the same sequence for all three).", ""]
    L += md_table(["optimizer", "training loss after epoch 1", "after epoch 10", f"after epoch {t['epochs']}",
                   "best val macro-F1 (epoch)", "seconds"],
                  [[r["optimizer"], f"{r['train_loss_epoch_1']:.4f}", f"{r['train_loss_epoch_10']:.4f}",
                    f"{r['train_loss_last']:.4f}", f"{r['best_val_macro_f1']:.3f} ({r['best_epoch']})", r["seconds"]]
                   for r in t["rows"]])
    L += ["", "![curves](optimizer_curves.png)", ""]

    # ---- 2, 3
    for number, block, factor, title, figure in ((2, act, "activation", "Activation functions", "activation_study.png"),
                                                 (3, ini, "initializer", "Weight initialization", "initialization_study.png")):
        L += [f"## {number}. {title}", "",
              f"Network {'-'.join(map(str, block['layer_sizes']))} (five hidden layers), {block['fixed']} in every run, "
              f"momentum, learning rate {cfg['studies']['lr']}, {cfg['studies']['epochs']} epochs, no weight decay, no class "
              f"weighting. Only the {factor} changes. A network that outputs the same probability for all "
              f"{len(R['class_names'])} classes has loss {block['uniform_loss']:.3f}.", ""]
        L += md_table([factor, "weight gradient in layer 1 at the start", "in the last hidden layer",
                       "ratio first / last hidden", "output spread of the last hidden layer at the start",
                       "training loss after epoch 1", f"after epoch {cfg['studies']['epochs']}", "training macro-F1",
                       "best val macro-F1 (epoch)"],
                      [[r[factor], sci(r["gradient_first_layer_at_start"]), sci(r["gradient_last_hidden_layer_at_start"]),
                        sci(r["gradient_ratio_first_to_last_hidden"]), sci(r["output_std_last_hidden_at_start"]),
                        f"{r['train_loss_epoch_1']:.4f}", f"{r['train_loss_last']:.4f}", f"{r['train_macro_f1_last']:.3f}",
                        f"{r['best_val_macro_f1']:.3f} ({r['best_epoch']})"] for r in block["rows"]])
        L += ["", "Gradient: mean absolute gradient of the loss with respect to the weights of the layer, on "
                  f"{cfg['studies']['probe_batch']} training crops. Output spread: standard deviation of the layer's outputs.",
              "", f"![{factor}]({figure})", ""]

    # ---- 4
    L += ["## 4. Hebb's rule and Oja's rule", "",
          f"One linear neuron with {heb['inputs']:,} inputs (the centred 32x32 crops), {heb['steps']:,} single-sample "
          f"updates, learning rate {heb['lr']:g}, the same random start for both rules. Reference: the first "
          "right-singular vector of the crop matrix from week 2.", ""]
    L += md_table(["rule", "length of w at the end", "|cos| between w and the SVD direction: start", "end"],
                  [[rule, sci(heb[rule]["final_norm"]), f"{heb[rule]['start_abs_cosine_to_svd']:.4f}",
                    f"{heb[rule]['final_abs_cosine_to_svd']:.4f}"] for rule in ("hebb", "oja")])
    reached = heb["oja"]["first_step_with_abs_cosine_0.99"]
    L += ["", f"Oja's neuron reaches |cos| 0.99 " + (f"after {reached:,} updates" if reached else "in none of its updates")
              + f". The variance of its output over all crops is {heb['oja']['variance_of_output']:.2f}; the largest "
              f"eigenvalue of the covariance matrix (from the SVD) is {heb['first_eigenvalue']:.2f}.", "",
          "![hebbian](hebb_oja.png)", ""]

    # ---- 5
    L += ["## 5. Competitive learning", "",
          f"{comp['units']} winner-take-all units on {comp['features']}, standardised. No labels are used in training. "
          f"Quantization error: {comp['quantization_error'][0]:.3f} at the start, {comp['quantization_error'][-1]:.3f} "
          f"after {len(comp['quantization_error']) - 1} epochs. Inputs won per unit: {comp['wins_train']}.", ""]
    L += md_table(["split", "purity", "share of the largest class (purity of one single cluster)", "NMI with the class labels",
                   "NMI with shuffled labels"],
                  [[s, f"{comp[s]['purity']:.3f}", f"{comp[s]['largest_class_share']:.3f}", f"{comp[s]['nmi']:.3f}",
                    f"{comp[s]['nmi_with_shuffled_labels']:.4f}"] for s in ("train", "val")])
    L += ["", "NMI: normalised mutual information, 0 for clusters unrelated to the classes, 1 for identical partitions.",
          "", "![competitive](competitive.png)", ""]

    # ---- 6
    task = err["task"]
    L += ["## 6. Error-correction learning: perceptron and delta rule", "", "### 6.1 Logic gates", "",
          f"Perceptron on AND: converged after {err['perceptron_AND']['epochs_run']} epochs "
          f"({err['perceptron_AND']['mistakes_in_total']} corrections in total). On XOR: "
          + ("converged" if err["perceptron_XOR"]["converged"] else
             f"no epoch without a mistake in {err['perceptron_XOR']['epochs_run']} epochs")
          + f"; {err['perceptron_XOR']['correct_of_4']} of 4 correct at the end.", "",
          f"### 6.2 Recognition on real crops: `{task['positive']}` against `{task['negative']}`", "",
          f"64 SVD features, {task['train_crops']:,} training and {task['val_crops']:,} validation crops. Always answering "
          f"the larger class gives {task['majority_share_val']:.3f} on validation.", ""]
    p, d, ls = err["perceptron"], err["delta_rule"], err["least_squares"]
    L += md_table(["rule", "training accuracy", "validation accuracy", "what happened"], [
        ["perceptron", f"{p['train_accuracy_last']:.3f}", f"{p['val_accuracy_last']:.3f} (between {p['val_accuracy_min']:.3f} "
         f"and {p['val_accuracy_max']:.3f} over the epochs)",
         f"never converges: {p['mistakes_first_epoch']:,} corrections in the first epoch, {p['mistakes_last_epoch']:,} in the last"],
        ["delta rule", f"{d['train_accuracy_last']:.3f}", f"{d['val_accuracy_last']:.3f}",
         f"squared error {d['train_mse_first_epoch']:.4f} after epoch 1, {d['train_mse_last']:.4f} at the end"],
        ["least squares, solved exactly", f"{ls['train_accuracy']:.3f}", f"{ls['val_accuracy']:.3f}",
         f"squared error {d['least_squares_mse']:.4f}: the floor the delta rule approaches"]])
    L += ["", f"Largest difference between a delta-rule weight and the exact least-squares weight: "
              f"{d['max_weight_difference_to_least_squares']:.4f}.", "", "![error correction](error_correction.png)", ""]

    # ---- 7
    s, e = rbm["start"], rbm["end"]
    L += ["## 7. Energy-based learning: a restricted Boltzmann machine", "",
          f"{rbm['visible']} binary visible units (16x16 crops, each thresholded at its own mean brightness; "
          f"{rbm['pixels_on_share']:.1%} of pixels on), {rbm['hidden']} hidden units, {rbm['parameters']:,} parameters, "
          f"contrastive divergence with {cfg['rbm']['cd_steps']} Gibbs step, {rbm['epochs']} epochs in {rbm['seconds']} s.", ""]
    L += md_table(["", "before training", f"after {rbm['epochs']} epochs"], [
        ["wrong pixels in the reconstruction, training crops", f"{s['train_wrong_pixels']:.1%}", f"{e['train_wrong_pixels']:.1%}"],
        ["wrong pixels in the reconstruction, validation crops", f"{s['val_wrong_pixels']:.1%}", f"{e['val_wrong_pixels']:.1%}"],
        ["mean free energy, training crops", f"{s['train_free_energy']:.1f}", f"{e['train_free_energy']:.1f}"],
        ["mean free energy, validation crops", f"{s['val_free_energy']:.1f}", f"{e['val_free_energy']:.1f}"],
        ["mean free energy, scrambled patterns", f"{s['scrambled_free_energy']:.1f}", f"{e['scrambled_free_energy']:.1f}"],
        ["gap: scrambled minus validation", f"{s['free_energy_gap_scrambled_minus_val']:.1f}",
         f"{e['free_energy_gap_scrambled_minus_val']:.1f}"]])
    L += ["", f"Reference: answering every pixel with its most frequent value gets "
              f"{rbm['baseline_wrong_pixels_using_pixel_means']:.1%} of the validation pixels wrong. Scrambled patterns "
              "have the same on-probability for every pixel as the validation crops, but each pixel is taken from a "
              "different crop, so the picture is gone. Lower free energy means higher probability under the model.",
          "", "![rbm curves](rbm_training.png)", "", "![rbm images](rbm_images.png)", ""]

    # ---- 8
    L += ["## 8. Association: a Hopfield memory with Hebbian storage", "",
          f"{hop['units']} units. Patterns are stored in one step with Hebb's rule; each stored pattern is then "
          f"recalled from a copy with {hop['flip_fraction']:.0%} of its units flipped (up to {cfg['hopfield']['cues']} "
          f"patterns per load). Theory for random patterns: recall with a few wrong units up to about 0.138 N = "
          f"{hop['theoretical_capacity_random']} patterns, recall without any wrong unit up to about N / (4 ln N) = "
          f"{hop['units'] / (4 * np.log(hop['units'])):.1f} patterns.", ""]
    L += md_table(["patterns stored", "load P/N", "random: recalled exactly", "random: mean overlap",
                   "crop patterns: recalled exactly", "crop patterns: mean overlap"],
                  [[r["patterns"], f"{r['load']:.3f}", f"{r['random_recalled_exactly']:.0%}", f"{r['random_mean_overlap']:.3f}",
                    f"{r['crops_recalled_exactly']:.0%}", f"{r['crops_mean_overlap']:.3f}"] for r in hop["rows"]])
    po = hop["mean_abs_overlap_between_patterns"]
    L += ["", f"Largest load at which every tested cue was recalled exactly: {hop['largest_load_with_all_cues_recalled']['random']} "
              f"random patterns, {hop['largest_load_with_all_cues_recalled']['crops']} crop patterns. Mean absolute overlap "
              f"between two different patterns: {po['random']:.3f} for random patterns, {po['crops']:.3f} for crop patterns. "
              f"In the example recall ({hop['example_patterns_stored']} crop patterns stored) the energy falls from "
              f"{hop['example_energy_start_end'][0]:.1f} to {hop['example_energy_start_end'][1]:.1f}.",
          "", "![hopfield](hopfield.png)", ""]

    # ---- 9
    L += ["## 9. Approximation: an MLP fits a curve", "",
          f"{apx['function']}; {apx['train_points']} training points with noise of standard deviation {apx['noise_std']}. "
          f"MLP {'-'.join(map(str, apx['layer_sizes']))} with tanh units ({apx['parameters']:,} parameters), squared-error loss.", ""]
    L += md_table(["model", "root-mean-square error against the true function (400 grid points)"], [
        ["straight line (least squares)", f"{apx['rmse_straight_line_against_true_function']:.4f}"],
        ["MLP", f"{apx['rmse_mlp_against_true_function']:.4f}"]])
    L += ["", f"Training loss: {apx['train_mse_first_epoch']:.4f} after the first epoch, {apx['train_mse_last']:.4f} at the end "
              f"(the noise alone contributes about {0.5 * apx['noise_std'] ** 2:.4f}).", "", "![approximation](approximation.png)", ""]

    # ---- 10
    mlp_row = next(r for r in o["task"]["rows"] if r["optimizer"] == "momentum")
    L += ["## 10. How the rules differ from error-correction learning", "",
          "Error-correction learning needs a teacher: the weights change in proportion to the difference between the "
          "target and the output. The other rules have no target at all.", ""]
    L += md_table(["rule", "teacher", "update for one input x", "what the weights end up as", "measured in this run"], [
        ["Hebb", "no", "dw = lr * y * x", "the direction of largest variance, with a length that grows without bound",
         f"|cos| {heb['hebb']['final_abs_cosine_to_svd']:.3f} to the SVD direction, length {sci(heb['hebb']['final_norm'])}"],
        ["Oja", "no", "dw = lr * y * (x - y * w)", "the first principal direction, length 1",
         f"|cos| {heb['oja']['final_abs_cosine_to_svd']:.3f}, length {heb['oja']['final_norm']:.3f}"],
        ["competitive (winner-take-all)", "no", "dw_k = lr * (x - w_k), for the winning unit k only",
         "cluster centres of the inputs", f"quantization error {comp['quantization_error'][0]:.2f} to "
         f"{comp['quantization_error'][-1]:.2f}; NMI with the classes {comp['val']['nmi']:.3f}"],
        ["perceptron", "yes", "dw = lr * (t - y) * x, y = step(w . x)", "any separating boundary; no end if none exists",
         f"AND solved in {err['perceptron_AND']['epochs_run']} epochs, XOR and the crop task never"],
        ["delta rule", "yes", "dw = lr * (t - y) * x, y = w . x", "the least-squares weights",
         f"squared error {d['train_mse_last']:.4f} against the exact minimum {d['least_squares_mse']:.4f}"],
        ["backpropagation", "yes", "the delta rule, with the error passed back through the hidden layers",
         "a local minimum of the loss", f"baseline MLP: best val macro-F1 {mlp_row['best_val_macro_f1']:.3f} in this run"],
        ["contrastive divergence (RBM)", "no", "dW = lr * (v h^T on the data - v h^T on the reconstruction)",
         "a model that gives the data low energy", f"free-energy gap to scrambled patterns {s['free_energy_gap_scrambled_minus_val']:.1f} "
         f"to {e['free_energy_gap_scrambled_minus_val']:.1f}"],
        ["Hopfield storage", "no", "W = (1/N) * sum of s s^T, in one step", "energy minima at the stored patterns",
         f"all cues recalled up to {hop['largest_load_with_all_cues_recalled']['random']} random patterns of {hop['units']} units"]])
    L += ["", "- **Signal.** Hebb, Oja, competitive learning, contrastive divergence and Hopfield storage use only the "
              "inputs (and the unit's own output). Perceptron, delta rule and backpropagation use the error against a target.",
          "- **Locality.** Every rule except backpropagation changes a weight using only quantities available at "
          "that connection. Backpropagation needs the error from all the layers above, which is what lets it train hidden layers.",
          "- **What is found.** Unsupervised rules find structure of the inputs (directions of variance, clusters, "
          "probable patterns); whether that structure matches the classes is a separate question, answered here by "
          "the cluster scores in section 5.", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "learning.yaml"))
    ap.add_argument("--smoke", action="store_true", help="small subset and few steps; writes to *_smoke folders")
    args = ap.parse_args()

    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    report_dir = REPO / "reports" / f"learning{suffix}"
    data_dir, exp_dir = report_dir / "data", REPO / "experiments" / f"learning{suffix}"
    for d in (data_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)
    fundamentals = REPO / "reports" / f"fundamentals{suffix}" / "results.json"
    if not fundamentals.exists():
        raise SystemExit(f"[learning] {fundamentals} is missing: run 'train.bat fundamentals' first")
    week2 = read_json(fundamentals)
    features = week2["config"]["features"]
    side, k = int(features["crop_side"]), int(features["components"])
    pca = PCA.load(REPO / "models" / f"fundamentals{suffix}" / f"pca_k{k}.npz")
    if args.smoke:
        cfg["optimizers"]["task"]["epochs"] = 3
        cfg["studies"].update(epochs=2)
        cfg["hebbian"]["steps"] = 2000
        cfg["competitive"]["epochs"] = 2
        cfg["error_correction"]["epochs"] = 3
        cfg["rbm"]["epochs"] = 2
        cfg["hopfield"]["loads"] = [2, 4, 8, 16]
        cfg["approximation"]["epochs"] = 30

    names = week2["baseline"]["class_names"]
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "class_names": names}
    log("loading the training and validation crops")
    limits = {"train": 900, "val": 300} if args.smoke else {"train": 0, "val": 0}
    splits = {s: crop_data.load_split(s, limit=limits[s], seed=seed) for s in ("train", "val")}
    vec = {s: crop_data.as_vectors(d, side) for s, d in splits.items()}
    labels = {s: d["labels"] for s, d in splits.items()}
    feats = {s: pca.transform(v, k, whiten=bool(features["whiten"])).astype(np.float64) for s, v in vec.items()}
    n_classes = len(names)

    log("1/9 optimizers")
    R["optimizers"] = part_optimizers(data_dir, exp_dir, feats, labels, n_classes, cfg["optimizers"],
                                      week2["baseline"]["selected"]["mlp"], seed)
    log("2/9 activation study")
    R["activations"] = part_study(data_dir, exp_dir, feats, labels, n_classes, cfg["studies"], seed, "activation")
    log("3/9 initialization study")
    R["initializers"] = part_study(data_dir, exp_dir, feats, labels, n_classes, cfg["studies"], seed, "initializer")
    log("4/9 Hebb and Oja")
    R["hebbian"] = part_hebbian(data_dir, vec["train"], pca, cfg["hebbian"], seed, side)
    log("5/9 competitive learning")
    R["competitive"] = part_competitive(data_dir, vec, labels, names, cfg["competitive"], seed, side)
    log("6/9 perceptron and delta rule")
    R["error_correction"] = part_error_correction(data_dir, feats, labels, names, cfg["error_correction"], seed)
    patterns = {s: binary_patterns(vec[s], side, int(cfg["rbm"]["side"])) for s in ("train", "val")}
    log("7/9 restricted Boltzmann machine")
    R["rbm"] = part_rbm(data_dir, patterns, cfg["rbm"], seed)
    log("8/9 Hopfield memory")
    R["hopfield"] = part_hopfield(data_dir, patterns["train"], cfg["hopfield"], seed)
    log("9/9 function approximation")
    R["approximation"] = part_approximation(data_dir, cfg["approximation"], seed)

    R["seconds"] = round(time.time() - t_start, 1)
    write_json(report_dir / "results.json", R)
    write_report(report_dir / "LEARNING_REPORT.md", R, cfg, args.smoke)
    log(f"wrote {report_dir / 'LEARNING_REPORT.md'}  ({R['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
