#!/usr/bin/env python3
"""Stage "fundamentals": everything of weeks 2 that is computed, on the CPU, with NumPy only.

    1. McCulloch-Pitts and sigmoid neurons, XOR, a first MLP          (wsc.fundamentals)
    2. Tensor sandbox on real crops                                   (wsc.tensor_math.sandbox)
    3. Backpropagation checked against finite differences and against
       an independent expression graph                                (gradcheck, autodiff)
    4. SVD: a hand-written Jacobi SVD, spectrum of the crops, rank-k
       compression, PCA features                                      (wsc.tensor_math.svd)
    5. Baseline classifiers on the PCA features of the SortWaste crops:
       majority class, softmax regression, MLP                        (wsc.fundamentals)

Writes
    reports/fundamentals/FUNDAMENTALS_REPORT.md, results.json, tensor_sandbox.md, data/*.csv|npz
    experiments/fundamentals/<run>/  config.yaml, metrics.csv, run.json
    models/fundamentals/             pca_k64.npz, mlp_baseline.npz, softmax_regression.npz
The figures are drawn afterwards by tools/plot_fundamentals.py from the files in data/.

Usage:
    python tools/run_fundamentals.py            # about 2 minutes
    python tools/run_fundamentals.py --smoke    # small subset, few epochs; writes to *_smoke folders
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

from wsc.core import write_csv, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.evaluation.classification import aggregate_by_group, bootstrap_by_group, evaluate  # noqa: E402
from wsc.fundamentals import neuron as nr  # noqa: E402
from wsc.fundamentals.activations import log_softmax  # noqa: E402
from wsc.fundamentals.gradcheck import check_mlp_gradients, numerical_gradient, relative_error  # noqa: E402
from wsc.fundamentals.losses import mean_squared_error, softmax_cross_entropy  # noqa: E402
from wsc.fundamentals.mlp import MLP  # noqa: E402
from wsc.fundamentals.optimizers import Momentum, make_optimizer  # noqa: E402
from wsc.fundamentals.training import balanced_class_weights, fit, loss_and_backward  # noqa: E402
from wsc.tensor_math import sandbox  # noqa: E402
from wsc.tensor_math.autodiff import Tensor, cross_entropy  # noqa: E402
from wsc.tensor_math.svd import PCA, jacobi_svd, rank_k  # noqa: E402


def log(message):
    print(f"[fundamentals] {message}", flush=True)


# --------------------------------------------------------------------------- #
# 1. Neurons
# --------------------------------------------------------------------------- #
def two_moons(n, noise, rng):
    """Two interleaved half circles: a small 2-D problem that no straight line separates."""
    half = n // 2
    t0, t1 = rng.uniform(0, np.pi, half), rng.uniform(0, np.pi, half)
    upper = np.stack([np.cos(t0), np.sin(t0)], axis=1)
    lower = np.stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)
    x = np.concatenate([upper, lower]) + rng.normal(0.0, noise, (2 * half, 2))
    y = np.concatenate([np.zeros(half, np.int64), np.ones(half, np.int64)])
    order = rng.permutation(2 * half)
    return x[order], y[order]


def grid_points(x_range, y_range, n=160):
    gx, gy = np.meshgrid(np.linspace(*x_range, n), np.linspace(*y_range, n))
    return np.stack([gx.ravel(), gy.ravel()], axis=1), gx.shape


def part_neurons(data_dir, seed):
    x = nr.binary_inputs(2)
    out = {"inputs": x.tolist(), "gates": {}, "single_neuron_solutions": {}}
    for name in ("AND", "OR", "NAND", "NOR"):
        gate = nr.GATES[name]
        out["gates"][name] = {"weights": gate.weights.tolist(), "threshold": gate.threshold,
                              "output": gate(x).tolist(), "expected": nr.TRUTH[name](x[:, 0], x[:, 1]).tolist()}
    not_gate = nr.GATES["NOT"]
    out["gates"]["NOT"] = {"weights": not_gate.weights.tolist(), "threshold": not_gate.threshold,
                           "output": not_gate(nr.binary_inputs(1)).tolist(), "expected": [1, 0]}
    grid = np.arange(-4.0, 4.5, 0.5)
    out["search_grid"] = {"values_per_parameter": len(grid), "combinations": len(grid) ** 3,
                          "range": [float(grid[0]), float(grid[-1])]}
    for name in ("AND", "OR", "NAND", "NOR", "XOR"):
        target = nr.TRUTH[name](x[:, 0], x[:, 1])
        out["single_neuron_solutions"][name] = len(nr.search_single_neuron(target, grid, grid))
    out["xor_network_output"] = nr.xor_network(x).tolist()

    # Sigmoid neuron: learns what one line can separate, fails on XOR.
    points, shape = grid_points((-0.5, 1.5), (-0.5, 1.5))
    curves, grids = {}, {"shape": np.array(shape), "points": points, "xor_inputs": x}
    out["sigmoid_neuron"] = {}
    for name in ("AND", "OR", "XOR"):
        target = nr.TRUTH[name](x[:, 0], x[:, 1])
        neuron = nr.SigmoidNeuron(2, seed=seed)
        losses = neuron.fit(x, target, lr=1.0, epochs=2000)
        curves[f"sigmoid_{name}"] = losses
        grids[f"sigmoid_{name}"] = neuron(points)
        grids[f"target_{name}"] = target
        out["sigmoid_neuron"][name] = {
            "final_loss": losses[-1], "correct_of_4": int((neuron.predict(x) == target).sum()),
            "weights": neuron.w.tolist(), "bias": neuron.b, "outputs": neuron(x).tolist()}

    # The smallest MLP that solves XOR.
    target = nr.TRUTH["XOR"](x[:, 0], x[:, 1])
    mlp = MLP([2, 4, 2], "tanh", init="xavier", seed=seed)
    history = fit(mlp, x.astype(np.float64), target, Momentum(0.5, 0.9), epochs=2000, batch_size=4, seed=seed)
    curves["mlp_XOR"] = [h["train_loss_running"] for h in history]
    grids["mlp_XOR"] = mlp.predict_proba(points)[:, 1]
    out["mlp_xor"] = {"sizes": mlp.sizes, "hidden_activation": "tanh", "parameters": mlp.n_parameters(),
                      "final_loss": curves["mlp_XOR"][-1], "correct_of_4": int((mlp.predict(x.astype(float)) == target).sum()),
                      "outputs": mlp.predict_proba(x.astype(np.float64))[:, 1].tolist()}
    write_csv(data_dir / "xor_curves.csv", [{"epoch": i + 1, **{k: v[i] for k, v in curves.items()}}
                                            for i in range(2000)])

    # Two moons: linear neuron against an MLP, with a held-out part.
    rng = np.random.default_rng(seed)
    mx, my = two_moons(600, 0.18, rng)
    train, test = slice(0, 400), slice(400, 600)
    linear = nr.SigmoidNeuron(2, seed=seed)
    linear.fit(mx[train], my[train], lr=0.5, epochs=3000)
    moons = MLP([2, 16, 16, 2], "tanh", init="xavier", seed=seed)
    fit(moons, mx[train], my[train], Momentum(0.05, 0.9), epochs=300, batch_size=32, seed=seed)
    mpoints, mshape = grid_points((-1.7, 2.7), (-1.3, 1.8))
    np.savez(data_dir / "decision_boundaries.npz", **grids, moons_shape=np.array(mshape), moons_points=mpoints,
             moons_x=mx, moons_y=my, moons_train=np.arange(600) < 400,
             moons_linear=linear(mpoints), moons_mlp=moons.predict_proba(mpoints)[:, 1])
    out["two_moons"] = {
        "train_points": 400, "test_points": 200, "noise": 0.18,
        "sigmoid_neuron": {"train_accuracy": float((linear.predict(mx[train]) == my[train]).mean()),
                           "test_accuracy": float((linear.predict(mx[test]) == my[test]).mean())},
        "mlp": {"sizes": moons.sizes, "parameters": moons.n_parameters(),
                "train_accuracy": float((moons.predict(mx[train]) == my[train]).mean()),
                "test_accuracy": float((moons.predict(mx[test]) == my[test]).mean())}}
    return out


# --------------------------------------------------------------------------- #
# 2. Tensor sandbox
# --------------------------------------------------------------------------- #
def part_tensor(report_dir, data_dir, train, vectors, names, seed):
    images = np.asarray(train["images"][train["index"][:8]])
    records = sandbox.run_examples(images, seed)
    lines = ["# Tensor sandbox", "",
             "Generated by `tools/run_fundamentals.py` from `wsc/tensor_math/sandbox.py`, on the first eight",
             f"training crops, shape {images.shape}. Every example below passed an assertion that compares the",
             "vectorised result with the same quantity computed by an explicit loop or by indexing.", ""]
    topic = None
    for r in records:
        if r["topic"] != topic:
            topic = r["topic"]
            lines += [f"## {topic.capitalize()}", ""]
        lines += [f"**{r['title']}**", "", "```python", r["code"], "```", "", f"Shapes: `{r['shapes']}`  ",
                  f"Result: {r['result']}.", ""]
    (report_dir / "tensor_sandbox.md").write_text("\n".join(lines), encoding="utf-8")

    # Pictures of three of the operations, and inner products between the class means.
    x = images[:1].astype(np.float32) / 255.0
    small = sandbox.block_mean(x, 4)
    centred = small - small.mean(axis=(0, 1, 2))
    labels = train["labels"]
    centre = vectors.mean(axis=0)
    means = np.stack([vectors[labels == c].mean(axis=0) - centre for c in range(len(names))]).astype(np.float64)
    norms = np.linalg.norm(means, axis=1)
    cosine = (means @ means.T) / np.outer(norms, norms)
    np.savez(data_dir / "tensor_ops.npz", original=x[0], block_mean=small[0], centred=centred[0],
             class_cosine=cosine, class_mean_images=(means + centre).reshape(len(names), 32, 32, 3)
             if vectors.shape[1] == 3072 else np.zeros((len(names), 1, 1, 3)))
    return {"examples": len(records), "topics": sorted({r["topic"] for r in records}),
            "class_mean_cosine": cosine.tolist(), "transcript": "tensor_sandbox.md"}


# --------------------------------------------------------------------------- #
# 3. Gradient checks
# --------------------------------------------------------------------------- #
def autodiff_loss(model, x, y):
    """The MLP's loss rebuilt as an expression graph over copies of its parameters."""
    params = [Tensor(p) for p in model.parameters()]
    h = Tensor(x)
    for i in range(0, len(params), 2):
        h = h @ params[i] + params[i + 1]
        if i < len(params) - 2:
            h = getattr(h, model.hidden_activation)()
    return cross_entropy(h, y), params


def part_gradcheck(data_dir, features, labels, n_classes, cfg, seed):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(12, 5)), rng.integers(0, 4, 12)
    rows = []

    def add(name, model, evaluate_fn):
        t0 = time.time()
        result = check_mlp_gradients(model, evaluate_fn)
        rows.append({"case": name, "parameters": model.n_parameters(),
                     "max_relative_error": max(r["relative_error"] for r in result),
                     "max_abs_difference": max(r["max_abs_difference"] for r in result),
                     "seconds": round(time.time() - t0, 2)})

    for activation in ("sigmoid", "tanh", "relu"):
        m = MLP([5, 7, 6, 4], activation, init="xavier", seed=seed)
        add(f"5-7-6-4, {activation}, cross-entropy", m, lambda b, m=m: loss_and_backward(m, x, y, backward=b))
    m = MLP([5, 8, 4], "tanh", init="xavier", seed=seed)
    weights = np.array([0.3, 1.0, 2.5, 4.0])
    add("5-8-4, tanh, weighted cross-entropy + weight decay", m,
        lambda b: loss_and_backward(m, x, y, weights, 0.01, backward=b))
    reg = MLP([5, 6, 2], "tanh", "identity", init="xavier", seed=seed)
    target = rng.normal(size=(12, 2))

    def regression(backward):
        loss, grad = mean_squared_error(reg.forward(x), target)
        if backward:
            reg.backward(grad)
        return loss
    add("5-6-2, tanh, squared error", reg, regression)

    # The baseline network itself, on real PCA features: every one of its parameters is checked.
    base_cfg = cfg["baseline"]
    sizes = [features.shape[1]] + list(base_cfg["models"]["mlp"]["hidden"]) + [n_classes]
    base = MLP(sizes, base_cfg["hidden_activation"], init=base_cfg["init"], seed=seed)
    bx, by = features[:16].astype(np.float64), labels[:16]
    class_weights = balanced_class_weights(labels, n_classes)
    add(f"{'-'.join(map(str, sizes))}, {base_cfg['hidden_activation']}, baseline network on 16 real crops, "
        "weighted loss + weight decay", base,
        lambda b: loss_and_backward(base, bx, by, class_weights, base_cfg["grid"]["weight_decay"][0], backward=b))

    # Finite-difference step size: truncation error for large eps, rounding error for small eps.
    sweep_model = MLP([5, 7, 6, 4], "tanh", init="xavier", seed=seed)
    loss_and_backward(sweep_model, x, y)
    analytic = np.concatenate([g.ravel() for g in sweep_model.gradients()])
    sweep = []
    for exponent in range(1, 14):
        eps = 10.0 ** -exponent
        numeric = np.concatenate([
            numerical_gradient(lambda: loss_and_backward(sweep_model, x, y, backward=False), p, eps).ravel()
            for p in sweep_model.parameters()])
        sweep.append({"eps": eps, "relative_error": relative_error(analytic, numeric)})
    write_csv(data_dir / "gradcheck_eps.csv", sweep)

    # Third route to the same gradient: the expression graph.
    loss_hand = loss_and_backward(sweep_model, x, y)
    hand = [g.copy() for g in sweep_model.gradients()]
    loss_graph, nodes = autodiff_loss(sweep_model, x, y)
    loss_graph.backward()
    graph_diff = max(float(np.max(np.abs(h - n.grad))) for h, n in zip(hand, nodes))
    best = min(sweep, key=lambda r: r["relative_error"])
    write_csv(data_dir / "gradcheck_cases.csv", rows)
    return {"cases": rows, "eps_sweep": sweep, "best_eps": best["eps"], "best_eps_error": best["relative_error"],
            "graph_vs_backprop_max_abs_difference": graph_diff,
            "graph_vs_backprop_loss_difference": abs(float(loss_graph.data) - loss_hand),
            "graph_nodes": len(loss_graph.topological_order())}


# --------------------------------------------------------------------------- #
# 4. SVD
# --------------------------------------------------------------------------- #
def part_svd(data_dir, model_dir, vec, labels, names, cfg, side):
    out = {}
    # (a) The hand-written Jacobi SVD compresses one grey-scale crop.
    grey = vec["val"][0].reshape(side, side, 3).astype(np.float64).mean(axis=2)
    t0 = time.time()
    u, s, vt = jacobi_svd(grey)
    jacobi_seconds = time.time() - t0
    lapack = np.linalg.svd(grey, compute_uv=False)
    ranks = [k for k in cfg["svd"]["jacobi_ranks"] if k <= side]
    approximations, rows = [], []
    for k in ranks:
        approx = rank_k(u, s, vt, k)
        approximations.append(approx)
        rows.append({"rank": k, "numbers_stored": k * (2 * side + 1), "of": side * side,
                     "relative_error": float(np.linalg.norm(grey - approx) / np.linalg.norm(grey)),
                     "error_predicted_from_singular_values": float(np.sqrt(np.sum(s[k:] ** 2)) / np.linalg.norm(grey))})
    np.savez(data_dir / "jacobi_crop.npz", original=grey, ranks=np.array(ranks), approximations=np.array(approximations),
             singular_values=s)
    out["jacobi"] = {"matrix": f"{side} x {side}", "seconds": round(jacobi_seconds, 3),
                     "max_abs_difference_to_lapack_singular_values": float(np.max(np.abs(s - lapack))),
                     "reconstruction_error_full_rank": float(np.max(np.abs((u * s) @ vt - grey))),
                     "orthogonality_error": float(np.max(np.abs(vt @ vt.T - np.eye(len(s))))), "ranks": rows}

    # (b) PCA of the training crops.
    x_train = vec["train"]
    t0 = time.time()
    pca = PCA().fit(x_train)
    out["pca_fit_seconds"] = round(time.time() - t0, 1)
    out["matrix"] = list(x_train.shape)
    ratio = pca.explained_variance_ratio
    cumulative = np.cumsum(ratio)
    write_csv(data_dir / "svd_spectrum.csv", [
        {"component": i + 1, "singular_value": float(pca.singular_values[i]), "explained_variance_ratio": float(ratio[i]),
         "cumulative": float(cumulative[i])} for i in range(len(ratio))])
    out["components_for_variance"] = {str(p): int(np.searchsorted(cumulative, p) + 1) for p in (0.5, 0.8, 0.9, 0.95, 0.99)
                                      if cumulative[-1] >= p}
    k = int(cfg["features"]["components"])
    out["components_kept"] = k
    out["explained_variance_kept"] = float(cumulative[k - 1])
    out["compression"] = {"numbers_per_crop_before": int(x_train.shape[1]), "after": k,
                          "factor": round(x_train.shape[1] / k, 1)}

    # (c) Reconstruction error against the number of components: training crops (exactly the
    #     discarded singular-value energy) and validation crops the SVD never saw (measured).
    energy = pca.singular_values.astype(np.float64) ** 2
    total_values = x_train.shape[0] * x_train.shape[1]
    x_val = vec["val"]
    val_centred = (x_val - pca.mean).astype(np.float64)
    val_coefficients = val_centred @ pca.components.T.astype(np.float64)
    val_total = float(np.sum(val_centred ** 2))
    val_cumulative = np.cumsum(np.sum(val_coefficients ** 2, axis=0))
    rows = []
    for rank in [r for r in cfg["svd"]["error_ranks"] if r <= len(energy)]:
        rows.append({"rank": rank, "train_mse": float(energy[rank:].sum() / total_values),
                     "val_mse": float(max(val_total - val_cumulative[rank - 1], 0.0) / val_centred.size)})
    write_csv(data_dir / "svd_reconstruction_error.csv", rows)
    out["reconstruction_error"] = rows
    # Cross-check of the Eckart-Young shortcut by an actual reconstruction at the kept rank.
    measured = float(np.mean((x_train[:2000] - pca.reconstruct(x_train[:2000], k)) ** 2))
    direct = float(np.mean((x_val - pca.reconstruct(x_val, k)) ** 2))
    out["val_mse_at_kept_rank"] = {"from_coefficients": next(r["val_mse"] for r in rows if r["rank"] == k)
                                   if any(r["rank"] == k for r in rows) else None, "by_reconstruction": direct}
    out["train_mse_first_2000_crops_at_kept_rank_by_reconstruction"] = measured
    out["variance_per_value"] = {"train": float(energy.sum() / total_values), "val": val_total / val_centred.size}

    # (d) Pictures: one validation crop per class at several ranks; the first principal components.
    examples = []
    recon_ranks = [r for r in cfg["svd"]["reconstruction_ranks"] if r <= len(energy)]
    for c in range(len(names)):
        hits = np.flatnonzero(labels["val"] == c)
        if len(hits):
            row = x_val[hits[len(hits) // 2]][None]
            examples.append([row[0]] + [pca.reconstruct(row, r)[0] for r in recon_ranks])
    np.savez(data_dir / "svd_reconstructions.npz", ranks=np.array(recon_ranks),
             images=np.clip(np.array(examples), 0.0, 1.0).reshape(len(examples), len(recon_ranks) + 1, side, side, 3))
    np.savez(data_dir / "svd_components.npz", components=pca.components[:16].reshape(-1, side, side, 3),
             mean=pca.mean.reshape(side, side, 3))
    model_dir.mkdir(parents=True, exist_ok=True)
    pca.save(model_dir / f"pca_k{k}.npz", k)
    return out, pca


# --------------------------------------------------------------------------- #
# 5. Baseline classifiers
# --------------------------------------------------------------------------- #
def evaluate_predictions(proba, y, objects, n_classes, n_boot, seed):
    """Metrics per crop and per object (probabilities averaged over the crops of an object)."""
    pred = proba.argmax(axis=1)
    per_crop = evaluate(y, pred, n_classes)
    per_crop["ci95"] = bootstrap_by_group(y, pred, objects, n_classes, n_boot, seed)
    keys, mean_proba, index = aggregate_by_group(proba, objects)
    y_object = np.zeros(len(keys), dtype=np.int64)
    y_object[index] = y
    object_pred = mean_proba.argmax(axis=1)
    per_object = evaluate(y_object, object_pred, n_classes)
    per_object["ci95"] = bootstrap_by_group(y_object, object_pred, np.arange(len(keys)), n_classes, n_boot, seed)
    return {"per_crop": per_crop, "per_object": per_object}


def setting_name(setting):
    return f"{setting['class_weighting']}_lr{setting['lr']:g}_wd{setting['weight_decay']:g}"


def train_run(run_dir, sizes, setting, optimizer_name, seed, feats, labels, n_classes, cfg):
    """One training run. Keeps the weights of the epoch with the best validation macro-F1.

    `setting` holds the three tuned values: class_weighting, lr, weight_decay.
    """
    weighting, lr, weight_decay = setting["class_weighting"], float(setting["lr"]), float(setting["weight_decay"])
    model = MLP(sizes, cfg["hidden_activation"], init=cfg["init"], seed=seed)
    class_weights = balanced_class_weights(labels["train"], n_classes) if weighting == "balanced" else None
    optimizer = make_optimizer(optimizer_name, lr, cfg["momentum"])
    best = {"val_macro_f1": -1.0, "epoch": 0, "state": None}

    def on_epoch(epoch, row):
        for split in ("train", "val"):
            logits = model.forward(feats[split])
            scores = evaluate(labels[split], logits.argmax(axis=1), n_classes)
            row[f"{split}_loss"] = float(-log_softmax(logits)[np.arange(len(logits)), labels[split]].mean())
            row[f"{split}_accuracy"] = scores["accuracy"]
            row[f"{split}_macro_f1"] = scores["macro_f1"]
        if row["val_macro_f1"] > best["val_macro_f1"]:
            best.update(val_macro_f1=row["val_macro_f1"], epoch=epoch, state=model.get_state())

    t0 = time.time()
    history = fit(model, feats["train"], labels["train"], optimizer, cfg["epochs"], cfg["batch_size"], seed,
                  class_weights, weight_decay, on_epoch)
    seconds = round(time.time() - t0, 1)
    final_state = model.get_state()
    model.set_state(best["state"])
    hyper = {"layer_sizes": sizes, "hidden_activation": cfg["hidden_activation"], "initializer": cfg["init"],
             "optimizer": optimizer_name, "learning_rate": lr,
             "momentum": cfg["momentum"] if optimizer_name != "sgd" else None, "batch_size": cfg["batch_size"],
             "epochs_run": cfg["epochs"], "epoch_kept": best["epoch"], "weight_decay": weight_decay,
             "class_weighting": weighting, "seed": seed}
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_csv(run_dir / "metrics.csv", history)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(hyper, sort_keys=False), encoding="utf-8")
        write_json(run_dir / "run.json", {
            "hyperparameters": hyper, "parameters_total": model.n_parameters(),
            "parameters_by_layer": model.parameter_table(), "seconds": seconds,
            "best_epoch": best["epoch"], "best_val_macro_f1": best["val_macro_f1"],
            "final_epoch": {k: history[-1][k] for k in ("train_loss", "val_loss", "train_macro_f1", "val_macro_f1")},
            "class_weights": None if class_weights is None else class_weights.tolist()})
    return {"model": model, "history": history, "best_epoch": best["epoch"], "best_val_macro_f1": best["val_macro_f1"],
            "seconds": seconds, "hyperparameters": hyper, "final_state": final_state}


def part_baseline(exp_dir, model_dir, data_dir, feats, labels, objects, names, cfg, seed):
    n_classes = len(names)
    n_boot = int(cfg["bootstrap"])
    out = {"class_names": names, "samples": {s: int(len(labels[s])) for s in labels},
           "objects": {s: int(len(np.unique(objects[s]))) for s in objects},
           "train_class_counts": np.bincount(labels["train"], minlength=n_classes).tolist()}

    # Reference without learning: always answer the most frequent training class.
    majority = int(np.bincount(labels["train"], minlength=n_classes).argmax())
    out["majority"] = {"class": names[majority]}
    for split in ("val", "test"):
        proba = np.zeros((len(labels[split]), n_classes))
        proba[:, majority] = 1.0
        out["majority"][split] = evaluate_predictions(proba, labels[split], objects[split], n_classes, n_boot, seed)

    # Grid: for each model, every combination of class weighting, learning rate and weight decay.
    # Validation macro-F1 decides; the test set is not touched here.
    settings = [{"class_weighting": w, "lr": lr, "weight_decay": wd} for w in cfg["grid"]["class_weighting"]
                for lr in cfg["grid"]["lr"] for wd in cfg["grid"]["weight_decay"]]
    out["grid_values"] = cfg["grid"]
    runs, grid = {}, []
    for model_name, spec in cfg["models"].items():
        sizes = [feats["train"].shape[1]] + list(spec["hidden"]) + [n_classes]
        log(f"training {model_name}, layers {sizes}: {len(settings)} settings")
        for setting in settings:
            name = f"{model_name}_{setting_name(setting)}"
            run = train_run(exp_dir / name, sizes, setting, cfg["optimizer"], seed, feats, labels, n_classes, cfg)
            run["setting"] = setting
            runs[name] = run
            last = run["history"][-1]
            grid.append({"run": name, "model": model_name, **setting,
                         "parameters": run["model"].n_parameters(), "best_epoch": run["best_epoch"],
                         "val_macro_f1": run["best_val_macro_f1"],
                         "val_accuracy": run["history"][run["best_epoch"] - 1]["val_accuracy"],
                         "train_macro_f1_at_best_epoch": run["history"][run["best_epoch"] - 1]["train_macro_f1"],
                         "train_macro_f1_last_epoch": last["train_macro_f1"], "val_macro_f1_last_epoch": last["val_macro_f1"],
                         "seconds": run["seconds"]})
    out["grid"] = grid
    write_csv(data_dir / "baseline_grid.csv", grid)

    out["selected"] = {}
    file_names = {"mlp": "mlp_baseline.npz", "softmax_regression": "softmax_regression.npz"}
    for model_name in cfg["models"]:
        chosen = max((g for g in grid if g["model"] == model_name), key=lambda g: g["val_macro_f1"])
        run = runs[chosen["run"]]
        model = run["model"]
        result = {"run": chosen["run"], "setting": run["setting"], "best_epoch": run["best_epoch"],
                  "parameters": model.n_parameters(), "parameters_by_layer": model.parameter_table(),
                  "hyperparameters": run["hyperparameters"], "seconds": run["seconds"]}
        for split in ("val", "test"):
            result[split] = evaluate_predictions(model.predict_proba(feats[split]), labels[split], objects[split],
                                                 n_classes, n_boot, seed)
        model.save(model_dir / file_names.get(model_name, f"{model_name}.npz"))
        result["weights_file"] = f"models/{model_dir.name}/{file_names.get(model_name, model_name + '.npz')}"
        out["selected"][model_name] = result
        write_csv(data_dir / f"baseline_history_{model_name}.csv", run["history"])
        write_json(exp_dir / chosen["run"] / "evaluation.json", {s: result[s] for s in ("val", "test")})
        log(f"selected {chosen['run']}: val macro-F1 {chosen['val_macro_f1']:.4f}, "
            f"test macro-F1 {result['test']['per_crop']['macro_f1']:.4f}")

    # The chosen MLP setting with other seeds: how much of a difference is just the random start?
    if "mlp" in out["selected"]:
        chosen = out["selected"]["mlp"]
        sizes = chosen["hyperparameters"]["layer_sizes"]
        seeds, rows = [seed + i for i in range(int(cfg["repeat_seeds"]))], []
        log(f"training the chosen MLP setting with {len(seeds) - 1} more seeds")
        for s in seeds:
            run = runs[chosen["run"]] if s == seed else train_run(
                None, sizes, chosen["setting"], cfg["optimizer"], s, feats, labels, n_classes, cfg)
            row = {"seed": s, "best_epoch": run["best_epoch"], "val_macro_f1": run["best_val_macro_f1"]}
            for split in ("test",):
                pred = run["model"].predict(feats[split])
                scores = evaluate(labels[split], pred, n_classes)
                row.update(test_macro_f1=scores["macro_f1"], test_accuracy=scores["accuracy"])
            rows.append(row)
        f1 = np.array([r["test_macro_f1"] for r in rows])
        out["seeds"] = {"runs": rows, "test_macro_f1_mean": float(f1.mean()),
                        "test_macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
                        "test_macro_f1_min": float(f1.min()), "test_macro_f1_max": float(f1.max())}
        write_csv(data_dir / "baseline_seeds.csv", rows)

        # Plain SGD against momentum: same network, same initial weights, same minibatch order.
        compare, curves = [], {}
        for optimizer_name in cfg["optimizers_compared"]:
            if optimizer_name == cfg["optimizer"]:
                run = runs[chosen["run"]]
            else:
                log(f"training the chosen MLP with {optimizer_name}")
                run = train_run(exp_dir / f"mlp_{setting_name(chosen['setting'])}_{optimizer_name}", sizes,
                                chosen["setting"], optimizer_name, seed, feats, labels, n_classes, cfg)
            curves[optimizer_name] = run["history"]
            compare.append({"optimizer": optimizer_name, "train_loss_epoch_1": run["history"][0]["train_loss"],
                            "train_loss_epoch_10": run["history"][min(9, len(run["history"]) - 1)]["train_loss"],
                            "train_loss_last_epoch": run["history"][-1]["train_loss"],
                            "best_val_macro_f1": run["best_val_macro_f1"], "best_epoch": run["best_epoch"]})
        # How long plain SGD needs to reach the training loss the momentum run had after 10 epochs.
        if len(compare) == 2 and compare[0]["optimizer"] == "sgd":
            target = compare[1]["train_loss_epoch_10"]
            compare[0]["epochs_to_reach_the_other_runs_epoch_10_loss"] = next(
                (h["epoch"] for h in curves["sgd"] if h["train_loss"] <= target), None)
        out["optimizers"] = compare
        epochs = len(next(iter(curves.values())))
        write_csv(data_dir / "baseline_optimizers.csv", [
            {"epoch": e + 1, **{f"{name}_{key}": h[e][key] for name, h in curves.items()
                                for key in ("train_loss", "val_macro_f1")}} for e in range(epochs)])

        # Weight decay against overfitting: the chosen learning rate and weighting, every weight decay.
        picked = chosen["setting"]
        family = sorted((g for g in grid if g["model"] == "mlp" and g["lr"] == picked["lr"]
                         and g["class_weighting"] == picked["class_weighting"]), key=lambda g: g["weight_decay"])
        out["regularization"] = {
            "lr": picked["lr"], "class_weighting": picked["class_weighting"],
            "rows": [{"weight_decay": g["weight_decay"], "best_val_macro_f1": g["val_macro_f1"],
                      "best_epoch": g["best_epoch"], "train_macro_f1_last_epoch": g["train_macro_f1_last_epoch"],
                      "val_macro_f1_last_epoch": g["val_macro_f1_last_epoch"],
                      "val_loss_last_epoch": runs[g["run"]]["history"][-1]["val_loss"],
                      "train_loss_last_epoch": runs[g["run"]]["history"][-1]["train_loss"]} for g in family]}
        write_csv(data_dir / "baseline_regularization.csv", [
            {"epoch": e + 1, **{f"wd{g['weight_decay']:g}_{key}": runs[g["run"]]["history"][e][key]
                                for g in family for key in ("train_macro_f1", "val_macro_f1")}}
            for e in range(epochs)])
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def f3(v):
    return f"{v:.3f}"


def ci(block, key):
    lo, hi = block["ci95"][key]
    return f"{block[key]:.3f} ({lo:.3f} to {hi:.3f})"


def write_report(path, R, cfg, smoke):
    n, t, g, s, b = R["neurons"], R["tensor"], R["gradcheck"], R["svd"], R["baseline"]
    L = ["# Fundamentals Report", "",
         f"Generated by `tools/run_fundamentals.py` on {R['generated']}"
         + (" (**SMOKE RUN on a small subset: the numbers mean nothing**)" if smoke else "") + ".",
         "Everything here is computed with NumPy on the CPU by the code in `wsc/fundamentals/` and",
         "`wsc/tensor_math/`; no deep-learning library is involved. Every number was produced by this run.",
         f"Seed {R['seed']}. Run time {R['seconds']} s.", ""]

    # ---- 1 neurons
    L += ["## 1. Neurons", "", "### 1.1 McCulloch-Pitts neuron", "",
          "Fires when the weighted sum of its binary inputs reaches the threshold. Weights are set by hand.", ""]
    rows = []
    for name in ("AND", "OR", "NAND", "NOR"):
        gate = n["gates"][name]
        rows.append([name, gate["weights"], gate["threshold"], " ".join(map(str, gate["output"])),
                     "yes" if gate["output"] == gate["expected"] else "NO"])
    L += md_table(["gate", "weights", "threshold", "output for inputs 00 01 10 11", "matches the truth table"], rows)
    gate = n["gates"]["NOT"]
    L += ["", f"NOT: weight {gate['weights'][0]:.0f}, threshold {gate['threshold']:.0f}, output for inputs 0, 1: "
              f"{gate['output'][0]}, {gate['output'][1]}.", "",
          f"**XOR needs more than one neuron.** A search over {n['search_grid']['combinations']:,} combinations of two "
          f"weights and a threshold (each from {n['search_grid']['range'][0]:.0f} to {n['search_grid']['range'][1]:.0f} "
          "in steps of 0.5) finds this many single neurons per gate: "
          + ", ".join(f"{k} {v}" for k, v in n["single_neuron_solutions"].items())
          + ". The reason is given in `wsc/fundamentals/neuron.py`: the four XOR conditions contradict each other.",
          f"Three neurons in two layers, AND(OR(a, b), NAND(a, b)), give {n['xor_network_output']} for inputs 00 01 10 11.", ""]
    L += ["### 1.2 Sigmoid neuron and the first multilayer network", "",
          "One sigmoid neuron trained by gradient descent (cross-entropy loss, 2,000 epochs):", ""]
    L += md_table(["task", "final loss", "correct of 4", "outputs for 00 01 10 11"],
                  [[k, f"{v['final_loss']:.4f}", v["correct_of_4"], " ".join(f"{o:.2f}" for o in v["outputs"])]
                   for k, v in n["sigmoid_neuron"].items()])
    m = n["mlp_xor"]
    L += ["", f"On XOR the single neuron ends at loss {n['sigmoid_neuron']['XOR']['final_loss']:.4f} "
              f"(log 2 = 0.6931: it answers 0.5 for every input). A {'-'.join(map(str, m['sizes']))} network with tanh "
              f"hidden units ({m['parameters']} parameters, backpropagation, momentum) reaches loss {m['final_loss']:.5f} "
              f"and {m['correct_of_4']} of 4 correct; outputs " + " ".join(f"{o:.3f}" for o in m["outputs"]) + ".", ""]
    tm = n["two_moons"]
    L += [f"Two-moons toy problem ({tm['train_points']} training points, {tm['test_points']} held out): the sigmoid "
          f"neuron reaches {tm['sigmoid_neuron']['test_accuracy']:.1%} test accuracy, the "
          f"{'-'.join(map(str, tm['mlp']['sizes']))} MLP {tm['mlp']['test_accuracy']:.1%} "
          f"(training accuracy {tm['sigmoid_neuron']['train_accuracy']:.1%} and {tm['mlp']['train_accuracy']:.1%}).", "",
          "![decision boundaries](neuron_decision_boundaries.png)", "", "![xor curves](xor_training_curves.png)", ""]

    # ---- 2 tensor
    L += ["## 2. Tensor mathematics", "",
          f"{t['examples']} worked examples on real crops ({', '.join(t['topics'])}), each verified against an explicit "
          f"loop: [`{t['transcript']}`]({t['transcript']}).", "", "![tensor operations](tensor_operations.png)", ""]

    # ---- 3 gradient checks
    L += ["## 3. Backpropagation checked numerically", "",
          "The gradient from backpropagation is compared with central finite differences for every parameter.",
          "Relative error = ||analytic - numeric|| / (||analytic|| + ||numeric||); required: below 1e-6.", ""]
    L += md_table(["network and loss", "parameters checked", "largest relative error", "largest absolute difference"],
                  [[c["case"], f"{c['parameters']:,}", f"{c['max_relative_error']:.1e}", f"{c['max_abs_difference']:.1e}"]
                   for c in g["cases"]])
    L += ["", f"Step size: the error is smallest at eps = {g['best_eps']:.0e} ({g['best_eps_error']:.1e}); larger steps "
              "suffer from truncation, smaller ones from rounding.", "",
          f"An independent route, the expression graph of `wsc/tensor_math/autodiff.py` ({g['graph_nodes']} nodes for the "
          f"same network and loss), gives the same gradient as the hand-written backpropagation to within "
          f"{g['graph_vs_backprop_max_abs_difference']:.1e} (loss difference {g['graph_vs_backprop_loss_difference']:.1e}).",
          "", "![gradient check](gradient_check_epsilon.png)", ""]

    # ---- 4 SVD
    j = s["jacobi"]
    L += ["## 4. Singular value decomposition", "", "### 4.1 A hand-written SVD", "",
          f"`jacobi_svd` (one-sided Jacobi rotations) on a {j['matrix']} grey-scale crop: singular values differ from "
          f"LAPACK's by at most {j['max_abs_difference_to_lapack_singular_values']:.1e}, U S V^T reproduces the crop to "
          f"{j['reconstruction_error_full_rank']:.1e}, V is orthogonal to {j['orthogonality_error']:.1e}. Rank-k compression:", ""]
    L += md_table(["rank k", "numbers stored", "relative error", "predicted from the discarded singular values"],
                  [[r["rank"], f"{r['numbers_stored']:,} of {r['of']:,}", f"{r['relative_error']:.4f}",
                    f"{r['error_predicted_from_singular_values']:.4f}"] for r in j["ranks"]])
    L += ["", "Storing rank k takes k columns of U, k rows of V^T and k singular values, so for a matrix this "
              "small the factors stop saving space at about half the full rank.",
          "", "![jacobi](svd_jacobi_crop.png)", "", "### 4.2 Spectrum of the object crops", "",
          f"Training matrix: {s['matrix'][0]:,} crops x {s['matrix'][1]:,} values "
          f"({cfg['features']['crop_side']}x{cfg['features']['crop_side']} RGB), mean removed; SVD in {s['pca_fit_seconds']} s. "
          "Components needed for a share of the variance: "
          + ", ".join(f"{float(p):.0%}: {k}" for p, k in s["components_for_variance"].items()) + ".",
          f"**{s['components_kept']} components keep {s['explained_variance_kept']:.1%} of the variance**: "
          f"{s['compression']['numbers_per_crop_before']:,} numbers per crop become {s['compression']['after']}, "
          f"a factor of {s['compression']['factor']}.", "", "![spectrum](svd_spectrum.png)", "",
          "### 4.3 Compression error", "",
          "Mean squared error per value (pixel values in 0 to 1). Training: exactly the discarded singular-value "
          "energy. Validation: crops the SVD never saw.", ""]
    L += md_table(["components", "training MSE", "validation MSE"],
                  [[r["rank"], f"{r['train_mse']:.5f}", f"{r['val_mse']:.5f}"] for r in s["reconstruction_error"]])
    v = s["val_mse_at_kept_rank"]
    L += ["", f"Variance per value before compression: training {s['variance_per_value']['train']:.5f}, validation "
              f"{s['variance_per_value']['val']:.5f}. Check of the shortcut at {s['components_kept']} components: validation "
              f"MSE by actually reconstructing the crops = {v['by_reconstruction']:.5f}.", "",
          "![reconstructions](svd_reconstructions.png)", "", "![error](svd_reconstruction_error.png)", "",
          "![components](svd_components.png)", ""]

    # ---- 5 baseline
    L += ["## 5. Baseline classifiers on the SVD features", "",
          f"Input: the {s['components_kept']} whitened principal components of each crop. Data: "
          + ", ".join(f"{k} {b['samples'][k]:,} crops of {b['objects'][k]:,} objects" for k in ("train", "val", "test"))
          + ". Classes: " + ", ".join(f"`{c}`" for c in b["class_names"]) + ".", "",
          "### 5.1 Model selection on the validation split", ""]
    gv = b["grid_values"]
    L += [f"For each model, {len(gv['class_weighting']) * len(gv['lr']) * len(gv['weight_decay'])} settings were "
          "trained: class weighting x learning rate x weight decay. Each run keeps the epoch with the best "
          "validation macro-F1; the test split is not used here. Cells: best validation macro-F1 (epoch kept). "
          "Bold: the setting chosen for the model.", ""]
    for model_name, picked in b["selected"].items():
        for weighting in gv["class_weighting"]:
            rows = []
            for lr in gv["lr"]:
                row = [f"learning rate {lr:g}"]
                for wd in gv["weight_decay"]:
                    g = next(x for x in b["grid"] if x["model"] == model_name and x["class_weighting"] == weighting
                             and x["lr"] == lr and x["weight_decay"] == wd)
                    mark = "**" if g["run"] == picked["run"] else ""
                    row.append(f"{mark}{g['val_macro_f1']:.3f} ({g['best_epoch']}){mark}")
                rows.append(row)
            L += [f"{model_name}, class weighting `{weighting}`:", ""]
            L += md_table([""] + [f"weight decay {wd:g}" for wd in gv["weight_decay"]], rows) + [""]
    L += ["Every run with its curves: `experiments/fundamentals/`; summary: `data/baseline_grid.csv`.", ""]

    def describe(setting):
        return (f"weighting {setting['class_weighting']}, learning rate {setting['lr']:g}, "
                f"weight decay {setting['weight_decay']:g}")
    L += ["### 5.2 Results", "",
          "Per crop, with a 95% interval from resampling whole objects (crops of one object are not independent).", ""]
    rows = [["majority class (`" + b["majority"]["class"] + "`)", "-", ci(b["majority"]["val"]["per_crop"], "macro_f1"),
             ci(b["majority"]["test"]["per_crop"], "macro_f1"), ci(b["majority"]["test"]["per_crop"], "accuracy")]]
    for name, r in b["selected"].items():
        rows.append([name, describe(r["setting"]) + f", epoch {r['best_epoch']}", ci(r["val"]["per_crop"], "macro_f1"),
                     ci(r["test"]["per_crop"], "macro_f1"), ci(r["test"]["per_crop"], "accuracy")])
    L += md_table(["model", "chosen setting", "val macro-F1", "**test macro-F1**", "test accuracy"], rows)
    L += ["", "Per object (class probabilities averaged over the up to four crops of an object):", ""]
    rows = [["majority class", ci(b["majority"]["test"]["per_object"], "macro_f1"),
             ci(b["majority"]["test"]["per_object"], "accuracy")]]
    for name, r in b["selected"].items():
        rows.append([name, ci(r["test"]["per_object"], "macro_f1"), ci(r["test"]["per_object"], "accuracy")])
    L += md_table(["model", "test macro-F1", "test accuracy"], rows)
    if "mlp" in b["selected"]:
        r = b["selected"]["mlp"]["test"]["per_crop"]
        L += ["", "Per class, MLP, test split, per crop:", ""]
        L += md_table(["class", "test crops", "precision", "recall", "F1"],
                      [[f"`{c}`", r["support"][i], f3(r["precision"][i]), f3(r["recall"][i]), f3(r["f1"][i])]
                       for i, c in enumerate(b["class_names"])])
    if "seeds" in b:
        sd = b["seeds"]
        L += ["", f"**Random start.** The chosen MLP setting trained with {len(sd['runs'])} seeds: test macro-F1 "
                  f"{sd['test_macro_f1_mean']:.3f} on average (standard deviation {sd['test_macro_f1_std']:.3f}, "
                  f"range {sd['test_macro_f1_min']:.3f} to {sd['test_macro_f1_max']:.3f})."]
    if "optimizers" in b:
        L += ["", "### 5.3 SGD against momentum", "",
              "Same network, same initial weights, same minibatch order, same learning rate.", ""]
        L += md_table(["optimizer", "training loss after epoch 1", "after epoch 10", "after the last epoch",
                       "best val macro-F1 (epoch)"],
                      [[o["optimizer"], f"{o['train_loss_epoch_1']:.4f}", f"{o['train_loss_epoch_10']:.4f}",
                        f"{o['train_loss_last_epoch']:.4f}", f"{o['best_val_macro_f1']:.3f} ({o['best_epoch']})"]
                       for o in b["optimizers"]])
        first = b["optimizers"][0]
        if "epochs_to_reach_the_other_runs_epoch_10_loss" in first:
            n_epochs = first["epochs_to_reach_the_other_runs_epoch_10_loss"]
            L += ["", "The training loss that momentum reaches after 10 epochs, plain SGD reaches "
                  + (f"after {n_epochs} epochs." if n_epochs else "in none of its epochs.")]
        L += ["", "![optimizers](baseline_optimizers.png)"]
    if "regularization" in b:
        rg = b["regularization"]
        L += ["", "### 5.4 Weight decay against overfitting", "",
              f"The MLP at the chosen learning rate ({rg['lr']:g}) and class weighting (`{rg['class_weighting']}`), "
              "after the last epoch. The gap between training and validation is the overfitting.", ""]
        L += md_table(["weight decay", "training macro-F1", "validation macro-F1", "gap", "training loss",
                       "validation loss", "best validation macro-F1 (epoch)"],
                      [[f"{r['weight_decay']:g}", f3(r["train_macro_f1_last_epoch"]), f3(r["val_macro_f1_last_epoch"]),
                        f3(r["train_macro_f1_last_epoch"] - r["val_macro_f1_last_epoch"]),
                        f3(r["train_loss_last_epoch"]), f3(r["val_loss_last_epoch"]),
                        f"{r['best_val_macro_f1']:.3f} ({r['best_epoch']})"] for r in rg["rows"]])
        L += ["", "![regularization](baseline_regularization.png)"]
    L += ["", "### 5.5 Figures", "", "![curves](baseline_training_curves.png)", "",
          "![confusion](baseline_confusion_matrix.png)", "", "![per class](baseline_per_class_f1.png)", ""]

    # ---- 6 parameters vs hyperparameters
    if "mlp" in b["selected"]:
        r = b["selected"]["mlp"]
        L += ["## 6. Parameters and hyperparameters of the baseline MLP", "",
              f"**Parameters** are the numbers training changes: {r['parameters']:,} here.", ""]
        L += md_table(["layer", "activation", "weights", "biases", "parameters"],
                      [[p["layer"], p["activation"], p["weights"], p["biases"], f"{p['parameters']:,}"]
                       for p in r["parameters_by_layer"]])
        h = r["hyperparameters"]
        L += ["", "**Hyperparameters** are chosen before or around training and are not changed by gradient descent:", ""]
        L += md_table(["hyperparameter", "value", "how it was set"], [
            ["input features", f"{h['layer_sizes'][0]} principal components of {cfg['features']['crop_side']}x"
                               f"{cfg['features']['crop_side']} crops, whitened", "fixed in advance"],
            ["hidden layers", " and ".join(map(str, h["layer_sizes"][1:-1])) + " units", "fixed in advance"],
            ["hidden activation", h["hidden_activation"], "fixed in advance"],
            ["initializer", h["initializer"], "fixed in advance"],
            ["optimizer", f"{h['optimizer']}, momentum {h['momentum']}", "fixed in advance"],
            ["batch size", h["batch_size"], "fixed in advance"],
            ["learning rate", f"{h['learning_rate']:g}", "chosen on validation macro-F1, from " + ", ".join(f"{v:g}" for v in gv["lr"])],
            ["weight decay", f"{h['weight_decay']:g}", "chosen on validation macro-F1, from "
             + ", ".join(f"{v:g}" for v in gv["weight_decay"])],
            ["class weighting", h["class_weighting"], "chosen on validation macro-F1, from "
             + ", ".join(gv["class_weighting"])],
            ["training length", f"epoch {h['epoch_kept']} of {h['epochs_run']}", "chosen on validation macro-F1"],
            ["seed", h["seed"], "fixed in advance"]])
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "fundamentals.yaml"))
    ap.add_argument("--smoke", action="store_true", help="small subset and few epochs; writes to *_smoke folders")
    args = ap.parse_args()

    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    report_dir = REPO / "reports" / f"fundamentals{suffix}"
    data_dir = report_dir / "data"
    exp_dir = REPO / "experiments" / f"fundamentals{suffix}"
    model_dir = REPO / "models" / f"fundamentals{suffix}"
    for d in (data_dir, exp_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        cfg["baseline"].update(epochs=4, repeat_seeds=2, bootstrap=200)
        cfg["baseline"]["grid"] = {"lr": [0.05], "weight_decay": [0.0001, 0.01], "class_weighting": ["none"]}

    if not (crop_data.CROP_DIR / "crops_train.npy").exists():
        raise SystemExit("[fundamentals] the crops are missing: run 'train.bat prepare' first")
    names = crop_data.class_names()
    side = int(cfg["features"]["crop_side"])
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg}

    log("1/5 neurons")
    R["neurons"] = part_neurons(data_dir, seed)

    log("loading the crops")
    limits = {"train": 900, "val": 300, "test": 300} if args.smoke else {"train": 0, "val": 0, "test": 0}
    splits = {s: crop_data.load_split(s, limit=limits[s], seed=seed) for s in ("train", "val", "test")}
    vec = {s: crop_data.as_vectors(d, side) for s, d in splits.items()}
    labels = {s: d["labels"] for s, d in splits.items()}
    objects = {s: d["objects"] for s, d in splits.items()}

    log("2/5 tensor sandbox")
    R["tensor"] = part_tensor(report_dir, data_dir, splits["train"], vec["train"], names, seed)

    log("3/5 singular value decomposition")
    R["svd"], pca = part_svd(data_dir, model_dir, vec, labels, names, cfg, side)
    k = int(cfg["features"]["components"])
    feats = {s: pca.transform(v, k, whiten=bool(cfg["features"]["whiten"])).astype(np.float64) for s, v in vec.items()}

    log("4/5 gradient checks")
    R["gradcheck"] = part_gradcheck(data_dir, feats["train"], labels["train"], len(names), cfg, seed)

    log("5/5 baseline classifiers")
    R["baseline"] = part_baseline(exp_dir, model_dir, data_dir, feats, labels, objects, names, cfg["baseline"], seed)

    R["seconds"] = round(time.time() - t_start, 1)
    write_json(report_dir / "results.json", R)
    write_report(report_dir / "FUNDAMENTALS_REPORT.md", R, cfg, args.smoke)
    log(f"wrote {report_dir / 'FUNDAMENTALS_REPORT.md'}  ({R['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
