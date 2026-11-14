#!/usr/bin/env python3
"""Figures of the stage "fundamentals".

Reads only the files that tools/run_fundamentals.py wrote to reports/fundamentals/data/ and
results.json; it computes no metric. Usage:

    python tools/plot_fundamentals.py            # reports/fundamentals/*.png
    python tools/plot_fundamentals.py --smoke    # reports/fundamentals_smoke/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (plot_style selects the Agg backend)
from matplotlib.gridspec import GridSpec  # noqa: E402

CLASS_0, CLASS_1 = ps.CATEGORICAL[0], ps.CATEGORICAL[1]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def image_axis(ax, image, title=None, **kwargs):
    ax.imshow(image, interpolation="nearest", **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="normal", color=ps.INK_SECONDARY, pad=5)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9,
                color=ps.INK_SECONDARY, annotation_clip=False)


def end_labels(ax, x, values, fmt="{:.2f}"):
    """Value labels at the right end of two lines. Where the lines end too close together for two
    labels, one label carries both values, in legend order, instead of two overlapping ones."""
    lo, hi = ax.get_ylim()
    if len(values) == 2 and abs(values[0] - values[1]) < 0.07 * (hi - lo):
        end_label(ax, x, sum(values) / 2, " / ".join(fmt.format(v) for v in values))
    else:
        for v in values:
            end_label(ax, x, v, fmt.format(v))


# --------------------------------------------------------------------------- #
def fig_decision_boundaries(data, out):
    d = np.load(data / "decision_boundaries.npz")
    field = ps.colormap(ps.DIVERGING_BLUE_ORANGE, "field")
    fig = plt.figure(figsize=(10.5, 7.4))
    gs = GridSpec(2, 6, figure=fig, hspace=0.42, wspace=0.9)

    def panel(ax, grid, shape, extent, px, py, title, ring=70):
        ax.imshow(grid.reshape(shape), origin="lower", extent=extent, cmap=field, vmin=0, vmax=1, alpha=0.42,
                  aspect="auto", interpolation="bilinear")
        xs = np.linspace(extent[0], extent[1], shape[1])
        ys = np.linspace(extent[2], extent[3], shape[0])
        ax.contour(xs, ys, grid.reshape(shape), levels=[0.5], colors=[ps.INK], linewidths=1.4)
        for cls, color in ((0, CLASS_0), (1, CLASS_1)):
            sel = py == cls
            ax.scatter(px[sel, 0], px[sel, 1], s=ring, color=color, edgecolors=ps.SURFACE, linewidths=1.6, zorder=3,
                       label=f"class {cls}")
        ax.set_title(title, fontsize=10.5)
        ax.grid(False)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    shape = tuple(d["shape"])
    x = d["xor_inputs"].astype(float)
    extent = (-0.5, 1.5, -0.5, 1.5)
    cases = [("sigmoid_OR", "target_OR", "One sigmoid neuron, OR: solved"),
             ("sigmoid_XOR", "target_XOR", "One sigmoid neuron, XOR: fails"),
             ("mlp_XOR", "target_XOR", "2-4-2 MLP, XOR: solved")]
    for i, (grid, target, title) in enumerate(cases):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        panel(ax, d[grid], shape, extent, x, d[target], title, ring=150)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("input a")
        if i == 0:
            ax.set_ylabel("input b")
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.14), ncol=2, borderaxespad=0, handletextpad=0.3)

    mshape = tuple(d["moons_shape"])
    mextent = (-1.7, 2.7, -1.3, 1.8)
    test = ~d["moons_train"]
    for i, (grid, title) in enumerate((("moons_linear", "One sigmoid neuron, two moons (held-out points shown)"),
                                       ("moons_mlp", "2-16-16-2 MLP, two moons (held-out points shown)"))):
        ax = fig.add_subplot(gs[1, 3 * i:3 * i + 3])
        panel(ax, d[grid], mshape, mextent, d["moons_x"][test], d["moons_y"][test], title, ring=34)
        ax.set_xlabel("x1")
        if i == 0:
            ax.set_ylabel("x2")
    fig.text(0.125, 0.955, "Decision boundaries: the black line is where the output crosses 0.5",
             fontsize=12, fontweight="bold", color=ps.INK)
    ps.save(fig, out / "neuron_decision_boundaries.png")


def fig_xor_curves(data, out):
    rows = read_csv(data / "xor_curves.csv")
    epoch = column(rows, "epoch")
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    series = [("sigmoid_XOR", "one sigmoid neuron on XOR", ps.CATEGORICAL[1]),
              ("sigmoid_OR", "one sigmoid neuron on OR", ps.CATEGORICAL[2]),
              ("mlp_XOR", "2-4-2 MLP on XOR", ps.CATEGORICAL[0])]
    for key, label, color in series:
        y = column(rows, key)
        ax.plot(epoch, y, color=color, label=label)
        end_label(ax, epoch[-1], y[-1], f"{y[-1]:.3f}" if y[-1] >= 0.001 else f"{y[-1]:.0e}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("epoch (log scale)")
    ax.set_ylabel("cross-entropy loss (log scale)")
    ax.set_title("A single neuron cannot leave log 2 = 0.693 on XOR; a hidden layer can")
    ax.legend(loc="lower left")
    ps.save(fig, out / "xor_training_curves.png")


def fig_tensor_ops(data, out, names):
    d = np.load(data / "tensor_ops.npz")
    fig = plt.figure(figsize=(13.0, 4.4))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1, 1, 1, 0.62, 1.75], wspace=0.16)
    image_axis(fig.add_subplot(gs[0]), d["original"], "a crop\n(128, 128, 3)")
    image_axis(fig.add_subplot(gs[1]), np.clip(d["block_mean"], 0, 1), "6-D reshape, 4x4 block mean\n(32, 32, 3)")
    image_axis(fig.add_subplot(gs[2]), np.clip(d["centred"] + 0.5, 0, 1),
               "broadcast: minus mean colour\n(shown shifted to mid-grey)")
    ax = fig.add_subplot(gs[4])
    cos = d["class_cosine"]
    im = ax.imshow(cos, cmap=ps.colormap(ps.DIVERGING_BLUE_RED, "div"), vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{cos[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=7,
                        color="#ffffff" if abs(cos[i, j]) > 0.62 else ps.INK)
    ax.set_title("inner products: cosine similarity between\nthe class-mean crops (overall mean removed)",
                 fontsize=9.5, fontweight="normal", color=ps.INK_SECONDARY, pad=5)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)
    fig.suptitle("Tensor operations on real crops", x=0.125, ha="left", fontsize=12, fontweight="bold", y=1.0)
    ps.save(fig, out / "tensor_operations.png")


def fig_gradcheck(data, out):
    rows = read_csv(data / "gradcheck_eps.csv")
    eps, err = column(rows, "eps"), column(rows, "relative_error")
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.axhline(1e-6, color=ps.AXIS, linewidth=1.0)
    ax.text(eps.min(), 1e-6, "required: below 1e-6", ha="right", va="top", fontsize=8.5, color=ps.INK_SECONDARY)
    ax.plot(eps, err, color=ps.CATEGORICAL[0], marker="o", markersize=6.5, markeredgecolor=ps.SURFACE, markeredgewidth=1.6)
    best = int(np.argmin(err))
    ax.annotate(f"smallest error {err[best]:.0e}\nat eps = {eps[best]:.0e}", (eps[best], err[best]), xytext=(0, -34),
                textcoords="offset points", ha="center", fontsize=9, color=ps.INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_ylim(err.min() / 300, err.max() * 5)
    ax.set_xlabel("finite-difference step eps (smaller to the right)")
    ax.set_ylabel("relative error")
    ax.set_title("Backpropagation against finite differences: truncation error, then rounding error")
    ps.save(fig, out / "gradient_check_epsilon.png")


def fig_jacobi(data, out, results):
    d = np.load(data / "jacobi_crop.npz")
    ranks = d["ranks"]
    errors = {r["rank"]: r["relative_error"] for r in results["svd"]["jacobi"]["ranks"]}
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(1.75 * (len(ranks) + 1), 2.5))
    image_axis(axes[0], d["original"], "original", cmap="gray", vmin=0, vmax=1)
    for ax, k, approx in zip(axes[1:], ranks, d["approximations"]):
        image_axis(ax, np.clip(approx, 0, 1), f"rank {k}\nerror {errors[int(k)]:.0%}", cmap="gray", vmin=0, vmax=1)
    fig.suptitle("Rank-k approximations of one grey crop by the hand-written Jacobi SVD", x=0.02, ha="left",
                 fontsize=12, fontweight="bold", y=1.08)
    ps.save(fig, out / "svd_jacobi_crop.png")


def fig_spectrum(data, out, results):
    rows = read_csv(data / "svd_spectrum.csv")
    idx, sv, cum = column(rows, "component"), column(rows, "singular_value"), column(rows, "cumulative")
    k = results["svd"]["components_kept"]
    keep = sv > sv[0] * 1e-9
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    a.plot(idx[keep], sv[keep], color=ps.CATEGORICAL[0])
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("component (log scale)")
    a.set_ylabel("singular value (log scale)")
    a.set_title("Singular values of the crop matrix")
    b.plot(idx, 100 * cum, color=ps.CATEGORICAL[0])
    b.set_xscale("log")
    b.set_ylim(0, 103)
    b.set_xlabel("components kept (log scale)")
    b.set_ylabel("variance explained (%)")
    b.set_title("Cumulative variance")
    if k <= len(idx):
        for ax, y in ((a, sv[k - 1]), (b, 100 * cum[k - 1])):
            ax.scatter([k], [y], s=62, color=ps.CATEGORICAL[0], edgecolors=ps.SURFACE, linewidths=1.6, zorder=3)
        a.annotate(f"component {k}", (k, sv[k - 1]), xytext=(8, 8), textcoords="offset points", fontsize=9,
                   color=ps.INK_SECONDARY)
        b.annotate(f"{k} components: {100 * cum[k - 1]:.1f}%", (k, 100 * cum[k - 1]), xytext=(10, -14),
                   textcoords="offset points", fontsize=9, color=ps.INK_SECONDARY)
    ps.save(fig, out / "svd_spectrum.png")


def fig_reconstructions(data, out, names):
    d = np.load(data / "svd_reconstructions.npz")
    images, ranks = d["images"], d["ranks"]
    rows, cols = images.shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(1.5 * cols + 1.5, 1.5 * rows), squeeze=False)
    titles = ["original\n3,072 numbers"] + [f"{k} components" for k in ranks]
    for r in range(rows):
        for c in range(cols):
            image_axis(axes[r, c], images[r, c], titles[c] if r == 0 else None)
        axes[r, 0].set_ylabel(names[r] if rows == len(names) else "", rotation=0, ha="right", va="center", fontsize=9,
                              color=ps.INK_SECONDARY, labelpad=8)
    fig.subplots_adjust(top=0.92, hspace=0.12, wspace=0.08)
    fig.suptitle("Validation crops rebuilt from their first principal components", x=0.02, ha="left", fontsize=12,
                 fontweight="bold", y=0.99)
    ps.save(fig, out / "svd_reconstructions.png")


def fig_reconstruction_error(data, out, results):
    rows = read_csv(data / "svd_reconstruction_error.csv")
    rank, train, val = column(rows, "rank"), column(rows, "train_mse"), column(rows, "val_mse")
    k = results["svd"]["components_kept"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    # At full rank the error is zero (nothing is discarded); a log axis cannot show that point.
    shown = (train > 1e-9) & (val > 1e-9)
    ax.plot(rank[shown], train[shown], color=ps.SPLIT_COLORS["train"], marker="o", markersize=6,
            markeredgecolor=ps.SURFACE, markeredgewidth=1.5, label="training crops (discarded singular-value energy)")
    ax.plot(rank[shown], val[shown], color=ps.SPLIT_COLORS["val"], marker="o", markersize=6,
            markeredgecolor=ps.SURFACE, markeredgewidth=1.5, label="validation crops (measured)")
    ax.axvline(k, color=ps.AXIS, linewidth=1.0)
    ax.text(k, ax.get_ylim()[1], f" {k} kept", ha="left", va="top", fontsize=8.5, color=ps.INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("components kept (log scale)")
    ax.set_ylabel("mean squared error per value (log scale)")
    ax.set_title("Compression error against the number of components (zero at the full 3,072)"
                 if not shown.all() else "Compression error against the number of components")
    ax.legend(loc="lower left")
    ps.save(fig, out / "svd_reconstruction_error.png")


def fig_components(data, out):
    d = np.load(data / "svd_components.npz")
    comps = d["components"]
    fig, axes = plt.subplots(2, 8, figsize=(11.5, 3.3))
    for i, ax in enumerate(axes.ravel()):
        if i == 0:
            image_axis(ax, np.clip(d["mean"], 0, 1), "mean crop")
        elif i - 1 < len(comps):
            c = comps[i - 1]
            image_axis(ax, np.clip(0.5 + c / (2 * np.abs(c).max()), 0, 1), f"component {i}")
        else:
            ax.axis("off")
    fig.suptitle("The mean crop and the first principal directions (grey = 0)", x=0.02, ha="left", fontsize=12,
                 fontweight="bold", y=1.02)
    ps.save(fig, out / "svd_components.png")


def fig_training_curves(data, out, results):
    rows = read_csv(data / "baseline_history_mlp.csv")
    epoch = column(rows, "epoch")
    kept = results["baseline"]["selected"]["mlp"]["best_epoch"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, key, title, ylabel in ((a, "loss", "Cross-entropy loss", "loss"), (b, "macro_f1", "Macro-F1", "macro-F1")):
        ends = []
        for split in ("train", "val"):
            y = column(rows, f"{split}_{key}")
            ax.plot(epoch, y, color=ps.SPLIT_COLORS[split], label={"train": "training", "val": "validation"}[split])
            ends.append(y[-1])
        end_labels(ax, epoch[-1], ends)
        ax.axvline(kept, color=ps.AXIS, linewidth=1.0)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    b.text(kept, b.get_ylim()[0], f" epoch kept: {kept}", ha="left", va="bottom", fontsize=8.5, color=ps.INK_SECONDARY)
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, borderaxespad=0)
    fig.suptitle("Baseline MLP on 64 SVD features: training against validation", x=0.125, ha="left", fontsize=12,
                 fontweight="bold", y=1.08)
    ps.save(fig, out / "baseline_training_curves.png")


def fig_optimizers(data, out):
    rows = read_csv(data / "baseline_optimizers.csv")
    epoch = column(rows, "epoch")
    names = sorted({k.rsplit("_train_loss", 1)[0] for k in rows[0] if k.endswith("_train_loss")},
                   key=lambda n: ["sgd", "momentum", "nesterov"].index(n))
    labels = {"sgd": "SGD", "momentum": "SGD with momentum 0.9", "nesterov": "Nesterov"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, key, title in ((a, "train_loss", "Training loss"), (b, "val_macro_f1", "Validation macro-F1")):
        ends = []
        for i, name in enumerate(names):
            y = column(rows, f"{name}_{key}")
            ax.plot(epoch, y, color=ps.OPTIMIZER_COLORS[name], label=labels[name])
            ends.append(y[-1])
        end_labels(ax, epoch[-1], ends)
        ax.set_xlabel("epoch")
        ax.set_title(title)
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=len(names), borderaxespad=0)
    fig.suptitle("Same network, same start, same batches: plain SGD against momentum", x=0.125, ha="left",
                 fontsize=12, fontweight="bold", y=1.08)
    ps.save(fig, out / "baseline_optimizers.png")


def fig_regularization(data, out, results):
    """Small multiples: one panel per weight decay, training against validation macro-F1."""
    reg = results["baseline"]["regularization"]
    rows = read_csv(data / "baseline_regularization.csv")
    epoch = column(rows, "epoch")
    decays = [r["weight_decay"] for r in reg["rows"]]
    fig, axes = plt.subplots(1, len(decays), figsize=(3.6 * len(decays) + 0.6, 3.7), sharey=True, squeeze=False)
    fig.subplots_adjust(wspace=0.42)             # room for the value labels at the right end of each panel
    ends = {}
    for ax, wd in zip(axes[0], decays):
        ends[wd] = []
        for split in ("train", "val"):
            y = column(rows, f"wd{wd:g}_{split}_macro_f1")
            ax.plot(epoch, y, color=ps.SPLIT_COLORS[split], label={"train": "training", "val": "validation"}[split])
            ends[wd].append(y[-1])
        ax.set_title(f"weight decay {wd:g}", fontsize=10.5)
        ax.set_xlabel("epoch")
    for ax, wd in zip(axes[0], decays):          # after all panels are drawn: the y-axis is shared
        end_labels(ax, epoch[-1], ends[wd])
    axes[0][0].set_ylabel("macro-F1")
    axes[0][0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=2, borderaxespad=0)
    fig.suptitle("Weight decay: too little overfits, too much cannot learn "
                 f"(MLP, learning rate {reg['lr']:g}, weighting {reg['class_weighting']})",
                 x=0.07, ha="left", fontsize=12, fontweight="bold", y=1.1)
    ps.save(fig, out / "baseline_regularization.png")


def fig_confusion(out, results, names):
    block = results["baseline"]["selected"]["mlp"]["test"]["per_crop"]
    cm = np.array(block["confusion"], dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(share, cmap=ps.sequential_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticklabels([f"{n}  ({int(s)})" for n, s in zip(names, cm.sum(axis=1))])
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if share[i, j] >= 0.005:
                ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if share[i, j] > 0.5 else ps.INK)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class (test crops)")
    ax.set_title(f"Baseline MLP, test crops: where each true class goes (% of the row)\n"
                 f"macro-F1 {block['macro_f1']:.3f}, accuracy {block['accuracy']:.3f}")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    ps.save(fig, out / "baseline_confusion_matrix.png")


def fig_per_class(out, results, names):
    selected = results["baseline"]["selected"]
    models = [m for m in ("softmax_regression", "mlp") if m in selected]
    labels = {"softmax_regression": "softmax regression", "mlp": "MLP 64-128-64-8"}
    support = selected[models[0]]["test"]["per_crop"]["support"]
    fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(names) + 1.6))
    height, pitch = 0.3, 0.34
    for k, model in enumerate(models):
        f1 = selected[model]["test"]["per_crop"]["f1"]
        ys = [i + (k - (len(models) - 1) / 2) * pitch for i in range(len(names))]
        ax.barh(ys, f1, height=height, color=ps.MODEL_COLORS[model], label=labels[model], linewidth=0)
        for y, v in zip(ys, f1):
            ax.text(v + 0.008, y, f"{v:.2f}", va="center", fontsize=8, color=ps.INK_SECONDARY)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n}  ({s})" for n, s in zip(names, support)])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on the test crops (number of test crops in brackets)")
    ax.set_title("Per-class F1 of the two baselines")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(models), borderaxespad=0.2)
    ps.save(fig, out / "baseline_per_class_f1.png")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = REPO / "reports" / ("fundamentals_smoke" if args.smoke else "fundamentals")
    data = out / "data"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_fundamentals.py first")
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    names = results["baseline"]["class_names"]
    ps.apply_style()
    fig_decision_boundaries(data, out)
    fig_xor_curves(data, out)
    fig_tensor_ops(data, out, names)
    fig_gradcheck(data, out)
    fig_jacobi(data, out, results)
    fig_spectrum(data, out, results)
    fig_reconstructions(data, out, names)
    fig_reconstruction_error(data, out, results)
    fig_components(data, out)
    fig_training_curves(data, out, results)
    fig_optimizers(data, out)
    fig_regularization(data, out, results)
    fig_confusion(out, results, names)
    fig_per_class(out, results, names)
    print(f"[plots] wrote 14 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
