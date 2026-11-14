#!/usr/bin/env python3
"""Figures of the stage "learning" (week 3).

Reads only the files that tools/run_learning.py wrote to reports/learning/data/ and results.json;
it computes no result of its own. Usage:

    python tools/plot_learning.py            # reports/learning/*.png
    python tools/plot_learning.py --smoke    # reports/learning_smoke/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from plot_fundamentals import column, end_label, image_axis, read_csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

OPTIMIZER_LABELS = {"gd": "gradient descent", "sgd": "SGD", "momentum": "momentum 0.9", "nesterov": "Nesterov 0.9"}
MARK = dict(markeredgecolor=ps.SURFACE, markeredgewidth=1.4)


def label_ends(ax, x, series, fmt="{:.2f}"):
    """Value labels at the right end of several lines; a label that would sit on top of one already
    placed is left out (the values are in the report's table)."""
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    placed = []
    for value in sorted(series, reverse=True):
        pos = np.log10(value) if log else value
        span = (np.log10(hi) - np.log10(lo)) if log else (hi - lo)
        if all(abs(pos - p) > 0.06 * span for p in placed):
            end_label(ax, x, value, fmt.format(value))
            placed.append(pos)


def suptitle(fig, text, y=1.02, x=0.02):
    fig.suptitle(text, x=x, ha="left", fontsize=12, fontweight="bold", y=y)


# --------------------------------------------------------------------------- #
def fig_optimizer_paths(data, out, results):
    d = np.load(data / "optimizer_paths.npz")
    a = d["curvatures"]
    rows = {r["optimizer"]: r for r in results["optimizers"]["quadratic"]["rows"]}
    names = ("gd", "sgd", "momentum", "nesterov")
    reach = 1.08 * max(float(np.abs(d[n][:, 1]).max()) for n in names)        # no path leaves the picture
    gx, gy = np.meshgrid(np.linspace(-4.6, 1.6, 240), np.linspace(-reach, reach, 240))
    f = 0.5 * (a[0] * gx ** 2 + a[1] * gy ** 2)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        ax.contour(gx, gy, f, levels=[0.5, 2, 5, 10, 20, 40, 70, 110], colors=[ps.AXIS], linewidths=0.8)
        path = d[name]
        ax.plot(path[:, 0], path[:, 1], color=ps.OPTIMIZER_COLORS[name], linewidth=1.5, marker="o", markersize=4.5, **MARK)
        ax.scatter([path[0, 0]], [path[0, 1]], s=58, color=ps.INK, edgecolors=ps.SURFACE, linewidths=1.5, zorder=4)
        ax.scatter([0], [0], s=70, marker="+", color=ps.INK, linewidths=1.6, zorder=4)
        r = rows[name]
        reached = r["first_step_with_f_below_0.01"]
        ax.set_title(f"{OPTIMIZER_LABELS[name]}: f ends at {r['f_last']:.0e}"
                     + (f", below 0.01 from step {reached}" if reached is not None else ", never below 0.01"), fontsize=10)
        ax.grid(False)
        ax.set_xlim(-4.6, 1.6)
        ax.set_ylim(-reach, reach)
    axes[1, 0].set_xlabel("w1 (shallow direction)")
    axes[1, 1].set_xlabel("w1 (shallow direction)")
    axes[0, 0].set_ylabel("w2 (steep direction)")
    axes[1, 0].set_ylabel("w2 (steep direction)")
    q = results["optimizers"]["quadratic"]["settings"]
    suptitle(fig, f"{q['steps']} steps on a ravine: same start (black dot), same learning rate {q['lr']}; "
                  "the minimum is the cross", y=0.975, x=0.07)
    ps.save(fig, out / "optimizer_paths.png")


def curve_panels(rows, names, colors, labels, panels, title, path, legend_cols=None):
    epoch = column(rows, "epoch")
    fig, axes = plt.subplots(1, len(panels), figsize=(5.25 * len(panels), 3.9), squeeze=False)
    fig.subplots_adjust(wspace=0.32)
    for ax, (key, panel_title, ylabel, log) in zip(axes[0], panels):
        ends = []
        for name in names:
            y = column(rows, f"{name}_{key}")
            ax.plot(epoch, y, color=colors[name], label=labels[name])
            ends.append(float(y[-1]))
        if log:
            ax.set_yscale("log")
        label_ends(ax, epoch[-1], ends)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
    axes[0][0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=legend_cols or len(names), borderaxespad=0)
    suptitle(fig, title, y=1.1, x=0.07)
    ps.save(fig, path)


def fig_optimizer_curves(data, out, results):
    names = [r["optimizer"] for r in results["optimizers"]["task"]["rows"]]
    t = results["optimizers"]["task"]
    curve_panels(read_csv(data / "optimizer_curves.csv"), names, ps.OPTIMIZER_COLORS, OPTIMIZER_LABELS,
                 [("train_loss", "Training loss", "cross-entropy loss", False),
                  ("val_macro_f1", "Validation macro-F1", "macro-F1", False)],
                 f"Four optimizers on the baseline MLP: same start, learning rate {t['lr']:g} "
                 f"(gradient descent: {t['updates_per_epoch']['gd']} step per epoch, the others "
                 f"{t['updates_per_epoch']['minibatch']})", out / "optimizer_curves.png")


def study_figure(data, out, results, key, factor, colors, file_name, title, measure, measure_label, zero_note,
                 note_side):
    layers = read_csv(data / f"{factor}_layers.csv")
    curves = read_csv(data / f"{factor}_curves.csv")
    values = [r[factor] for r in results[key]["rows"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    fig.subplots_adjust(wspace=0.32)
    hidden = max(int(r["layer"]) for r in layers) - 1
    for value in values:
        ys = np.array([float(r[measure]) for r in layers if r[factor] == value])
        if np.all(ys[:hidden] > 0):
            a.plot(range(1, hidden + 1), ys[:hidden], color=colors[value], marker="o", markersize=6.5, label=value, **MARK)
    a.set_yscale("log")
    a.set_xticks(range(1, hidden + 1))
    a.set_xlabel("hidden layer (1 is next to the input)")
    a.set_ylabel(measure_label)
    a.set_title("Before training, layer by layer")
    a.text(0.02 if note_side == "left" else 0.98, 0.04, zero_note, transform=a.transAxes, fontsize=8.5,
           color=ps.INK_SECONDARY, ha=note_side)
    epoch = column(curves, "epoch")
    ends, finals = [], {}
    for value in values:
        y = column(curves, f"{value}_train_loss")
        b.plot(epoch, y, color=colors[value], label=value)
        ends.append(float(y[-1]))
        finals[value] = y
    label_ends(b, epoch[-1], ends)
    # Two curves that lie on top of each other look like one: say so.
    same = [f"{p} and {q}" for i, p in enumerate(values) for q in values[i + 1:]
            if float(np.max(np.abs(finals[p] - finals[q]))) < 0.01]
    if same:
        b.text(0.98, 0.96, "; ".join(same) + (" coincide" if len(same) == 1 else ": each pair coincides"),
               transform=b.transAxes, ha="right", va="top", fontsize=8.5, color=ps.INK_SECONDARY)
    b.set_xlabel("epoch")
    b.set_ylabel("training loss")
    b.set_title("Training")
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=len(values), borderaxespad=0)
    suptitle(fig, title, y=1.1, x=0.07)
    ps.save(fig, out / file_name)


def fig_hebbian(data, out, results):
    rows = read_csv(data / "hebbian.csv")
    step = column(rows, "step")
    vectors = np.load(data / "hebbian_vectors.npz")
    fig = plt.figure(figsize=(12.5, 3.9))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1.5, 1.5, 0.62, 0.62], wspace=0.5)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for rule, label, color in (("hebb", "Hebb", ps.CATEGORICAL[1]), ("oja", "Oja", ps.CATEGORICAL[0])):
        y = column(rows, f"{rule}_norm")
        a.plot(step, y, color=color, label=label)
        end_label(a, step[-1], y[-1], f"{y[-1]:.0e}" if y[-1] > 100 else f"{y[-1]:.2f}")
    a.set_yscale("log")
    a.set_xlabel("single-sample updates")
    a.set_ylabel("length of the weight vector (log scale)")
    a.set_title("Length of the weights")
    a.legend(loc="upper left")
    cos = column(rows, "oja_abs_cosine")
    gap = float(np.max(np.abs(cos - column(rows, "hebb_abs_cosine"))))
    b.plot(step, cos, color=ps.CATEGORICAL[0])
    end_label(b, step[-1], cos[-1], f"{cos[-1]:.3f}")
    b.set_ylim(0, 1.04)
    b.set_xlabel("single-sample updates")
    b.set_ylabel("|cos| to the first SVD direction")
    b.set_title("Direction of the weights (Oja)")
    b.text(0.97, 0.06, f"Hebb's curve differs from this one\nby at most {gap:.3f}", transform=b.transAxes, ha="right",
           fontsize=8.5, color=ps.INK_SECONDARY)
    suptitle(fig, "Hebb's weights grow without bound; Oja's stay at length 1 and turn into the first SVD direction",
             y=1.06, x=0.07)

    def as_image(v):
        return np.clip(0.5 + v / (2 * np.abs(v).max()), 0, 1)
    image_axis(fig.add_subplot(gs[2]), as_image(vectors["svd"]), "first direction\nfrom the SVD")
    image_axis(fig.add_subplot(gs[3]), as_image(vectors["oja"]), "weights learned\nby Oja's rule")
    ps.save(fig, out / "hebb_oja.png")


def fig_competitive(data, out, results, names):
    d = np.load(data / "competitive.npz")
    table = d["contingency_val"].astype(float)
    share = table / np.maximum(table.sum(axis=0, keepdims=True), 1)       # where each class goes
    units = len(table)
    fig = plt.figure(figsize=(11.5, 4.6))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.5], wspace=0.34)
    a = fig.add_subplot(gs[0])
    wins = d["wins"]
    a.barh(range(units), wins, height=0.62, color=[tuple(c) for c in d["prototypes_rgb"]], edgecolor=ps.AXIS, linewidth=0.8)
    for i, w in enumerate(wins):
        a.text(w + wins.max() * 0.015, i, f"{int(w):,}", va="center", fontsize=8.5, color=ps.INK_SECONDARY)
    a.set_yticks(range(units))
    a.set_yticklabels([f"unit {i + 1}" for i in range(units)])
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.set_xlim(0, wins.max() * 1.16)
    a.set_xlabel("training crops won")
    a.set_title("Each unit, drawn in the mean colour\nof its prototype", fontsize=10.5)
    b = fig.add_subplot(gs[1])
    im = b.imshow(share.T, cmap=ps.sequential_cmap(), vmin=0, vmax=max(0.5, float(share.max())), aspect="auto")
    b.set_yticks(range(len(names)))
    b.set_yticklabels(names, fontsize=9)
    b.set_xticks(range(units))
    b.set_xticklabels([f"unit {i + 1}" for i in range(units)], fontsize=9)
    b.grid(False)
    for i in range(units):
        for j in range(len(names)):
            if share[i, j] >= 0.005:
                b.text(i, j, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                       color="#ffffff" if share[i, j] > 0.6 * im.get_clim()[1] else ps.INK)
    v = results["competitive"]["val"]
    b.set_title(f"Validation crops: % of each class won by each unit\n(NMI {v['nmi']:.3f}; identical partitions would give 1)",
                fontsize=10.5)
    bar = fig.colorbar(im, ax=b, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    ps.save(fig, out / "competitive.png")


def fig_error_correction(data, out, results):
    rows = read_csv(data / "error_correction.csv")
    toy = [r for r in rows if r["toy_AND_mistakes"] != ""]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    fig.subplots_adjust(wspace=0.32)
    for key, label, color in (("toy_XOR_mistakes", "XOR", ps.CATEGORICAL[1]), ("toy_AND_mistakes", "AND", ps.CATEGORICAL[0])):
        a.plot(column(toy, "epoch"), column(toy, key), color=color, marker="o", markersize=5.5, label=label, **MARK)
    a.set_xlabel("epoch")
    a.set_ylabel("corrections in the epoch (of 4 inputs)")
    a.set_ylim(-0.2, 4.4)
    a.set_title("Perceptron on two gates")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, borderaxespad=0)
    epoch = column(rows, "epoch")
    e = results["error_correction"]
    # The second label starts further right, clear of the perceptron's early peaks.
    for value, text, x in ((e["least_squares"]["val_accuracy"], "exact least squares", epoch[0]),
                           (e["task"]["majority_share_val"], "always the larger class", epoch[len(epoch) // 3])):
        b.axhline(value, color=ps.AXIS, linewidth=1.0)
        b.text(x, value, f"{text}: {value:.3f}", ha="left", va="bottom", fontsize=8.5, color=ps.INK_SECONDARY)
    ends = []
    for key, label, color in (("perceptron_val_accuracy", "perceptron", ps.CATEGORICAL[1]),
                              ("delta_val_accuracy", "delta rule", ps.CATEGORICAL[0])):
        y = column(rows, key)
        b.plot(epoch, y, color=color, label=label)
        ends.append(float(y[-1]))
    label_ends(b, epoch[-1], ends, "{:.3f}")
    b.set_xlabel("epoch")
    b.set_ylabel("validation accuracy")
    t = e["task"]
    b.set_title(f"`{t['positive']}` against `{t['negative']}` crops")
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, borderaxespad=0)
    suptitle(fig, "Error correction: the perceptron stops only if a separating line exists; the delta rule settles anyway",
             y=1.1, x=0.07)
    ps.save(fig, out / "error_correction.png")


def fig_rbm_training(data, out, results):
    rows = read_csv(data / "rbm.csv")
    epoch = column(rows, "epoch")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    fig.subplots_adjust(wspace=0.36)
    base = results["rbm"]["baseline_wrong_pixels_using_pixel_means"]
    a.axhline(100 * base, color=ps.AXIS, linewidth=1.0)
    a.text(epoch[-1], 100 * base, f"most frequent value of each pixel: {100 * base:.1f}%", ha="right", va="bottom",
           fontsize=8.5, color=ps.INK_SECONDARY)
    ends = []
    for split, label in (("train", "training crops"), ("val", "validation crops")):
        y = 100 * column(rows, f"{split}_wrong_pixels")
        a.plot(epoch, y, color=ps.SPLIT_COLORS[split], label=label)
        ends.append(float(y[-1]))
    a.set_ylim(0, None)
    label_ends(a, epoch[-1], ends, "{:.1f}%")
    a.set_xlabel("epoch")
    a.set_ylabel("wrong pixels in the reconstruction (%)")
    a.set_title("Reconstruction")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, borderaxespad=0)
    ends = []
    for key, label, color in (("scrambled_free_energy", "scrambled patterns", ps.REFERENCE_GREY),
                              ("val_free_energy", "validation crops", ps.SPLIT_COLORS["val"])):
        y = column(rows, key)
        b.plot(epoch, y, color=color, label=label)
        ends.append(float(y[-1]))
    label_ends(b, epoch[-1], ends, "{:.0f}")
    b.set_xlabel("epoch")
    b.set_ylabel("mean free energy (lower = more probable)")
    b.set_title("Energy")
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, borderaxespad=0)
    suptitle(fig, "RBM: the energy of real crops falls further than that of scrambled ones", y=1.1, x=0.07)
    ps.save(fig, out / "rbm_training.png")


def fig_rbm_images(data, out):
    d = np.load(data / "rbm_images.npz")
    n = len(d["originals"])
    fig = plt.figure(figsize=(11.0, 5.4))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[2, 2.05], hspace=0.28)
    top = GridSpecFromSubplotSpec(2, n, subplot_spec=outer[0], wspace=0.06, hspace=0.06)
    for i in range(n):
        image_axis(fig.add_subplot(top[0, i]), d["originals"][i], cmap="gray", vmin=0, vmax=1)
        image_axis(fig.add_subplot(top[1, i]), d["reconstructions"][i], cmap="gray", vmin=0, vmax=1)
    fig.text(0.125, 0.905, "Validation crops as 16x16 binary patterns (top) and their reconstructions (below)",
             fontsize=9.5, color=ps.INK_SECONDARY)
    filters = d["filters"]
    cols = 16
    bottom = GridSpecFromSubplotSpec(2, cols, subplot_spec=outer[1], wspace=0.06, hspace=0.06)
    limit = float(np.abs(filters).max())
    for i in range(min(len(filters), 2 * cols)):
        image_axis(fig.add_subplot(bottom[i // cols, i % cols]), filters[i], cmap=ps.colormap(ps.DIVERGING_BLUE_RED, "div"),
                   vmin=-limit, vmax=limit)
    fig.text(0.125, 0.475, "Weights of 32 hidden units (red: the unit wants the pixel on; blue: off)", fontsize=9.5,
             color=ps.INK_SECONDARY)
    suptitle(fig, "What the RBM learned", y=0.975, x=0.125)
    ps.save(fig, out / "rbm_images.png")


def fig_hopfield(data, out, results):
    rows = read_csv(data / "hopfield.csv")
    stored = column(rows, "patterns")
    h = results["hopfield"]
    n = h["units"]
    example = np.load(data / "hopfield_example.npz")
    fig = plt.figure(figsize=(12.5, 3.9))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.55, 1.55, 0.5, 0.5, 0.5], wspace=0.4)
    panels = (("recalled_exactly", "Cues recalled without any error", "share of cues", 100.0, "{:.0f}%"),
              ("mean_overlap", "Mean overlap with the stored pattern", "overlap (1 = identical)", 1.0, "{:.2f}"))
    for i, (key, title, ylabel, scale, fmt) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        for x, text in ((n / (4 * np.log(n)), "N / (4 ln N)"), (0.138 * n, "0.138 N")):
            ax.axvline(x, color=ps.AXIS, linewidth=1.0)
            ax.text(x, 1.02 * scale, text, ha="center", va="bottom", fontsize=8, color=ps.INK_SECONDARY)
        ends = []
        for kind, label, color in (("random", "random patterns", ps.CATEGORICAL[0]),
                                   ("crops", "crop patterns", ps.CATEGORICAL[1])):
            y = scale * column(rows, f"{kind}_{key}")
            ax.plot(stored, y, color=color, marker="o", markersize=5.5, label=label, **MARK)
            ends.append(float(y[-1]))
        ax.set_ylim(-0.04 * scale, 1.12 * scale)
        label_ends(ax, stored[-1], ends, fmt)
        ax.set_xlabel(f"patterns stored in {n} units")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, pad=16)
        if i == 1:
            ax.legend(loc="lower left")           # the empty corner of the overlap panel
    for i, (key, title) in enumerate((("stored", "stored"), ("cue", f"cue: {h['flip_fraction']:.0%}\nflipped"),
                                      ("recalled", "recalled"))):
        image_axis(fig.add_subplot(gs[2 + i]), example[key], title, cmap="gray", vmin=-1, vmax=1)
    ps.save(fig, out / "hopfield.png")


def fig_approximation(data, out, results):
    d = np.load(data / "approximation.npz")
    r = results["approximation"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.scatter(d["x"], d["t"], s=14, color=ps.MUTED, linewidths=0, alpha=0.75, label="training points (with noise)")
    ax.plot(d["grid"], d["line"], color=ps.REFERENCE_GREY, linewidth=1.4,
            label=f"straight line, error {r['rmse_straight_line_against_true_function']:.2f}")
    ax.plot(d["grid"], d["truth"], color=ps.INK, linewidth=1.2, label="true function")
    ax.plot(d["grid"], d["mlp"], color=ps.CATEGORICAL[0],
            label=f"MLP, error {r['rmse_mlp_against_true_function']:.3f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"An MLP with {r['parameters']:,} parameters approximates {r['function'].split(' on ')[0]}")
    ax.legend(loc="lower left", bbox_to_anchor=(1.01, 0.0), borderaxespad=0)
    ps.save(fig, out / "approximation.png")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = REPO / "reports" / ("learning_smoke" if args.smoke else "learning")
    data = out / "data"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_learning.py first")
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    names = results["class_names"]
    ps.apply_style()
    fig_optimizer_paths(data, out, results)
    fig_optimizer_curves(data, out, results)
    study_figure(data, out, results, "activations", "activation", ps.ACTIVATION_COLORS, "activation_study.png",
                 "Activation functions in a five-hidden-layer MLP (Xavier initialization)", "gradient_at_start",
                 "mean |gradient| of the weights (log scale)", "step: exactly 0 in every hidden layer (not drawn)",
                 "right")
    study_figure(data, out, results, "initializers", "initializer", ps.INITIALIZER_COLORS, "initialization_study.png",
                 "Weight initialization in a five-hidden-layer ReLU MLP", "output_std_at_start",
                 "spread of the layer outputs (log scale)", "zeros: exactly 0 in every hidden layer (not drawn)",
                 "left")
    fig_hebbian(data, out, results)
    fig_competitive(data, out, results, names)
    fig_error_correction(data, out, results)
    fig_rbm_training(data, out, results)
    fig_rbm_images(data, out)
    fig_hopfield(data, out, results)
    fig_approximation(data, out, results)
    print(f"[plots] wrote 11 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
