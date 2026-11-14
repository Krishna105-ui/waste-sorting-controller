#!/usr/bin/env python3
"""Figures of the stage "classify" (week 4).

Reads only what tools/run_classify.py wrote (reports/classify/results.json and data/*.npz, and the
metrics.csv of every run in experiments/classify/); it computes no metric of its own. Usage:

    python tools/plot_classify.py            # reports/classify/*.png
    python tools/plot_classify.py --smoke    # reports/classify_smoke/*.png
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
from matplotlib.ticker import MaxNLocator  # noqa: E402

GROUP_LABEL = {"wastecnn": "WasteCNN (scratch)", "resnet18_scratch": "ResNet-18 (scratch)",
               "resnet18_imagenet": "ResNet-18 (ImageNet)", "googlenet_imagenet": "GoogLeNet (ImageNet)",
               "baseline": "baseline MLP (NumPy)"}
# Colour follows the architecture; the from-scratch ResNet-18 control shares ResNet-18's hue and is
# told apart by a hollow marker and a dashed line, never by colour alone.
GROUP_COLOR = {"wastecnn": ps.MODEL_COLORS["wastecnn"], "resnet18_scratch": ps.MODEL_COLORS["resnet18"],
               "resnet18_imagenet": ps.MODEL_COLORS["resnet18"], "googlenet_imagenet": ps.MODEL_COLORS["googlenet"],
               "baseline": ps.MODEL_COLORS["mlp"]}
HOLLOW = {"resnet18_scratch"}
MARK = dict(markeredgecolor=ps.SURFACE, markeredgewidth=1.4)


def suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", y=y)


def history(exp, run):
    return read_csv(exp / run / "metrics.csv")


def marker_style(group):
    color = GROUP_COLOR[group]
    if group in HOLLOW:
        return dict(marker="o", markersize=8, markerfacecolor=ps.SURFACE, markeredgecolor=color, markeredgewidth=2)
    return dict(marker="o", markersize=8, markerfacecolor=color, **MARK)


# --------------------------------------------------------------------------- #
def fig_benchmark_curves(R, exp, out):
    bench = R["benchmark"]
    fig, axes = plt.subplots(1, len(bench), figsize=(3.3 * len(bench), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, b in zip(axes, bench):
        h = history(exp, b["run"])
        ep = column(h, "epoch")
        for split, key in (("train", "train_macro_f1"), ("val", "val_macro_f1")):
            ax.plot(ep, column(h, key), color=ps.SPLIT_COLORS[split], label=split)
        best = b["best_epoch"]
        ax.axvline(best, color=ps.AXIS, linewidth=1, zorder=0)
        ax.plot([best], [column(h, "val_macro_f1")[best - 1]], color=ps.SPLIT_COLORS["val"], linestyle="none",
                **{**MARK, "marker": "o", "markersize": 8, "markerfacecolor": ps.SPLIT_COLORS["val"]})
        ax.set_title(f"{GROUP_LABEL[b['group']]}\n{b['run']}", fontsize=9.5)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("macro-F1 (no augmentation)")
    axes[0].legend(loc="upper left")
    suptitle(fig, "Selected run of each architecture: training crops vs validation crops, per epoch "
                  "(dot and line: the epoch kept)", y=1.08)
    fig.tight_layout()
    ps.save(fig, out / "benchmark_curves.png")


def fig_benchmark_test(R, out):
    rows = [(b["group"], b["test"]) for b in R["benchmark"]] + [("baseline", R["baseline"]["test"])]
    rows.sort(key=lambda r: r[1]["per_crop"]["macro_f1"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.55 * len(rows) + 1.6), sharey=True)
    for ax, unit, title in ((axes[0], "per_crop", "per crop"), (axes[1], "per_object", "per object")):
        for y, (g, t) in enumerate(rows):
            block = t[unit]
            lo, hi = block["ci95"]["macro_f1"]
            ax.plot([lo, hi], [y, y], color=GROUP_COLOR[g], linewidth=2, solid_capstyle="round",
                    linestyle="--" if g in HOLLOW else "-")
            ax.plot([block["macro_f1"]], [y], linestyle="none", zorder=3, **marker_style(g))
            end_label(ax, hi, y, f"{block['macro_f1']:.3f}")
        ax.axvline(0.40, color=ps.INK_SECONDARY, linewidth=1, linestyle=":", zorder=0)
        ax.text(0.40, len(rows) - 0.4, " target 0.40", fontsize=8.5, color=ps.INK_SECONDARY, va="bottom")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(rows) - 0.1)
        ax.set_title(f"test macro-F1, {title}", fontsize=10.5)
        ax.set_xlabel("macro-F1 with 95% interval (objects resampled)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([GROUP_LABEL[g] for g, _ in rows])
    suptitle(fig, "Classification benchmark on the SortWaste test crops (8 classes)", y=1.03)
    fig.tight_layout()
    ps.save(fig, out / "benchmark_test_f1.png")


def fig_confusion(R, out, names):
    g = R["selected_overall"]
    b = next(x for x in R["benchmark"] if x["group"] == g)
    block = b["test"]["per_crop"]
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
    ax.set_title(f"{GROUP_LABEL[g]}, test crops: where each true class goes (% of the row)\n"
                 f"macro-F1 {block['macro_f1']:.3f}, accuracy {block['accuracy']:.3f}")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    ps.save(fig, out / "confusion_matrix.png")


def fig_per_class(R, out, names):
    series = [(b["group"], b["test"]["per_crop"]["f1"]) for b in R["benchmark"]]
    series.append(("baseline", R["baseline"]["test"]["per_crop"]["f1"]))
    support = R["benchmark"][0]["test"]["per_crop"]["support"]
    fig, ax = plt.subplots(figsize=(8.4, 0.55 * len(names) + 1.8))
    offsets = np.linspace(-0.27, 0.27, len(series))
    for (g, f1), dy in zip(series, offsets):
        y = np.arange(len(names)) + dy
        ax.plot(f1, y, linestyle="none", zorder=3, label=GROUP_LABEL[g],
                **{**marker_style(g), "markersize": 7})
    for i in range(len(names)):
        if i % 2 == 0:
            ax.axhspan(i - 0.45, i + 0.45, color=ps.GRID, alpha=0.35, zorder=0, linewidth=0)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n}  ({s})" for n, s in zip(names, support)])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.0)
    ax.set_xlabel("F1 on the test crops")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title("Per-class F1 on the test crops (number of test crops in brackets)")
    ps.save(fig, out / "per_class_f1.png")


def fig_ablations(R, out):
    ab = [a for a in R["ablations"] if a["role"] != "reference"]
    ref = next(a for a in R["ablations"] if a["role"] == "reference")
    spread = R["seeds"]["spread"]
    order = sorted(ab, key=lambda a: a["difference"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(order) + 1.8), sharey=True)
    color = ps.MODEL_COLORS["wastecnn"]
    ax = axes[0]
    ax.axvspan(-spread, spread, color=ps.GRID, alpha=0.8, zorder=0, linewidth=0)
    ax.text(spread, len(order) - 0.35, f" seed spread {spread:.3f}", ha="left", va="bottom", fontsize=8.5,
            color=ps.INK_SECONDARY)
    for y, a in enumerate(order):
        d = 0.0 if a["diverged"] else a["difference"]
        ax.barh(y, d, height=0.62, color=color if not a["diverged"] else ps.AXIS, zorder=2)
        if a["diverged"]:
            ax.text(0, y, "  diverged", va="center", fontsize=8.5, color=ps.INK_SECONDARY)
        elif a["beyond_seed_spread"]:
            ax.text(d, y, f" {d:+.3f} " if d >= 0 else f" {d:+.3f} ", va="center", ha="left" if d >= 0 else "right",
                    fontsize=8.5, color=ps.INK_SECONDARY)
    ax.axvline(0, color=ps.INK_SECONDARY, linewidth=1)
    finite = [abs(a["difference"]) for a in order if not a["diverged"]]
    lim = max(0.05, 1.3 * spread, 1.3 * max(finite) if finite else 0.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([a["change"] for a in order])
    ax.set_xlabel(f"validation macro-F1 minus the reference ({ref['best_val_macro_f1']:.3f})")
    ax.set_title("Effect on validation macro-F1", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for y, a in enumerate(order):
        ax.barh(y, a["gap_last"], height=0.62, color=color if not a["diverged"] else ps.AXIS, zorder=2)
    ax.axvline(ref["gap_last"], color=ps.INK_SECONDARY, linewidth=1, linestyle=":")
    ax.text(ref["gap_last"], len(order) - 0.35, f" reference {ref['gap_last']:+.3f}", fontsize=8.5,
            color=ps.INK_SECONDARY, va="bottom")
    ax.axvline(0, color=ps.AXIS, linewidth=1)
    ax.set_xlabel("train minus validation macro-F1 at the last epoch")
    ax.set_title("Overfitting at the end of training", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    suptitle(fig, "WasteCNN: one setting changed at a time", y=1.03)
    fig.tight_layout()
    ps.save(fig, out / "ablations.png")


def fig_overfitting(R, exp, out):
    wanted = ["wastecnn_reference", "wastecnn_no_augmentation", "wastecnn_no_dropout", "wastecnn_no_weight_decay"]
    names = {r["name"]: r for r in R["runs"]}
    shown = [n for n in wanted if n in names]
    fig, axes = plt.subplots(2, len(shown), figsize=(3.2 * len(shown), 6.0), sharex=True)
    axes = np.atleast_2d(axes.T).T if len(shown) == 1 else axes
    for j, run in enumerate(shown):
        h = history(exp, run)
        ep = column(h, "epoch")
        top, bottom = axes[0, j], axes[1, j]
        for split in ("train", "val"):
            top.plot(ep, column(h, f"{split}_macro_f1"), color=ps.SPLIT_COLORS[split], label=split)
            bottom.plot(ep, column(h, f"{split}_loss"), color=ps.SPLIT_COLORS[split], label=split)
        top.set_title(names[run]["change"], fontsize=10)
        top.set_ylim(0, 1)
        bottom.set_xlabel("epoch")
        bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel("macro-F1 (no augmentation)")
    axes[1, 0].set_ylabel("cross-entropy (no augmentation)")
    axes[0, 0].legend(loc="upper left")
    suptitle(fig, "Overfitting and generalization: the reference against runs with less regularization "
                  "(scores on unaugmented crops)", y=1.04)
    fig.tight_layout()
    ps.save(fig, out / "overfitting_curves.png")


def fig_feature_maps(R, data, out, names):
    d = np.load(data / "feature_maps.npz")
    crops, classes = d["crops"], d["class_ids"]
    stages = sorted(k for k in d.files if k.startswith("stage"))
    per_stage = 2
    cols = 1 + per_stage * len(stages)
    fig, axes = plt.subplots(len(crops), cols, figsize=(1.35 * cols, 1.55 * len(crops) + 0.5))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.08, hspace=0.3)
    info = {s["stage"]: s for s in R["feature_maps"]["stages"]}
    for i in range(len(crops)):
        image_axis(axes[i, 0], crops[i], f"crop: {names[int(classes[i])]}")
        for s, key in enumerate(stages):
            m = d[key][i]
            for c in range(per_stage):
                ax = axes[i, 1 + s * per_stage + c]
                fmap = m[c]
                image_axis(ax, fmap / fmap.max() if fmap.max() > 0 else fmap, cmap=ps.sequential_cmap(), vmin=0, vmax=1)
                if i == 0:
                    st = info[s + 1]
                    ax.set_title(f"stage {s + 1}, ch {st['shown_channels'][c]}\n{st['size'][0]}x{st['size'][1]}",
                                 fontsize=8, fontweight="normal", color=ps.INK_SECONDARY, pad=4)
    suptitle(fig, f"WasteCNN feature maps ({R['feature_maps']['run']}): the two most active channels of each stage, "
                  "each scaled to its own maximum (darker = stronger)", y=1.04)
    ps.save(fig, out / "feature_maps.png")


def filter_grid(weights, cols):
    """(N, 3, k, k) kernels -> one RGB mosaic, every kernel scaled to [0, 1] on its own."""
    n, _, k, _ = weights.shape
    rows = int(np.ceil(n / cols))
    pad = 1
    mosaic = np.ones((rows * (k + pad) + pad, cols * (k + pad) + pad, 3))
    for i in range(n):
        w = weights[i].transpose(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-12)
        r, c = divmod(i, cols)
        mosaic[pad + r * (k + pad):pad + r * (k + pad) + k, pad + c * (k + pad):pad + c * (k + pad) + k] = w
    return mosaic


def fig_filters(R, data, out):
    fm = np.load(data / "feature_maps.npz")
    rn = np.load(data / "filters_resnet18.npz")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.4, 1.4]})
    image_axis(axes[0], filter_grid(fm["wastecnn_conv1"], 8), "WasteCNN, 32 filters 3x3 (scratch)")
    image_axis(axes[1], filter_grid(rn["imagenet"], 8), "ResNet-18, 64 filters 7x7: ImageNet weights")
    image_axis(axes[2], filter_grid(rn["fine_tuned"], 8), "ResNet-18 after fine-tuning on the crops")
    suptitle(fig, "First-layer filters, each scaled to its own range", y=1.04)
    ps.save(fig, out / "filters.png")


def fig_weight_change(R, out):
    rows = R["weight_change"]["rows"]
    values = [r["relative_change"] for r in rows]
    stage = [r["layer"].split(".")[0] for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    x = np.arange(len(rows))
    ax.bar(x, values, width=0.7, color=ps.MODEL_COLORS["resnet18"], zorder=2)
    starts = {}
    for i, s in enumerate(stage):
        starts.setdefault(s, i)
    ax.set_xticks([starts[s] + (sum(1 for t in stage if t == s) - 1) / 2 for s in starts])
    ax.set_xticklabels(list(starts))
    for s, i in starts.items():
        if i:
            ax.axvline(i - 0.5, color=ps.AXIS, linewidth=0.8, zorder=0)
    ax.set_ylabel("||W - W_ImageNet|| / ||W_ImageNet||")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"How far fine-tuning moved each convolution of ResNet-18 ({R['weight_change']['run']}), "
                 "input side on the left")
    ps.save(fig, out / "weight_change.png")


def fig_conv3d(R, data, out):
    d = np.load(data / "conv3d.npz")
    vol, mask, t = d["volume"], d["mask"], int(d["shown_output_frame"])
    c3 = R["conv3d"]
    kernels = ["spatial_edge", "temporal_difference", "temporal_mean", "moving_edge"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 4.9))
    frames = c3["frames"]
    for j, (k, title) in enumerate(((t, "frame t-1"), (t + 1, "frame t"), (t + 2, "frame t+1"))):
        image_axis(axes[0, j], vol[k], f"{title} (frame {frames[k]})", cmap="gray", vmin=0, vmax=1)
    image_axis(axes[0, 3], vol[t + 1], "frame t with the labelled objects", cmap="gray", vmin=0, vmax=1)
    axes[0, 3].contour(mask.astype(float), levels=[0.5], colors=[ps.CATEGORICAL[1]], linewidths=1.2)
    div = ps.colormap(ps.DIVERGING_BLUE_RED, "div")
    for j, k in enumerate(kernels):
        r = d[f"response_{k}"][t]
        if k == "temporal_mean":
            image_axis(axes[1, j], r, None, cmap="gray", vmin=0, vmax=1)
        else:
            lim = float(np.percentile(np.abs(r), 99.5)) or 1.0
            image_axis(axes[1, j], r, None, cmap=div, vmin=-lim, vmax=lim)
        io = c3["inside_outside"][k]
        axes[1, j].set_title(f"{k.replace('_', ' ')}\nobjects / elsewhere: {io['ratio']:.2f}", fontsize=9.5,
                             fontweight="normal", color=ps.INK_SECONDARY, pad=5)
    suptitle(fig, f"3D convolution over consecutive frames (scene {c3['scene']}, 5 frames per second): "
                  "four hand-set 3x3x3 kernels, response at frame t (blue negative, red positive)", y=1.03)
    fig.tight_layout()
    ps.save(fig, out / "conv3d.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    out = REPO / "reports" / f"classify{suffix}"
    exp = REPO / "experiments" / f"classify{suffix}"
    data = out / "data"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_classify.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    names = R["class_names"]
    ps.apply_style()
    fig_benchmark_curves(R, exp, out)
    fig_benchmark_test(R, out)
    fig_confusion(R, out, names)
    fig_per_class(R, out, names)
    fig_ablations(R, out)
    fig_overfitting(R, exp, out)
    fig_feature_maps(R, data, out, names)
    fig_filters(R, data, out)
    fig_weight_change(R, out)
    fig_conv3d(R, data, out)
    print(f"[plots] wrote 10 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
