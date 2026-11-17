#!/usr/bin/env python3
"""Figures of the stage "explain". Reads reports/explain/results.json and data/figures.npz.

    python tools/plot_explain.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from wsc.explain.gradcam import heat_overlay  # noqa: E402

STAGE_TEXT = {"last": "last stage", "previous": "stage before it"}
STAGE_COLOR = {"last": ps.CATEGORICAL[0], "previous": ps.CATEGORICAL[1]}
RANDOM_COLOR = {"last": ps.INK_SECONDARY, "previous": ps.MUTED}


def grid_text(block):
    return " x ".join(str(v) for v in block["grid"])


def fig_deletion(R, out):
    groups, stages, split = R["groups"], R["stages"], R["config"]["selection"]["report_split"]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.9), sharey=True, squeeze=False)
    top = 0.0
    for ax, g in zip(axes[0], groups):
        for s in stages:
            b = R["deletion"][g][s][split]
            x = [100 * f for f in b["fractions"]]
            for key, color, label in (("drop_cam", STAGE_COLOR[s], f"heatmap, {STAGE_TEXT[s]} ({grid_text(b)})"),
                                      ("drop_random", RANDOM_COLOR[s], f"random region, {grid_text(b)} grid")):
                y = b["delete"][key]
                ax.plot(x, y, color=color, marker="o", markersize=6, markeredgecolor=ps.SURFACE, markeredgewidth=1.5,
                        label=label, zorder=3)
                top = max(top, max(y))
        ax.set_title(R["models"][g]["title"])
        ax.set_xlabel("% of the crop replaced by grey")
        ax.set_xticks([100 * f for f in R["config"]["deletion"]["fractions"]])
    axes[0][0].set_ylabel("mean drop of the predicted\nclass's probability")
    axes[0][0].set_ylim(0, top * 1.12)
    axes[0][-1].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(f"Deletion test, {R['splits'][split]['n']:,} test crops: probability lost when the heatmap's region, or a random one, is replaced",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=ps.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    ps.save(fig, out / "deletion.png")


def scale_bar(fig, rect):
    """The heat scale that every overlay uses: dark = little evidence for the class, bright = much."""
    cax = fig.add_axes(rect)
    bar = fig.colorbar(cm.ScalarMappable(norm=Normalize(0, 1), cmap="inferno"), cax=cax, orientation="horizontal")
    bar.set_ticks([0, 1])
    bar.set_ticklabels(["none", "strongest in this crop"])
    bar.ax.tick_params(labelsize=8.5, length=0)
    bar.outline.set_visible(False)
    cax.set_title("evidence for the class (each map scaled to its own maximum)", fontsize=8.5, color=ps.INK_SECONDARY,
                  loc="left", pad=4, fontweight="normal")


def show(ax, image, title=None):
    ax.imshow(image, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="normal", color=ps.INK_SECONDARY, pad=4, loc="center")


def fig_examples(R, F, out):
    names, groups, stages = R["class_names"], R["groups"], R["stages"]
    if "example_images" not in F:
        return False
    images, labels = F["example_images"], F["example_labels"]
    n, cols = len(images), 1 + len(groups) * len(stages)
    fig, axes = plt.subplots(n, cols, figsize=(1.75 * cols + 1.3, 1.75 * n + 1.1), squeeze=False)
    for i in range(n):
        show(axes[i][0], images[i], "crop" if i == 0 else None)
        axes[i][0].set_ylabel(names[int(labels[i])], rotation=0, ha="right", va="center", fontsize=9.5, color=ps.INK, labelpad=8)
        col = 1
        for g in groups:
            for s in stages:
                head = f"{R['models'][g]['title']}\n{STAGE_TEXT[s]}" if i == 0 else None
                show(axes[i][col], heat_overlay(images[i], F[f"example_cam_{g}_{s}"][i]), head)
                if s == stages[0]:
                    axes[i][col].text(0.03, 0.04, f"p {F[f'example_p_{g}'][i]:.2f}", transform=axes[i][col].transAxes,
                                      fontsize=8, color="white", bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "linewidth": 0})
                col += 1
    fig.suptitle("Grad-CAM for the predicted class: one correctly classified test crop per class",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=ps.INK)
    fig.tight_layout(rect=(0, 0.045, 1, 0.965), h_pad=0.4, w_pad=0.4)
    scale_bar(fig, (0.30, 0.018, 0.42, 0.012))
    ps.save(fig, out / "gradcam_examples.png")
    return True


def fig_difficult(R, F, out):
    names = R["class_names"]
    if "difficult_images" not in F:
        return False
    images, n = F["difficult_images"], len(F["difficult_images"])
    blocks = 2 if n > 4 else 1
    rows = int(np.ceil(n / blocks))
    fig, axes = plt.subplots(rows, 3 * blocks, figsize=(1.95 * 3 * blocks + 0.4, 2.2 * rows + 1.1), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i in range(n):
        r, c = i % rows, 3 * (i // rows)
        true, pred = names[int(F["difficult_labels"][i])], names[int(F["difficult_predicted"][i])]
        for ax, image, title in (
                (axes[r][c], images[i], f"true: {true}"),
                (axes[r][c + 1], heat_overlay(images[i], F["difficult_cam_predicted"][i]),
                 f"predicted: {pred} ({F['difficult_confidence'][i]:.2f})"),
                (axes[r][c + 2], heat_overlay(images[i], F["difficult_cam_true"][i]),
                 f"heat for {true} ({F['difficult_p_true'][i]:.2f})")):
            ax.axis("on")
            show(ax, image, title)
            ax.title.set_fontsize(7.8)
    model = R["models"][R["figures"]["difficult_model"]]["title"]
    fig.suptitle(f"{model}: its most confident errors on the test crops ({STAGE_TEXT[R['selection']['default_stage']]})",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=ps.INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.955), h_pad=0.8, w_pad=0.4)
    scale_bar(fig, (0.30, 0.02, 0.42, 0.013))
    ps.save(fig, out / "gradcam_difficult.png")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = REPO / "reports" / ("explain_smoke" if args.smoke else "explain")
    if not (out / "results.json").exists():
        print(f"[explain] ERROR: {out / 'results.json'} is missing: run tools/run_explain.py first")
        return 1
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    F = np.load(out / "data" / "figures.npz")
    ps.apply_style()
    fig_deletion(R, out)
    drawn = ["deletion.png"] + [name for name, ok in (("gradcam_examples.png", fig_examples(R, F, out)),
                                                      ("gradcam_difficult.png", fig_difficult(R, F, out))) if ok]
    print(f"[explain] figures: {', '.join(drawn)} in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
