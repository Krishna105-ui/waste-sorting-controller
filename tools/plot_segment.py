#!/usr/bin/env python3
"""Figures of the stage "segment" (week 5).

Reads only what tools/run_segment.py wrote (reports/segment/results.json and the run's metrics.csv);
it computes no metric of its own. Usage:

    python tools/plot_segment.py            # reports/segment/*.png
    python tools/plot_segment.py --smoke    # reports/segment_smoke/*.png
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
from plot_fundamentals import read_csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

RUN = "wasteyolo_r18_multitask"
# Three measures of one model, three fixed slots of the categorical order.
MEASURE = {"box": ("box AP@0.5", ps.CATEGORICAL[0]), "mask": ("mask AP@0.5", ps.CATEGORICAL[1]),
           "iou": ("semantic IoU", ps.CATEGORICAL[2])}


def suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", y=y)


def series(rows, key):
    xs, ys = [], []
    for r in rows:
        if r.get(key) not in (None, ""):
            xs.append(float(r["epoch"]))
            ys.append(float(r[key]))
    return np.array(xs), np.array(ys)


def fig_curves(R, exp, out):
    rows = read_csv(exp / RUN / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    parts = [("train_box", "box", ps.CATEGORICAL[0]), ("train_cls", "class", ps.CATEGORICAL[3]),
             ("train_dfl", "distribution", ps.CATEGORICAL[4]), ("train_mask", "instance mask", ps.CATEGORICAL[1]),
             ("train_semantic", "semantic", ps.CATEGORICAL[2])]
    for key, label, colour in parts:
        x, y = series(rows, key)
        axes[0].plot(x, y, color=colour, label=label)
    axes[0].set_title("Training loss parts (weighted)", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=8.5)
    for key, label, colour in (("val_box_map50", "box mAP@0.5", ps.CATEGORICAL[0]),
                               ("val_mask_map50", "mask mAP@0.5", ps.CATEGORICAL[1]),
                               ("val_miou", "mIoU (4 classes)", ps.CATEGORICAL[2])):
        x, y = series(rows, key)
        axes[1].plot(x, y, color=colour, marker="o", markersize=4, label=label)
    best = R["run"]["best"]["epoch"]
    axes[1].axvline(best, color=ps.AXIS, linewidth=1, zorder=0)
    axes[1].text(best, 0.02, f" epoch kept: {best}", fontsize=8.5, color=ps.INK_SECONDARY)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation", fontsize=10.5)
    axes[1].legend(loc="upper left", fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    suptitle(fig, "Multi-task WasteYOLO-R18 on ZeroWaste-f", y=1.04)
    fig.tight_layout()
    ps.save(fig, out / "segment_curves.png")


def fig_per_class(R, out):
    names = R["class_names"]
    t = R["evaluation"]["test"]
    objects = R["data"]["test"]["objects_per_class"]
    vals = {"box": t["box"]["ap50_per_class"], "mask": t["mask"]["ap50_per_class"], "iou": t["semantic"]["iou"][1:]}
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(names) + 1.6))
    y = np.arange(len(names))
    h = 0.26
    for k, (key, (label, colour)) in enumerate(MEASURE.items()):
        ax.barh(y + (k - 1) * h, np.nan_to_num(np.array(vals[key], dtype=float)), height=h - 0.03, color=colour,
                label=label, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ({o} objects)" for n, o in zip(names, objects)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("test")
    ax.set_title("Per class on the test frames: box and mask AP@0.5, semantic IoU")
    ps.save(fig, out / "segment_per_class.png")


def fig_confusion(R, out):
    labels = ["background"] + R["class_names"]
    cm = np.array(R["evaluation"]["test"]["confusion"], dtype=float)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(share, cmap=ps.sequential_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if share[i, j] >= 0.005:
                ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if share[i, j] > 0.5 else ps.INK)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("annotated label (test pixels)")
    ax.set_title("Semantic head, test pixels: where each label goes (% of the row)")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    ps.save(fig, out / "segment_confusion.png")


def fig_purity(R, out):
    p = R["area_purity"]
    pairs = np.array(p["pairs"], dtype=float).reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 100], [0, 100], color=ps.AXIS, linewidth=1, zorder=0)
    if len(pairs):
        ax.plot(100 * pairs[:, 1], 100 * pairs[:, 0], linestyle="none", marker="o", markersize=5, alpha=0.55,
                markerfacecolor=ps.CATEGORICAL[0], markeredgecolor=ps.SURFACE, markeredgewidth=0.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xlabel("from the annotated mask (%)")
    ax.set_ylabel("from the semantic head (%)")
    ax.set_title(f"Area purity of '{p['target']}', one dot per test frame\n"
                 f"mean error {p['mae_points']:.1f} points; on the diagonal = exact", fontsize=10.5)
    ps.save(fig, out / "segment_purity.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    out = REPO / "reports" / f"segment{suffix}"
    exp = REPO / "experiments" / f"segment{suffix}"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_segment.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ps.apply_style()
    fig_curves(R, exp, out)
    fig_per_class(R, out)
    fig_confusion(R, out)
    fig_purity(R, out)
    print(f"[plots] wrote 4 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
