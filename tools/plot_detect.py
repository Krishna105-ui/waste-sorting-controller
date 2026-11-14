#!/usr/bin/env python3
"""Figures of the stage "detect" (week 5).

Reads only what tools/run_detect.py wrote (reports/detect/results.json, data/pr_curves_test.npz and
the metrics.csv of each run); it computes no metric of its own. Usage:

    python tools/plot_detect.py            # reports/detect/*.png
    python tools/plot_detect.py --smoke    # reports/detect_smoke/*.png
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

TITLE = {"wasteyolo_r18": "WasteYOLO-R18", "retinanet_r18": "RetinaNet-R18", "wasteyolo_r18_e60": "WasteYOLO-R18, 60 epochs"}
# One fixed slot of the categorical order per detector run (the same colours as in the sample images).
COLOR = {"wasteyolo_r18": ps.CATEGORICAL[2], "retinanet_r18": ps.CATEGORICAL[1], "wasteyolo_r18_e60": ps.CATEGORICAL[0]}


def suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", y=y)


def values(rows, key):
    xs, ys = [], []
    for r in rows:
        if r.get(key) not in (None, ""):
            xs.append(float(r["epoch"]))
            ys.append(float(r[key]))
    return np.array(xs), np.array(ys)


def fig_curves(R, exp, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in R["runs"]:
        rows = read_csv(exp / name / "metrics.csv")
        ep, loss = values(rows, "train_loss")
        axes[0].plot(ep, loss / loss[0], color=COLOR[name], label=TITLE[name])
        for key, style in (("val_map50", "-"), ("val_map50_95", "--")):
            x, y = values(rows, key)
            axes[1].plot(x, y, color=COLOR[name], linestyle=style, marker="o", markersize=4,
                         label=f"{TITLE[name]}, mAP@{'0.5' if key == 'val_map50' else '0.5:0.95'}")
        best = R["runs"][name]["best"]
        axes[1].plot([best["epoch"]], [best["map50_95"]], linestyle="none", marker="o", markersize=9,
                     markerfacecolor=COLOR[name], markeredgecolor=ps.SURFACE, markeredgewidth=1.5)
    axes[0].set_title("Training loss, relative to the first epoch", fontsize=10.5)
    axes[0].set_ylabel("loss / loss of epoch 1")
    axes[1].set_title("Validation mAP (big dot: the epoch kept)", fontsize=10.5)
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper left", fontsize=8)
    suptitle(fig, "Detector training on SortWaste (each loss is relative: the two losses have different scales)", y=1.05)
    fig.tight_layout()
    ps.save(fig, out / "detect_curves.png")


def fig_per_class(R, out):
    names = R["class_names"]
    objects = R["data"]["test"]["objects_per_class"]
    models = list(R["evaluation"])
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(names) + 1.6))
    y = np.arange(len(names))
    h = 0.36
    for k, name in enumerate(models):
        ap = np.array(R["evaluation"][name]["test"]["ap50_per_class"], dtype=float)
        ax.barh(y + (k - 0.5) * h, np.nan_to_num(ap), height=h - 0.04, color=COLOR[name], label=TITLE[name], zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ({o} objects)" for n, o in zip(names, objects)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("AP@0.5 on the test frames")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Per-class average precision (test); fewer objects = less certain value")
    ps.save(fig, out / "detect_per_class_ap.png")


def fig_pr(R, data, out):
    names = R["class_names"]
    d = np.load(data / "pr_curves_test.npz")
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.8 * rows), sharex=True, sharey=True)
    for c, ax in enumerate(axes.ravel()):
        if c >= len(names):
            ax.set_visible(False)
            continue
        for name in R["evaluation"]:
            key = f"{name}__{c}__"
            if key + "recall" in d.files and len(d[key + "recall"]):
                p = np.maximum.accumulate(d[key + "precision"][::-1])[::-1]
                ax.plot(d[key + "recall"], p, color=COLOR[name], linewidth=1.8, label=TITLE[name])
        ax.set_title(names[c], fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel("recall")
    for ax in axes[:, 0]:
        ax.set_ylabel("precision")
    axes.ravel()[0].legend(loc="lower left", fontsize=8)
    suptitle(fig, "Precision-recall curves on the test frames, IoU 0.5 (precision made monotone, as AP uses it)", y=1.03)
    fig.tight_layout()
    ps.save(fig, out / "detect_pr_curves.png")


def fig_purity(R, out):
    q = R["quality_control"]
    true = np.array(q["true_purity"], dtype=float)
    scenes = q["window_scenes"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    if not len(true):
        ax.text(0.5, 0.5, "no complete 5-second window in the evaluated frames", ha="center", va="center",
                transform=ax.transAxes, color=ps.INK_SECONDARY)
        ps.save(fig, out / "detect_purity.png")
        return
    x = np.arange(len(true))
    ax.plot(x, 100 * true, color=ps.INK, linewidth=2, marker="o", markersize=5, label="annotations")
    for name, b in q["models"].items():
        ax.plot(x, 100 * np.array(b["test_pred_purity"], dtype=float), color=COLOR[name], linewidth=1.8,
                marker="o", markersize=4, label=f"{TITLE[name]} (score >= {b['chosen_threshold']:g})")
    alert = 100 * (1 - R["streams"]["alert_contaminant_share"])
    ax.axhline(alert, color=ps.INK_SECONDARY, linestyle=":", linewidth=1)
    ax.text(len(true) - 0.5, alert, " alert below this line", va="bottom", ha="right", fontsize=8.5, color=ps.INK_SECONDARY)
    for i in range(1, len(scenes)):
        if scenes[i] != scenes[i - 1]:
            ax.axvline(i - 0.5, color=ps.AXIS, linewidth=1)
    starts = [0] + [i for i in range(1, len(scenes)) if scenes[i] != scenes[i - 1]]
    for s in starts:
        ax.text(s, 2, f" scene {scenes[s]}", fontsize=8, color=ps.INK_SECONDARY)
    ax.set_ylim(0, 100)
    ax.set_xlabel("5-second window of the test scenes, in order")
    ax.set_ylabel(f"count purity of '{q['target']}' (%)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="lower right", ncol=3, fontsize=8.5)
    ax.set_title("Stream purity per window: detections against the same rule on the annotations (test)")
    ps.save(fig, out / "detect_purity.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    out = REPO / "reports" / f"detect{suffix}"
    exp = REPO / "experiments" / f"detect{suffix}"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_detect.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ps.apply_style()
    fig_curves(R, exp, out)
    fig_per_class(R, out)
    fig_pr(R, out / "data", out)
    fig_purity(R, out)
    print(f"[plots] wrote 4 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
