#!/usr/bin/env python3
"""Figure of the stage "robustness" (week 8). Reads only reports/robustness/results.json.

    python tools/plot_robustness.py [--smoke]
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

import matplotlib.pyplot as plt  # noqa: E402


def panel(ax, conditions, key, title, color):
    titles = [c["title"] for c in conditions]
    values = np.array([c[key] for c in conditions], dtype=float)
    y = np.arange(len(titles))
    clean = values[0]
    ax.axvline(clean, color=ps.AXIS, linestyle=":", linewidth=1, zorder=1)
    ax.hlines(y[1:], clean, values[1:], color=color, linewidth=2, alpha=0.5, zorder=2)
    ax.scatter(values[1:], y[1:], s=48, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter([clean], [0], s=48, color=ps.INK_SECONDARY, edgecolor="white", linewidth=1.5, zorder=3)
    for yi, v in zip(y, values):
        ax.text(v, yi - 0.32, f"{v:.3f}", ha="center", fontsize=8.5, color=ps.INK_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(titles)
    ax.grid(axis="y", visible=False)
    hi = max(values.max(), 1e-3)
    ax.set_xlim(0, min(1.0, hi * 1.15))
    ax.set_title(title, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = REPO / "reports" / ("robustness_smoke" if args.smoke else "robustness")
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_robustness.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ps.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panel(axes[0], R["detector"]["conditions"], "map50", f"Detector {R['detector']['run']}: test mAP@0.5", ps.CATEGORICAL[0])
    panel(axes[1], R["classifier"]["conditions"], "macro_f1", f"Classifier {R['classifier']['run']}: test macro-F1",
          ps.CATEGORICAL[1])
    axes[0].invert_yaxis()                          # shared y axis: invert once, clean on top
    axes[0].set_xlabel("mAP@0.5 (dotted line: clean frames)")
    axes[1].set_xlabel("macro-F1 (dotted line: clean crops)")
    ps.save(fig, out / "robustness_conditions.png")
    print(f"[plots] wrote 1 figure to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
