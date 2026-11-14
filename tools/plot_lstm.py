#!/usr/bin/env python3
"""Figures of the stage "lstm" (week 6). Reads only what tools/run_lstm.py wrote.

    python tools/plot_lstm.py            # reports/lstm/*.png
    python tools/plot_lstm.py --smoke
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
from plot_fundamentals import column, read_csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

TITLE = {"lstm": "stacked LSTM", "rnn": "tanh RNN", "persistence": "persistence", "moving_average": "moving average"}
# The two learned models take two hues; the two no-learning baselines are drawn in greys/dashes.
COLOR = {"lstm": ps.CATEGORICAL[0], "rnn": ps.CATEGORICAL[1], "persistence": ps.INK_SECONDARY, "moving_average": ps.MUTED}
STYLE = {"lstm": "-", "rnn": "-", "persistence": "--", "moving_average": ":"}


def suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", y=y)


def fig_curves(R, exp, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=False)
    for ax, key, title in ((axes[0], "train_loss", "training loss"), (axes[1], "val_composition_mae", "validation composition error (points)")):
        for name in ("lstm", "rnn"):
            rows = read_csv(exp / f"{name}_seed{R['chosen_seed'][name]}.csv")
            ax.plot(column(rows, "epoch"), column(rows, key), color=COLOR[name], label=TITLE[name])
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("epoch")
    axes[1].axhline(R["val"]["persistence"]["composition_mae_points"], color=COLOR["persistence"], linestyle="--",
                    linewidth=1.2, label="persistence (no training)")
    axes[1].legend(loc="upper right")
    suptitle(fig, "Stream forecasters: training (seed chosen on validation)", y=1.05)
    fig.tight_layout()
    ps.save(fig, out / "lstm_curves.png")


def fig_forecast(R, data, out):
    d = np.load(data / "forecasts_test.npz", allow_pickle=False)
    scenes, ids = d["scenes"], d["target_ids"]
    scene = sorted(set(scenes.tolist()))[0]
    sel = np.flatnonzero(scenes == scene)
    t = (np.arange(len(sel)) + R["config"]["windows"]["input_len"]) / 5.0
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t, 100 * d["truth"][sel][:, ids].sum(1), color=ps.INK, linewidth=2.2, label="what came (annotations)")
    for name in ("persistence", "moving_average", "rnn", "lstm"):
        ax.plot(t, 100 * d[name][sel][:, ids].sum(1), color=COLOR[name], linestyle=STYLE[name], linewidth=1.6,
                label=TITLE[name])
    ax.axhline(100 * (1 - R["alert_share"]), color=ps.AXIS, linewidth=1)
    ax.text(t[0], 100 * (1 - R["alert_share"]) - 1.5, "alert below this line", va="top", ha="left", fontsize=8.5,
            color=ps.INK_SECONDARY)
    ax.set_xlabel(f"seconds into test scene {scene} (forecast made at this time for the next 2 s)")
    ax.set_ylabel(f"count purity of '{R['target']}' (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", ncol=5, fontsize=8.5)
    ax.set_title("Forecast of the next 2 seconds' purity, one test scene")
    ps.save(fig, out / "lstm_purity_forecast.png")


def fig_errors(R, out):
    names = ["lstm", "rnn", "persistence", "moving_average"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for ax, key, title in ((axes[0], "purity_mae_points", "purity error"), (axes[1], "composition_mae_points", "composition error")):
        for y, n in enumerate(names):
            v = R["test"][n][key]
            ax.barh(y, v, height=0.6, color=COLOR[n], zorder=2)
            sd = R["test_seed_spread"].get(n, {}).get(key)
            if sd:
                ax.plot([v - sd, v + sd], [y, y], color=ps.INK, linewidth=1.2, zorder=3)
            ax.text(v + (sd or 0), y, f"  {v:.2f}", va="center", fontsize=9, color=ps.INK_SECONDARY)
        ax.set_title(f"test {title} (percentage points)", fontsize=10.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.25 * max(R["test"][n][key] for n in names))
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([TITLE[n] for n in names])
    axes[0].invert_yaxis()
    suptitle(fig, "Lower is better; the black bar is ± one standard deviation over seeds", y=1.06)
    fig.tight_layout()
    ps.save(fig, out / "lstm_errors.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    out, exp = REPO / "reports" / f"lstm{suffix}", REPO / "experiments" / f"lstm{suffix}"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_lstm.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ps.apply_style()
    fig_curves(R, exp, out)
    fig_forecast(R, out / "data", out)
    fig_errors(R, out)
    print(f"[plots] wrote 3 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
