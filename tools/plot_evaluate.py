#!/usr/bin/env python3
"""Figures of the stage "evaluate" (week 7). Reads only reports/benchmarks/results.json.

    python tools/plot_evaluate.py [--smoke]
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

CONFIG_COLOR = {("cuda", "fp16"): ps.CATEGORICAL[0], ("cuda", "fp32"): ps.CATEGORICAL[1], ("cpu", "fp32"): ps.INK_SECONDARY}


def fig_latency(R, out):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for b in R["speed"]:
        lat = np.array(b["latencies_ms"])
        key = (b["device"], b["precision"])
        ax.plot(np.sort(lat), np.linspace(0, 100, len(lat)), color=CONFIG_COLOR.get(key, ps.MUTED),
                label=f"{b['device'].upper()} {b['precision']}: median {b['ms_p50']:.0f} ms")
    ax.axvline(200, color=ps.AXIS, linestyle=":", linewidth=1)
    ax.text(200, 3, " 200 ms = one frame of the 5-fps footage", fontsize=8.5, color=ps.INK_SECONDARY)
    ax.axvline(1000 / 15, color=ps.AXIS, linestyle="--", linewidth=1)
    ax.text(1000 / 15, 90, " 15 fps target", fontsize=8.5, color=ps.INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_xlabel("milliseconds per frame, end to end (log scale)")
    ax.set_ylabel("% of frames at or below")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.set_title("Latency of the whole chain per frame (cumulative)")
    ps.save(fig, out / "benchmark_latency.png")


def fig_counting(R, out):
    c = R["counting"]
    names = R["class_names"]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.6))
    y = np.arange(len(names))
    ax.barh(y - 0.18, c["true_per_class"], height=0.34, color=ps.INK_SECONDARY, label="annotated objects", zorder=2)
    ax.barh(y + 0.18, c["counted_per_class"], height=0.34, color=ps.CATEGORICAL[2], label="counted by the tracker", zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("objects in the test scenes")
    ax.set_title(f"Unique objects: {c['true_total']} annotated, {c['counted_total']} counted")
    ps.save(fig, out / "benchmark_counting.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = REPO / "reports" / ("benchmarks_smoke" if args.smoke else "benchmarks")
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_evaluate.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ps.apply_style()
    fig_latency(R, out)
    fig_counting(R, out)
    print(f"[plots] wrote 2 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
