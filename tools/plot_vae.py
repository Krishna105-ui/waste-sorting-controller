#!/usr/bin/env python3
"""Figures of the stage "vae" (week 6). Reads only what tools/run_vae.py wrote.

    python tools/plot_vae.py            # reports/vae/*.png
    python tools/plot_vae.py --smoke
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
from plot_fundamentals import column, image_axis, read_csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

VARIANT_COLOR = {"real only": ps.CATEGORICAL[0], "real + VAE samples": ps.CATEGORICAL[1],
                 "real only, rare-class weights as with samples": ps.CATEGORICAL[2]}
VARIANT_OFFSET = {"real only": -0.18, "real + VAE samples": 0.0, "real only, rare-class weights as with samples": 0.18}


def suptitle(fig, text, y=1.02):
    fig.suptitle(text, x=0.02, ha="left", fontsize=12, fontweight="bold", y=y)


def img(x):
    return np.clip(np.transpose(x, (1, 2, 0)), 0, 1)


def fig_training(exp, out):
    rows = read_csv(exp / "cvae_metrics.csv")
    ep = column(rows, "epoch")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for split, colour in (("train", ps.SPLIT_COLORS["train"]), ("val", ps.SPLIT_COLORS["val"])):
        axes[0].plot(ep, column(rows, f"{split}_reconstruction"), color=colour, label=split)
        axes[1].plot(ep, column(rows, f"{split}_kl"), color=colour, label=split)
    axes[2].plot(ep, column(rows, "beta"), color=ps.INK_SECONDARY)
    for ax, t in zip(axes, ("reconstruction (BCE summed over a crop)", "KL divergence (nats)", "beta")):
        ax.set_title(t, fontsize=10.5)
        ax.set_xlabel("epoch")
    axes[0].legend()
    suptitle(fig, "Conditional VAE training (validation scored without sampling noise)", y=1.05)
    fig.tight_layout()
    ps.save(fig, out / "vae_training.png")


def fig_reconstructions(d, names, out):
    n = len(d["originals"])
    fig, axes = plt.subplots(3, max(n, 8), figsize=(1.4 * max(n, 8), 4.8))
    for i in range(axes.shape[1]):
        for r in range(3):
            axes[r, i].axis("off")
    for i in range(n):
        image_axis(axes[0, i], img(d["originals"][i]), names[int(d["original_classes"][i])])
        image_axis(axes[1, i], img(d["recon"][i]))
    for i in range(len(d["interpolation"])):
        image_axis(axes[2, i], img(d["interpolation"][i]), "start" if i == 0 else "end" if i == len(d["interpolation"]) - 1 else None)
    axes[0, 0].text(-0.15, 0.5, "crop", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", color=ps.INK_SECONDARY)
    axes[1, 0].text(-0.15, 0.5, "reconstruction", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right",
                    color=ps.INK_SECONDARY)
    axes[2, 0].text(-0.15, 0.5, "interpolation", transform=axes[2, 0].transAxes, rotation=90, va="center", ha="right",
                    color=ps.INK_SECONDARY)
    suptitle(fig, "Validation crops and their reconstructions (from the latent mean); bottom: a straight line in "
                  "latent space between two crops of one class", y=1.04)
    ps.save(fig, out / "vae_reconstructions.png")


def fig_samples(d, names, out):
    ys = d["sample_classes"]
    classes = sorted(set(ys.tolist()))
    k = int((ys == classes[0]).sum())
    fig, axes = plt.subplots(len(classes), k, figsize=(1.15 * k + 1.4, 1.15 * len(classes)))
    for r, c in enumerate(classes):
        idx = np.flatnonzero(ys == c)
        for j in range(k):
            image_axis(axes[r, j], img(d["samples"][idx[j]]))
        axes[r, 0].text(-0.1, 0.5, names[c], transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9,
                        color=ps.INK_SECONDARY)
    suptitle(fig, "Samples drawn for each class (z from N(0, I), class given to the decoder)", y=1.01)
    ps.save(fig, out / "vae_samples.png")


def fig_latent(d, names, R, out):
    xy, cls = d["latent_2d"], d["latent_classes"]
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    for c in range(len(names)):
        sel = cls == c
        ax.plot(xy[sel, 0], xy[sel, 1], linestyle="none", marker="o", markersize=3.5, alpha=0.55,
                markerfacecolor=ps.CATEGORICAL[c], markeredgewidth=0, label=f"{names[c]} ({int(sel.sum())})")
    ax.set_xlabel("first principal component")
    ax.set_ylabel("second principal component")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=2)
    ax.set_title(f"Latent means of the validation crops, first two principal components "
                 f"({100 * R['latent']['explained_2d']:.0f}% of the variance)", fontsize=10.5)
    ps.save(fig, out / "vae_latent.png")


def fig_rare(R, out):
    s = R["rare_study"]
    names = R["class_names"]
    classes = R["config"]["rare_study"]["classes"]
    labels = classes + ["macro-F1 (all 8)"]
    fig, ax = plt.subplots(figsize=(8.4, 0.75 * len(labels) + 2.0))
    for r in s["runs"]:
        vals = [r["test"]["per_crop"]["f1"][names.index(c)] for c in classes] + [r["test"]["per_crop"]["macro_f1"]]
        offset = VARIANT_OFFSET[r["variant"]]
        ax.plot(vals, np.arange(len(labels)) + offset, linestyle="none", marker="o", markersize=8,
                markerfacecolor=VARIANT_COLOR[r["variant"]], markeredgecolor=ps.SURFACE, markeredgewidth=1.2,
                label=r["variant"] if r["seed"] == s["seeds"][0] else None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 on the real test crops (one dot per seed)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title("Rare-class study: WasteCNN with and without VAE samples, and the reweighting control")
    ps.save(fig, out / "vae_rare_study.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    suffix = "_smoke" if args.smoke else ""
    out, exp = REPO / "reports" / f"vae{suffix}", REPO / "experiments" / f"vae{suffix}"
    if not (out / "results.json").exists():
        raise SystemExit("[plots] results.json is missing: run tools/run_vae.py first")
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    d = np.load(out / "data" / "vae_images.npz")
    names = R["class_names"]
    ps.apply_style()
    fig_training(exp, out)
    fig_reconstructions(d, names, out)
    fig_samples(d, names, out)
    fig_latent(d, names, R, out)
    fig_rare(R, out)
    print(f"[plots] wrote 5 figures to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
