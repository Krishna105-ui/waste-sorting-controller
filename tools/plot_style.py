"""Shared chart style for every figure this project generates.

One palette, one set of chrome rules, so the audit charts, training curves and
the final metric dashboard read as a single system. Colours were checked with a
colour-vision-deficiency validator (adjacent-pair order matters: do not reorder).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed categorical order. A series keeps its slot for the life of the project.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# The three splits always wear the same colours.
SPLIT_COLORS = {"train": CATEGORICAL[0], "val": CATEGORICAL[1], "test": CATEGORICAL[2]}

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Models keep one colour in every figure that compares models (slots in the validated order).
MODEL_COLORS = {"softmax_regression": CATEGORICAL[0], "mlp": CATEGORICAL[1], "wastecnn": CATEGORICAL[2],
                "resnet18": CATEGORICAL[3], "googlenet": CATEGORICAL[4]}

# Optimizers, activations and initializers keep one colour wherever they are compared. In each
# family the degenerate reference (one step per epoch; no gradient; no signal) is drawn in grey, so
# that the three real contenders use the three hues that stay distinguishable for every pair.
REFERENCE_GREY = INK_SECONDARY
OPTIMIZER_COLORS = {"gd": REFERENCE_GREY, "sgd": CATEGORICAL[0], "momentum": CATEGORICAL[1], "nesterov": CATEGORICAL[2]}
ACTIVATION_COLORS = {"step": REFERENCE_GREY, "sigmoid": CATEGORICAL[0], "tanh": CATEGORICAL[1], "relu": CATEGORICAL[2]}
INITIALIZER_COLORS = {"zeros": REFERENCE_GREY, "normal": CATEGORICAL[0], "xavier": CATEGORICAL[1], "he": CATEGORICAL[2]}

# Diverging scales: two opposite hues around a neutral grey midpoint (never a hue at the middle).
DIVERGING_MID = "#f0efec"
DIVERGING_BLUE_RED = ["#184f95", "#3987e5", "#9ec5f4", DIVERGING_MID, "#f0a8a7", "#e34948", "#a32a2a"]
DIVERGING_BLUE_ORANGE = [CATEGORICAL[0], DIVERGING_MID, CATEGORICAL[1]]


def colormap(colors, name="wsc"):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def sequential_cmap():
    """One hue, light to dark; the lightest end recedes into the chart surface."""
    return colormap([SURFACE] + SEQUENTIAL_BLUE, "wsc_sequential")


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
