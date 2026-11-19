"""The PDF report of one run, built from the run's folder (summary.json and frames.csv), so that a run made
by the dashboard and one made by run.bat give the same report. Three A4 pages: the headline numbers and
the objects per material; the purity, the objects and the speed over time; the alert log and what the
numbers do not show."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from . import session as S  # noqa: E402

A4 = (8.27, 11.69)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
TARGET, CONTAMINANT, FORECAST, CRITICAL = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
}
LIMITS = [
    "Purity and sorting efficiency are counts of objects seen in images. They are a proxy and never the mass purity "
    "a bale is sold on: a large and a small object count the same.",
    "Objects the detector misses are not counted, and the rare contaminants (metal, cardboard) are the ones it misses "
    "most often (reports/qc/QC_REPORT.md, reports/benchmarks/BENCHMARK_REPORT.md). Whenever such objects pass, the true "
    "contaminant share is higher than the one shown.",
    "The alert rule also raises false alerts (reports/qc/QC_REPORT.md, section 1): an alert is a prompt to look at the "
    "belt, not a measurement.",
    "The models know two industrial belts filmed from above. On another plant, camera or lighting the numbers are not "
    "validated (reports/robustness/ROBUSTNESS_REPORT.md).",
]


def pct(value, digits=0):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def num(value, digits=0):
    return "n/a" if value is None else f"{value:,.{digits}f}"


def header(fig, title, run_id, page, pages):
    fig.text(0.07, 0.955, title, fontsize=15, fontweight="bold", color=INK, va="center")
    fig.text(0.93, 0.955, "Waste Sorting and Recycling Quality Controller", fontsize=8.5, color=MUTED, ha="right", va="center")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.935, 0.935], color=AXIS, linewidth=0.8))
    fig.text(0.07, 0.03, run_id, fontsize=7.5, color=MUTED)
    fig.text(0.93, 0.03, f"page {page} of {pages}", fontsize=7.5, color=MUTED, ha="right")


def tile(fig, x, y, w, h, label, value, note=""):
    fig.add_artist(plt.Rectangle((x, y), w, h, facecolor="#f6f6f3", edgecolor=GRID, linewidth=0.8, transform=fig.transFigure))
    fig.text(x + 0.012, y + h - 0.018, label, fontsize=8, color=INK2, va="top")
    fig.text(x + 0.012, y + h * 0.42, value, fontsize=17, fontweight="bold", color=INK, va="center")
    if note:
        fig.text(x + 0.012, y + 0.010, note, fontsize=7, color=MUTED, va="bottom")


def page_summary(pdf, tb, k, run_id, pages):
    s = tb["summary"]
    fig = plt.figure(figsize=A4)
    header(fig, "Recycling quality report", run_id, 1, pages)
    stream = ", ".join(tb["class_names"][i] for i in tb["target_ids"])
    facts = [("Run", run_id), ("Started", s.get("started") or "not recorded"),
             ("Source", f"{s.get('source') or s.get('mode') or 'not recorded'}, {k['frames']:,} frames, "
                        f"{k['stream_seconds']:.0f} s of belt at {tb['fps']:g} frames per second"),
             ("Target stream", f"{tb['target']} ({stream}); every other material is a contaminant"),
             ("Detector", f"{s.get('detector') or 'not recorded'}, score threshold {s.get('score_threshold')}"),
             ("Alert rule", f"contaminants above {100 * tb['alert_share']:.0f}% of the objects in the last {tb['window']} frames")]
    for i, (name, text) in enumerate(facts):
        fig.text(0.07, 0.905 - 0.021 * i, name, fontsize=8.5, color=MUTED)
        fig.text(0.21, 0.905 - 0.021 * i, text, fontsize=8.5, color=INK)
    counts = S.final_counts(tb)
    total = int(counts.sum()) if counts is not None else None
    eff = (float(counts[tb["target_ids"]].sum()) / total) if total else None
    tiles = [("Objects counted", num(total), "each object once"),
             ("Sorting efficiency", pct(eff, 1), "target objects / objects counted"),
             ("Mean purity", pct(k["purity_mean"], 1), f"of the {tb['window']}-frame windows"),
             ("Time in alert", pct(k["alert_time_share"]), f"{k['frames_in_alert']:,} of {k['frames']:,} frames"),
             ("Alerts raised", num(k["alerts_raised"]), f"{k['forecast_warnings']} forecast warnings" if tb["horizon"] else "contamination rule"),
             ("Processing speed", "n/a" if not s.get("processing_fps_median") and not s.get("frames_per_second_end_to_end")
              else f"{(s.get('processing_fps_median') or s.get('frames_per_second_end_to_end')):.1f} fps",
              "chain per frame, median" if s.get("processing_fps_median") else "end to end")]
    w, h, gap = 0.272, 0.072, 0.021
    for i, (label, value, note) in enumerate(tiles):
        tile(fig, 0.07 + (i % 3) * (w + gap), 0.685 - (i // 3) * (h + 0.014), w, h, label, value, note)

    ax = fig.add_axes((0.25, 0.22, 0.66, 0.33))
    names = tb["class_names"]
    if counts is not None:
        order = np.argsort(-counts, kind="stable")
        y = np.arange(len(names))
        target = set(tb["target_ids"])
        ax.barh(y, counts[order], height=0.5, color=[TARGET if int(c) in target else CONTAMINANT for c in order], zorder=2)
        for yi, c in zip(y, order):
            share = f"  {counts[c]:,}" + (f"  ({100 * counts[c] / total:.0f}%)" if total else "")
            ax.text(counts[c], yi, share, va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(y)
        ax.set_yticklabels([names[c] for c in order])
        ax.invert_yaxis()
        ax.set_xlim(0, max(1, counts.max()) * 1.22)
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TARGET), plt.Rectangle((0, 0), 1, 1, color=CONTAMINANT)],
                  labels=[f"in the target stream ({tb['target']})", "contaminant"], loc="lower right")
    ax.set_xlabel("objects counted (each once)")
    ax.set_title("Objects counted per material")
    fig.text(0.07, 0.165, "How to read the numbers", fontsize=9.5, fontweight="bold")
    text = ("Sorting efficiency is the share of the counted objects that belong to the target stream: on a belt meant to "
            "carry that stream, every other object is a sorting error.  Purity is the same share over the last "
            f"{tb['window']} frames, which is what the alert rule watches.  Both count objects in images; neither is a mass.")
    fig.text(0.07, 0.148, "\n".join(wrap(text, 122)), fontsize=8.5, color=INK2, va="top", linespacing=1.4)
    est = S.impact_of(tb)
    rng = lambda v: f"{v[0]:,.2f} to {v[1]:,.2f}"  # noqa: E731
    fig.text(0.07, 0.088, "Impact estimate (assumed masses, not measured)", fontsize=9.5, fontweight="bold")
    text = (f"{est['objects_recovered']:,} target-stream objects: recovered material (= avoided disposal) {rng(est['recovered_kg'])} kg, "
            f"CO2e saved {rng(est['co2e_kg'])} kg, energy saved {rng(est['energy_mj'])} MJ.  Objects counted x an assumed "
            "mass per item x the EPA WARM v15 saving of recycling over landfill (configs/impact.yaml); the camera weighs nothing.")
    fig.text(0.07, 0.071, "\n".join(wrap(text, 122)), fontsize=8.5, color=INK2, va="top", linespacing=1.4)
    pdf.savefig(fig)
    plt.close(fig)


def shade_alerts(ax, tb):
    first = True
    half = 0.5 / tb["fps"]
    for start, end in S.runs_of(tb["alert"]):
        ax.axvspan(tb["t"][start] - half, tb["t"][end - 1] + half, color=CRITICAL, alpha=0.12, linewidth=0,
                   label="frames in alert" if first else None, zorder=1)
        first = False


def page_trends(pdf, tb, run_id, pages):
    fig = plt.figure(figsize=A4)
    header(fig, "The run over time", run_id, 2, pages)
    t = np.array(tb["t"])
    rows = [("purity", 0.30)] + [("objects", 0.17)] + ([("counted", 0.17)] if tb.get("unique") is not None else []) \
        + ([("speed", 0.13)] if tb.get("chain_ms") else [])
    top = 0.90
    for kind, height in rows:
        ax = fig.add_axes((0.11, top - height, 0.80, height - 0.055))
        top -= height + 0.012
        if kind == "purity":
            shade_alerts(ax, tb)
            ax.plot(t, 100 * S.nan_array(tb["purity"]), color=TARGET, label=f"purity, last {tb['window']} frames", zorder=3)
            if any(v is not None for v in tb["forecast"]):
                ax.plot(t, 100 * S.nan_array(tb["forecast"]), color=FORECAST, linewidth=1.3, label="LSTM forecast of the next 2 s", zorder=3)
            line = 100 * (1 - tb["alert_share"])
            ax.axhline(line, color=INK2, linewidth=0.9)
            ax.text(t[0] if len(t) else 0, line - 1.5, f" alert line {line:.0f}%", fontsize=8, color=INK2, ha="left", va="top")
            ax.set_ylim(0, 100)
            ax.set_ylabel("%")
            ax.set_title(f"Purity of the {tb['target']} stream")
            ax.legend(loc="lower left", ncols=3)
        elif kind == "objects":
            ax.plot(t, tb["objects"], color=INK2, linewidth=1.2)
            ax.set_ylim(0, None)
            ax.set_title("Objects in the frame")
        elif kind == "counted":
            target = tb["unique"][:, tb["target_ids"]].sum(axis=1)
            total = tb["unique"].sum(axis=1)
            ax.plot(t, target, color=TARGET, label="target stream")
            ax.plot(t, total - target, color=CONTAMINANT, label="contaminants")
            ax.set_ylim(0, None)
            ax.set_title("Objects counted so far")
            ax.legend(loc="upper left", ncols=2)
        else:
            ms = np.array(tb["chain_ms"])
            ax.plot(t, 1000.0 / np.maximum(ms, 1e-6), color=INK2, linewidth=1.0)
            ax.set_ylim(0, None)
            ax.set_title("Processing speed of the chain (frames per second, per frame)")
        ax.set_xlim(t[0] if len(t) else 0, t[-1] if len(t) > 1 else 1)
        if kind == rows[-1][0]:
            ax.set_xlabel("seconds of belt")
    pdf.savefig(fig)
    plt.close(fig)


def page_alerts(pdf, tb, run_id, pages):
    fig = plt.figure(figsize=A4)
    header(fig, "Alert log and limits", run_id, 3, pages)
    rows = S.event_rows(tb)
    shown = rows[:26]
    y = 0.905
    if not rows:
        fig.text(0.07, y, "No contamination alert and no forecast warning in this run.", fontsize=9.5, color=INK2)
        y -= 0.03
    else:
        cols = [(0.07, "kind"), (0.235, "at (s)"), (0.305, "frames"), (0.375, "purity then"), (0.47, "worst / forecast"), (0.60, "detail")]
        for x, name in cols:
            fig.text(x, y, name, fontsize=8, color=MUTED)
        fig.add_artist(plt.Line2D([0.07, 0.93], [y - 0.008, y - 0.008], color=AXIS, linewidth=0.8))
        y -= 0.024
        for r in shown:
            alert = r["kind"] == "contamination alert"
            worst = r["purity_worst"] if alert else r["forecast_purity"]
            detail = (r["main_contaminants_in_window"] if alert else f"alert followed: {r['followed_by_alert']}")
            cells = [r["kind"], f"{r['t_seconds']:.1f}", str(r["frames"]),
                     "n/a" if r["purity_at_start"] == "" else f"{100 * r['purity_at_start']:.0f}%",
                     "n/a" if worst == "" else f"{100 * worst:.0f}%", detail[:52]]
            for (x, _name), text in zip(cols, cells):
                fig.text(x, y, text, fontsize=8.5, color=INK if alert else INK2)
            y -= 0.0205
        if len(rows) > len(shown):
            fig.text(0.07, y, f"{len(rows) - len(shown)} more in alerts.csv.", fontsize=8.5, color=MUTED)
            y -= 0.0205
        fig.text(0.07, y - 0.004, "A contamination alert is one run of consecutive frames in alert; \"detail\" names the main "
                 "contaminants in the window at its worst frame.", fontsize=8, color=MUTED)
        y -= 0.016
        if tb["horizon"]:
            fig.text(0.07, y - 0.004, f"A forecast warning: the LSTM puts the purity of the next {tb['horizon']} frames below the "
                     "alert line while no alert is on.", fontsize=8, color=MUTED)
            y -= 0.016
    y -= 0.04
    fig.text(0.07, y, "What these numbers do not show", fontsize=10.5, fontweight="bold")
    y -= 0.026
    for item in LIMITS:
        lines = wrap(item, 118)
        fig.text(0.075, y, "•", fontsize=9, color=INK2, va="top")
        fig.text(0.09, y, "\n".join(lines), fontsize=8.5, color=INK2, va="top", linespacing=1.4)
        y -= 0.0165 * len(lines) + 0.008
    pdf.savefig(fig)
    plt.close(fig)


def wrap(text, width):
    import textwrap
    return textwrap.wrap(text, width)


def build_pdf(run_folder, path=None):
    """Write the report of the run in `run_folder`; returns the path of the PDF."""
    run_folder = Path(run_folder)
    tb = S.load_saved(run_folder)
    k = S.kpi(tb)
    path = Path(path or run_folder / "report.pdf")
    with plt.rc_context(STYLE), PdfPages(path) as pdf:
        page_summary(pdf, tb, k, run_folder.name, 3)
        page_trends(pdf, tb, run_folder.name, 3)
        page_alerts(pdf, tb, run_folder.name, 3)
        info = pdf.infodict()
        info["Title"] = f"Recycling quality report: {run_folder.name}"
        info["Subject"] = "Waste Sorting and Recycling Quality Controller"
    return path
