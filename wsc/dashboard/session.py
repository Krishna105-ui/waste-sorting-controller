"""What the dashboard measures while a stream runs, its alert log, and how a run is saved and read back.

Every number on the page comes from the application chain (wsc/app/pipeline.py) frame by frame; nothing
is simulated. Definitions, the same on the page, in the CSV files and in the PDF report:

  objects counted      tracks the tracker confirmed, each object once
  purity score         the application's count purity: target-stream objects / all objects seen in the last
                       `window` frames (25 frames = 5 s of the 5-fps footage, configs/streams.yaml)
  sorting efficiency   target-stream objects / all objects counted since the start, each object once. On a
                       belt meant to carry the target stream every other object is a sorting error, so this
                       is the share of the counted objects that were sorted correctly. Like the purity it is
                       an image-count proxy (never mass), and it inherits the detector's misses.
  processing FPS       1000 / median time of the chain per frame (detector, tracker, monitor, drawing) over
                       the last 25 frames, as measured in the run. At 5 frames per second the laptop's GPU idles
                       between frames and drops to a low-power state: the chain then needs about 86 ms per frame
                       against 22 ms when the same scene is played 4 times faster (measured 2026-11-17).
  contamination alert  the application's rule: contaminant share of the window above `alert_share`
  forecast warning     the LSTM's forecast of the next 2 s puts the purity below the alert line while no
                       alert is on yet. Warnings less than one forecast horizon apart are one warning.
  unknown, inspect     tracks the unknown-object check flags (stage "openset"): mean score of the track's crops above
                       the threshold. Flag only: they stay in the counts and the purity.

The statistics are plain functions of a table of per-frame columns, so a running session and a run read
back from its folder (also one made by run.bat) are summarised by the same code.
"""
from __future__ import annotations

import csv
import json
import math
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..core import REPO, read_json, to_jsonable
from ..quality_control import impact
from ..quality_control.purity import stream_class_ids

OUTPUTS = REPO / "outputs"
FPS_WINDOW = 25            # frames behind the "processing FPS" figure
MAX_POINTS = 240           # points per line the page is sent
MAX_BARS = 40
PREVIEW_WIDTH = 960
RUN_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")
STAMP = re.compile(r"_(\d{8}_\d{6})$")


def none_if_nan(value):
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def runs_of(flags):
    """(start, end) of every run of consecutive True values, end exclusive."""
    flags = np.asarray(flags, dtype=bool)
    if not len(flags):
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def stream_settings():
    return yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))


def clock(epoch):
    return None if epoch is None else time.strftime("%H:%M:%S", time.localtime(epoch))


# --------------------------------------------------------------------------- #
# Statistics of a table of per-frame columns
# --------------------------------------------------------------------------- #
def nan_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def contamination_events(tb):
    """One event per run of consecutive frames in alert."""
    events = []
    purity, names, target = nan_array(tb["purity"]), tb["class_names"], set(tb["target_ids"])
    for start, end in runs_of(tb["alert"]):
        p = purity[start:end]
        worst = start + int(np.nanargmin(p)) if np.any(~np.isnan(p)) else start
        summed = tb["counts"][max(0, worst - tb["window"] + 1):worst + 1].sum(axis=0)
        total = float(summed.sum())
        contaminants = sorted(((summed[c] / total, names[c]) for c in range(len(names)) if c not in target and summed[c] > 0),
                              reverse=True)[:3] if total else []
        still_on = end == len(tb["alert"]) and not tb["finished"]
        full = tb.get("window_full")
        events.append({
            "kind": "contamination", "severity": "critical", "frame": tb["frame"][start], "t": tb["t"][start],
            "clock": clock(tb["wall"][start]) if tb.get("wall") else None,
            "frame_end": None if still_on else tb["frame"][end - 1], "t_end": None if still_on else tb["t"][end - 1],
            "frames": end - start, "active": still_on,
            "purity_start": none_if_nan(purity[start]), "purity_worst": none_if_nan(purity[worst]),
            "frame_worst": tb["frame"][worst],
            "top_contaminants": [{"class": n, "share": float(s)} for s, n in contaminants],
            "window_full": bool(full[start]) if full else None})
    return events


def merge_runs(runs, gap):
    """Runs (start, end) that are at most `gap` frames apart, joined into one."""
    out = []
    for start, end in runs:
        if out and start - out[-1][1] <= gap:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def forecast_events(tb):
    """One event per stretch of frames in which the forecast is below the alert line and no alert is on.
    The forecast looks `horizon` frames ahead, so a warning that returns within that many frames says
    nothing new: such stretches are one event (`frames` counts from its first to its last frame)."""
    if not tb["horizon"]:
        return []
    alert = np.asarray(tb["alert"], dtype=bool)
    warn = np.array([f is not None and (1.0 - f) > tb["alert_share"] for f in tb["forecast"]], dtype=bool) & ~alert
    events = []
    for start, end in merge_runs(runs_of(warn), tb["horizon"]):
        ahead = alert[start + 1:start + 1 + tb["horizon"]]
        known = tb["finished"] or start + tb["horizon"] < len(alert)
        followed = bool(ahead.any()) if (ahead.any() or known) else None
        events.append({
            "kind": "forecast", "severity": "warning", "frame": tb["frame"][start], "t": tb["t"][start],
            "clock": clock(tb["wall"][start]) if tb.get("wall") else None, "frames": end - start,
            "forecast_purity": tb["forecast"][start], "purity_now": tb["purity"][start], "followed_by_alert": followed,
            "frames_until_alert": int(np.argmax(ahead)) + 1 if ahead.any() else None})
    return events


def events(tb):
    """Alert log: contamination alerts, forecast warnings and the run's own notes, newest first."""
    out = contamination_events(tb) + forecast_events(tb) + list(tb.get("notes", []))
    return sorted(out, key=lambda e: (e["t"], e["kind"] == "info"), reverse=True)


def kpi(tb):
    n = len(tb["frame"])
    out = {"frames": n, "stream_seconds": tb["t"][-1] if n else 0.0, "objects_counted": 0, "contaminants_counted": 0,
           "objects_in_frame": 0, "purity": None, "purity_mean": None, "forecast_purity": None, "efficiency": None,
           "fps_processing": None, "chain_ms_median": None, "alert": False, "frames_in_alert": 0, "alert_time_share": None,
           "alerts_raised": 0, "forecast_warnings": 0, "throughput_per_minute": None, "window_frames_filled": min(n, tb["window"]),
           "unknown_flagged": int(tb["unknown"][-1]) if n and tb.get("unknown") else 0}
    if not n:
        return out
    purity = nan_array(tb["purity"])
    alert = np.asarray(tb["alert"], dtype=bool)
    out.update({"objects_in_frame": int(tb["objects"][-1]), "purity": none_if_nan(purity[-1]),
                "purity_mean": none_if_nan(np.nanmean(purity)) if np.any(~np.isnan(purity)) else None,
                "forecast_purity": tb["forecast"][-1], "alert": bool(alert[-1]), "frames_in_alert": int(alert.sum()),
                "alert_time_share": float(alert.mean()), "alerts_raised": len(runs_of(alert)),
                "forecast_warnings": len(forecast_events(tb))})
    if tb.get("unique") is not None:
        unique = tb["unique"][-1]
        total, target = int(unique.sum()), int(unique[tb["target_ids"]].sum())
        out.update({"objects_counted": total, "contaminants_counted": total - target,
                    "efficiency": target / total if total else None})
        if out["stream_seconds"] > 0:
            out["throughput_per_minute"] = 60.0 * total / out["stream_seconds"]
    if tb.get("chain_ms"):
        recent = float(np.median(tb["chain_ms"][-FPS_WINDOW:]))
        out.update({"chain_ms_median": recent, "fps_processing": 1000.0 / recent if recent > 0 else None,
                    "chain_ms_median_run": float(np.median(tb["chain_ms"]))})
    return out


def materials(tb):
    names, target = tb["class_names"], set(tb["target_ids"])
    n = len(tb["frame"])
    unique = tb["unique"][-1] if n and tb.get("unique") is not None else np.zeros(len(names), dtype=np.int64)
    window = tb["counts"][-tb["window"]:].sum(axis=0) if n else np.zeros(len(names), dtype=np.int64)
    frame = tb["counts"][-1] if n else np.zeros(len(names), dtype=np.int64)
    return [{"class": names[c], "index": c, "target": c in target, "counted": int(unique[c]), "in_window": int(window[c]),
             "in_frame": int(frame[c])} for c in range(len(names))]


def series(tb, max_points=MAX_POINTS):
    """The run as at most `max_points` buckets of consecutive frames, for the page's lines."""
    n = len(tb["frame"])
    out = {"bucket_frames": 1, "t": [], "frame": [], "purity": [], "forecast": [], "alert": [], "objects": [], "fps": [],
           "counted": [], "efficiency": []}
    if not n:
        return out
    b = max(1, math.ceil(n / max_points))
    out["bucket_frames"] = b
    purity, forecast = nan_array(tb["purity"]), nan_array(tb["forecast"])
    alert, objects = np.asarray(tb["alert"], dtype=bool), np.asarray(tb["objects"], dtype=np.float64)
    chain = np.asarray(tb["chain_ms"], dtype=np.float64) if tb.get("chain_ms") else None
    unique = tb.get("unique")
    for start in range(0, n, b):
        end = min(n, start + b)
        out["t"].append(tb["t"][end - 1])
        out["frame"].append(tb["frame"][end - 1])
        for key, values in (("purity", purity), ("forecast", forecast)):
            chunk = values[start:end]
            out[key].append(float(np.nanmean(chunk)) if np.any(~np.isnan(chunk)) else None)
        out["alert"].append(bool(alert[start:end].any()))
        out["objects"].append(float(objects[start:end].mean()))
        out["fps"].append(1000.0 / float(np.median(chain[start:end])) if chain is not None else None)
        if unique is not None:
            last = unique[end - 1]
            total = int(last.sum())
            out["counted"].append(total)
            out["efficiency"].append(float(last[tb["target_ids"]].sum()) / total if total else None)
    return out


def throughput(tb, max_bars=MAX_BARS):
    """Objects newly counted per stretch of `window` frames (or a multiple of it), split into target stream
    and contaminants. A track's class can still change while it is followed, so a stretch can lose an object
    of one group to the other; such negative steps are shown as zero."""
    n, unique = len(tb["frame"]), tb.get("unique")
    out = {"bucket_frames": tb["window"], "t_start": [], "t_end": [], "target": [], "contaminant": [], "partial": []}
    if not n or unique is None:
        return out
    b = tb["window"] * max(1, math.ceil(n / (tb["window"] * max_bars)))
    out["bucket_frames"] = b
    total, target = unique.sum(axis=1), unique[:, tb["target_ids"]].sum(axis=1)
    prev_total = prev_target = 0
    for start in range(0, n, b):
        end = min(n, start + b)
        new_total, new_target = int(total[end - 1]) - prev_total, int(target[end - 1]) - prev_target
        prev_total, prev_target = int(total[end - 1]), int(target[end - 1])
        out["t_start"].append(tb["t"][start])
        out["t_end"].append(tb["t"][end - 1])
        out["target"].append(max(0, new_target))
        out["contaminant"].append(max(0, new_total - new_target))
        out["partial"].append(end - start < b)
    return out


def class_rows(tb):
    mats = materials(tb)
    total = sum(m["counted"] for m in mats)
    est = impact_of(tb)["classes"]
    return [{"class": m["class"], "in_target_stream": "yes" if m["target"] else "no", "objects_counted": m["counted"],
             "share_of_counted": round(m["counted"] / total, 4) if total else "", **impact.csv_columns(e)}
            for m, e in zip(mats, est)]


def impact_of(tb):
    """The impact estimate of the objects counted so far (wsc/quality_control/impact.py)."""
    n = len(tb["frame"])
    return impact.estimate(final_counts(tb), tb["class_names"], tb["target_ids"], tb["t"][-1] if n else None)


def event_rows(tb):
    rows = []
    for e in sorted(contamination_events(tb) + forecast_events(tb), key=lambda e: e["t"]):
        if e["kind"] == "contamination":
            detail = "; ".join(f"{c['class']} {100 * c['share']:.0f}%" for c in e["top_contaminants"])
            rows.append({"kind": "contamination alert", "frame": e["frame"], "t_seconds": round(e["t"], 2), "clock": e["clock"] or "",
                         "frames": e["frames"], "frame_end": "" if e["frame_end"] is None else e["frame_end"],
                         "purity_at_start": "" if e["purity_start"] is None else round(e["purity_start"], 4),
                         "purity_worst": "" if e["purity_worst"] is None else round(e["purity_worst"], 4),
                         "forecast_purity": "", "followed_by_alert": "", "main_contaminants_in_window": detail})
        else:
            followed = {True: "yes", False: "no", None: "not known yet"}[e["followed_by_alert"]]
            rows.append({"kind": "forecast warning", "frame": e["frame"], "t_seconds": round(e["t"], 2), "clock": e["clock"] or "",
                         "frames": e["frames"], "frame_end": "",
                         "purity_at_start": "" if e["purity_now"] is None else round(e["purity_now"], 4), "purity_worst": "",
                         "forecast_purity": round(e["forecast_purity"], 4), "followed_by_alert": followed,
                         "main_contaminants_in_window": ""})
    return rows


EVENT_FIELDS = ["kind", "frame", "t_seconds", "clock", "frames", "frame_end", "purity_at_start", "purity_worst",
                "forecast_purity", "followed_by_alert", "main_contaminants_in_window"]
CLASS_FIELDS = ["class", "in_target_stream", "objects_counted", "share_of_counted"] + impact.CSV_FIELDS


def csv_text(rows, fields):
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# A running session
# --------------------------------------------------------------------------- #
class SessionStats:
    """The per-frame columns of one run. `add` is called by the worker thread, the readers by the server."""

    def __init__(self, class_names, target, target_ids, window, alert_share, fps, mode="video", source="", horizon=0,
                 facts=None, started=None):
        self.class_names, self.target = list(class_names), target
        self.target_ids = [int(i) for i in target_ids]
        self.window, self.alert_share, self.fps, self.horizon = int(window), float(alert_share), float(fps), int(horizon)
        self.mode, self.source, self.facts = mode, source, dict(facts or {})
        self.started = time.time() if started is None else started
        self.ended, self.state, self.busy_seconds = None, "running", 0.0
        self.lock = threading.Lock()
        self.cols = {k: [] for k in ("frame", "t", "wall", "objects", "purity", "window_full", "alert", "forecast",
                                     "forecast_p", "chain_ms", "unknown")}
        self.counts, self.unique = [], []
        self.notes = [{"kind": "info", "severity": "info", "frame": 0, "t": 0.0, "clock": clock(self.started),
                       "text": f"Run started: {source or mode}"}]

    def __len__(self):
        return len(self.cols["frame"])

    def add(self, result, unique_counts, chain_ms, t=None, busy_ms=None):
        """One processed frame: the pipeline's result, the tracker's counts so far, the chain's time."""
        n = len(self.class_names)
        with self.lock:
            k = len(self.cols["frame"])
            c = self.cols
            c["frame"].append(k)
            c["t"].append(float(k / self.fps if t is None else t))
            c["wall"].append(time.time())
            c["objects"].append(int(result["objects"]))
            c["purity"].append(none_if_nan(result["purity_window"]))
            c["window_full"].append(bool(result.get("window_full", False)))
            c["alert"].append(bool(result["alert"]))
            c["forecast"].append(none_if_nan(result.get("forecast_purity")))
            c["forecast_p"].append(none_if_nan(result.get("forecast_alert_probability")))
            c["chain_ms"].append(float(chain_ms))
            c["unknown"].append(int(result.get("unknown_flagged", 0)))
            for track in result.get("unknown_new", []):
                self.notes.append({"kind": "unknown", "severity": "warning", "frame": k, "t": c["t"][-1],
                                   "clock": clock(c["wall"][-1]), "text": f"Unknown object #{int(track)}: flagged for inspection"})
            self.counts.append(np.bincount(np.asarray(result["classes"], dtype=np.int64), minlength=n)[:n])
            self.unique.append(np.asarray(unique_counts, dtype=np.int64).copy())
            self.busy_seconds += (chain_ms if busy_ms is None else busy_ms) / 1000.0

    def finish(self, state="finished", text=None):
        with self.lock:
            if self.ended is not None:
                return
            self.ended, self.state = time.time(), state
            n = len(self.cols["frame"])
            counted = int(self.unique[-1].sum()) if n else 0
            self.notes.append({"kind": "info", "severity": "info", "frame": max(0, n - 1),
                               "t": self.cols["t"][-1] if n else 0.0, "clock": clock(self.ended),
                               "text": text or f"Run {state}: {n} frames, {counted} objects counted"})

    def table(self):
        n = len(self.class_names)
        with self.lock:
            tb = {k: list(v) for k, v in self.cols.items()}
            tb["counts"] = np.array(self.counts, dtype=np.int64).reshape(-1, n)
            tb["unique"] = np.array(self.unique, dtype=np.int64).reshape(-1, n)
            tb["notes"] = list(self.notes)
            tb["finished"] = self.ended is not None
        tb.update({"class_names": self.class_names, "target": self.target, "target_ids": self.target_ids,
                   "window": self.window, "alert_share": self.alert_share, "horizon": self.horizon, "fps": self.fps})
        return tb

    def snapshot(self):
        tb = self.table()
        k = kpi(tb)
        wall = (self.ended or time.time()) - self.started
        k["wall_seconds"] = wall
        k["fps_stream"] = len(tb["frame"]) / wall if wall > 0 and len(tb["frame"]) else None
        return {"kpi": k, "materials": materials(tb), "events": events(tb), "series": series(tb),
                "throughput": throughput(tb), "impact": impact_of(tb)}

    def summary(self, tb=None):
        """The run in one record. The first keys are those of the application's own summary.json."""
        tb = tb or self.table()
        k, n = kpi(tb), len(tb["frame"])
        unique = tb["unique"][-1] if n else np.zeros(len(self.class_names), dtype=np.int64)
        wall = (self.ended or time.time()) - self.started
        return {
            "frames": n, "seconds": round(wall, 2),
            "frames_per_second_end_to_end": round(n / self.busy_seconds, 2) if self.busy_seconds > 0 else None,
            "detector": self.facts.get("detector"), "score_threshold": self.facts.get("score_threshold"),
            "target_stream": self.target, "unique_objects_per_class": dict(zip(self.class_names, unique.tolist())),
            "unique_objects": int(unique.sum()), "unique_object_purity": k["efficiency"],
            "mean_window_purity": k["purity_mean"], "frames_in_alert": k["frames_in_alert"], "unknown_flagged": k["unknown_flagged"],
            "note": "count purity from detections: an image-based proxy, not the mass purity of the stream",
            # the dashboard's own
            "made_by": "dashboard", "mode": self.mode, "source": self.source, "state": self.state,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            "stream_fps": self.fps, "stream_seconds": k["stream_seconds"], "window_frames": self.window,
            "alert_contaminant_share": self.alert_share, "forecast_horizon_frames": self.horizon,
            "sorting_efficiency": k["efficiency"], "processing_fps_median": (1000.0 / k["chain_ms_median_run"]
                                                                            if k.get("chain_ms_median_run") else None),
            "chain_ms_median": k.get("chain_ms_median_run"), "alerts_raised": k["alerts_raised"],
            "forecast_warnings": k["forecast_warnings"], "alert_time_share": k["alert_time_share"],
            "throughput_per_minute": k["throughput_per_minute"], **{f"fact_{a}": b for a, b in self.facts.items()
                                                                    if a not in ("detector", "score_threshold")},
            "definitions": {
                "sorting_efficiency": "target-stream objects / all objects counted, each object once (image-count proxy)",
                "purity_window": f"target-stream objects / all objects seen in the last {self.window} frames",
                "processing_fps_median": "1000 / median milliseconds of the chain per frame (detector, tracker, monitor, drawing)",
                "frames_per_second_end_to_end": "frames / seconds of work, pacing pauses excluded (reading, chain, video and preview writing)"}}

    def frame_rows(self, tb=None):
        tb = tb or self.table()
        names, rows = self.class_names, []
        for i in range(len(tb["frame"])):
            row = {"frame": tb["frame"][i], "t": round(tb["t"][i], 3), "clock": clock(tb["wall"][i]), "objects": tb["objects"][i]}
            row.update({f"count_{n}": int(v) for n, v in zip(names, tb["counts"][i])})
            row.update({"purity_window": "" if tb["purity"][i] is None else tb["purity"][i], "window_full": int(tb["window_full"][i]),
                        "alert": int(tb["alert"][i]), "forecast_purity": "" if tb["forecast"][i] is None else tb["forecast"][i],
                        "forecast_alert_probability": "" if tb["forecast_p"][i] is None else tb["forecast_p"][i],
                        "chain_ms": round(tb["chain_ms"][i], 3)})
            row.update({f"unique_{n}": int(v) for n, v in zip(names, tb["unique"][i])})
            row["unique_objects"] = int(tb["unique"][i].sum())
            row["unknown_flagged"] = int(tb["unknown"][i]) if tb.get("unknown") else 0
            rows.append(row)
        return rows

    def save(self, out_dir):
        """summary.json, frames.csv, classes.csv and alerts.csv of the run so far. Can be called at any time."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tb = self.table()
        (out_dir / "summary.json").write_text(json.dumps(to_jsonable(self.summary(tb)), indent=2, allow_nan=False),
                                              encoding="utf-8")
        rows = self.frame_rows(tb)
        if rows:
            with open(out_dir / "frames.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        (out_dir / "classes.csv").write_text(csv_text(class_rows(tb), CLASS_FIELDS), encoding="utf-8", newline="")
        (out_dir / "alerts.csv").write_text(csv_text(event_rows(tb), EVENT_FIELDS), encoding="utf-8", newline="")
        return out_dir


# --------------------------------------------------------------------------- #
# Runs read back from their folder (made by the dashboard or by run.bat)
# --------------------------------------------------------------------------- #
def _number(text):
    if text is None or text == "" or str(text).lower() == "nan":
        return None
    return float(text)


def load_saved(out_dir):
    """A saved run as the same table the live statistics use. Raises FileNotFoundError without frames.csv."""
    out_dir = Path(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8").replace("NaN", "null"))
    with open(out_dir / "frames.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0].keys()) if rows else []
    names = [h[len("count_"):] for h in header if h.startswith("count_")] or list(summary.get("unique_objects_per_class", {}))
    cfg = stream_settings()
    target = summary.get("target_stream") or cfg["default_target"]["sortwaste"]
    fps = float(summary.get("stream_fps") or 5.0)
    has_unique = all(f"unique_{n}" in header for n in names) and bool(names)
    tb = {
        "class_names": names, "target": target, "target_ids": [int(i) for i in stream_class_ids(cfg["streams"]["sortwaste"], names, target)],
        "window": int(summary.get("window_frames") or cfg["window_frames"]),
        "alert_share": float(summary.get("alert_contaminant_share") or cfg["alert_contaminant_share"]),
        "horizon": int(summary.get("forecast_horizon_frames") or 0), "fps": fps, "finished": True,
        "frame": [int(r["frame"]) for r in rows],
        "t": [float(r["t"]) if r.get("t") not in (None, "") else int(r["frame"]) / fps for r in rows],
        "wall": None, "objects": [int(float(r["objects"])) for r in rows],
        "purity": [_number(r.get("purity_window")) for r in rows], "alert": [bool(int(float(r["alert"]))) for r in rows],
        "window_full": [bool(int(r["window_full"])) for r in rows] if "window_full" in header else None,
        "forecast": [_number(r.get("forecast_purity")) for r in rows],
        "forecast_p": [_number(r.get("forecast_alert_probability")) for r in rows],
        "chain_ms": [float(r["chain_ms"]) for r in rows] if "chain_ms" in header else None,
        "unknown": [int(float(r["unknown_flagged"])) for r in rows] if "unknown_flagged" in header else None,
        "counts": np.array([[int(float(r[f"count_{n}"])) for n in names] for r in rows], dtype=np.int64).reshape(-1, len(names)),
        "unique": (np.array([[int(float(r[f"unique_{n}"])) for n in names] for r in rows], dtype=np.int64).reshape(-1, len(names))
                   if has_unique else None),
        "notes": [], "summary": summary, "dir": out_dir}
    if tb["unique"] is None and rows and summary.get("unique_objects_per_class"):
        # a run.bat run stores the final counts only: enough for the totals, not for the lines over time
        final = np.array([[int(summary["unique_objects_per_class"].get(n, 0)) for n in names]], dtype=np.int64)
        tb["final_unique"] = final[0]
    return tb


def final_counts(tb):
    """Objects counted per class at the end of a table (None when the run did not record them)."""
    if tb.get("unique") is not None and len(tb["unique"]):
        return tb["unique"][-1]
    return tb.get("final_unique")


def run_started(name, folder=None):
    m = STAMP.search(name)
    if m:
        try:
            return time.mktime(time.strptime(m.group(1), "%Y%m%d_%H%M%S"))
        except ValueError:
            pass
    return folder.stat().st_mtime if folder is not None else None


def past_runs(outputs=None, limit=200):
    """Every saved run with a summary.json under outputs/, oldest first: the dashboard's history."""
    outputs = Path(outputs or OUTPUTS)
    runs = []
    if not outputs.is_dir():
        return runs
    for folder in outputs.iterdir():
        path = folder / "summary.json"
        if not folder.is_dir() or not path.is_file():
            continue
        try:
            s = json.loads(path.read_text(encoding="utf-8").replace("NaN", "null"))
        except (OSError, ValueError):
            continue
        frames = int(s.get("frames") or 0)
        if not frames:
            continue
        started = run_started(folder.name, folder)
        runs.append({
            "id": folder.name, "mode": s.get("mode") or folder.name.split("_")[0], "made_by": s.get("made_by", "run.bat"),
            "started_epoch": started, "started": time.strftime("%Y-%m-%d %H:%M", time.localtime(started)) if started else None,
            "frames": frames, "target": s.get("target_stream"), "objects": s.get("unique_objects"),
            "efficiency": s.get("unique_object_purity"), "purity_mean": s.get("mean_window_purity"),
            "alert_time_share": (s.get("frames_in_alert") or 0) / frames,
            "fps": s.get("processing_fps_median") or s.get("frames_per_second_end_to_end"),
            "fps_kind": "chain" if s.get("processing_fps_median") else "end to end",
            "has_frames": (folder / "frames.csv").is_file(), "has_video": (folder / "annotated.mp4").is_file()})
    runs.sort(key=lambda r: (r["started_epoch"] or 0, r["id"]))
    return runs[-limit:]


def run_dir(run_id, outputs=None):
    """The folder of a saved run, or None: only plain folder names directly under outputs/ are accepted."""
    if not run_id or not RUN_NAME.match(run_id) or run_id in (".", ".."):
        return None
    folder = Path(outputs or OUTPUTS) / run_id
    return folder if (folder / "summary.json").is_file() else None


# --------------------------------------------------------------------------- #
# The worker: the application chain on a stream, in its own thread
# --------------------------------------------------------------------------- #
def make_pipeline(target=None, cpu=False, precision="fp16", review=True):
    import torch

    from ..app.pipeline import Pipeline
    detect_dir = REPO / "models" / "detect"
    if not (detect_dir / "selected.json").exists():
        raise RuntimeError("no trained detector (models/detect/selected.json): run 'train.bat detect' first")
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    from ..quality_control.review import settings
    return Pipeline(device, detect_dir, precision=precision, target=target, review_low=settings()["low"] if review else None)


def pipeline_facts(pipe):
    from ..quality_control.tracker import motion_text
    return {"detector": pipe.detector.run, "score_threshold": pipe.count_threshold,
            "device": str(pipe.detector.device), "tracker": f"motion {motion_text(pipe.tracker.motion)}",
            "forecaster": bool(pipe.forecaster), "precision": "fp16" if pipe.detector.amp else "fp32"}


def open_source(mode, path=None, index=0):
    """(frames, fps, total, name, release) of a demo, video or camera source."""
    from ..app.__main__ import frames_of
    if mode == "demo":
        video = REPO / "demo" / "sortwaste_test_scene.mp4"
        if not video.exists():
            import sys
            sys.path.insert(0, str(REPO / "tools"))
            import make_demo_video
            make_demo_video.main([])
        frames, fps, total = frames_of(video)
        return frames, fps, total, video.name, None
    if mode == "video":
        if not path or not Path(path).exists():
            raise RuntimeError(f"this path does not exist: {path}")
        frames, fps, total = frames_of(path)
        return frames, fps, total, Path(path).name, None
    if mode == "camera":
        cap = cv2.VideoCapture(int(index))
        if not cap.isOpened():
            raise RuntimeError(f"camera {index} cannot be opened")

        def gen():
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        return gen(), 10.0, 0, f"cam{index}", cap.release
    raise RuntimeError(f"unknown mode {mode}")


class LiveSession:
    """One run of the chain on a source. start() returns at once; the page polls snapshot() and reads the
    annotated frames with frame_jpeg()."""

    def __init__(self, mode, path=None, index=0, target=None, cpu=False, speed=1.0, record=True, pipeline=None,
                 source=None, outputs=None):
        self.mode, self.path, self.index, self.target, self.cpu = mode, path, int(index), target, bool(cpu)
        self.speed, self.record = float(speed), bool(record)
        self._pipeline, self._source = pipeline, source          # injected by the tests
        self.outputs = Path(outputs or OUTPUTS)
        self.state, self.error, self.stats, self.out_dir = "starting", None, None, None
        self.total, self.source_name, self.facts = 0, mode, {}
        self.last = None                                         # the last frame and its result, for the explanations
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._jpeg, self._jpeg_id = None, 0
        self._thread = threading.Thread(target=self._run, name="wsc-session", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        self._thread.join(timeout)

    @property
    def active(self):
        return self.state in ("starting", "running")

    def frame_jpeg(self, after=0, timeout=1.0):
        """(id, JPEG bytes) of the newest annotated frame once its id is above `after`; (after, None) on timeout."""
        with self._cond:
            if self._jpeg_id <= after:
                self._cond.wait(timeout)
            return (self._jpeg_id, self._jpeg) if self._jpeg_id > after else (after, None)

    def _publish(self, img):
        if img.shape[1] > PREVIEW_WIDTH:
            f = PREVIEW_WIDTH / img.shape[1]
            img = cv2.resize(img, (PREVIEW_WIDTH, int(round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._cond:
                self._jpeg, self._jpeg_id = buf.tobytes(), self._jpeg_id + 1
                self._cond.notify_all()

    def _run(self):
        release = writer = None
        try:
            pipe = self._pipeline or make_pipeline(self.target, self.cpu)
            frames, fps, total, name, release = self._source or open_source(self.mode, self.path, self.index)
            self.total, self.source_name, self.facts = int(total or 0), name, pipeline_facts(pipe)
            monitor = pipe.monitor
            self.out_dir = self.outputs / f"dashboard_{self.mode}_{Path(name).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.stats = SessionStats(pipe.class_names, monitor.target, monitor.target_ids, monitor.window, monitor.alert_share,
                                      fps, self.mode, name, pipe.forecaster.horizon if pipe.forecaster else 0, self.facts)
            self.state = "running"
            queue = None
            if getattr(pipe, "review_low", None) is not None:
                from ..quality_control.review import ReviewQueue
                queue = ReviewQueue(self.path or name, self.out_dir.name, pipe.class_names)
            paced = self.mode != "camera" and self.speed > 0
            preview, preview_objects = None, -1
            t_start = time.perf_counter()
            for k, frame in enumerate(frames):
                if frame is None or self._stop.is_set():
                    break
                t0 = time.perf_counter()
                result = pipe.process(frame)
                img = pipe.draw(frame, result)
                chain_ms = 1000.0 * (time.perf_counter() - t0)
                unique = pipe.tracker.counts()
                if self.record:
                    if writer is None:
                        writer = cv2.VideoWriter(str(self.out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (img.shape[1], img.shape[0]))
                    writer.write(img)
                if result["objects"] > preview_objects:
                    preview, preview_objects = img, result["objects"]
                self._publish(img)
                if queue is not None:
                    queue.add(frame, k, *result["uncertain"])
                self.last = {"frame": frame, "result": result, "index": k}
                stream_t = (time.perf_counter() - t_start) if self.mode == "camera" else None
                self.stats.add(result, unique, chain_ms, stream_t, 1000.0 * (time.perf_counter() - t0))
                if paced:
                    wait = t_start + (k + 1) / (fps * self.speed) - time.perf_counter()
                    if wait > 0 and self._stop.wait(wait):
                        break
            stopped = self._stop.is_set()
            self.stats.finish("stopped" if stopped else "finished")
            if preview is not None:
                cv2.imwrite(str(self.out_dir / "preview.png"), preview)
            self.state = "stopped" if stopped else "finished"
        except Exception as e:                                   # shown on the page; the server keeps running
            self.error = f"{type(e).__name__}: {e}"
            if self.stats is not None:
                self.stats.finish("failed", f"Run failed: {self.error}")
            self.state = "failed"
        finally:
            if writer is not None:
                writer.release()
            if release is not None:
                release()
            if self.stats is not None and len(self.stats) and self.out_dir is not None:
                try:
                    self.stats.save(self.out_dir)
                except OSError as e:
                    self.error = self.error or f"could not save the run: {e}"
            with self._cond:
                self._cond.notify_all()

    def describe(self):
        s = self.stats
        return {"id": self.out_dir.name if self.out_dir else None, "mode": self.mode, "source": self.source_name,
                "target": s.target if s else self.target, "target_classes": [s.class_names[i] for i in s.target_ids] if s else [],
                "class_names": s.class_names if s else [], "window": s.window if s else None,
                "alert_share": s.alert_share if s else None, "fps": s.fps if s else None, "speed": self.speed,
                "total_frames": self.total, "started": clock(s.started) if s else None, "horizon": s.horizon if s else 0,
                "out_dir": str(self.out_dir) if self.out_dir else None, **self.facts}

    def snapshot(self):
        out = {"state": self.state, "error": self.error, "session": self.describe(), "frame_id": self._jpeg_id}
        if self.stats is not None:
            out.update(self.stats.snapshot())
        if self.mode == "demo":
            meta = REPO / "demo" / "sortwaste_test_scene.json"
            if meta.exists():
                m = read_json(meta)
                out["ground_truth"] = {"scene": m["scene"], "objects": m["objects"], "per_class": m["objects_per_class"]}
        return out
