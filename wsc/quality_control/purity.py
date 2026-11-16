"""Count purity and contamination alerts over windows of frames (docs/DESIGN.md section 7).

count purity of a window = objects of the target stream / all objects, where an object is counted
once per frame it is seen in ("object-frames"; counting each physical object once needs the tracker
of week 7). A window with no objects has no purity (NaN) and is left out of every average.
An alert is raised for a window whose contaminant share, 1 - purity, exceeds a threshold.

The same functions are applied to ground-truth boxes and to detections, so the error of the system
is measured against the same rule applied to the annotations; there are no human-labelled
contamination events in either dataset.
"""
from __future__ import annotations

import numpy as np


def stream_class_ids(streams, class_names, target):
    """Class indices that belong to the target stream."""
    members = streams[target]
    unknown = set(members) - set(class_names)
    if unknown:
        raise ValueError(f"stream {target!r} names unknown classes {sorted(unknown)}")
    return sorted(class_names.index(n) for n in members)


def frame_counts(classes_per_frame, target_ids):
    """(n_frames, 2): objects of the target stream and all objects, per frame."""
    target = np.isin
    return np.array([[int(target(np.asarray(c), target_ids).sum()), len(c)] for c in classes_per_frame],
                    dtype=np.int64).reshape(-1, 2)


def windows(scenes, frames, window):
    """Consecutive, non-overlapping windows of `window` frames inside each scene.

    scenes, frames: one entry per image. Returns a list of index arrays (into the images); a scene's
    last, incomplete window is dropped."""
    scenes, frames = np.asarray(scenes), np.asarray(frames)
    out = []
    for scene in sorted(set(scenes.tolist())):
        idx = np.flatnonzero(scenes == scene)
        idx = idx[np.argsort(frames[idx], kind="stable")]
        for start in range(0, len(idx) - window + 1, window):
            out.append(idx[start:start + window])
    return out


def window_purity(counts, window_index):
    """Count purity of every window (NaN where the window holds no objects)."""
    out = np.full(len(window_index), np.nan)
    for i, idx in enumerate(window_index):
        target, total = counts[idx].sum(0)
        if total:
            out[i] = target / total
    return out


def compare(pred_purity, true_purity, alert_share):
    """Purity error in percentage points and agreement of the alerts with the ground-truth rule."""
    ok = ~np.isnan(pred_purity) & ~np.isnan(true_purity)
    err = 100.0 * np.abs(pred_purity[ok] - true_purity[ok])
    pred_alert = (1.0 - pred_purity[ok]) > alert_share
    true_alert = (1.0 - true_purity[ok]) > alert_share
    tp = int((pred_alert & true_alert).sum())
    fp = int((pred_alert & ~true_alert).sum())
    fn = int((~pred_alert & true_alert).sum())
    return {"windows": int(ok.sum()), "windows_without_objects": int((~ok).sum()),
            "mae_points": float(err.mean()) if err.size else float("nan"),
            "max_error_points": float(err.max()) if err.size else float("nan"),
            "bias_points": float(100.0 * np.mean(pred_purity[ok] - true_purity[ok])) if ok.any() else float("nan"),
            "true_alerts": int(true_alert.sum()), "raised_alerts": int(pred_alert.sum()), "alerts_found": tp,
            "false_alerts": fp,
            "alert_precision": tp / (tp + fp) if tp + fp else float("nan"),
            "alert_recall": tp / (tp + fn) if tp + fn else float("nan")}
