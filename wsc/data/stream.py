"""Windows over the per-frame stream table (data/processed/sortwaste/stream_frames.csv), NumPy only.

Per frame, 3 x C features (C = 8 classes): objects visible per class, objects appearing for the
first time per class, and each class's share of the objects in the frame (0 when the frame is empty).
A window is `input_len` consecutive frames of one scene; its target is the class composition of the
next `horizon` frames (object-frames per class / all object-frames). Windows never cross a scene
boundary or a gap in the frame numbers, and a window whose horizon holds no object is skipped.

The two no-learning baselines need nothing but the input window:
  persistence     the composition of the last `horizon` input frames ("it stays as it just was")
  moving average  the composition of the whole input window
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core import read_csv


def load_scenes(csv_path, class_names):
    """{split: [{"scene", "frames", "counts" (T, C), "new" (T, C)}]} in frame order."""
    rows = read_csv(csv_path)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], r["scene"])].append(r)
    out = defaultdict(list)
    for (split, scene), rs in sorted(groups.items()):
        rs.sort(key=lambda r: int(r["frame"]))
        out[split].append({
            "scene": scene, "frames": np.array([int(r["frame"]) for r in rs]),
            "counts": np.array([[int(r[f"count_{n}"]) for n in class_names] for r in rs], dtype=np.float64),
            "new": np.array([[int(r[f"new_{n}"]) for n in class_names] for r in rs], dtype=np.float64)})
    return dict(out)


def composition(counts):
    """Shares of the classes in summed counts (..., C); NaN rows where nothing was seen."""
    total = counts.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, counts / np.maximum(total, 1e-12), np.nan)


def frame_features(scene):
    counts = scene["counts"]
    shares = np.nan_to_num(composition(counts))
    return np.concatenate([counts, scene["new"], shares], axis=1)


def make_windows(scenes, input_len, horizon, stride=1, target_scenes=None):
    """Stacked windows of a list of scenes.

    Returns X (N, input_len, 3C), target composition (N, C), persistence and moving-average
    compositions (N, C), and the scene name of every window.

    target_scenes: the same scenes from another source (the annotations) when the inputs come from
    the detections: the target composition (and which windows have one) is then taken from them,
    while the inputs and the two baselines use what the system sees, `scenes`."""
    xs, ys, pers, mavg, names = [], [], [], [], []
    for k, sc in enumerate(scenes):
        feats = frame_features(sc)
        frames, counts = sc["frames"], sc["counts"]
        truth = counts
        if target_scenes is not None:
            tsc = target_scenes[k]
            if tsc["scene"] != sc["scene"] or not np.array_equal(tsc["frames"], frames):
                raise ValueError(f"target scene {tsc['scene']} does not match input scene {sc['scene']}")
            truth = tsc["counts"]
        for s in range(0, len(frames) - input_len - horizon + 1, stride):
            span = frames[s:s + input_len + horizon]
            if np.any(np.diff(span) != 1):
                continue
            future = truth[s + input_len:s + input_len + horizon].sum(0)
            if future.sum() == 0:
                continue
            past = counts[s:s + input_len]
            xs.append(feats[s:s + input_len])
            ys.append(composition(future))
            recent, whole = composition(past[-horizon:].sum(0)), composition(past.sum(0))
            # an empty input stretch has no composition: fall back to the training-free uniform guess
            uniform = np.full(counts.shape[1], 1.0 / counts.shape[1])
            pers.append(np.where(np.isnan(recent), uniform, recent))
            mavg.append(np.where(np.isnan(whole), uniform, whole))
            names.append(sc["scene"])
    c = scenes[0]["counts"].shape[1] if scenes else 0
    shape = (0, input_len, 3 * c)
    return (np.array(xs, dtype=np.float32).reshape(-1, *shape[1:]), np.array(ys).reshape(-1, c),
            np.array(pers).reshape(-1, c), np.array(mavg).reshape(-1, c), np.array(names))


class Standardizer:
    """Zero mean, unit spread for the count features (the first 2C); shares are left as they are."""

    def __init__(self, x, n_scaled):
        flat = x.reshape(-1, x.shape[-1])[:, :n_scaled]
        self.n, self.mean, self.std = n_scaled, flat.mean(0), flat.std(0) + 1e-6

    def __call__(self, x):
        x = x.copy()
        x[..., :self.n] = (x[..., :self.n] - self.mean) / self.std
        return x


def forecast_scores(pred_comp, true_comp, target_ids, alert_share):
    """Composition and purity errors in percentage points, and the alert rule applied to both."""
    comp_mae = 100 * float(np.mean(np.abs(pred_comp - true_comp)))
    p_pur, t_pur = pred_comp[:, target_ids].sum(1), true_comp[:, target_ids].sum(1)
    err = 100 * (p_pur - t_pur)
    pa, ta = (1 - p_pur) > alert_share, (1 - t_pur) > alert_share
    tp, fp, fn = int((pa & ta).sum()), int((pa & ~ta).sum()), int((~pa & ta).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"composition_mae_points": comp_mae, "purity_mae_points": float(np.mean(np.abs(err))),
            "purity_rmse_points": float(np.sqrt(np.mean(err ** 2))), "purity_bias_points": float(np.mean(err)),
            "alerts_due": int(ta.sum()), "alerts_raised": int(pa.sum()), "alert_precision": prec, "alert_recall": rec,
            "alert_f1": f1, "windows": int(len(true_comp))}
