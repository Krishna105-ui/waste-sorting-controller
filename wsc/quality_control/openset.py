"""Unknown-object check (configs/openset.yaml): how unlike the training crops a detected object is.

Four scores, higher = more unknown, all from one pass of a crop classifier:
    msp          -max softmax probability (low confidence; the baseline)
    energy       -logsumexp(logits)
    mahalanobis  min over classes of (f - mu_c)^T P (f - mu_c), f the penultimate features, mu_c the class means and
                 P the inverse of one covariance shared by the classes (training crops)
    knn          distance of f/|f| to its k-th nearest training crop (also normalised)

The application flags a track when the mean score of its crops so far is above the threshold the stage "openset"
chose on validation. Flag only: purity and alerts do not change.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata

from ..core import REPO, read_json
from ..data.augment import eval_transform

SCORES = ("msp", "energy", "mahalanobis", "knn")


@torch.no_grad()
def features_and_logits(model, images, size, device, batch_size=256):
    """Penultimate features (the input of model.fc) and logits of uint8 RGB crops (N, S, S, 3), as float32 numpy."""
    feats, logits = [], []
    hook = model.fc.register_forward_pre_hook(lambda _m, args: feats.append(args[0].float().cpu().numpy()))
    try:
        model.eval()
        for start in range(0, len(images), batch_size):
            x = torch.from_numpy(np.array(images[start:start + batch_size], dtype=np.uint8, copy=True)).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits.append(model(eval_transform(x, size)).float().cpu().numpy())
    finally:
        hook.remove()
    if not logits:
        return np.zeros((0, model.fc.in_features), np.float32), np.zeros((0, model.fc.out_features), np.float32)
    return np.concatenate(feats), np.concatenate(logits)


def fit(features, labels, n_classes, ridge=1e-6, knn_bank=True):
    """Statistics of the training crops for the distance scores."""
    f = np.asarray(features, np.float64)
    means = np.stack([f[labels == c].mean(0) for c in range(n_classes)])
    centred = f - means[labels]
    cov = centred.T @ centred / len(f)
    cov += ridge * np.trace(cov) / len(cov) * np.eye(len(cov))
    out = {"means": means.astype(np.float32), "precision": np.linalg.inv(cov).astype(np.float32)}
    if knn_bank:
        out["bank"] = normalise(f).astype(np.float32)
    return out


def normalise(f):
    f = np.asarray(f, np.float64)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)


def score(kind, features, logits, stats=None, k=10, chunk=512):
    """Unknown score of each crop (higher = more unknown)."""
    z = np.asarray(logits, np.float64)
    if kind == "msp":
        p = np.exp(z - z.max(1, keepdims=True))
        return -(p / p.sum(1, keepdims=True)).max(1)
    if kind == "energy":
        m = z.max(1, keepdims=True)
        return -(m[:, 0] + np.log(np.exp(z - m).sum(1)))
    f = np.asarray(features, np.float64)
    if kind == "mahalanobis":
        p = np.asarray(stats["precision"], np.float64)
        d = [(((f - mu) @ p) * (f - mu)).sum(1) for mu in np.asarray(stats["means"], np.float64)]
        return np.min(d, axis=0)
    if kind == "knn":
        bank, q = np.asarray(stats["bank"], np.float32), normalise(f).astype(np.float32)
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            sim = q[s:s + chunk] @ bank.T
            kth = -np.partition(-sim, k - 1, axis=1)[:, k - 1]                 # k-th largest cosine similarity
            out[s:s + chunk] = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * kth))       # Euclidean distance of unit vectors
        return out
    raise ValueError(f"unknown score {kind!r}")


def auroc(known, unknown):
    """P(score of an unknown > score of a known), ties counted half (Mann-Whitney)."""
    known, unknown = np.asarray(known, np.float64), np.asarray(unknown, np.float64)
    if not len(known) or not len(unknown):
        return float("nan")
    r = rankdata(np.concatenate([known, unknown]))
    return float((r[len(known):].sum() - len(unknown) * (len(unknown) + 1) / 2) / (len(known) * len(unknown)))


def threshold_for(known_scores, false_rejection):
    """The score above which `false_rejection` of these known crops lie."""
    return float(np.quantile(np.asarray(known_scores, np.float64), 1.0 - false_rejection))


def bootstrap_auroc(known, unknown, known_groups, unknown_groups, n_boot=1000, seed=0, level=0.95):
    """Interval of the AUROC from resampling whole groups (objects or photos) of each side."""
    rng = np.random.default_rng(seed)
    known, unknown = np.asarray(known), np.asarray(unknown)
    if not len(known) or not len(unknown):
        return [float("nan"), float("nan")]
    sides = []
    for groups in (known_groups, unknown_groups):
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        sides.append([np.flatnonzero(inv == g) for g in range(inv.max() + 1)])
    vals = []
    for _ in range(n_boot):
        pick = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for members in sides]
        vals.append(auroc(known[pick[0]], unknown[pick[1]]))
    a = (1 - level) / 2
    return [float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))]


def group_means(values, groups):
    """Mean of `values` per group, in the order of np.unique(groups)."""
    keys, inv = np.unique(np.asarray(groups), return_inverse=True)
    return np.bincount(inv, weights=np.asarray(values, np.float64)) / np.bincount(inv), keys


class UnknownCheck:
    """The application's check: the classifier, score and threshold the stage "openset" stored in models/openset/."""

    def __init__(self, device, model_dir=None):
        from ..explain.gradcam import classifier_spec, load_classifier
        model_dir = model_dir or REPO / "models" / "openset"
        sel = read_json(model_dir / "selected.json")
        spec = classifier_spec(sel["classifier_group"], sel.get("suffix", ""))
        self.model, self.size, self.device = load_classifier(spec, device), int(spec["input_size"]), device
        self.kind, self.threshold, self.k = sel["score"], float(sel["threshold"]), int(sel.get("knn_k", 10))
        with np.load(model_dir / sel["stats"]) as z:
            self.stats = {key: z[key] for key in z.files}
        self.sums = {}                                    # track id -> [sum of scores, crops]

    def scores(self, crops):
        if not len(crops):
            return np.zeros(0)
        f, z = features_and_logits(self.model, crops, self.size, self.device)
        return score(self.kind, f, z, self.stats, self.k)

    def update(self, track_ids, crop_scores):
        """Add one frame's scores; returns, per box, whether its track's mean score is above the threshold."""
        flags = np.zeros(len(track_ids), bool)
        for j, (t, s) in enumerate(zip(track_ids, crop_scores)):
            acc = self.sums.setdefault(int(t), [0.0, 0])
            acc[0] += float(s)
            acc[1] += 1
            flags[j] = acc[0] / acc[1] > self.threshold
        return flags

    def flagged(self, min_crops=1):
        """Tracks whose mean score over all their crops so far is above the threshold (the rule O-01 measured on
        whole test objects), among tracks with at least `min_crops` crops (the tracker's min_hits)."""
        return {t for t, (total, n) in self.sums.items() if n >= min_crops and total / n > self.threshold}
