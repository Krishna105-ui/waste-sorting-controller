"""Classification metrics on NumPy arrays: confusion matrix, precision, recall, F1, bootstrap.

Conventions
  * confusion[t, p] counts samples of true class t predicted as class p.
  * precision_c = TP / (TP + FP), recall_c = TP / (TP + FN), F1_c = 2 P R / (P + R); a ratio with a
    zero denominator is reported as 0.
  * macro-F1 is the unweighted mean of F1 over the classes that occur in the ground truth of the
    evaluated set. With eight very unequal classes it is the headline number, because accuracy is
    dominated by the frequent classes.
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def _safe_divide(num, den):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    return np.divide(num, den, out=np.zeros(np.broadcast(num, den).shape), where=den > 0)


def scores_from_confusion(cm):
    """Metrics from one confusion matrix (C, C), or from a stack of them (B, C, C)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    precision = _safe_divide(tp, predicted)
    recall = _safe_divide(tp, support)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    present = support > 0
    n_present = present.sum(axis=-1)
    return {
        "accuracy": _safe_divide(tp.sum(axis=-1), cm.sum(axis=(-2, -1))),
        "macro_f1": _safe_divide((f1 * present).sum(axis=-1), n_present),
        "macro_precision": _safe_divide((precision * present).sum(axis=-1), n_present),
        "macro_recall": _safe_divide((recall * present).sum(axis=-1), n_present),
        "precision": precision, "recall": recall, "f1": f1, "support": support,
    }


def evaluate(y_true, y_pred, n_classes):
    """Scalar and per-class metrics of one set of predictions, as plain Python values."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    s = scores_from_confusion(cm)
    return {
        "n": int(cm.sum()), "accuracy": float(s["accuracy"]), "macro_f1": float(s["macro_f1"]),
        "macro_precision": float(s["macro_precision"]), "macro_recall": float(s["macro_recall"]),
        "precision": s["precision"].tolist(), "recall": s["recall"].tolist(), "f1": s["f1"].tolist(),
        "support": s["support"].astype(int).tolist(), "confusion": cm.tolist(),
    }


def aggregate_by_group(proba, groups):
    """Average the class probabilities of all samples of a group (all crops of one object).

    Returns (sorted group keys, mean probabilities (G, C), group index of every sample).
    """
    keys, index = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.zeros((len(keys), proba.shape[1]), dtype=np.float64)
    np.add.at(sums, index, proba)
    counts = np.bincount(index, minlength=len(keys))[:, None]
    return keys, sums / counts, index


def _group_confusions(y_true, y_pred, index, n_groups, n_classes):
    """(G, C*C): the confusion counts contributed by each group, flattened."""
    per_group = np.zeros((n_groups, n_classes * n_classes), dtype=np.float64)
    np.add.at(per_group, (index, np.asarray(y_true) * n_classes + np.asarray(y_pred)), 1.0)
    return per_group


def paired_bootstrap_by_group(y_true, pred_a, pred_b, groups, n_classes, n_boot=2000, seed=0, level=0.95):
    """Difference in macro-F1 and accuracy, model A minus model B, on the same samples.

    Both models are scored on the same resample of whole groups in every round, so the interval
    describes the difference itself; that is tighter, and more honest, than comparing two separate
    intervals. `share_not_better` is the fraction of rounds in which A does not beat B.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(index.max()) + 1
    conf_a = _group_confusions(y_true, pred_a, index, n_groups, n_classes)
    conf_b = _group_confusions(y_true, pred_b, index, n_groups, n_classes)
    rng = np.random.default_rng(seed)
    times_drawn = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot)
    sa = scores_from_confusion((times_drawn @ conf_a).reshape(n_boot, n_classes, n_classes))
    sb = scores_from_confusion((times_drawn @ conf_b).reshape(n_boot, n_classes, n_classes))
    point_a = scores_from_confusion(conf_a.sum(axis=0).reshape(n_classes, n_classes))
    point_b = scores_from_confusion(conf_b.sum(axis=0).reshape(n_classes, n_classes))
    lo, hi = 100.0 * (1.0 - level) / 2.0, 100.0 * (1.0 + level) / 2.0
    out = {"level": level, "n_boot": n_boot, "n_groups": n_groups}
    for key in ("macro_f1", "accuracy"):
        diff = sa[key] - sb[key]
        out[key] = {"difference": float(point_a[key] - point_b[key]),
                    "ci": [float(v) for v in np.percentile(diff, [lo, hi])],
                    "share_not_better": float(np.mean(diff <= 0.0))}
    return out


def evaluate_probabilities(proba, y_true, groups, n_classes, n_boot=2000, seed=0):
    """Scores per sample and per group (probabilities averaged over the samples of a group, e.g. the
    crops of one object), each with a bootstrap interval that resamples whole groups."""
    proba = np.asarray(proba, dtype=np.float64)
    y_true = np.asarray(y_true)
    pred = proba.argmax(axis=1)
    per_sample = evaluate(y_true, pred, n_classes)
    per_sample["ci95"] = bootstrap_by_group(y_true, pred, groups, n_classes, n_boot, seed)
    keys, mean_proba, index = aggregate_by_group(proba, groups)
    y_group = np.zeros(len(keys), dtype=np.int64)
    y_group[index] = y_true
    group_pred = mean_proba.argmax(axis=1)
    per_group = evaluate(y_group, group_pred, n_classes)
    per_group["ci95"] = bootstrap_by_group(y_group, group_pred, np.arange(len(keys)), n_classes, n_boot, seed)
    return {"per_crop": per_sample, "per_object": per_group}


def bootstrap_by_group(y_true, y_pred, groups, n_classes, n_boot=2000, seed=0, level=0.95):
    """Percentile confidence intervals of accuracy and macro-F1, resampling whole groups.

    Samples that belong to one object (several crops of one track) are not independent, so the
    object is the unit that is drawn with replacement, and all its samples come along.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(index.max()) + 1
    per_group = np.zeros((n_groups, n_classes * n_classes), dtype=np.float64)
    np.add.at(per_group, (index, np.asarray(y_true) * n_classes + np.asarray(y_pred)), 1.0)
    rng = np.random.default_rng(seed)
    times_drawn = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot)
    cms = (times_drawn @ per_group).reshape(n_boot, n_classes, n_classes)
    s = scores_from_confusion(cms)
    lo, hi = 100.0 * (1.0 - level) / 2.0, 100.0 * (1.0 + level) / 2.0
    return {
        "level": level, "n_boot": n_boot, "n_groups": n_groups,
        "accuracy": [float(v) for v in np.percentile(s["accuracy"], [lo, hi])],
        "macro_f1": [float(v) for v in np.percentile(s["macro_f1"], [lo, hi])],
    }
