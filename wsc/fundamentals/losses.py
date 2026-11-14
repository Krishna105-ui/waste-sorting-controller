"""Loss functions. Each returns (loss value, gradient with respect to its first argument)."""
from __future__ import annotations

import numpy as np

from .activations import log_softmax, sigmoid


def mean_squared_error(pred, target):
    """L = 1/N * sum_n 1/2 * ||pred_n - target_n||^2      dL/dpred = (pred - target) / N"""
    diff = pred - target
    n = pred.shape[0]
    return 0.5 * float(np.sum(diff * diff)) / n, diff / n


def binary_cross_entropy_with_logits(z, target):
    """Sigmoid followed by cross-entropy, on the logit z.

    L = 1/N * sum_n [ log(1 + exp(z_n)) - t_n * z_n ]      dL/dz = (sigmoid(z) - t) / N
    log(1 + exp(z)) is computed as max(z, 0) + log(1 + exp(-|z|)), which cannot overflow.
    """
    n = z.shape[0]
    softplus = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    return float(np.sum(softplus - target * z)) / n, (sigmoid(z) - target) / n


def softmax_cross_entropy(logits, labels, class_weights=None):
    """Softmax followed by cross-entropy, on the logits. `labels` are class indices.

    With weights w (one per class) the loss is the weighted mean
        L = sum_n w[y_n] * (-log p_n[y_n]) / sum_n w[y_n]
    and its gradient with respect to the logits is
        dL/dz_n = w[y_n] * (p_n - onehot(y_n)) / sum_n w[y_n].
    Without weights this is the usual (p - onehot) / N.
    """
    n = logits.shape[0]
    logp = log_softmax(logits)
    w = np.ones(n, dtype=logits.dtype) if class_weights is None else np.asarray(class_weights, logits.dtype)[labels]
    total = float(w.sum())
    loss = -float(np.sum(w * logp[np.arange(n), labels])) / total
    grad = np.exp(logp)
    grad[np.arange(n), labels] -= 1.0
    grad *= (w / total)[:, None]
    return loss, grad
