"""Hebbian learning on one linear neuron y = w . x, and Oja's correction of it.

Hebb's rule strengthens a weight when input and output are active together:

    dw = lr * y * x

No target and no error are involved; the rule is local (each weight sees only its own input and the
neuron's output). Averaged over the data the update is lr * C w, with C the covariance matrix of
the inputs, so w turns towards the direction of largest variance, but its length grows without
bound: nothing in the rule ever reduces a weight.

Oja's rule adds a decay proportional to y^2:

    dw = lr * y * (x - y * w)

The extra term keeps the length of w at 1, and w converges to the first principal direction of the
data: the same vector as the first right-singular vector of the centred data matrix.
"""
from __future__ import annotations

import numpy as np

RULES = ("hebb", "oja")


def hebb_step(w, x, lr):
    return w + lr * (w @ x) * x


def oja_step(w, x, lr):
    y = w @ x
    return w + lr * y * (x - y * w)


def train_linear_neuron(x, rule, lr, steps, seed, reference=None, record_every=100):
    """Present `steps` randomly drawn rows of x, one at a time.

    Returns (w, history). The history records the length of w and, if a reference direction is
    given, |cos| of the angle between w and it (the sign of a principal direction is arbitrary).
    Both rules start from the same random unit vector for the same seed.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
    step_fn = hebb_step if rule == "hebb" else oja_step
    rng = np.random.default_rng(seed)
    w = rng.normal(size=x.shape[1])
    w /= np.linalg.norm(w)
    picks = rng.integers(0, x.shape[0], size=steps)
    if reference is not None:
        reference = np.asarray(reference, np.float64) / np.linalg.norm(reference)
    history = []

    def record(step):
        norm = float(np.linalg.norm(w))
        row = {"step": step, "norm": norm}
        if reference is not None:
            row["abs_cosine"] = float(abs(w @ reference) / norm)
        history.append(row)

    record(0)
    for t, i in enumerate(picks, start=1):
        w = step_fn(w, x[i].astype(np.float64), lr)
        if t % record_every == 0 or t == steps:
            record(t)
    return w, history
