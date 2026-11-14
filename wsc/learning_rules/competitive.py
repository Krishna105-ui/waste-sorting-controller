"""Winner-take-all competitive learning, and scores that compare clusters with class labels.

Every unit holds a prototype vector. For each input the units compete: the one whose prototype is
closest wins, and only the winner learns, moving its prototype a little towards the input:

    k = argmin_j ||x - w_j||          w_k <- w_k + lr * (x - w_k)

There is no teacher: the units divide the input space among themselves (an online form of k-means).
A unit that never wins never learns (a "dead unit"), which is why the prototypes start on data points.
"""
from __future__ import annotations

import numpy as np


class WinnerTakeAll:
    def __init__(self, n_units, lr=0.05, seed=0):
        self.n_units, self.lr, self.seed = int(n_units), float(lr), int(seed)
        self.prototypes = None

    def winners(self, x):
        """Index of the closest prototype for every row of x."""
        d = ((x[:, None, :] - self.prototypes[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    def quantization_error(self, x):
        """Mean squared distance between each input and its winner's prototype."""
        d = ((x[:, None, :] - self.prototypes[None, :, :]) ** 2).sum(axis=2)
        return float(d.min(axis=1).mean())

    def fit(self, x, epochs):
        """Online training; the learning rate falls linearly to a tenth of its start.

        Returns one row per epoch: quantization error and how many inputs each unit won.
        """
        rng = np.random.default_rng(self.seed)
        x = np.asarray(x, np.float64)
        self.prototypes = x[rng.choice(len(x), self.n_units, replace=False)].copy()
        history = [{"epoch": 0, "quantization_error": self.quantization_error(x),
                    "wins": np.bincount(self.winners(x), minlength=self.n_units).tolist()}]
        total, seen = epochs * len(x), 0
        for epoch in range(1, epochs + 1):
            for i in rng.permutation(len(x)):
                lr = self.lr * (1.0 - 0.9 * seen / total)
                k = int(((self.prototypes - x[i]) ** 2).sum(axis=1).argmin())
                self.prototypes[k] += lr * (x[i] - self.prototypes[k])
                seen += 1
            history.append({"epoch": epoch, "quantization_error": self.quantization_error(x),
                            "wins": np.bincount(self.winners(x), minlength=self.n_units).tolist()})
        return history


def contingency(clusters, labels, n_clusters, n_classes):
    """table[k, c] = number of samples in cluster k with class c."""
    table = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(table, (np.asarray(clusters), np.asarray(labels)), 1)
    return table


def purity(table):
    """Share of samples that belong to the most frequent class of their cluster."""
    return float(table.max(axis=1).sum() / table.sum())


def normalized_mutual_information(table):
    """I(cluster; class) / sqrt(H(cluster) * H(class)): 0 for independent, 1 for identical partitions."""
    p = table / table.sum()
    pk, pc = p.sum(axis=1), p.sum(axis=0)
    nonzero = p > 0
    mutual = float(np.sum(p[nonzero] * np.log(p[nonzero] / np.outer(pk, pc)[nonzero])))
    hk = -float(np.sum(pk[pk > 0] * np.log(pk[pk > 0])))
    hc = -float(np.sum(pc[pc > 0] * np.log(pc[pc > 0])))
    return mutual / np.sqrt(hk * hc) if hk > 0 and hc > 0 else 0.0
