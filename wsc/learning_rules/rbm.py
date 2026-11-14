"""Restricted Boltzmann machine with binary units, trained by contrastive divergence.

An energy-based model: instead of an error to correct, every joint state of visible units v and
hidden units h has an energy

    E(v, h) = - a . v - b . h - v^T W h

and the model assigns probability p(v, h) = exp(-E(v, h)) / Z. Learning lowers the energy of the
training patterns and raises it everywhere else. The exact gradient of the log-likelihood is

    d log p(v) / dW = <v h^T>_data - <v h^T>_model

The second average runs over all states of the model and is intractable, so contrastive divergence
(Hinton, 2002) replaces it by the statistics after k steps of Gibbs sampling started at the data.
"Restricted" means no connections inside a layer, which makes both conditionals factorise:

    p(h_j = 1 | v) = sigmoid(b_j + v . W[:, j])        p(v_i = 1 | h) = sigmoid(a_i + W[i, :] . h)

The free energy F(v) = -log sum_h exp(-E(v, h)) = -a . v - sum_j softplus(b_j + v . W[:, j]) is the
energy of a visible pattern with the hidden units summed out; p(v) = exp(-F(v)) / Z.
"""
from __future__ import annotations

import itertools

import numpy as np


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))        # equal to 1 / (1 + exp(-z)), without overflow


def _softplus(z):
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


class RBM:
    def __init__(self, n_visible, n_hidden, seed=0, visible_mean=None):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0.0, 0.01, (n_visible, n_hidden))
        self.b = np.zeros(n_hidden)
        self.a = np.zeros(n_visible)
        if visible_mean is not None:              # start the visible biases at the data's log-odds
            p = np.clip(np.asarray(visible_mean, np.float64), 0.01, 0.99)
            self.a = np.log(p / (1.0 - p))

    # ------------------------------------------------------------ the model
    def hidden_prob(self, v):
        return _sigmoid(v @ self.W + self.b)

    def visible_prob(self, h):
        return _sigmoid(h @ self.W.T + self.a)

    def energy(self, v, h):
        return -(v @ self.a) - (h @ self.b) - np.einsum("ni,ij,nj->n", v, self.W, h)

    def free_energy(self, v):
        return -(v @ self.a) - _softplus(v @ self.W + self.b).sum(axis=1)

    def reconstruct(self, v):
        """One deterministic up-down pass: probabilities of the visible units given p(h | v)."""
        return self.visible_prob(self.hidden_prob(v))

    # ------------------------------------------------------------- learning
    def cd_step(self, v0, lr, k=1):
        """One contrastive-divergence update on a batch. Returns the mean squared reconstruction error."""
        ph0 = self.hidden_prob(v0)
        h = (self.rng.random(ph0.shape) < ph0).astype(np.float64)
        for step in range(k):
            pv = self.visible_prob(h)
            if step < k - 1:
                v = (self.rng.random(pv.shape) < pv).astype(np.float64)
                ph = self.hidden_prob(v)
                h = (self.rng.random(ph.shape) < ph).astype(np.float64)
        phk = self.hidden_prob(pv)
        n = v0.shape[0]
        # Data statistics minus model statistics. Hidden states are sampled while the chain runs;
        # probabilities are used in the statistics themselves and for the last visible state,
        # which lowers the sampling noise of the estimate (Hinton, 2010, "A practical guide").
        self.W += lr * (v0.T @ ph0 - pv.T @ phk) / n
        self.a += lr * (v0 - pv).mean(axis=0)
        self.b += lr * (ph0 - phk).mean(axis=0)
        return float(np.mean((v0 - pv) ** 2))

    def fit(self, v, epochs, lr=0.05, batch_size=64, k=1, on_epoch=None):
        v = np.asarray(v, np.float64)
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(v))
            for start in range(0, len(v), batch_size):
                self.cd_step(v[order[start:start + batch_size]], lr, k)
            if on_epoch is not None:
                on_epoch(epoch)
        return self

    # ------------------------------------- exact quantities (tiny models only)
    def log_partition(self):
        """log Z by summing over every visible state. Only feasible for about 20 visible units."""
        n = self.W.shape[0]
        if n > 20:
            raise ValueError("exact partition function is only computed for up to 20 visible units")
        states = np.array(list(itertools.product((0.0, 1.0), repeat=n)))
        neg_f = -self.free_energy(states)
        top = neg_f.max()
        return float(top + np.log(np.exp(neg_f - top).sum()))

    def log_likelihood(self, v):
        """Exact mean log p(v) of the rows of v (tiny models only)."""
        return float((-self.free_energy(np.asarray(v, np.float64))).mean() - self.log_partition())
