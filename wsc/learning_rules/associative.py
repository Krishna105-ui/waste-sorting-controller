"""Hopfield associative memory: Hebbian storage, recall by energy descent.

Patterns of +1 / -1 are stored in one shot with Hebb's rule, without iterating and without an error:

    W = (1 / N) * sum_p  s_p s_p^T          (zero diagonal)

Recall starts from a cue and updates one unit at a time, s_i <- sign(sum_j W_ij s_j). Each such
update can only lower, never raise, the energy E(s) = -1/2 s^T W s, so the state slides into the
nearest energy minimum; if the memory is not overloaded, that minimum is the stored pattern closest
to the cue. With random patterns the network holds about 0.138 N of them (Amit, Gutfreund and
Sompolinsky, 1985); correlated patterns interfere much earlier.
"""
from __future__ import annotations

import numpy as np


class Hopfield:
    def __init__(self, n_units):
        self.n = int(n_units)
        self.W = np.zeros((self.n, self.n))

    def store(self, patterns):
        """patterns: (P, N) array of +1 / -1. Replaces whatever was stored before."""
        p = np.asarray(patterns, np.float64)
        self.W = p.T @ p / self.n
        np.fill_diagonal(self.W, 0.0)
        return self

    def energy(self, state):
        return float(-0.5 * state @ self.W @ state)

    def recall(self, cue, rng, max_sweeps=50):
        """Asynchronous updates in random order until a full sweep changes nothing.

        Returns (final state, energy after every sweep, including the start).
        """
        s = np.asarray(cue, np.float64).copy()
        energies = [self.energy(s)]
        for _ in range(max_sweeps):
            changed = False
            for i in rng.permutation(self.n):
                new = 1.0 if self.W[i] @ s >= 0 else -1.0
                if new != s[i]:
                    s[i] = new
                    changed = True
            energies.append(self.energy(s))
            if not changed:
                break
        return s, energies


def corrupt(pattern, fraction, rng):
    """Flip the sign of a random `fraction` of the units."""
    out = np.asarray(pattern, np.float64).copy()
    flip = rng.choice(len(out), int(round(fraction * len(out))), replace=False)
    out[flip] *= -1.0
    return out


def overlap(a, b):
    """Normalised agreement of two +1 / -1 patterns: 1 identical, 0 unrelated, -1 inverted."""
    return float(a @ b / len(a))
