"""The two classic single neurons: McCulloch-Pitts (1943) and the sigmoid neuron.

A McCulloch-Pitts neuron has binary inputs, fixed weights and a hard threshold: it fires (outputs
1) when the weighted sum of its inputs reaches the threshold. Nothing is learned; the designer
chooses the weights. (The original paper used excitatory inputs of weight +1 and inhibitory inputs
with absolute veto; the form with weights +1 / -1 used here is the common textbook generalisation.)

One such neuron draws a single straight line through the input space, so it can compute AND, OR and
NOT but not XOR. For XOR, with weights w1, w2 and threshold t, the four rows of the truth table need
    0 < t,   w1 >= t,   w2 >= t,   w1 + w2 < t
and adding the middle two gives w1 + w2 >= 2t > t, which contradicts the last one. Two layers of
neurons solve it: XOR(a, b) = AND(OR(a, b), NAND(a, b)).

The sigmoid neuron replaces the threshold by the smooth function 1 / (1 + exp(-z)). Its output is
differentiable in the weights, so the weights can be learned by gradient descent.
"""
from __future__ import annotations

import itertools

import numpy as np

from .activations import sigmoid
from .losses import binary_cross_entropy_with_logits


class McCullochPittsNeuron:
    def __init__(self, weights, threshold):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.threshold = float(threshold)

    def __call__(self, x):
        """x: (..., n_inputs) array of 0/1. Returns 0/1."""
        return (np.asarray(x, np.float64) @ self.weights >= self.threshold).astype(np.int64)


GATES = {
    "AND": McCullochPittsNeuron([1, 1], 2),
    "OR": McCullochPittsNeuron([1, 1], 1),
    "NAND": McCullochPittsNeuron([-1, -1], -1),
    "NOR": McCullochPittsNeuron([-1, -1], 0),
    "NOT": McCullochPittsNeuron([-1], 0),
}

TRUTH = {
    "AND": lambda a, b: a & b,
    "OR": lambda a, b: a | b,
    "NAND": lambda a, b: 1 - (a & b),
    "NOR": lambda a, b: 1 - (a | b),
    "XOR": lambda a, b: a ^ b,
}


def binary_inputs(n):
    """All 2^n input rows, in counting order: [[0, 0], [0, 1], [1, 0], [1, 1]] for n = 2."""
    return np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int64)


def xor_network(x):
    """XOR from three McCulloch-Pitts neurons in two layers."""
    hidden = np.stack([GATES["OR"](x), GATES["NAND"](x)], axis=-1)
    return GATES["AND"](hidden)


def search_single_neuron(target, weight_values, threshold_values):
    """Every (w1, w2, threshold) on the given grid for which one neuron reproduces `target`.

    `target` is the wanted output for the four rows of binary_inputs(2). For XOR the list is empty
    for any grid, by the argument in the module docstring; the search just shows it concretely.
    """
    x = binary_inputs(2)
    target = np.asarray(target)
    found = []
    for w1, w2, t in itertools.product(weight_values, weight_values, threshold_values):
        if np.array_equal(McCullochPittsNeuron([w1, w2], t)(x), target):
            found.append((w1, w2, t))
    return found


class SigmoidNeuron:
    """y = sigmoid(w . x + b), trained by batch gradient descent on the cross-entropy loss."""

    def __init__(self, n_inputs, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.5, n_inputs)
        self.b = 0.0

    def logit(self, x):
        return np.asarray(x, np.float64) @ self.w + self.b

    def __call__(self, x):
        return sigmoid(self.logit(x))

    def predict(self, x):
        return (self.logit(x) >= 0).astype(np.int64)

    def fit(self, x, t, lr=1.0, epochs=2000):
        """Returns the loss after every epoch. dL/dw = x^T (y - t) / N, dL/db = mean(y - t)."""
        x, t = np.asarray(x, np.float64), np.asarray(t, np.float64)
        losses = []
        for _ in range(epochs):
            loss, grad_z = binary_cross_entropy_with_logits(self.logit(x), t)
            self.w -= lr * (x.T @ grad_z)
            self.b -= lr * float(grad_z.sum())
            losses.append(loss)
        return losses
