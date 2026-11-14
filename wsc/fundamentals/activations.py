"""Activation functions and their derivatives.

Every activation is a pair (f, f'). The derivative receives both the pre-activation z and the
output a = f(z), because for sigmoid and tanh the derivative is cheapest in terms of a.
"""
from __future__ import annotations

import numpy as np


def step(z):
    """Heaviside step, the activation of the McCulloch-Pitts neuron: 1 where z >= 0, else 0."""
    return (np.asarray(z) >= 0).astype(np.float64)


def sigmoid(z):
    """1 / (1 + exp(-z)), evaluated so that exp never overflows."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(z, 0.0)


def identity(z):
    return z


def softmax(z):
    """Row-wise softmax. Subtracting the row maximum first keeps exp in range."""
    shifted = z - z.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z):
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


# name -> (function, derivative(z, a))
ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda z, a: a * (1.0 - a)),
    "tanh": (tanh, lambda z, a: 1.0 - a * a),
    "relu": (relu, lambda z, a: (z > 0).astype(z.dtype)),
    "identity": (identity, lambda z, a: np.ones_like(z)),
    # The step function has derivative 0 almost everywhere: no gradient flows through it, which is
    # exactly why it cannot be trained by backpropagation.
    "step": (step, lambda z, a: np.zeros_like(z)),
}
