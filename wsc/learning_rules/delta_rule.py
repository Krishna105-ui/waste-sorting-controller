"""Error-correction learning on a single neuron: the perceptron rule and the delta rule.

Both are supervised: a teacher supplies the target t, and the weights change in proportion to the
error the neuron makes.

    perceptron (Rosenblatt)      y = step(w . x + b)      dw = lr * (t - y) * x
    delta rule (Widrow-Hoff)     y = w . x + b            dw = lr * (t - y) * x

The formulas look the same; the difference is the output. The perceptron's error is -1, 0 or +1, so
it learns only from mistakes and stops at the first weight vector that separates the classes; if no
line separates them it never stops. The delta rule's error is a real number: it is stochastic
gradient descent on the squared error and converges to the least-squares solution whether or not
the classes are separable. Backpropagation is the delta rule carried through hidden layers.
"""
from __future__ import annotations

import numpy as np


class Perceptron:
    def __init__(self, n_inputs):
        self.w = np.zeros(n_inputs)
        self.b = 0.0

    def predict(self, x):
        return (np.asarray(x, np.float64) @ self.w + self.b >= 0).astype(np.int64)

    def fit(self, x, t, epochs, lr=1.0, seed=0, on_epoch=None):
        """Targets are 0 / 1. Returns the number of mistakes in every epoch; stops after an epoch
        without a mistake (the data is then separated)."""
        rng = np.random.default_rng(seed)
        x, t = np.asarray(x, np.float64), np.asarray(t)
        mistakes = []
        for epoch in range(1, epochs + 1):
            count = 0
            for i in rng.permutation(len(x)):
                error = int(t[i]) - int(x[i] @ self.w + self.b >= 0)
                if error:
                    self.w += lr * error * x[i]
                    self.b += lr * error
                    count += 1
            mistakes.append(count)
            if on_epoch is not None:
                on_epoch(epoch, count)
            if count == 0:
                break
        return mistakes


class DeltaRuleNeuron:
    """Linear neuron (Adaline) trained with the delta rule, one sample at a time."""

    def __init__(self, n_inputs):
        self.w = np.zeros(n_inputs)
        self.b = 0.0

    def output(self, x):
        return np.asarray(x, np.float64) @ self.w + self.b

    def mean_squared_error(self, x, t):
        return float(np.mean((self.output(x) - t) ** 2))

    def fit(self, x, t, epochs, lr, seed=0, on_epoch=None):
        """Returns the mean squared error on (x, t) after every epoch. The learning rate decays as
        lr / (1 + epoch / 10) after each epoch so the weights settle instead of jittering."""
        rng = np.random.default_rng(seed)
        x, t = np.asarray(x, np.float64), np.asarray(t, np.float64)
        errors = []
        for epoch in range(1, epochs + 1):
            rate = lr / (1.0 + (epoch - 1) / 10.0)
            for i in rng.permutation(len(x)):
                error = t[i] - (x[i] @ self.w + self.b)
                self.w += rate * error * x[i]
                self.b += rate * error
            errors.append(self.mean_squared_error(x, t))
            if on_epoch is not None:
                on_epoch(epoch, errors[-1])
        return errors


def least_squares(x, t):
    """The weights and bias that minimise the squared error exactly: what the delta rule approaches."""
    design = np.hstack([np.asarray(x, np.float64), np.ones((len(x), 1))])
    solution, *_ = np.linalg.lstsq(design, np.asarray(t, np.float64), rcond=None)
    return solution[:-1], float(solution[-1])
