"""First-order optimizers. `step(params, grads)` updates the parameter arrays in place.

Gradient descent and stochastic gradient descent use the same update rule; they differ only in the
gradient they are given: the whole training set (batch GD) or one minibatch (SGD).
"""
from __future__ import annotations

import numpy as np


class SGD:
    """w <- w - lr * g"""

    name = "sgd"

    def __init__(self, lr):
        self.lr = float(lr)

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


GradientDescent = SGD


class Momentum:
    """Classical (heavy-ball) momentum:  v <- mu * v - lr * g ;  w <- w + v"""

    name = "momentum"

    def __init__(self, lr, momentum=0.9):
        self.lr, self.momentum = float(lr), float(momentum)
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.velocity):
            v *= self.momentum
            v -= self.lr * g
            p += v


class Nesterov:
    """Nesterov accelerated gradient.

    The textbook form evaluates the gradient at the look-ahead point w + mu * v. Storing the
    look-ahead point as the parameter gives an equivalent update that needs only the ordinary
    gradient g at the stored parameter (Sutskever et al., 2013):

        v_new = mu * v - lr * g ;   w <- w - mu * v + (1 + mu) * v_new
    """

    name = "nesterov"

    def __init__(self, lr, momentum=0.9):
        self.lr, self.momentum = float(lr), float(momentum)
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        mu = self.momentum
        for p, g, v in zip(params, grads, self.velocity):
            previous = v.copy()
            v *= mu
            v -= self.lr * g
            p += -mu * previous + (1.0 + mu) * v


def stability_limit(name, momentum=0.9):
    """Largest value of (learning rate x curvature) for which the method converges on f(w) = 1/2 a w^2.

    Each method turns into a linear recurrence on a quadratic; it converges exactly when all roots
    of the recurrence's characteristic polynomial lie inside the unit circle:

        gradient descent    w' = (1 - lr a) w                              lr a < 2
        momentum            z^2 - (1 + mu - lr a) z + mu = 0               lr a < 2 (1 + mu)
        Nesterov            z^2 - (1 + mu)(1 - lr a) z + mu (1 - lr a) = 0   lr a < 2 (1 + mu) / (1 + 2 mu)

    Momentum widens the range of usable learning rates; Nesterov's look-ahead narrows it again,
    below that of plain gradient descent when mu > 0.
    """
    if name in ("gd", "sgd"):
        return 2.0
    if name == "momentum":
        return 2.0 * (1.0 + momentum)
    if name == "nesterov":
        return 2.0 * (1.0 + momentum) / (1.0 + 2.0 * momentum)
    raise ValueError(f"unknown optimizer {name!r}")


OPTIMIZERS = {"gd": SGD, "sgd": SGD, "momentum": Momentum, "nesterov": Nesterov}


def make_optimizer(name, lr, momentum=0.9):
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}")
    return OPTIMIZERS[name](lr) if name in ("gd", "sgd") else OPTIMIZERS[name](lr, momentum)
