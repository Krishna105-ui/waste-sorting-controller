"""Numerical gradient checking: compare backpropagation with central finite differences."""
from __future__ import annotations

import numpy as np


def numerical_gradient(f, x, eps=1e-5):
    """Central-difference gradient of the scalar function f() with respect to the array x.

    f takes no argument: it must read x itself, because x is perturbed in place, one element at a
    time:  dL/dx_i ~ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps).  The error of this estimate is
    O(eps^2) from truncation plus O(machine epsilon / eps) from rounding, so in double precision
    it is smallest for eps around 1e-5 (the cube root of the machine epsilon); the stage
    `fundamentals` plots this trade-off.
    """
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        original = x[i]
        x[i] = original + eps
        plus = f()
        x[i] = original - eps
        minus = f()
        x[i] = original
        grad[i] = (plus - minus) / (2.0 * eps)
        it.iternext()
    return grad


def relative_error(a, b):
    """||a - b|| / (||a|| + ||b||) with Euclidean norms: scale-free, 0 for identical arrays.

    The norm of the whole array is used rather than an element-by-element ratio. A finite
    difference carries an absolute rounding error of about 1e-11 here, which is a large *relative*
    error for a gradient element that happens to be nearly zero, although nothing is wrong with it.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-300))


def check_mlp_gradients(model, evaluate, eps=1e-5):
    """Relative error between backpropagation and finite differences for every parameter array.

    `evaluate(backward)` must run a forward pass and return the scalar loss; when `backward` is
    true it must also backpropagate, so that model.gradients() holds the analytic gradient of that
    same loss. Returns a list of rows, one per parameter array.
    """
    def loss_only():
        return evaluate(False)

    evaluate(True)                            # fills model.gradients() by backpropagation
    analytic = [g.copy() for g in model.gradients()]
    rows = []
    for index, (param, grad) in enumerate(zip(model.parameters(), analytic)):
        numeric = numerical_gradient(loss_only, param, eps)
        rows.append({"layer": index // 2 + 1, "parameter": "weights" if index % 2 == 0 else "biases",
                     "elements": int(param.size), "relative_error": relative_error(grad, numeric),
                     "max_abs_difference": float(np.max(np.abs(grad - numeric))),
                     "max_abs_gradient": float(np.max(np.abs(grad)))})
    return rows
