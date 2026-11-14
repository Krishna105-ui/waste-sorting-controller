"""A multilayer perceptron with hand-written forward pass and backpropagation.

Notation for one dense layer with input x (N samples in rows), weights W and bias b:

    forward    z = x W + b          a = f(z)
    backward   dL/dz = dL/da * f'(z)
               dL/dW = x^T dL/dz    dL/db = sum_n dL/dz_n    dL/dx = dL/dz W^T

The backward pass is the chain rule applied layer by layer, from the loss to the input.
"""
from __future__ import annotations

import numpy as np

from .activations import ACTIVATIONS, softmax

INITIALIZERS = ("zeros", "normal", "xavier", "he")


def init_weights(n_in, n_out, method, rng, dtype=np.float64):
    """Initial weight matrix of shape (n_in, n_out)."""
    if method == "zeros":
        w = np.zeros((n_in, n_out))
    elif method == "normal":          # small random numbers, the same scale for every layer
        w = rng.normal(0.0, 0.01, (n_in, n_out))
    elif method == "xavier":          # Glorot: keeps the variance for tanh / sigmoid layers
        limit = np.sqrt(6.0 / (n_in + n_out))
        w = rng.uniform(-limit, limit, (n_in, n_out))
    elif method == "he":              # He: keeps the variance for ReLU layers
        w = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))
    else:
        raise ValueError(f"unknown initializer {method!r}; choose from {INITIALIZERS}")
    return w.astype(dtype)


class Dense:
    """Fully connected layer a = f(x W + b)."""

    def __init__(self, n_in, n_out, activation, rng, init="he", dtype=np.float64):
        self.activation = activation
        self.f, self.df = ACTIVATIONS[activation]
        self.W = init_weights(n_in, n_out, init, rng, dtype)
        self.b = np.zeros(n_out, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = self.z = self.a = None

    def forward(self, x):
        self.x = x
        self.z = x @ self.W + self.b
        self.a = self.f(self.z)
        return self.a

    def backward(self, grad_a):
        """Takes dL/da, stores dL/dW and dL/db, returns dL/dx."""
        grad_z = grad_a * self.df(self.z, self.a)
        self.dW = self.x.T @ grad_z
        self.db = grad_z.sum(axis=0)
        return grad_z @ self.W.T


class MLP:
    """Feed-forward network. `sizes` lists the layer widths, input first: [64, 128, 64, 8]."""

    def __init__(self, sizes, hidden_activation="relu", output_activation="identity", init="he", seed=0,
                 dtype=np.float64):
        self.sizes = [int(s) for s in sizes]
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.init = init
        self.dtype = np.dtype(dtype)
        rng = np.random.default_rng(seed)
        last = len(self.sizes) - 2
        self.layers = [
            Dense(n_in, n_out, output_activation if i == last else hidden_activation, rng, init, dtype)
            for i, (n_in, n_out) in enumerate(zip(self.sizes[:-1], self.sizes[1:]))
        ]

    # ------------------------------------------------------------------ passes
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_out):
        """Backpropagate dL/d(output) through all layers; returns dL/d(input)."""
        for layer in reversed(self.layers):
            grad_out = layer.backward(grad_out)
        return grad_out

    def add_weight_decay(self, weight_decay):
        """L2 penalty 1/2 * wd * sum(W^2) on the weights (not the biases): adds wd * W to dW."""
        penalty = 0.0
        for layer in self.layers:
            penalty += 0.5 * weight_decay * float(np.sum(layer.W * layer.W))
            layer.dW += weight_decay * layer.W
        return penalty

    # ------------------------------------------------------------- parameters
    def parameters(self):
        return [p for layer in self.layers for p in (layer.W, layer.b)]

    def gradients(self):
        return [g for layer in self.layers for g in (layer.dW, layer.db)]

    def n_parameters(self):
        return int(sum(p.size for p in self.parameters()))

    def parameter_table(self):
        """One row per layer: shapes and counts (parameters are what training changes)."""
        return [{"layer": i + 1, "activation": layer.activation, "weights": f"{layer.W.shape[0]} x {layer.W.shape[1]}",
                 "biases": layer.b.size, "parameters": layer.W.size + layer.b.size}
                for i, layer in enumerate(self.layers)]

    def get_state(self):
        return [p.copy() for p in self.parameters()]

    def set_state(self, state):
        for p, s in zip(self.parameters(), state):
            p[...] = s

    # --------------------------------------------------------------- inference
    def predict_proba(self, x):
        """Class probabilities; expects the output layer to produce logits (identity activation)."""
        return softmax(self.forward(x))

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    # ----------------------------------------------------------------- storage
    def save(self, path):
        arrays = {f"p{i}": p for i, p in enumerate(self.parameters())}
        np.savez(path, sizes=np.array(self.sizes), hidden_activation=self.hidden_activation,
                 output_activation=self.output_activation, init=self.init, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["sizes"].tolist(), str(data["hidden_activation"]), str(data["output_activation"]),
                        str(data["init"]), dtype=data["p0"].dtype)
            model.set_state([data[f"p{i}"] for i in range(2 * len(model.layers))])
        return model
