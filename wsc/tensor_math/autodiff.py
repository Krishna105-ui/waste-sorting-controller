"""A small reverse-mode automatic-differentiation engine on NumPy arrays.

An expression such as  loss = ((x @ W + b).tanh() ** 2).mean()  is recorded as a graph while it is
computed: every result remembers the tensors it was made from and a rule that turns the gradient of
the result into gradients of those inputs. `backward()` walks the graph from the result back to the
leaves in reverse topological order and applies the rules: this is the chain rule, mechanised.

It exists to show how frameworks compute gradients, and as an independent check of the hand-written
backpropagation in wsc.fundamentals (tests/test_tensor_math.py compares the two).
"""
from __future__ import annotations

import numpy as np


def _unbroadcast(grad, shape):
    """Sum `grad` over the axes that broadcasting added or stretched, so it has `shape` again."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, parents=(), op="leaf"):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.parents = tuple(parents)
        self.op = op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _wrap(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    # -------------------------------------------------------------- arithmetic
    def __add__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def backward():
            self.grad += _unbroadcast(out.grad * other.data, self.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.shape)
        out._backward = backward
        return out

    def __pow__(self, exponent):
        out = Tensor(self.data ** exponent, (self,), f"**{exponent}")

        def backward():
            self.grad += out.grad * exponent * self.data ** (exponent - 1)
        out._backward = backward
        return out

    def __matmul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._wrap(other) - self

    def __rtruediv__(self, other):
        return self._wrap(other) / self

    # ----------------------------------------------------------- element-wise
    def _unary(self, value, local_gradient, op):
        out = Tensor(value, (self,), op)

        def backward():
            self.grad += out.grad * local_gradient
        out._backward = backward
        return out

    def exp(self):
        value = np.exp(self.data)
        return self._unary(value, value, "exp")

    def log(self):
        return self._unary(np.log(self.data), 1.0 / self.data, "log")

    def tanh(self):
        value = np.tanh(self.data)
        return self._unary(value, 1.0 - value * value, "tanh")

    def sigmoid(self):
        value = 1.0 / (1.0 + np.exp(-self.data))
        return self._unary(value, value * (1.0 - value), "sigmoid")

    def relu(self):
        return self._unary(np.maximum(self.data, 0.0), (self.data > 0).astype(np.float64), "relu")

    # -------------------------------------------------------- shape and sums
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self.grad += np.broadcast_to(grad, self.shape)
        out._backward = backward
        return out

    def mean(self, axis=None, keepdims=False):
        count = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def backward():
            self.grad += out.grad.reshape(self.shape)
        out._backward = backward
        return out

    def log_softmax(self):
        """Row-wise log-softmax as one node (numerically stable)."""
        shifted = self.data - self.data.max(axis=1, keepdims=True)
        value = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        out = Tensor(value, (self,), "log_softmax")

        def backward():
            self.grad += out.grad - np.exp(value) * out.grad.sum(axis=1, keepdims=True)
        out._backward = backward
        return out

    # ---------------------------------------------------------------- backward
    def topological_order(self):
        order, seen = [], set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent in node.parents:
                visit(parent)
            order.append(node)
        visit(self)
        return order

    def backward(self):
        """Fill .grad of every tensor this scalar depends on with d(self)/d(tensor)."""
        if self.data.size != 1:
            raise ValueError("backward() starts from a scalar")
        order = self.topological_order()
        for node in order:
            node.grad = np.zeros_like(node.data)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()


def cross_entropy(logits, labels):
    """Mean softmax cross-entropy built from graph operations; `labels` are class indices."""
    onehot = np.zeros(logits.shape)
    onehot[np.arange(logits.shape[0]), labels] = 1.0
    return (logits.log_softmax() * onehot).sum() * (-1.0 / logits.shape[0])
