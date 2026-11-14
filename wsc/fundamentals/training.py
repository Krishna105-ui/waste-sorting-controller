"""Minibatch training loop for an MLP classifier (softmax cross-entropy)."""
from __future__ import annotations

import numpy as np

from .losses import softmax_cross_entropy


def loss_and_backward(model, x, y, class_weights=None, weight_decay=0.0, backward=True):
    """One forward pass (and, if asked, one backward pass). Returns the loss including the L2 term."""
    logits = model.forward(x)
    loss, grad = softmax_cross_entropy(logits, y, class_weights)
    if backward:
        model.backward(grad)
    if weight_decay:
        if backward:
            loss += model.add_weight_decay(weight_decay)
        else:
            loss += sum(0.5 * weight_decay * float(np.sum(layer.W * layer.W)) for layer in model.layers)
    return loss


def minibatches(n, batch_size, rng):
    """Shuffled index batches covering range(n) once."""
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def balanced_class_weights(labels, n_classes):
    """w_c = N / (C * n_c): every class contributes the same total weight to the loss."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes)
    present = counts > 0
    weights[present] = len(labels) / (present.sum() * counts[present])
    return weights


def fit_regression(model, x, t, optimizer, epochs, batch_size, seed):
    """Train `model` in place on real-valued targets with the squared-error loss.

    Returns the loss over the whole training set after every epoch.
    """
    from .losses import mean_squared_error

    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        for idx in minibatches(len(x), batch_size, rng):
            _, grad = mean_squared_error(model.forward(x[idx]), t[idx])
            model.backward(grad)
            optimizer.step(model.parameters(), model.gradients())
        losses.append(mean_squared_error(model.forward(x), t)[0])
    return losses


def layer_statistics(model, x, y, class_weights=None):
    """Signal and gradient size in every layer for one batch: how well a network is conditioned.

    Returns one row per layer with the standard deviation of its outputs and the mean absolute
    gradient of the loss with respect to its weights.
    """
    loss_and_backward(model, x, y, class_weights)
    return [{"layer": i + 1, "activation": layer.activation, "units": int(layer.b.size),
             "output_std": float(layer.a.std()), "mean_abs_weight_gradient": float(np.abs(layer.dW).mean())}
            for i, layer in enumerate(model.layers)]


def fit(model, x, y, optimizer, epochs, batch_size, seed, class_weights=None, weight_decay=0.0, on_epoch=None):
    """Train `model` in place. Returns one history row per epoch.

    `on_epoch(epoch, row)` is called after every epoch and may add entries (validation metrics) to
    the row. The order of the minibatches depends only on `seed`.
    """
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        total, seen = 0.0, 0
        for idx in minibatches(len(x), batch_size, rng):
            loss = loss_and_backward(model, x[idx], y[idx], class_weights, weight_decay)
            optimizer.step(model.parameters(), model.gradients())
            total += loss * len(idx)
            seen += len(idx)
        row = {"epoch": epoch, "train_loss_running": total / seen}
        if on_epoch is not None:
            on_epoch(epoch, row)
        history.append(row)
    return history
