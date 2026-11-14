"""Tensor sandbox: worked examples of creation, reshaping, broadcasting and products.

`run_examples(images)` takes a batch of images, shape (N, H, W, 3), and returns one record per
example: what is computed, the shapes involved, and the outcome. Every example checks its
vectorised result against the same quantity computed the slow, explicit way, so the record is
only produced if the two agree.
"""
from __future__ import annotations

import numpy as np


def block_mean(images, factor):
    """Downsample (N, H, W, C) by averaging factor x factor pixel blocks, using only a reshape.

    Splitting each spatial axis into (blocks, factor) turns the image into a 6-D tensor in which
    every block has its own two axes; averaging over those two axes shrinks the image.
    """
    n, h, w, c = images.shape
    if h % factor or w % factor:
        raise ValueError(f"image size {h}x{w} is not divisible by {factor}")
    return images.reshape(n, h // factor, factor, w // factor, factor, c).mean(axis=(2, 4))


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def run_examples(images, seed=0):
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) < 4 or min(images.shape[1:3]) < 16:
        raise ValueError("expected at least 4 images of shape (H, W, 3) with H, W >= 16")
    rng = np.random.default_rng(seed)
    out = []

    def record(topic, title, code, shapes, result):
        out.append({"topic": topic, "title": title, "code": code, "shapes": shapes, "result": result})

    # ------------------------------------------------------------- creation
    zeros, eye, ramp = np.zeros((2, 3)), np.eye(3), np.arange(12, dtype=np.float64)
    noise = rng.normal(size=(4, 5))
    assert zeros.sum() == 0 and np.array_equal(eye @ eye, eye) and ramp[-1] == 11 and noise.shape == (4, 5)
    record("creation", "Tensors from constants, ranges and a seeded random generator",
           "np.zeros((2, 3)); np.eye(3); np.arange(12.0); rng.normal(size=(4, 5))",
           "(2, 3), (3, 3), (12,), (4, 5)", "ranks 2, 2, 1, 2; the random tensor repeats for the same seed")

    x = images.astype(np.float32) / 255.0
    n, h, w, c = x.shape
    assert x.dtype == np.float32 and 0.0 <= x.min() and x.max() <= 1.0
    record("creation", "A batch of images is a rank-4 tensor",
           "x = images.astype(np.float32) / 255", f"{images.shape} uint8 -> {x.shape} float32",
           f"axes: image, row, column, colour channel; values in [{x.min():.2f}, {x.max():.2f}]")

    # ------------------------------------------------------------- reshaping
    flat = x.reshape(n, -1)
    assert flat.shape == (n, h * w * c) and np.shares_memory(flat, x)
    assert np.array_equal(flat.reshape(n, h, w, c), x)
    assert flat[1, (5 * w + 7) * c + 2] == x[1, 5, 7, 2]
    record("reshaping", "Flatten every image into one row vector, and back",
           "flat = x.reshape(N, -1); x2 = flat.reshape(N, H, W, 3)", f"{x.shape} -> {flat.shape} -> {x.shape}",
           "no data is copied (the two share memory); element [row, col, ch] sits at index (row*W + col)*3 + ch")

    chw = x.transpose(0, 3, 1, 2)
    assert chw.shape == (n, c, h, w) and chw[2, 1, 4, 9] == x[2, 4, 9, 1]
    record("reshaping", "Move the colour axis: channels-last to channels-first",
           "x.transpose(0, 3, 1, 2)", f"{x.shape} -> {chw.shape}",
           "a transpose reorders axes (y[n, c, i, j] = x[n, i, j, c]); a reshape with the same target shape would scramble the pixels")

    factor = 4 if h % 4 == 0 and w % 4 == 0 else 2
    small = block_mean(x, factor)
    assert np.allclose(small[0, 1, 2], x[0, factor:2 * factor, 2 * factor:3 * factor].mean(axis=(0, 1)), atol=1e-6)
    record("reshaping", f"Downsample by averaging {factor}x{factor} blocks with a 6-D reshape",
           f"x.reshape(N, H//{factor}, {factor}, W//{factor}, {factor}, 3).mean(axis=(2, 4))",
           f"{x.shape} -> {(n, h // factor, factor, w // factor, factor, c)} -> {small.shape}",
           "each output pixel equals the mean of its block, computed without a loop")

    # ---------------------------------------------------------- broadcasting
    # The sums run in float64: adding a few hundred thousand float32 numbers one after another
    # loses digits, and the "centred" data would then not be centred (measured below).
    channel_mean = x.mean(axis=(0, 1, 2), dtype=np.float64)
    centred = x - channel_mean
    looped = x.astype(np.float64)
    for ch in range(c):
        looped[..., ch] -= channel_mean[ch]
    assert centred.shape == x.shape and np.allclose(centred, looped, atol=1e-12)
    assert np.allclose(centred.mean(axis=(0, 1, 2)), 0.0, atol=1e-9)
    float32_residual = float(np.abs((x - x.mean(axis=(0, 1, 2))).mean(axis=(0, 1, 2), dtype=np.float64)).max())
    record("broadcasting", "Subtract the mean colour from every pixel of every image",
           "x - x.mean(axis=(0, 1, 2), dtype=np.float64)", f"{x.shape} - {channel_mean.shape} -> {centred.shape}",
           f"shapes are aligned from the right, so the 3 means stretch over {n * h * w:,} pixels; mean colour was "
           f"({channel_mean[0]:.3f}, {channel_mean[1]:.3f}, {channel_mean[2]:.3f}), afterwards 0. "
           f"With the mean accumulated in float32 instead, the result misses 0 by {float32_residual:.1e}")

    image_mean = x.mean(axis=(1, 2, 3), keepdims=True, dtype=np.float64)
    image_std = x.std(axis=(1, 2, 3), keepdims=True, dtype=np.float64)
    standard = (x - image_mean) / image_std
    assert image_mean.shape == (n, 1, 1, 1) and np.allclose(standard[3].std(), 1.0, atol=1e-9)
    record("broadcasting", "Standardise each image with its own mean and standard deviation",
           "(x - x.mean(axis=(1, 2, 3), keepdims=True, dtype=np.float64)) / x.std(axis=(1, 2, 3), keepdims=True, "
           "dtype=np.float64)",
           f"{x.shape} with {image_mean.shape} -> {standard.shape}",
           "keepdims leaves axes of length 1, which broadcast along rows, columns and channels")

    # ------------------------------------------------------- inner products
    a, b = flat[0].astype(np.float64), flat[1].astype(np.float64)
    slow = 0.0
    for u_i, v_i in zip(a, b):
        slow += u_i * v_i
    assert np.isclose(np.dot(a, b), slow, rtol=1e-10)
    cos = cosine_similarity(a - a.mean(), b - b.mean())
    assert -1.0 <= cos <= 1.0 and np.isclose(np.dot(a, a), np.linalg.norm(a) ** 2)
    record("inner product", "Inner product of two flattened images, and their cosine similarity",
           "np.dot(a, b);  np.dot(a, b) / (norm(a) * norm(b))", f"{a.shape} . {b.shape} -> scalar",
           f"dot = {np.dot(a, b):.2f} (equals the element-by-element sum); a.a = |a|^2; "
           f"cosine similarity of the centred images = {cos:.3f}")

    outer = np.outer(a[:6], b[:4])
    assert outer.shape == (6, 4) and outer[2, 3] == a[2] * b[3] and np.linalg.matrix_rank(outer) == 1
    record("outer product", "Outer product of two vectors is a rank-1 matrix",
           "np.outer(u, v)", "(6,) x (4,) -> (6, 4)",
           "entry [i, j] = u[i] * v[j]; every row is a multiple of v, so the rank is 1 "
           "(an SVD is a sum of such matrices)")

    # -------------------------------------------------------- matrix product
    features = flat[:4, :6].astype(np.float64)
    weights = rng.normal(size=(6, 3))
    product = features @ weights
    slow = np.zeros((4, 3))
    for i in range(4):
        for j in range(3):
            for k in range(6):
                slow[i, j] += features[i, k] * weights[k, j]
    assert np.allclose(product, slow)
    record("matrix product", "A batch through one dense layer is a matrix product",
           "features @ weights", "(4, 6) @ (6, 3) -> (4, 3)",
           "row i of the result holds the inner products of sample i with the 3 weight columns; "
           "equal to the triple loop")

    centred_flat = flat[:4].astype(np.float64) - flat[:4].mean(axis=1, keepdims=True)
    gram = np.einsum("nd,md->nm", centred_flat, centred_flat)
    assert np.allclose(gram, centred_flat @ centred_flat.T) and np.allclose(gram, gram.T)
    record("matrix product", "All pairwise inner products at once (Gram matrix) with einsum",
           "np.einsum('nd,md->nm', X, X)", f"{centred_flat.shape} -> {gram.shape}",
           "the index d appears twice on the left and not on the right, so it is summed; "
           "the result is symmetric and equals X @ X.T")

    # ------------------------------------------------------------ reductions
    mean_colour = x.mean(axis=(1, 2), dtype=np.float64)
    assert mean_colour.shape == (n, c)
    assert np.isclose(mean_colour[2, 1], x[2, :, :, 1].mean(dtype=np.float64), atol=1e-12)
    record("reduction", "Mean colour of every image: reduce over rows and columns only",
           "x.mean(axis=(1, 2), dtype=np.float64)", f"{x.shape} -> {mean_colour.shape}",
           "the axes named in `axis` disappear; the image and channel axes remain")
    return out
