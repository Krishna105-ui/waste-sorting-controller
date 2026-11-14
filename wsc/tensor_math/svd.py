"""Singular value decomposition: a hand-written algorithm, and PCA built on the SVD.

Every real matrix factors as A = U diag(s) V^T with orthonormal columns in U and V and
s_1 >= s_2 >= ... >= 0. Keeping only the k largest singular values gives the best rank-k
approximation of A in the least-squares sense (Eckart-Young), and the squared error of that
approximation is exactly the sum of the discarded s_i^2. That is what makes the SVD a tool for
compression and for choosing features.

`jacobi_svd` is written out here to show how an SVD can be computed. For the 15,225 x 3,072 crop
matrix the project calls LAPACK through `numpy.linalg.svd`, which is the same decomposition
computed by a faster algorithm; the test suite checks that the two agree.
"""
from __future__ import annotations

import numpy as np


def jacobi_svd(a, tol=1e-13, max_sweeps=60):
    """Thin SVD by one-sided Jacobi rotations (Hestenes). Returns U (m x n), s (n), Vt (n x n).

    The idea: rotate pairs of columns of A until all columns are orthogonal to each other. The
    rotations, multiplied together, are V; the lengths of the final columns are the singular
    values; the columns divided by their lengths are U. For m < n the transpose is decomposed.
    """
    a = np.array(a, dtype=np.float64)
    if a.shape[0] < a.shape[1]:
        u, s, vt = jacobi_svd(a.T, tol, max_sweeps)
        return vt.T, s, u.T
    n = a.shape[1]
    u, v = a.copy(), np.eye(n)
    for _ in range(max_sweeps):
        largest = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                alpha, beta, gamma = u[:, p] @ u[:, p], u[:, q] @ u[:, q], u[:, p] @ u[:, q]
                scale = np.sqrt(alpha * beta)
                if scale == 0.0 or abs(gamma) <= tol * scale:
                    continue
                largest = max(largest, abs(gamma) / scale)
                # Rotation angle that makes columns p and q orthogonal.
                zeta = (beta - alpha) / (2.0 * gamma)
                t = (1.0 if zeta >= 0 else -1.0) / (abs(zeta) + np.sqrt(1.0 + zeta * zeta))
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = c * t
                for m in (u, v):
                    col_p = m[:, p].copy()
                    m[:, p] = c * col_p - s * m[:, q]
                    m[:, q] = s * col_p + c * m[:, q]
        if largest <= tol:
            break
    singular = np.linalg.norm(u, axis=0)
    order = np.argsort(-singular)
    singular, u, v = singular[order], u[:, order], v[:, order]
    nonzero = singular > 0
    u[:, nonzero] /= singular[nonzero]
    return u, singular, v.T


def rank_k(u, s, vt, k):
    """Best rank-k approximation  U_k diag(s_k) V_k^T."""
    return (u[:, :k] * s[:k]) @ vt[:k]


class PCA:
    """Principal component analysis through the SVD of the centred data matrix.

    fit:        X - mean = U diag(s) V^T        the rows of V^T are the principal directions
    transform:  Z = (X - mean) V_k              k numbers per sample instead of n_features
    whitening divides component i by its standard deviation s_i / sqrt(N - 1).
    """

    def __init__(self):
        self.mean = self.components = self.singular_values = None
        self.n_samples = 0

    def fit(self, x):
        self.n_samples = x.shape[0]
        self.mean = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.singular_values, self.components = s, vt
        return self

    @property
    def explained_variance_ratio(self):
        energy = self.singular_values.astype(np.float64) ** 2
        return energy / energy.sum()

    def component_std(self, k):
        return self.singular_values[:k] / np.sqrt(self.n_samples - 1)

    def transform(self, x, k, whiten=False):
        z = (x - self.mean) @ self.components[:k].T
        return z / self.component_std(k) if whiten else z

    def inverse_transform(self, z, whiten=False):
        k = z.shape[1]
        if whiten:
            z = z * self.component_std(k)
        return z @ self.components[:k] + self.mean

    def reconstruct(self, x, k):
        return self.inverse_transform(self.transform(x, k))

    def save(self, path, k):
        np.savez(path, mean=self.mean, components=self.components[:k],
                 singular_values=self.singular_values[:k], n_samples=self.n_samples)

    @classmethod
    def load(cls, path):
        pca = cls()
        with np.load(path) as data:
            pca.mean, pca.components = data["mean"], data["components"]
            pca.singular_values, pca.n_samples = data["singular_values"], int(data["n_samples"])
        return pca
