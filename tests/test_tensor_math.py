"""Tensor sandbox, expression graph and SVD (wsc.tensor_math)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsc.fundamentals.gradcheck import numerical_gradient, relative_error  # noqa: E402
from wsc.fundamentals.mlp import MLP  # noqa: E402
from wsc.fundamentals.training import loss_and_backward  # noqa: E402
from wsc.tensor_math.autodiff import Tensor, cross_entropy  # noqa: E402
from wsc.tensor_math.sandbox import block_mean, cosine_similarity, run_examples  # noqa: E402
from wsc.tensor_math.svd import PCA, jacobi_svd, rank_k  # noqa: E402


class SandboxTest(unittest.TestCase):
    def test_every_worked_example_passes_its_own_check(self):
        images = np.random.default_rng(0).integers(0, 256, (6, 32, 48, 3), dtype=np.uint8)
        records = run_examples(images)
        topics = {r["topic"] for r in records}
        self.assertTrue({"creation", "reshaping", "broadcasting", "inner product", "matrix product"} <= topics)
        self.assertGreaterEqual(len(records), 10)

    def test_block_mean(self):
        x = np.arange(2 * 4 * 6 * 1, dtype=np.float64).reshape(2, 4, 6, 1)
        small = block_mean(x, 2)
        self.assertEqual(small.shape, (2, 2, 3, 1))
        self.assertEqual(small[0, 0, 0, 0], np.mean([0, 1, 6, 7]))
        self.assertEqual(small[1, 1, 2, 0], np.mean([24 + 16, 24 + 17, 24 + 22, 24 + 23]))
        with self.assertRaises(ValueError):
            block_mean(x, 4)

    def test_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 2.0])), 0.0)
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 2.0]), np.array([-2.0, -4.0])), -1.0)


class AutodiffTest(unittest.TestCase):
    def assert_gradients(self, build, *arrays, tol=1e-7):
        """`build` maps Tensors to a scalar Tensor; compare its gradients with finite differences."""
        tensors = [Tensor(a) for a in arrays]
        out = build(*tensors)
        out.backward()
        for i, (t, a) in enumerate(zip(tensors, arrays)):
            numeric = numerical_gradient(lambda: float(build(*[Tensor(v) for v in arrays]).data), a)
            self.assertLess(relative_error(t.grad, numeric), tol, f"input {i}")

    def test_scalar_expression_by_hand(self):
        # f = (x * y + x)^2 at x = 2, y = 3:  f = 64, df/dx = 2 * 8 * (y + 1) = 64, df/dy = 2 * 8 * x = 32
        x, y = Tensor(2.0), Tensor(3.0)
        f = (x * y + x) ** 2
        f.backward()
        self.assertEqual(float(f.data), 64.0)
        self.assertEqual(float(x.grad), 64.0)
        self.assertEqual(float(y.grad), 32.0)

    def test_a_tensor_used_twice_accumulates_both_paths(self):
        x = Tensor(3.0)
        f = x * x + x          # df/dx = 2x + 1
        f.backward()
        self.assertEqual(float(x.grad), 7.0)

    def test_elementwise_operations(self):
        rng = np.random.default_rng(0)
        a, b = rng.uniform(0.5, 2.0, (3, 4)), rng.uniform(0.5, 2.0, (3, 4))
        self.assert_gradients(lambda x, y: ((x * y - x / y + 2.0 - y) ** 3).sum(), a, b)
        self.assert_gradients(lambda x, y: (x.exp() * y.log() + x.tanh() - y.sigmoid()).mean(), a, b)
        self.assert_gradients(lambda x: (x - 1.2).relu().sum(), a)
        self.assert_gradients(lambda x: (1.0 / x + (3.0 - x)).sum(), a)

    def test_broadcasting_matmul_reshape_and_axis_sums(self):
        rng = np.random.default_rng(1)
        x, w, b = rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4,))
        self.assert_gradients(lambda x_, w_, b_: ((x_ @ w_ + b_).tanh() ** 2).mean(), x, w, b)
        self.assert_gradients(lambda x_: (x_.sum(axis=1, keepdims=True) * x_).sum(), x)
        self.assert_gradients(lambda x_: (x_.mean(axis=0) * x_.reshape(3, 5).sum(axis=1)).sum(), x)
        col = rng.normal(size=(5, 1))
        self.assert_gradients(lambda x_, c_: (x_ * c_).sum(), x, col)

    def test_backward_needs_a_scalar(self):
        with self.assertRaises(ValueError):
            Tensor(np.ones(3)).backward()

    def test_graph_gradients_equal_the_hand_written_backpropagation(self):
        """Three independent routes to the same gradient: backprop, the graph, finite differences."""
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(10, 6)), rng.integers(0, 3, 10)
        model = MLP([6, 5, 4, 3], "tanh", init="xavier", seed=3)
        loss_hand = loss_and_backward(model, x, y)
        params = [Tensor(p) for p in model.parameters()]
        h = Tensor(x)
        for i in range(0, len(params), 2):
            h = h @ params[i] + params[i + 1]
            if i < len(params) - 2:
                h = h.tanh()
        loss_graph = cross_entropy(h, y)
        loss_graph.backward()
        self.assertAlmostEqual(float(loss_graph.data), loss_hand, places=12)
        for hand, node in zip(model.gradients(), params):
            np.testing.assert_allclose(node.grad, hand, atol=1e-12)
        numeric = numerical_gradient(lambda: loss_and_backward(model, x, y, backward=False), model.layers[0].W)
        self.assertLess(relative_error(params[0].grad, numeric), 1e-6)


class SvdTest(unittest.TestCase):
    def test_jacobi_svd_agrees_with_lapack(self):
        rng = np.random.default_rng(0)
        for shape in ((8, 5), (5, 8), (12, 12), (30, 7)):
            with self.subTest(shape=shape):
                a = rng.normal(size=shape)
                u, s, vt = jacobi_svd(a)
                k = min(shape)
                np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), atol=1e-10)
                np.testing.assert_allclose((u * s) @ vt, a, atol=1e-10)
                np.testing.assert_allclose(u.T @ u, np.eye(k), atol=1e-10)
                np.testing.assert_allclose(vt @ vt.T, np.eye(k), atol=1e-10)
                self.assertTrue(np.all(np.diff(s) <= 0))

    def test_jacobi_svd_of_a_rank_deficient_matrix(self):
        rng = np.random.default_rng(1)
        a = np.outer(rng.normal(size=9), rng.normal(size=6)) + np.outer(rng.normal(size=9), rng.normal(size=6))
        u, s, vt = jacobi_svd(a)
        self.assertTrue(np.all(s[2:] < 1e-10))
        np.testing.assert_allclose((u * s) @ vt, a, atol=1e-10)

    def test_rank_k_error_is_the_discarded_energy(self):
        """Eckart-Young: ||A - A_k||_F^2 = sum of the squared singular values beyond k."""
        a = np.random.default_rng(2).normal(size=(20, 10))
        u, s, vt = jacobi_svd(a)
        for k in (1, 3, 7, 10):
            self.assertAlmostEqual(float(np.sum((a - rank_k(u, s, vt, k)) ** 2)), float(np.sum(s[k:] ** 2)), places=9)

    def test_pca(self):
        rng = np.random.default_rng(3)
        # 3 strong directions in 12 dimensions, plus a little noise, with a non-zero mean.
        x = rng.normal(size=(300, 3)) @ rng.normal(size=(3, 12)) * 3.0 + 0.05 * rng.normal(size=(300, 12)) + 5.0
        pca = PCA().fit(x)
        np.testing.assert_allclose(pca.components @ pca.components.T, np.eye(12), atol=1e-10)
        self.assertAlmostEqual(float(pca.explained_variance_ratio.sum()), 1.0)
        self.assertGreater(float(pca.explained_variance_ratio[:3].sum()), 0.99)
        z = pca.transform(x, 3, whiten=True)
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.cov(z.T), np.eye(3), atol=1e-10)      # whitened: unit variance, uncorrelated
        np.testing.assert_allclose(pca.inverse_transform(z, whiten=True), pca.reconstruct(x, 3), atol=1e-10)
        errors = [float(np.sum((x - pca.reconstruct(x, k)) ** 2)) for k in range(1, 13)]
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(errors, errors[1:])))
        for k in (2, 5):
            self.assertAlmostEqual(errors[k - 1], float(np.sum(pca.singular_values[k:] ** 2)), places=6)
        self.assertLess(errors[-1], 1e-15 * x.size * 100)


if __name__ == "__main__":
    unittest.main()
