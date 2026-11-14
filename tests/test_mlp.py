"""The hand-written MLP: gradient checks, optimizers, learning (wsc.fundamentals)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsc.fundamentals import activations as act  # noqa: E402
from wsc.fundamentals.gradcheck import check_mlp_gradients, numerical_gradient, relative_error  # noqa: E402
from wsc.fundamentals.losses import (binary_cross_entropy_with_logits, mean_squared_error,  # noqa: E402
                                     softmax_cross_entropy)
from wsc.fundamentals.mlp import MLP, init_weights  # noqa: E402
from wsc.fundamentals.optimizers import SGD, Momentum, Nesterov, make_optimizer  # noqa: E402
from wsc.fundamentals.training import balanced_class_weights, fit, loss_and_backward  # noqa: E402

TOLERANCE = 1e-6  # required agreement between backpropagation and finite differences


def toy_batch(seed=0, n=12, d=5, classes=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, classes, n)


class ActivationTest(unittest.TestCase):
    def test_derivatives_match_finite_differences(self):
        z = np.array([[-2.3, -0.4, 0.3, 1.7, 4.0]])
        for name in ("sigmoid", "tanh", "relu", "identity"):
            f, df = act.ACTIVATIONS[name]
            numeric = (f(z + 1e-6) - f(z - 1e-6)) / 2e-6
            np.testing.assert_allclose(df(z, f(z)), numeric, atol=1e-8, err_msg=name)

    def test_sigmoid_and_softmax_survive_extreme_inputs(self):
        s = act.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
        p = act.softmax(np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 0.0]]))
        self.assertTrue(np.all(np.isfinite(p)))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_allclose(p[1], [0.0, 0.5, 0.5])
        np.testing.assert_allclose(np.exp(act.log_softmax(np.array([[0.2, -1.0, 3.0]]))), act.softmax(np.array([[0.2, -1.0, 3.0]])))


class LossTest(unittest.TestCase):
    def test_values_computed_by_hand(self):
        loss, _ = mean_squared_error(np.array([[1.0, 2.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 2.0]]))
        self.assertAlmostEqual(loss, 0.5 * (1 + 4 + 0 + 4) / 2)
        loss, _ = softmax_cross_entropy(np.zeros((3, 4)), np.array([0, 1, 3]))
        self.assertAlmostEqual(loss, np.log(4.0))           # uniform prediction over 4 classes
        loss, _ = binary_cross_entropy_with_logits(np.zeros(5), np.array([0.0, 1.0, 1.0, 0.0, 1.0]))
        self.assertAlmostEqual(loss, np.log(2.0))

    def test_loss_gradients_match_finite_differences(self):
        rng = np.random.default_rng(3)
        logits, labels = rng.normal(size=(6, 4)), rng.integers(0, 4, 6)
        weights = np.array([0.5, 2.0, 1.0, 3.0])
        target = rng.normal(size=(6, 4))
        binary = rng.integers(0, 2, 6).astype(float)
        z = rng.normal(size=6)
        cases = [
            (lambda: softmax_cross_entropy(logits, labels), logits),
            (lambda: softmax_cross_entropy(logits, labels, weights), logits),
            (lambda: mean_squared_error(logits, target), logits),
            (lambda: binary_cross_entropy_with_logits(z, binary), z),
        ]
        for i, (loss_fn, variable) in enumerate(cases):
            numeric = numerical_gradient(lambda: loss_fn()[0], variable)
            self.assertLess(relative_error(loss_fn()[1], numeric), 1e-7, f"case {i}")

    def test_weighted_cross_entropy_is_a_weighted_mean(self):
        logits, labels = np.random.default_rng(0).normal(size=(5, 3)), np.array([0, 0, 1, 2, 2])
        w = np.array([1.0, 4.0, 0.5])
        per_sample = -act.log_softmax(logits)[np.arange(5), labels]
        loss, _ = softmax_cross_entropy(logits, labels, w)
        self.assertAlmostEqual(loss, float((w[labels] * per_sample).sum() / w[labels].sum()))


class BackpropagationTest(unittest.TestCase):
    def check(self, model, x, y, class_weights=None, weight_decay=0.0):
        rows = check_mlp_gradients(model, lambda backward: loss_and_backward(
            model, x, y, class_weights, weight_decay, backward=backward))
        for row in rows:
            self.assertLess(row["relative_error"], TOLERANCE, row)
            self.assertGreater(row["max_abs_gradient"], 0.0, f"gradient is identically zero: {row}")
        return max(r["relative_error"] for r in rows)

    def test_gradient_check_for_every_hidden_activation(self):
        x, y = toy_batch()
        for activation in ("sigmoid", "tanh", "relu"):
            with self.subTest(activation=activation):
                self.check(MLP([5, 7, 6, 4], activation, init="xavier", seed=1), x, y)

    def test_gradient_check_with_class_weights_and_weight_decay(self):
        x, y = toy_batch(seed=2)
        self.check(MLP([5, 8, 4], "tanh", init="xavier", seed=4), x, y,
                   class_weights=np.array([0.3, 1.0, 2.5, 4.0]), weight_decay=0.01)

    def test_gradient_check_for_regression_with_squared_error(self):
        rng = np.random.default_rng(5)
        x, t = rng.normal(size=(9, 3)), rng.normal(size=(9, 2))
        model = MLP([3, 6, 2], "tanh", "identity", init="xavier", seed=6)

        def evaluate(backward):
            loss, grad = mean_squared_error(model.forward(x), t)
            if backward:
                model.backward(grad)
            return loss
        for row in check_mlp_gradients(model, evaluate):
            self.assertLess(row["relative_error"], TOLERANCE, row)

    def test_gradient_with_respect_to_the_input(self):
        x, y = toy_batch(seed=7)
        model = MLP([5, 6, 4], "tanh", init="xavier", seed=8)
        logits = model.forward(x)
        _, grad = softmax_cross_entropy(logits, y)
        analytic = model.backward(grad)
        numeric = numerical_gradient(lambda: softmax_cross_entropy(model.forward(x), y)[0], x)
        self.assertLess(relative_error(analytic, numeric), TOLERANCE)

    def test_batch_gradient_is_the_mean_of_the_per_sample_gradients(self):
        x, y = toy_batch(seed=9)
        model = MLP([5, 6, 4], "relu", seed=10)
        loss_and_backward(model, x, y)
        batch = [g.copy() for g in model.gradients()]
        mean = [np.zeros_like(g) for g in batch]
        for i in range(len(x)):
            loss_and_backward(model, x[i:i + 1], y[i:i + 1])
            for m, g in zip(mean, model.gradients()):
                m += g / len(x)
        for b, m in zip(batch, mean):
            np.testing.assert_allclose(b, m, atol=1e-12)

    def test_parameter_count(self):
        model = MLP([64, 128, 64, 8])
        self.assertEqual(model.n_parameters(), 64 * 128 + 128 + 128 * 64 + 64 + 64 * 8 + 8)
        self.assertEqual(sum(r["parameters"] for r in model.parameter_table()), model.n_parameters())


class InitializerTest(unittest.TestCase):
    def test_scales(self):
        rng = np.random.default_rng(0)
        self.assertEqual(float(np.abs(init_weights(50, 40, "zeros", rng)).max()), 0.0)
        self.assertAlmostEqual(float(init_weights(400, 300, "normal", rng).std()), 0.01, places=3)
        self.assertAlmostEqual(float(init_weights(400, 300, "he", rng).std()), np.sqrt(2 / 400), places=3)
        xavier = init_weights(400, 300, "xavier", rng)
        self.assertLessEqual(float(np.abs(xavier).max()), np.sqrt(6 / 700))
        self.assertAlmostEqual(float(xavier.var()), 2 / 700, places=4)
        with self.assertRaises(ValueError):
            init_weights(3, 3, "unknown", rng)


class OptimizerTest(unittest.TestCase):
    def test_update_rules_on_one_parameter(self):
        g = [np.array([2.0])]
        w = [np.array([1.0])]
        SGD(0.1).step(w, g)
        np.testing.assert_allclose(w[0], [0.8])

        w, opt = [np.array([1.0])], Momentum(0.1, 0.9)
        opt.step(w, g)                                   # v = -0.2            w = 0.8
        opt.step(w, g)                                   # v = -0.18 - 0.2     w = 0.42
        np.testing.assert_allclose(w[0], [0.42])

        w, opt = [np.array([1.0])], Nesterov(0.1, 0.9)
        opt.step(w, g)                                   # v = -0.2    w = 1 + 1.9 * (-0.2)            = 0.62
        opt.step(w, g)                                   # v = -0.38   w = 0.62 + 0.18 + 1.9 * (-0.38) = 0.078
        np.testing.assert_allclose(w[0], [0.078])

    def test_nesterov_equals_the_look_ahead_formulation(self):
        """Textbook NAG on f(w) = 1/2 a w^2 against the reformulated update used in the code."""
        a, lr, mu = np.array([1.0, 10.0]), 0.05, 0.9
        w_text, v_text = np.array([1.0, 1.0]), np.zeros(2)
        stored, opt = [np.array([1.0, 1.0])], Nesterov(lr, mu)
        for _ in range(25):
            v_text = mu * v_text - lr * a * (w_text + mu * v_text)     # gradient at the look-ahead point
            w_text = w_text + v_text
            opt.step(stored, [a * stored[0]])                          # stored parameter = look-ahead point
            np.testing.assert_allclose(stored[0], w_text + mu * v_text, atol=1e-12)

    def test_stability_limits_on_a_quadratic(self):
        """Just inside the limit every method converges; just outside it diverges."""
        from wsc.fundamentals.optimizers import stability_limit
        self.assertAlmostEqual(stability_limit("gd"), 2.0)
        self.assertAlmostEqual(stability_limit("momentum", 0.9), 3.8)
        self.assertAlmostEqual(stability_limit("nesterov", 0.9), 3.8 / 2.8)
        curvature = 50.0
        for name in ("sgd", "momentum", "nesterov"):
            for factor, converges in ((0.97, True), (1.03, False)):
                lr = factor * stability_limit(name, 0.9) / curvature
                w, opt = [np.array([1.0])], make_optimizer(name, lr, 0.9)
                for _ in range(600):
                    opt.step(w, [curvature * w[0]])
                self.assertEqual(bool(abs(w[0][0]) < 1.0), converges, f"{name} at {factor} of its limit")
        with self.assertRaises(ValueError):
            stability_limit("adam")

    def test_all_optimizers_minimise_a_quadratic(self):
        a = np.array([1.0, 25.0])
        for name in ("sgd", "momentum", "nesterov"):
            w, opt = [np.array([1.0, 1.0])], make_optimizer(name, 0.02, 0.9)
            for _ in range(400):
                opt.step(w, [a * w[0]])
            self.assertLess(float(np.abs(w[0]).max()), 1e-3, name)
        with self.assertRaises(ValueError):
            make_optimizer("adamw", 0.1)


class LearningTest(unittest.TestCase):
    XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    XOR_Y = np.array([0, 1, 1, 0])

    def train_xor(self, seed):
        model = MLP([2, 4, 2], "tanh", init="xavier", seed=seed)
        history = fit(model, self.XOR_X, self.XOR_Y, Momentum(0.5, 0.9), epochs=400, batch_size=4, seed=seed)
        return model, history

    def test_mlp_solves_xor(self):
        model, history = self.train_xor(seed=0)
        np.testing.assert_array_equal(model.predict(self.XOR_X), self.XOR_Y)
        self.assertLess(history[-1]["train_loss_running"], 0.01)
        self.assertLess(history[-1]["train_loss_running"], history[0]["train_loss_running"])

    def test_same_seed_gives_the_same_run(self):
        a = [h["train_loss_running"] for h in self.train_xor(seed=3)[1]]
        b = [h["train_loss_running"] for h in self.train_xor(seed=3)[1]]
        c = [h["train_loss_running"] for h in self.train_xor(seed=4)[1]]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_balanced_class_weights(self):
        w = balanced_class_weights(np.array([0, 0, 0, 0, 0, 0, 1, 1, 2]), 4)
        np.testing.assert_allclose(w, [9 / 18, 9 / 6, 9 / 3, 0.0])
        # Every class that occurs carries the same total weight.
        np.testing.assert_allclose(w[:3] * np.array([6, 2, 1]), 3.0)

    def test_saved_model_reloads_identically(self):
        model, _ = self.train_xor(seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            model.save(path)
            again = MLP.load(path)
        self.assertEqual(again.sizes, model.sizes)
        self.assertEqual(again.hidden_activation, "tanh")
        np.testing.assert_array_equal(again.forward(self.XOR_X), model.forward(self.XOR_X))


if __name__ == "__main__":
    unittest.main()
