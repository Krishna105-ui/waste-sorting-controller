"""Hebb, Oja, competitive learning, perceptron and delta rule, RBM, Hopfield (wsc.learning_rules)."""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsc.learning_rules.associative import Hopfield, corrupt, overlap  # noqa: E402
from wsc.learning_rules.competitive import (WinnerTakeAll, contingency, normalized_mutual_information,  # noqa: E402
                                            purity)
from wsc.learning_rules.delta_rule import DeltaRuleNeuron, Perceptron, least_squares  # noqa: E402
from wsc.learning_rules.hebbian import hebb_step, oja_step, train_linear_neuron  # noqa: E402
from wsc.learning_rules.rbm import RBM  # noqa: E402


def anisotropic_data(seed=0, n=4000, d=10):
    """Zero-mean data whose variance is largest along one known direction."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales = np.array([3.0, 1.5] + [0.5] * (d - 2))
    return (rng.normal(size=(n, d)) * scales) @ basis.T, basis[:, 0]


class HebbianTest(unittest.TestCase):
    def test_single_updates_by_hand(self):
        w, x = np.array([1.0, 0.0]), np.array([2.0, 1.0])     # y = 2
        np.testing.assert_allclose(hebb_step(w, x, 0.1), [1.0 + 0.1 * 2 * 2, 0.1 * 2 * 1])
        np.testing.assert_allclose(oja_step(w, x, 0.1), [1.0 + 0.1 * 2 * (2 - 2 * 1), 0.1 * 2 * (1 - 0)])

    def test_oja_finds_the_first_principal_direction_and_keeps_unit_length(self):
        x, direction = anisotropic_data()
        w, history = train_linear_neuron(x, "oja", lr=0.002, steps=20000, seed=1, reference=direction)
        self.assertGreater(history[-1]["abs_cosine"], 0.99)
        self.assertAlmostEqual(history[-1]["norm"], 1.0, delta=0.05)
        # The same direction as the SVD gives.
        v1 = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][0]
        self.assertGreater(abs(w @ v1) / np.linalg.norm(w), 0.99)

    def test_plain_hebb_grows_without_bound(self):
        x, direction = anisotropic_data()
        _, history = train_linear_neuron(x, "hebb", lr=0.002, steps=3000, seed=1, reference=direction)
        norms = [h["norm"] for h in history]
        self.assertGreater(norms[-1], 1e6)
        self.assertTrue(all(b > a for a, b in zip(norms, norms[1:])))
        self.assertGreater(history[-1]["abs_cosine"], 0.99)      # the direction is right, the length is not

    def test_both_rules_start_from_the_same_weights(self):
        x, _ = anisotropic_data(n=50)
        a = train_linear_neuron(x, "hebb", 0.001, 0, seed=5)[0]
        b = train_linear_neuron(x, "oja", 0.001, 0, seed=5)[0]
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            train_linear_neuron(x, "bcm", 0.001, 1, seed=5)


class CompetitiveTest(unittest.TestCase):
    def blobs(self):
        rng = np.random.default_rng(0)
        centres = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
        labels = np.repeat(np.arange(3), 200)
        return centres[labels] + 0.4 * rng.normal(size=(600, 2)), labels, centres

    def test_units_settle_on_the_cluster_centres(self):
        x, labels, centres = self.blobs()
        net = WinnerTakeAll(3, lr=0.1, seed=3)
        history = net.fit(x, epochs=10)
        self.assertLess(history[-1]["quantization_error"], history[0]["quantization_error"])
        for c in centres:
            self.assertLess(np.linalg.norm(net.prototypes - c, axis=1).min(), 0.2)
        table = contingency(net.winners(x), labels, 3, 3)
        self.assertEqual(purity(table), 1.0)
        self.assertAlmostEqual(normalized_mutual_information(table), 1.0, places=9)
        self.assertEqual(sum(history[-1]["wins"]), 600)

    def test_cluster_scores_by_hand(self):
        # Two clusters, two classes: cluster 0 holds 3 + 1, cluster 1 holds 0 + 4.
        table = np.array([[3, 1], [0, 4]])
        self.assertAlmostEqual(purity(table), 7 / 8)
        p = table / 8
        mutual = sum(p[i, j] * np.log(p[i, j] / (p[i].sum() * p[:, j].sum()))
                     for i in range(2) for j in range(2) if p[i, j] > 0)
        hk = -2 * 0.5 * np.log(0.5)
        hc = -(3 / 8 * np.log(3 / 8) + 5 / 8 * np.log(5 / 8))
        self.assertAlmostEqual(normalized_mutual_information(table), mutual / np.sqrt(hk * hc))
        self.assertAlmostEqual(normalized_mutual_information(np.array([[10, 20], [20, 40]])), 0.0, places=12)
        np.testing.assert_array_equal(contingency([0, 0, 1], [1, 1, 0], 2, 2), [[0, 2], [1, 0]])


class ErrorCorrectionTest(unittest.TestCase):
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

    def test_perceptron_converges_on_separable_gates_and_then_stops(self):
        for name, target in (("AND", [0, 0, 0, 1]), ("OR", [0, 1, 1, 1]), ("NAND", [1, 1, 1, 0])):
            p = Perceptron(2)
            mistakes = p.fit(self.X, np.array(target), epochs=100)
            self.assertEqual(mistakes[-1], 0, name)
            self.assertLess(len(mistakes), 100, name)
            np.testing.assert_array_equal(p.predict(self.X), target, err_msg=name)

    def test_perceptron_never_converges_on_xor(self):
        p = Perceptron(2)
        mistakes = p.fit(self.X, np.array([0, 1, 1, 0]), epochs=200)
        self.assertEqual(len(mistakes), 200)
        self.assertTrue(all(m > 0 for m in mistakes))

    def test_perceptron_separates_two_blobs(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(-2, 0.5, (100, 3)), rng.normal(2, 0.5, (100, 3))])
        t = np.repeat([0, 1], 100)
        p = Perceptron(3)
        mistakes = p.fit(x, t, epochs=50)
        self.assertEqual(mistakes[-1], 0)
        self.assertEqual(float((p.predict(x) == t).mean()), 1.0)

    def test_delta_rule_approaches_the_least_squares_solution(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(400, 4))
        t = x @ np.array([1.5, -2.0, 0.5, 0.0]) + 0.7 + 0.3 * rng.normal(size=400)
        neuron = DeltaRuleNeuron(4)
        errors = neuron.fit(x, t, epochs=60, lr=0.02)
        w, b = least_squares(x, t)
        best = float(np.mean((x @ w + b - t) ** 2))
        self.assertLess(errors[-1], errors[0])
        self.assertLess(errors[-1] - best, 0.01 * best)
        np.testing.assert_allclose(neuron.w, w, atol=0.03)
        self.assertAlmostEqual(neuron.b, b, delta=0.03)

    def test_least_squares_solves_the_normal_equations(self):
        rng = np.random.default_rng(2)
        x, t = rng.normal(size=(50, 3)), rng.normal(size=50)
        w, b = least_squares(x, t)
        residual = x @ w + b - t
        np.testing.assert_allclose(x.T @ residual, 0.0, atol=1e-10)
        self.assertAlmostEqual(float(residual.sum()), 0.0, places=10)


class RbmTest(unittest.TestCase):
    def test_free_energy_equals_the_sum_over_hidden_states(self):
        rbm = RBM(5, 3, seed=0)
        rbm.W = np.random.default_rng(1).normal(size=(5, 3))
        rbm.a, rbm.b = np.array([0.2, -0.4, 0.1, 0.0, 0.7]), np.array([-0.3, 0.5, 0.1])
        v = np.array([[1.0, 0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        hidden = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
        for row in v:
            energies = rbm.energy(np.repeat(row[None], len(hidden), axis=0), hidden)
            self.assertAlmostEqual(float(rbm.free_energy(row[None])[0]), -float(np.log(np.exp(-energies).sum())), places=10)

    def test_conditionals_match_the_energy_function(self):
        """p(h_j = 1 | v) from the formula equals the ratio of Boltzmann weights."""
        rbm = RBM(4, 2, seed=3)
        rbm.W = np.random.default_rng(4).normal(size=(4, 2))
        rbm.b = np.array([0.3, -0.2])
        v = np.array([[1.0, 1.0, 0.0, 1.0]])
        on = np.exp(-rbm.energy(v, np.array([[1.0, 0.0]]))[0])
        off = np.exp(-rbm.energy(v, np.array([[0.0, 0.0]]))[0])
        self.assertAlmostEqual(float(rbm.hidden_prob(v)[0, 0]), on / (on + off), places=12)

    def test_probabilities_of_a_tiny_model_sum_to_one(self):
        rbm = RBM(6, 3, seed=5)
        rbm.W = np.random.default_rng(6).normal(size=(6, 3))
        states = np.array(list(itertools.product((0.0, 1.0), repeat=6)))
        log_p = -rbm.free_energy(states) - rbm.log_partition()
        self.assertAlmostEqual(float(np.exp(log_p).sum()), 1.0, places=10)
        with self.assertRaises(ValueError):
            RBM(30, 2).log_partition()

    def test_contrastive_divergence_raises_the_exact_likelihood_of_the_data(self):
        patterns = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [1, 1, 0, 0, 1, 1]], dtype=float)
        data = np.repeat(patterns, 40, axis=0)
        rbm = RBM(6, 4, seed=7)
        before = rbm.log_likelihood(patterns)
        self.assertAlmostEqual(before, -6 * np.log(2.0), delta=0.02)   # untrained: nearly uniform over 64 states
        errors = []
        rbm.fit(data, epochs=300, lr=0.1, batch_size=20,
                on_epoch=lambda e: errors.append(float(np.mean((rbm.reconstruct(patterns) - patterns) ** 2))))
        after = rbm.log_likelihood(patterns)
        self.assertGreater(after, before + 2.0)
        self.assertGreater(after, np.log(1 / 3) - 0.7)                  # close to the best possible, log(1/3)
        self.assertLess(errors[-1], 0.02)
        # Lower energy for the data than for patterns it never saw.
        others = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=float)
        self.assertLess(rbm.free_energy(patterns).max(), rbm.free_energy(others).min())


class HopfieldTest(unittest.TestCase):
    def test_stored_patterns_are_recalled_from_noisy_cues(self):
        rng = np.random.default_rng(0)
        patterns = rng.choice([-1.0, 1.0], size=(5, 100))
        net = Hopfield(100).store(patterns)
        for p in patterns:
            recalled, energies = net.recall(corrupt(p, 0.15, rng), rng)
            np.testing.assert_array_equal(recalled, p)
            self.assertTrue(all(b <= a + 1e-12 for a, b in zip(energies, energies[1:])), "energy went up")
            self.assertLess(energies[-1], energies[0])

    def test_weights_are_symmetric_with_zero_diagonal(self):
        patterns = np.random.default_rng(1).choice([-1.0, 1.0], size=(4, 30))
        net = Hopfield(30).store(patterns)
        np.testing.assert_array_equal(net.W, net.W.T)
        np.testing.assert_array_equal(np.diag(net.W), 0.0)

    def test_an_overloaded_memory_fails(self):
        rng = np.random.default_rng(2)
        patterns = rng.choice([-1.0, 1.0], size=(60, 100))            # load 0.6, far above 0.138
        net = Hopfield(100).store(patterns)
        exact = sum(np.array_equal(net.recall(corrupt(p, 0.1, rng), rng)[0], p) for p in patterns[:20])
        self.assertLess(exact, 5)

    def test_corrupt_and_overlap(self):
        rng = np.random.default_rng(3)
        p = np.ones(200)
        noisy = corrupt(p, 0.25, rng)
        self.assertEqual(int((noisy != p).sum()), 50)
        self.assertAlmostEqual(overlap(p, noisy), 0.5)
        self.assertEqual(overlap(p, -p), -1.0)


if __name__ == "__main__":
    unittest.main()
