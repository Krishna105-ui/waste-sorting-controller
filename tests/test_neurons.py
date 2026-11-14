"""McCulloch-Pitts and sigmoid neurons (wsc.fundamentals.neuron)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsc.fundamentals.neuron import (GATES, TRUTH, McCullochPittsNeuron, SigmoidNeuron, binary_inputs,  # noqa: E402
                                     search_single_neuron, xor_network)

X = binary_inputs(2)


class McCullochPittsTest(unittest.TestCase):
    def test_two_input_gates_match_their_truth_tables(self):
        for name in ("AND", "OR", "NAND", "NOR"):
            np.testing.assert_array_equal(GATES[name](X), TRUTH[name](X[:, 0], X[:, 1]), err_msg=name)

    def test_not_gate(self):
        np.testing.assert_array_equal(GATES["NOT"](binary_inputs(1)), [1, 0])

    def test_a_three_input_majority_neuron(self):
        majority = McCullochPittsNeuron([1, 1, 1], 2)
        x = binary_inputs(3)
        np.testing.assert_array_equal(majority(x), (x.sum(axis=1) >= 2).astype(int))

    def test_no_single_neuron_computes_xor(self):
        grid = np.arange(-4, 4.5, 0.5)
        xor = TRUTH["XOR"](X[:, 0], X[:, 1])
        self.assertEqual(search_single_neuron(xor, grid, grid), [])
        # The same search does find the linearly separable gates.
        for name in ("AND", "OR", "NAND", "NOR"):
            self.assertGreater(len(search_single_neuron(TRUTH[name](X[:, 0], X[:, 1]), grid, grid)), 0, name)

    def test_two_layers_of_neurons_compute_xor(self):
        np.testing.assert_array_equal(xor_network(X), [0, 1, 1, 0])


class SigmoidNeuronTest(unittest.TestCase):
    def test_learns_the_linearly_separable_gates(self):
        for name in ("AND", "OR", "NAND", "NOR"):
            target = TRUTH[name](X[:, 0], X[:, 1])
            neuron = SigmoidNeuron(2, seed=1)
            losses = neuron.fit(X, target, lr=1.0, epochs=2000)
            np.testing.assert_array_equal(neuron.predict(X), target, err_msg=name)
            self.assertLess(losses[-1], 0.05, name)
            self.assertLess(losses[-1], losses[0], name)

    def test_cannot_learn_xor(self):
        target = TRUTH["XOR"](X[:, 0], X[:, 1])
        neuron = SigmoidNeuron(2, seed=1)
        losses = neuron.fit(X, target, lr=1.0, epochs=5000)
        self.assertLessEqual(int((neuron.predict(X) == target).sum()), 3)
        # The best a single neuron can do on XOR is to output 0.5 everywhere: loss log(2).
        self.assertAlmostEqual(losses[-1], np.log(2.0), places=3)


if __name__ == "__main__":
    unittest.main()
