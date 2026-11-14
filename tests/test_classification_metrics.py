"""Classification metrics on cases computed by hand (wsc.evaluation.classification)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsc.evaluation.classification import (aggregate_by_group, bootstrap_by_group, confusion_matrix,  # noqa: E402
                                           evaluate, scores_from_confusion)

# truth:      0 0 0 0 1 1 1 2 2 2
# predicted:  0 0 1 2 1 1 0 2 2 2
Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
Y_PRED = np.array([0, 0, 1, 2, 1, 1, 0, 2, 2, 2])


class ConfusionTest(unittest.TestCase):
    def test_confusion_matrix_rows_are_truth(self):
        np.testing.assert_array_equal(confusion_matrix(Y_TRUE, Y_PRED, 3), [[2, 1, 1], [1, 2, 0], [0, 0, 3]])

    def test_scores_computed_by_hand(self):
        r = evaluate(Y_TRUE, Y_PRED, 3)
        self.assertEqual(r["n"], 10)
        self.assertAlmostEqual(r["accuracy"], 0.7)
        np.testing.assert_allclose(r["precision"], [2 / 3, 2 / 3, 3 / 4])
        np.testing.assert_allclose(r["recall"], [2 / 4, 2 / 3, 1.0])
        f1 = [2 * (2 / 3) * 0.5 / (2 / 3 + 0.5), 2 / 3, 2 * 0.75 / 1.75]
        np.testing.assert_allclose(r["f1"], f1)
        self.assertAlmostEqual(r["macro_f1"], sum(f1) / 3)
        self.assertEqual(r["support"], [4, 3, 3])

    def test_class_never_predicted_scores_zero_and_absent_class_is_left_out(self):
        # Class 1 occurs but is never predicted: F1 = 0 and it counts in the macro average.
        # Class 3 does not occur in the ground truth: it is left out of the macro average.
        r = evaluate(np.array([0, 0, 1, 2]), np.array([0, 0, 0, 2]), 4)
        np.testing.assert_allclose(r["f1"], [0.8, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(r["macro_f1"], (0.8 + 0.0 + 1.0) / 3)

    def test_majority_prediction(self):
        r = evaluate(np.array([0] * 6 + [1] * 3 + [2]), np.zeros(10, int), 3)
        self.assertAlmostEqual(r["accuracy"], 0.6)
        self.assertAlmostEqual(r["macro_f1"], (2 * 0.6 / 1.6) / 3)

    def test_stacked_confusion_matrices(self):
        cm = confusion_matrix(Y_TRUE, Y_PRED, 3)
        s = scores_from_confusion(np.stack([cm, cm.T]))
        self.assertEqual(s["macro_f1"].shape, (2,))
        self.assertAlmostEqual(float(s["macro_f1"][0]), float(scores_from_confusion(cm)["macro_f1"]))
        self.assertAlmostEqual(float(s["macro_f1"][1]), float(scores_from_confusion(cm.T)["macro_f1"]))


class GroupTest(unittest.TestCase):
    def test_probabilities_are_averaged_per_object(self):
        proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7], [1.0, 0.0]])
        keys, mean, index = aggregate_by_group(proba, np.array(["b", "a", "b", "a", "c"]))
        self.assertEqual(keys.tolist(), ["a", "b", "c"])
        np.testing.assert_allclose(mean, [[0.25, 0.75], [0.65, 0.35], [1.0, 0.0]])
        self.assertEqual(index.tolist(), [1, 0, 1, 0, 2])

    def test_bootstrap_is_reproducible_and_brackets_the_estimate(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 3, 600)
        y_pred = np.where(rng.random(600) < 0.7, y_true, rng.integers(0, 3, 600))
        groups = np.arange(600) // 3                       # 200 objects with 3 samples each
        point = evaluate(y_true, y_pred, 3)
        a = bootstrap_by_group(y_true, y_pred, groups, 3, n_boot=500, seed=1)
        b = bootstrap_by_group(y_true, y_pred, groups, 3, n_boot=500, seed=1)
        self.assertEqual(a, b)
        self.assertEqual(a["n_groups"], 200)
        for key in ("accuracy", "macro_f1"):
            lo, hi = a[key]
            self.assertLess(lo, point[key])
            self.assertGreater(hi, point[key])
            self.assertLess(hi - lo, 0.2)

    def test_perfectly_dependent_samples_do_not_shrink_the_interval(self):
        """Copying every sample 4 times into its group must leave the interval as wide as before."""
        rng = np.random.default_rng(2)
        y_true = rng.integers(0, 2, 150)
        y_pred = np.where(rng.random(150) < 0.75, y_true, 1 - y_true)
        single = bootstrap_by_group(y_true, y_pred, np.arange(150), 2, n_boot=4000, seed=3)
        copied = bootstrap_by_group(np.repeat(y_true, 4), np.repeat(y_pred, 4), np.repeat(np.arange(150), 4), 2,
                                    n_boot=4000, seed=3)
        self.assertEqual(single["accuracy"], copied["accuracy"])


if __name__ == "__main__":
    unittest.main()
