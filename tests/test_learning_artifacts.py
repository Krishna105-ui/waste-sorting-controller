"""Checks of what the stage "learning" left on disk.

The report of week 3 draws conclusions in words ("Oja converges to the SVD direction", "sigmoid
gradients vanish", ...). Each of them is asserted here against the numbers of the run, so that a
rerun which no longer supports a sentence fails a test instead of leaving the sentence standing.
Skipped, with a message, until "train.bat learning" has been run.
"""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

REPORT = REPO / "reports" / "learning"
FIGURES = ["optimizer_paths", "optimizer_curves", "activation_study", "initialization_study", "hebb_oja", "competitive",
           "error_correction", "rbm_training", "rbm_images", "hopfield", "approximation"]


@unittest.skipUnless((REPORT / "results.json").exists(), "no learning results yet: run 'train.bat learning' first")
class LearningArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")

    def rows(self, block, key):
        return {row[key]: row for row in self.r[block]["rows"]}

    def test_the_test_split_was_not_used(self):
        source = (REPO / "tools" / "run_learning.py").read_text(encoding="utf-8")
        self.assertNotIn('"test"', source)
        self.assertNotIn("'test'", source)

    def test_optimizers_on_the_ravine(self):
        q = self.r["optimizers"]["quadratic"]
        rows = {row["optimizer"]: row for row in q["rows"]}
        lr = q["settings"]["lr"]
        self.assertTrue(all(lr < limit for limit in q["largest_stable_lr"].values()), "a method is outside its stable range")
        self.assertLess(rows["nesterov"]["f_last"], rows["momentum"]["f_last"])
        self.assertLess(rows["momentum"]["f_last"], rows["gd"]["f_last"])
        self.assertIsNone(rows["gd"]["first_step_with_f_below_0.01"])
        self.assertLess(rows["nesterov"]["first_step_with_f_below_0.01"], rows["momentum"]["first_step_with_f_below_0.01"])

    def test_optimizers_on_the_task(self):
        rows = {row["optimizer"]: row for row in self.r["optimizers"]["task"]["rows"]}
        self.assertEqual(set(rows), {"gd", "sgd", "momentum", "nesterov"})
        self.assertGreater(rows["gd"]["train_loss_last"], rows["sgd"]["train_loss_last"])
        for name in ("momentum", "nesterov"):
            self.assertLess(rows[name]["train_loss_last"], rows["sgd"]["train_loss_last"])
            self.assertGreater(rows[name]["best_val_macro_f1"], rows["sgd"]["best_val_macro_f1"])

    def test_activation_study(self):
        rows = self.rows("activations", "activation")
        prior = rows["sigmoid"]["train_loss_last"]
        self.assertEqual(rows["step"]["gradient_first_layer_at_start"], 0.0)            # no gradient through a step
        self.assertLess(rows["sigmoid"]["gradient_ratio_first_to_last_hidden"], 0.01)   # vanishing gradient
        for name in ("tanh", "relu"):
            self.assertGreater(rows[name]["gradient_ratio_first_to_last_hidden"], 0.2)
            self.assertLess(rows[name]["train_loss_last"], prior - 0.3)
            self.assertGreater(rows[name]["best_val_macro_f1"], rows["sigmoid"]["best_val_macro_f1"] + 0.1)

    def test_initialization_study(self):
        rows = self.rows("initializers", "initializer")
        self.assertEqual(rows["zeros"]["gradient_first_layer_at_start"], 0.0)
        self.assertEqual(rows["zeros"]["output_std_last_hidden_at_start"], 0.0)
        self.assertLess(rows["normal"]["output_std_last_hidden_at_start"], 1e-4)        # the signal dies out
        self.assertAlmostEqual(rows["normal"]["train_loss_last"], rows["zeros"]["train_loss_last"], places=2)
        self.assertGreater(rows["he"]["output_std_last_hidden_at_start"], rows["xavier"]["output_std_last_hidden_at_start"])
        for name in ("xavier", "he"):
            self.assertLess(rows[name]["train_loss_last"], rows["zeros"]["train_loss_last"] - 0.3)

    def test_hebb_and_oja(self):
        h = self.r["hebbian"]
        self.assertGreater(h["hebb"]["final_norm"], 1e6)
        self.assertAlmostEqual(h["oja"]["final_norm"], 1.0, delta=0.05)
        self.assertGreater(h["oja"]["final_abs_cosine_to_svd"], 0.99)
        self.assertLess(h["oja"]["start_abs_cosine_to_svd"], 0.1)
        self.assertAlmostEqual(h["oja"]["variance_of_output"] / h["first_eigenvalue"], 1.0, delta=0.03)

    def test_competitive_learning(self):
        c = self.r["competitive"]
        self.assertLess(c["quantization_error"][-1], 0.7 * c["quantization_error"][0])
        self.assertTrue(all(w > 0 for w in c["wins_train"]), "a unit never won: dead unit")
        for split in ("train", "val"):
            self.assertGreater(c[split]["nmi"], 5 * c[split]["nmi_with_shuffled_labels"])
            self.assertLess(c[split]["nmi"], 0.3)        # the report says the clusters match the classes only weakly

    def test_error_correction(self):
        e = self.r["error_correction"]
        self.assertTrue(e["perceptron_AND"]["converged"])
        self.assertFalse(e["perceptron_XOR"]["converged"])
        self.assertGreater(e["perceptron"]["fewest_mistakes_in_an_epoch"], 0)
        self.assertLess(e["delta_rule"]["train_mse_last"], 1.02 * e["delta_rule"]["least_squares_mse"])
        self.assertGreater(e["delta_rule"]["val_accuracy_last"], e["task"]["majority_share_val"])
        self.assertGreater(e["delta_rule"]["val_accuracy_last"], e["perceptron"]["val_accuracy_last"])

    def test_rbm(self):
        rbm = self.r["rbm"]
        self.assertLess(rbm["end"]["val_wrong_pixels"], 0.5 * rbm["baseline_wrong_pixels_using_pixel_means"])
        self.assertLess(rbm["end"]["val_free_energy"], rbm["start"]["val_free_energy"])
        self.assertAlmostEqual(rbm["start"]["free_energy_gap_scrambled_minus_val"], 0.0, delta=1.0)
        self.assertGreater(rbm["end"]["free_energy_gap_scrambled_minus_val"], 50.0)

    def test_hopfield(self):
        h = self.r["hopfield"]
        best = h["largest_load_with_all_cues_recalled"]
        self.assertGreater(best["random"], best["crops"])
        self.assertGreaterEqual(best["random"], 10)            # N / (4 ln N) is 11.5 for 256 units
        self.assertLess(h["example_energy_start_end"][1], h["example_energy_start_end"][0])
        past = [row for row in h["rows"] if row["patterns"] > 1.3 * h["theoretical_capacity_random"]]
        self.assertTrue(past and all(row["random_mean_overlap"] < 0.9 for row in past))
        pairs = h["mean_abs_overlap_between_patterns"]
        self.assertGreater(pairs["crops"], 2 * pairs["random"])

    def test_approximation(self):
        a = self.r["approximation"]
        self.assertLess(a["rmse_mlp_against_true_function"], a["noise_std"])
        self.assertLess(a["rmse_mlp_against_true_function"], 0.2 * a["rmse_straight_line_against_true_function"])

    def test_report_and_figures_exist(self):
        report = (REPORT / "LEARNING_REPORT.md").read_text(encoding="utf-8")
        self.assertNotIn("SMOKE RUN", report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", report, f"{name} is not shown in the report")


if __name__ == "__main__":
    unittest.main()
