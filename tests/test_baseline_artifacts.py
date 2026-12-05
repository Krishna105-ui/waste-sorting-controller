"""Checks of what the stage "fundamentals" left on disk: weights, report numbers, figures.

Skipped, with a message, until "train.bat fundamentals" has been run.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json  # noqa: E402
from _withheld import withheld  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.evaluation.classification import evaluate  # noqa: E402
from wsc.fundamentals.mlp import MLP  # noqa: E402
from wsc.tensor_math.svd import PCA  # noqa: E402

REPORT = REPO / "reports" / "fundamentals"
MODELS = REPO / "models" / "fundamentals"
FIGURES = ["neuron_decision_boundaries", "xor_training_curves", "tensor_operations", "gradient_check_epsilon",
           "svd_jacobi_crop", "svd_spectrum", "svd_reconstructions", "svd_reconstruction_error", "svd_components",
           "baseline_training_curves", "baseline_optimizers", "baseline_regularization", "baseline_confusion_matrix",
           "baseline_per_class_f1"]


@unittest.skipUnless((REPORT / "results.json").exists() and (MODELS / "mlp_baseline.npz").exists(),
                     "no fundamentals results yet: run 'train.bat fundamentals' first")
class BaselineArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = read_json(REPORT / "results.json")

    def test_saved_weights_reproduce_the_reported_test_scores(self):
        """Load the stored PCA and weights, classify the test crops again, compare with the report."""
        if not (crop_data.CROP_DIR / "crops_test.csv").exists():
            self.skipTest("no prepared crops (an unpacked submission has none): run 'train.bat prepare' first")
        features = self.results["config"]["features"]
        k = int(features["components"])
        test = crop_data.load_split("test")
        pca = PCA.load(MODELS / f"pca_k{k}.npz")
        x = pca.transform(crop_data.as_vectors(test, int(features["crop_side"])), k,
                          whiten=bool(features["whiten"])).astype(np.float64)
        n_classes = len(self.results["baseline"]["class_names"])
        for name, file_name in (("mlp", "mlp_baseline.npz"), ("softmax_regression", "softmax_regression.npz")):
            reported = self.results["baseline"]["selected"][name]["test"]["per_crop"]
            scores = evaluate(test["labels"], MLP.load(MODELS / file_name).predict(x), n_classes)
            self.assertEqual(scores["confusion"], reported["confusion"], name)
            self.assertAlmostEqual(scores["macro_f1"], reported["macro_f1"], places=12, msg=name)

    def test_every_gradient_check_in_the_report_passes(self):
        cases = self.results["gradcheck"]["cases"]
        self.assertGreaterEqual(len(cases), 6)
        for case in cases:
            self.assertLess(case["max_relative_error"], 1e-6, case["case"])
        self.assertLess(self.results["gradcheck"]["graph_vs_backprop_max_abs_difference"], 1e-12)

    def test_the_selection_never_used_the_test_split(self):
        """The chosen run of each model is the one with the best validation score in the grid."""
        grid = self.results["baseline"]["grid"]
        for name, chosen in self.results["baseline"]["selected"].items():
            best = max((g for g in grid if g["model"] == name), key=lambda g: g["val_macro_f1"])
            self.assertEqual(chosen["run"], best["run"])
            self.assertAlmostEqual(chosen["val"]["per_crop"]["macro_f1"], best["val_macro_f1"], places=12)

    def test_point_estimates_lie_inside_their_intervals(self):
        for name, chosen in self.results["baseline"]["selected"].items():
            for split in ("val", "test"):
                for unit in ("per_crop", "per_object"):
                    block = chosen[split][unit]
                    for key in ("macro_f1", "accuracy"):
                        lo, hi = block["ci95"][key]
                        self.assertTrue(lo <= block[key] <= hi, f"{name} {split} {unit} {key}")

    def test_report_and_figures_exist(self):
        report = (REPORT / "FUNDAMENTALS_REPORT.md").read_text(encoding="utf-8")
        self.assertNotIn("SMOKE RUN", report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", report, f"{name} is not shown in the report")


if __name__ == "__main__":
    unittest.main()
