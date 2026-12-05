"""Checks of what the stage "classify" left on disk.

The report of week 4 states which run was selected, which differences are larger than the seed
spread and whether the acceptance target is met. Each of these is re-derived here from the files of
the run (metrics.csv of every run, results.json, the stored weights), so a rerun that no longer
supports a sentence fails a test. Skipped, with a message, until "train.bat classify" has been run.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_csv, read_json  # noqa: E402
from _withheld import withheld  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.evaluation.classification import evaluate  # noqa: E402
from wsc.models.classifiers import build_classifier  # noqa: E402
from wsc.train.classifier import predict_logits  # noqa: E402

REPORT = REPO / "reports" / "classify"
EXP = REPO / "experiments" / "classify"
MODELS = REPO / "models" / "classify"
FIGURES = ["benchmark_curves", "benchmark_test_f1", "confusion_matrix", "per_class_f1", "ablations",
           "overfitting_curves", "feature_maps", "filters", "weight_change", "conv3d"]


@unittest.skipUnless((REPORT / "results.json").exists(), "no classify results yet: run 'train.bat classify' first")
class ClassifyArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.runs = {row["name"]: row for row in cls.r["runs"]}

    def test_full_run_report_and_figures(self):
        self.assertFalse(self.r["smoke"])
        report = (REPORT / "CLASSIFY_REPORT.md").read_text(encoding="utf-8")
        self.assertNotIn("SMOKE RUN", report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", report, f"{name} is not shown in the report")

    def test_epoch_kept_is_the_best_validation_epoch(self):
        for name, row in self.runs.items():
            history = read_csv(EXP / name / "metrics.csv")
            self.assertEqual(len(history), row["epochs"], f"{name} did not run all its epochs")
            val = [float(h["val_macro_f1"]) for h in history]
            self.assertEqual(row["best_epoch"], int(np.argmax(val)) + 1, name)
            self.assertAlmostEqual(row["best_val_macro_f1"], max(val), places=12, msg=name)
            if not withheld(MODELS / name / "best.pt"):
                self.assertTrue((MODELS / name / "best.pt").exists(), name)
            self.assertFalse((MODELS / name / "last.pt").exists(), f"{name}: resume file left behind")

    def test_selection_used_validation_only(self):
        sel = self.r["selection"]
        for group, chosen in sel.items():
            members = [r for r in self.r["runs"] if r["group"] == group and not r["diverged"]]
            self.assertEqual(chosen, max(members, key=lambda r: r["best_val_macro_f1"])["name"], group)
        overall = max(sel, key=lambda g: self.runs[sel[g]]["best_val_macro_f1"])
        self.assertEqual(self.r["selected_overall"], overall)
        stored = read_json(MODELS / "selected.json")
        self.assertEqual((stored["group"], stored["run"]), (overall, sel[overall]))
        # The test split is loaded only after the selection is made.
        source = (REPO / "tools" / "run_classify.py").read_text(encoding="utf-8")
        self.assertLess(source.index('R["selected_overall"] = '), source.index('load_split("test"'))
        self.assertEqual(source.count('load_split("test"'), 1)

    def test_ablation_flags_follow_the_seed_spread(self):
        s = self.r["seeds"]
        values = [self.runs["wastecnn_reference"]["best_val_macro_f1"]] + \
                 [r["best_val_macro_f1"] for r in self.r["runs"] if r["role"] == "seed"]
        self.assertEqual(s["values"], values)
        self.assertAlmostEqual(s["spread"], max(values) - min(values), places=12)
        ref = self.runs["wastecnn_reference"]["best_val_macro_f1"]
        for a in self.r["ablations"]:
            self.assertAlmostEqual(a["difference"], a["best_val_macro_f1"] - ref, places=12)
            self.assertEqual(a["beyond_seed_spread"], abs(a["difference"]) > s["spread"], a["name"])

    def test_intervals_contain_their_point_estimates(self):
        blocks = [b[split] for b in self.r["benchmark"] for split in ("val", "test")] + [self.r["baseline"]["test"]]
        for block in blocks:
            for unit in ("per_crop", "per_object"):
                for key in ("macro_f1", "accuracy"):
                    lo, hi = block[unit]["ci95"][key]
                    self.assertTrue(lo <= block[unit][key] <= hi, f"{unit} {key}")
        for c in self.r["comparisons"]:
            lo, hi = c["macro_f1"]["ci"]
            self.assertTrue(lo <= c["macro_f1"]["difference"] <= hi, c["title"])

    def test_baseline_is_the_week2_model(self):
        b = self.r["baseline"]
        self.assertAlmostEqual(b["test"]["per_crop"]["macro_f1"], b["week2_reported_macro_f1"], places=12)

    def test_stored_weights_reproduce_the_test_score(self):
        """Reload the selected WasteCNN (on the CPU, float32) and the overall choice (GPU if present)."""
        if not (crop_data.CROP_DIR / "crops_test.csv").exists():
            self.skipTest("no prepared crops (an unpacked submission has none): run 'train.bat prepare' first")
        test = crop_data.load_split("test")
        groups = ["wastecnn", self.r["selected_overall"]]
        for group in dict.fromkeys(groups):
            entry = next(b for b in self.r["benchmark"] if b["group"] == group)
            cfg = read_json(EXP / entry["run"] / "config.json")
            model = build_classifier(cfg["arch"], cfg["num_classes"], pretrained=cfg["pretrained"],
                                     batch_norm=cfg.get("batch_norm", True), dropout=cfg.get("dropout"),
                                     init=cfg.get("init", "he"))
            model.load_state_dict(torch.load(MODELS / entry["run"] / "best.pt", map_location="cpu",
                                             weights_only=True)["model"])
            device = torch.device("cuda" if torch.cuda.is_available() and group != "wastecnn" else "cpu")
            logits = predict_logits(model.to(device), test["images"], cfg["input_size"], device,
                                    amp=device.type == "cuda")
            score = evaluate(test["labels"], logits.argmax(1), cfg["num_classes"])["macro_f1"]
            # float32 on the CPU against float16 on the GPU may flip a handful of close decisions
            self.assertAlmostEqual(score, entry["test"]["per_crop"]["macro_f1"], delta=0.01, msg=group)

    def test_imagenet_check_separates_real_from_random_weights(self):
        ic = self.r["imagenet_check"]
        self.assertGreater(ic["agreement_imagenet"], ic["agreement_random"])
        for arch, b in ic["networks"].items():
            self.assertGreater(b["distinct_top1"], b["distinct_top1_random_weights"], arch)

    def test_conv3d_matches_its_definition(self):
        c3 = self.r["conv3d"]
        self.assertLess(c3["max_error_against_definition"], 1e-12)
        self.assertLess(c3["spatial_kernel_vs_2d_max_error"], 1e-12)
        self.assertTrue(all(b - a == 1 for a, b in zip(c3["frames"], c3["frames"][1:])), "frames not consecutive")


if __name__ == "__main__":
    unittest.main()
