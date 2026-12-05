"""Checks of what the stage "vae" left on disk.

Re-derives from the run's own files: the kept VAE epoch (lowest validation loss once beta is fully
warmed up), the synthetic-crop counts, the paired differences and the written reading of the
rare-class study, the conditional check's mean, and that every variant of the study is scored on
the same real test crops. Skipped until "train.bat vae" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from wsc.core import read_csv, read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"vae{SUFFIX}"
EXP = REPO / "experiments" / f"vae{SUFFIX}"
MODELS = REPO / "models" / f"vae{SUFFIX}"
FIGURES = ["vae_training", "vae_reconstructions", "vae_samples", "vae_latent", "vae_rare_study"]


@unittest.skipUnless((REPORT / "results.json").exists(), "no VAE results yet: run 'train.bat vae' first")
class VaeArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "VAE_REPORT.md").read_text(encoding="utf-8")

    def test_full_run_report_and_figures(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", self.report, f"{name} is not shown in the report")
        if not withheld(MODELS / "cvae.pt"):
            self.assertTrue((MODELS / "cvae.pt").exists())

    def test_kept_epoch_has_the_lowest_validation_loss_after_the_warm_up(self):
        run = read_json(EXP / "cvae_run.json")
        warmup = int(run["config"]["train"]["beta_warmup_epochs"])
        history = read_csv(EXP / "cvae_metrics.csv")
        best = self.r["vae"]["best"]
        self.assertEqual(len(history), self.r["vae"]["epochs_run"])
        eligible = [h for h in history if int(h["epoch"]) >= warmup]
        if eligible:
            lowest = min(eligible, key=lambda h: float(h["val_loss"]))
            self.assertEqual(int(lowest["epoch"]), best["epoch"])
            self.assertAlmostEqual(float(lowest["val_loss"]), best["val_loss"], delta=1e-3 * abs(best["val_loss"]))

    def test_synthetic_counts_follow_the_configuration(self):
        s = self.r["rare_study"]
        ratio = float(self.r["config"]["rare_study"]["synthetic_per_real"])
        for name, real in s["real_counts"].items():
            self.assertEqual(s["synthetic_counts"][name], int(round(ratio * real)), name)

    def test_every_variant_is_scored_on_the_same_real_test_crops(self):
        runs = self.r["rare_study"]["runs"]
        self.assertTrue(runs)
        sizes = {r["test"]["per_crop"]["n"] for r in runs}
        self.assertEqual(len(sizes), 1, "the variants were scored on different test sets")
        if not SUFFIX:
            self.assertEqual(sizes.pop(), 3314)            # all real test crops (reports/prepare)
        variants = {r["variant"] for r in runs}
        self.assertEqual(variants, {"real only", "real + VAE samples", "real only, rare-class weights as with samples"})

    def test_paired_differences_and_the_reading(self):
        import run_vae
        s = self.r["rare_study"]
        by = {(r["variant"], r["seed"]): r for r in s["runs"]}
        for key, a, b in (("paired", run_vae.SAMPLES, run_vae.REAL), ("paired_control", run_vae.SAMPLES, run_vae.CONTROL),
                          ("paired_reweight", run_vae.CONTROL, run_vae.REAL)):
            self.assertEqual(len(s[key]), len(s["seeds"]), key)
            for p in s[key]:
                fa = by[(a, p["seed"])]["test"]["per_crop"]["macro_f1"]
                fb = by[(b, p["seed"])]["test"]["per_crop"]["macro_f1"]
                self.assertAlmostEqual(p["macro_f1"]["difference"], fa - fb, places=9)
                lo, hi = p["macro_f1"]["ci"]
                self.assertTrue(lo <= p["macro_f1"]["difference"] <= hi)
        self.assertIn(s["reading"], self.report)
        self.assertIn(s["reading_control"], self.report)
        self.assertEqual(s["reading"], run_vae.rare_study_reading([p["macro_f1"] for p in s["paired"]]))
        self.assertEqual(s["reading_control"], run_vae.control_reading([p["macro_f1"] for p in s["paired_control"]],
                                                                       [p["macro_f1"] for p in s["paired_reweight"]]))

    def test_control_trained_with_the_weights_the_samples_imply(self):
        s = self.r["rare_study"]
        names = self.r["class_names"]
        for n in s["real_counts"]:
            real, synth = s["real_counts"][n], s["synthetic_counts"][n]
            self.assertAlmostEqual(s["control_weight_scale"][n], real / (real + synth), places=12)
        for seed in s["seeds"]:
            plain = read_json(EXP / f"rare_real_seed{seed}" / "run.json")["class_weights"]
            control = read_json(EXP / f"rare_reweight_seed{seed}" / "run.json")["class_weights"]
            for i, name in enumerate(names):
                factor = s["control_weight_scale"].get(name, 1.0)
                self.assertAlmostEqual(control[i], plain[i] * factor, places=9, msg=f"{name}, seed {seed}")

    def test_conditional_check(self):
        c = self.r.get("conditional_check")
        if SUFFIX:                                          # not run in smoke mode
            return
        self.assertIsNotNone(c, "the classify stage has run, so the samples must be checked")
        self.assertAlmostEqual(c["mean_agreement"], float(np.mean(c["agreement"])), places=12)
        self.assertEqual(c["classifier"], read_json(REPO / "reports" / "classify" / "results.json")["selection"]["wastecnn"])
        self.assertIn(f"Mean over classes: {c['mean_agreement']:.3f}", self.report)


if __name__ == "__main__":
    unittest.main()
