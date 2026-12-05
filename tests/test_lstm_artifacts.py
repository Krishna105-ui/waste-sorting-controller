"""Checks of what the stage "lstm" left on disk.

Re-derives from the run's own files: the kept epoch of every run (lowest validation composition
error in its CSV), the seed chosen on validation, the seed spread written in the report, and the
two comparisons the report states in words (LSTM against persistence, LSTM against tanh RNN).
Skipped until "train.bat lstm" has been run.

Set WSC_ARTIFACT_SUFFIX=_smoke to run the same checks on the smoke-run outputs (development only).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_csv, read_json  # noqa: E402
from _withheld import withheld  # noqa: E402

SUFFIX = os.environ.get("WSC_ARTIFACT_SUFFIX", "")
REPORT = REPO / "reports" / f"lstm{SUFFIX}"
EXP = REPO / "experiments" / f"lstm{SUFFIX}"
MODELS = REPO / "models" / f"lstm{SUFFIX}"
FIGURES = ["lstm_curves", "lstm_errors", "lstm_purity_forecast"]


@unittest.skipUnless((REPORT / "results.json").exists(), "no LSTM results yet: run 'train.bat lstm' first")
class LstmArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read_json(REPORT / "results.json")
        cls.report = (REPORT / "LSTM_REPORT.md").read_text(encoding="utf-8")

    def test_full_run_report_and_figures(self):
        if not SUFFIX:
            self.assertFalse(self.r["smoke"])
            self.assertNotIn("SMOKE RUN", self.report)
        for name in FIGURES:
            path = REPORT / f"{name}.png"
            if not withheld(path):
                self.assertTrue(path.exists() and path.stat().st_size > 5000, name)
            self.assertIn(f"({name}.png)", self.report, f"{name} is not shown in the report")

    def test_epoch_kept_is_the_lowest_validation_error(self):
        for run in self.r["runs"]:
            history = read_csv(EXP / f"{run['model']}_seed{run['seed']}.csv")
            self.assertEqual(len(history), run["epochs_run"])
            errors = [float(h["val_composition_mae"]) for h in history]
            self.assertEqual(run["best"]["epoch"], int(np.argmin(errors)) + 1, f"{run['model']} seed {run['seed']}")
            if not withheld(MODELS / f"{run['model']}_seed{run['seed']}.pt"):
                self.assertTrue((MODELS / f"{run['model']}_seed{run['seed']}.pt").exists())

    def test_seed_chosen_on_validation_and_spread(self):
        for model in ("lstm", "rnn"):
            runs = [r for r in self.r["runs"] if r["model"] == model]
            chosen = min(runs, key=lambda r: r["val"]["composition_mae_points"])
            self.assertEqual(self.r["chosen_seed"][model], chosen["seed"], model)
            self.assertEqual(self.r["test"][model], chosen["test"], model)
            if len(runs) > 1:
                for key in ("composition_mae_points", "purity_mae_points"):
                    self.assertAlmostEqual(self.r["test_seed_spread"][model][key],
                                           float(np.std([r["test"][key] for r in runs], ddof=1)), places=12)
        stored = read_json(MODELS / "selected.json")
        self.assertEqual(stored["weights"], f"{stored['model']}_seed{self.r['chosen_seed'][stored['model']]}.pt")

    def test_application_keeps_the_lstm(self):
        """The student's decision of 2026-11-14 (experiment log T-01)."""
        self.assertEqual(read_json(MODELS / "selected.json")["model"], "lstm")

    def test_written_comparisons_follow_the_numbers(self):
        t = self.r["test"]
        beats = (t["lstm"]["composition_mae_points"] < t["persistence"]["composition_mae_points"]
                 and t["lstm"]["purity_mae_points"] < t["persistence"]["purity_mae_points"])
        if beats:
            self.assertIn("**Does the LSTM beat persistence?** Yes", self.report)
        else:
            self.assertNotIn("**Does the LSTM beat persistence?** Yes", self.report)
        better = "tanh RNN" if t["rnn"]["purity_mae_points"] < t["lstm"]["purity_mae_points"] else "stacked LSTM"
        self.assertIn(f"**LSTM against tanh RNN.** The {better}", self.report)


if __name__ == "__main__":
    unittest.main()
