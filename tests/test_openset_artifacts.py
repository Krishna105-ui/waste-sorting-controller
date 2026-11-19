"""The stored results of the stages "openset" (O-01) and "active" (A-01), re-derived from their saved scores: the
choice of the score on validation, the threshold, the false rejections, the TACO AUROCs, the condition sizes and
differences, and every generated reading. Skipped until the stage has run."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from wsc.core import read_json  # noqa: E402
from wsc.quality_control import openset as O  # noqa: E402

OS = REPO / "reports" / "openset" / "results.json"
AC = REPO / "reports" / "active" / "results.json"
CROPS = REPO / "data" / "processed" / "sortwaste" / "crops" / "crops_test.csv"


@unittest.skipUnless(OS.exists(), "the stage openset has not run: train.bat openset")
class OpensetArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = read_json(OS)
        cls.sel = read_json(REPO / "models" / "openset" / "selected.json")

    def test_full_run_on_every_class(self):
        self.assertFalse(self.R["smoke"])
        self.assertEqual([L["held_out"] for L in self.R["loco"]], self.R["class_names"])

    def test_the_score_was_chosen_on_validation(self):
        means = {k: float(np.mean([L["scores"][k]["val_auroc"] for L in self.R["loco"]])) for k in O.SCORES}
        for k in O.SCORES:
            self.assertAlmostEqual(means[k], self.R["selection"]["mean_val_auroc"][k], places=9)
        self.assertEqual(self.R["selection"]["score"], max(O.SCORES, key=means.get))
        self.assertEqual(self.sel["score"], self.R["selection"]["score"])

    @unittest.skipUnless(CROPS.exists(), "needs the prepared crops (train.bat prepare)")
    def test_leave_one_out_aurocs_from_the_saved_scores(self):
        from wsc.data import crops as C
        labels = {s: C.load_split(s)["labels"] for s in ("val", "test")}
        for c, L in enumerate(self.R["loco"]):
            z = np.load(REPO / "experiments" / "openset" / f"without_{L['held_out']}" / "scores.npz")
            for k in O.SCORES:
                for split, key in (("val", "val_auroc"), ("test", "auroc")):
                    unk = labels[split] == c
                    s = z[f"{split}_{k}"]
                    self.assertAlmostEqual(O.auroc(s[~unk], s[unk]), L["scores"][k][key], places=9)

    def test_threshold_and_false_rejections(self):
        z = np.load(REPO / "experiments" / "openset" / "full_scores.npz")
        thr = O.threshold_for(z["val"], self.sel["false_rejection_val"])
        self.assertAlmostEqual(thr, self.sel["threshold"], places=6)
        full = self.R["full"]
        self.assertAlmostEqual(float(np.mean(z["test"] > thr)), full["test_false_rejection_crops"], places=9)
        means, _keys = O.group_means(z["test"], z["test_objects"])
        self.assertAlmostEqual(float(np.mean(means > thr)), full["test_false_rejection_objects"], places=9)
        self.assertAlmostEqual(float(np.mean(z["val"] > thr)), 0.05, delta=0.002)

    def test_taco_aurocs_and_rates(self):
        best = self.R["selection"]["score"]
        t = np.load(REPO / "experiments" / "openset" / "taco_scores.npz")
        test = np.load(REPO / "experiments" / "openset" / "full_scores.npz")["test"]
        unk = t["unknown"]
        got = {"a": O.auroc(test, t[best][unk]), "b": O.auroc(t[best][~unk], t[best][unk]), "c": O.auroc(test, t[best][~unk])}
        for x in "abc":
            self.assertAlmostEqual(got[x], self.R["taco"]["auroc"][best][x]["auroc"], places=9)
        flagged = t[best] > self.sel["threshold"]
        self.assertAlmostEqual(float(flagged[unk].mean()), self.R["taco"]["at_threshold"]["unknown"], places=9)
        self.assertEqual(int(unk.sum()), self.R["taco"]["n_unknown"])

    def test_the_readings_follow_the_numbers(self):
        import run_openset
        self.assertEqual(run_openset.readings(self.R), self.R["reading"])
        text = (REPO / "reports" / "openset" / "OPENSET_REPORT.md").read_text(encoding="utf-8")
        for line in self.R["reading"]:
            self.assertIn(line, text)


@unittest.skipUnless(AC.exists(), "the stage active has not run: train.bat active")
class ActiveArtifactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = read_json(AC)
        cls.pool = json.loads((REPO / "experiments" / "active" / "pool_rows.json").read_text(encoding="utf-8"))

    def test_the_operator_is_stated_as_simulated(self):
        self.assertTrue(self.R["simulated_operator"])
        self.assertIn("The operator is simulated", (REPO / "reports" / "active" / "ACTIVE_REPORT.md").read_text(encoding="utf-8"))

    def test_conditions_b_and_c_by_the_rule(self):
        rows, b, c = self.pool["rows"], self.pool["B"], self.pool["C"]
        self.assertEqual(len(b), self.R["budget"])
        self.assertEqual(len(c), len(b))
        for idx in (b, c):
            objects = [rows[i]["object"] for i in idx]
            self.assertNotIn(None, objects)
            self.assertEqual(len(set(objects)), len(objects))
        self.assertTrue(all(rows[i]["uncertain"] for i in b))
        lowest = {}
        for r in rows:
            if r["uncertain"] and r["object"] is not None:
                lowest[r["object"]] = min(lowest.get(r["object"], 1.0), r["score"])
        self.assertEqual(sorted(rows[i]["score"] for i in b), sorted(lowest.values()))

    @unittest.skipUnless(CROPS.exists(), "needs the prepared annotations (train.bat prepare)")
    def test_no_pool_object_is_a_test_object(self):
        test = read_json(REPO / "data" / "processed" / "sortwaste" / "test.json")
        vid = {im["id"]: im["video"] for im in test["images"]}
        test_objects = {f"{vid[a['image_id']]}:{a['track_id']}" for a in test["annotations"]}
        self.assertFalse({r["object"] for r in self.pool["rows"]} & test_objects)

    def test_paired_differences_and_readings(self):
        import run_active
        for key, vals in self.R["paired"].items():
            a, b = key.split("_minus_")
            for d, ra, rb in zip(vals, self.R["results"][a], self.R["results"][b]):
                self.assertAlmostEqual(d["macro_f1"]["difference"], ra["per_crop"]["macro_f1"] - rb["per_crop"]["macro_f1"], places=9)
        self.assertEqual(run_active.readings(self.R), self.R["reading"])


if __name__ == "__main__":
    unittest.main()
