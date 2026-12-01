"""The stage "dashboard" (tools/build_dashboard.py).

Helpers on hand-made rows (bars proportional and labelled, the emphasis rule, the meter capped at the
whole, status never shown by colour alone); then the page the stage wrote: its embedded values must
equal what the stored results give now (a stale dashboard fails), every target and status must follow
configs/acceptance.yaml, and the targets must be the ones the stage reports state. The page checks are
skipped until "train.bat dashboard" has been run.
"""
import json
import re
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import build_dashboard as bd  # noqa: E402

PAGE = REPO / "reports" / "dashboard.html"


class HelpersTest(unittest.TestCase):
    def test_bars_are_proportional_and_labelled(self):
        svg = bd.hbar([{"name": "alpha", "value": 0.5}, {"name": "beta", "value": 0.25}], 1.0, 2)
        self.assertEqual(svg.count("<path"), 2)
        for text in (">alpha<", ">beta<", ">0.50<", ">0.25<"):
            self.assertIn(text, svg)
        ends = [float(m) for m in re.findall(r"A[\d.]+,[\d.]+ 0 0 1 ([\d.]+),", svg)][::2]
        x0 = 210
        self.assertAlmostEqual((ends[0] - x0) / (ends[1] - x0), 2.0, places=2)   # 0.5 is twice 0.25
        self.assertNotIn("muted", svg)                                           # no emphasis without a selected row

    def test_emphasis_greys_the_rest(self):
        svg = bd.hbar([{"name": "a", "value": 0.5, "selected": True}, {"name": "b", "value": 0.4}], 1.0, 2)
        self.assertEqual(svg.count('class="bar muted"'), 1)
        self.assertEqual(svg.count('class="bar"'), 1)

    def test_values_beyond_the_scale_stop_at_its_end(self):
        svg = bd.hbar([{"name": "a", "value": 2.0}], 1.0, 2)
        ends = [float(m) for m in re.findall(r"A[\d.]+,[\d.]+ 0 0 1 ([\d.]+),", svg)]
        self.assertLessEqual(max(ends), 210 + 420 + 1e-6)
        self.assertIn(">2.00<", svg)                                             # the label still gives the value

    def test_meter_is_capped_at_the_whole(self):
        self.assertIn("width:50.0%", bd.meter(5, 10))
        self.assertIn("width:100.0%", bd.meter(12, 10))
        self.assertIn("width:0.0%", bd.meter(0, 0))

    def test_status_is_never_colour_alone(self):
        self.assertIn("Met", bd.status(True))
        self.assertIn("Not met", bd.status(False))


@unittest.skipUnless(PAGE.exists(), "no dashboard yet: run 'train.bat dashboard' first")
class DashboardArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = PAGE.read_text(encoding="utf-8")
        m = re.search(r'<script type="application/json" id="dashboard-data">(.*?)</script>', cls.html, re.S)
        cls.data = json.loads(m.group(1).replace("<\\/", "</"))
        cls.cfg = yaml.safe_load((REPO / "configs" / "acceptance.yaml").read_text(encoding="utf-8"))

    def test_the_page_shows_the_stored_results(self):
        fresh = json.loads(json.dumps(bd.collect(False)))
        self.assertEqual(self.data, fresh, "the dashboard is out of date: run 'train.bat dashboard'")
        self.assertFalse(self.data["smoke"])
        self.assertNotIn("SMOKE RUN", self.html)

    def test_targets_and_status_follow_the_configuration(self):
        rows = {a["id"]: a for a in self.data["acceptance"]}
        self.assertEqual(set(rows), {t["id"] for t in self.cfg["targets"]})
        for t in self.cfg["targets"]:
            a = rows[t["id"]]
            if "at_least" in t:
                self.assertEqual(a["met"], a["value"] >= t["at_least"], t["id"])
            else:
                self.assertEqual(a["met"], a["value"] <= t["at_most"], t["id"])
            self.assertIn(bd.num(a["value"], a["digits"]), self.html, t["id"])

    def test_targets_are_the_ones_the_stage_reports_state(self):
        t = {x["id"]: x for x in self.cfg["targets"]}
        detect = (REPO / "reports" / "detect" / "DETECT_REPORT.md").read_text(encoding="utf-8")
        classify = (REPO / "reports" / "classify" / "CLASSIFY_REPORT.md").read_text(encoding="utf-8")
        bench = (REPO / "reports" / "benchmarks" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
        self.assertIn(f"acceptance target of {t['detection']['at_least']:.2f}", detect)
        self.assertIn(f"acceptance target of {t['classification']['at_least']:.2f}", classify)
        self.assertIn(f"{t['purity']['at_most']:g} percentage points or less", detect)
        self.assertIn(f"{t['speed']['at_least']:g} frames per second or more", bench)
        self.assertIn(f"{t['memory']['at_most'] / 1024:g} GB or less", bench)


class ConfusionTableTest(unittest.TestCase):
    def test_cells_are_shaded_by_their_share_of_the_row(self):
        page = bd.confusion_html([[3, 1], [0, 4]], ["a", "b"])
        self.assertEqual(re.findall(r"opacity:([\d.]+)", page), ["0.675", "0.225", "0.000", "0.900"])   # 0.9 x 3/4, 1/4, 0, 1
        self.assertEqual(page.count("cm diag"), 2)
        self.assertIn("a predicted as b: 1 of 4 (25%)", page)


@unittest.skipUnless((REPO / "reports" / "classify" / "data" / "labels.npz").exists(), "no stored predictions")
class ModelMetricsTest(unittest.TestCase):
    """The metrics the dashboard recomputes from the stored predictions equal what each stage reported."""

    @classmethod
    def setUpClass(cls):
        cls.R = {s: json.loads((REPO / "reports" / s / "results.json").read_text(encoding="utf-8")) for s in bd.STAGES}
        cls.M = bd.model_metrics(cls.R, "")

    def test_classification(self):
        c = self.R["classify"]
        stored = {x["group"]: x["test"]["per_crop"] for x in c["benchmark"]}
        stored["baseline"] = c["baseline"]["test"]["per_crop"]
        names = {bd.CLASSIFY_NAMES.get(g, "baseline MLP (NumPy)"): g for g in stored}
        for row in self.M["classification"]["models"]:
            s = stored[names[row["name"]]]
            for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                self.assertAlmostEqual(row[k], s[k], places=12, msg=(row["name"], k))
            self.assertLessEqual(min(s["f1"]) - 1e-12, row["weighted_f1"])
            self.assertLessEqual(row["weighted_f1"], max(s["f1"]) + 1e-12)
        sel = stored[c["selected_overall"]]
        m = self.M["classification"]
        self.assertEqual(m["confusion"], sel["confusion"])
        self.assertEqual([sum(r) for r in m["confusion"]], sel["support"])
        for i, row in enumerate(m["per_class"]):
            self.assertAlmostEqual(row["precision"], sel["precision"][i], places=12)
            self.assertAlmostEqual(row["recall"], sel["recall"][i], places=12)
            self.assertAlmostEqual(row["f1"], sel["f1"][i], places=12)
        self.assertAlmostEqual(m["majority"]["accuracy"], max(sel["support"]) / sum(sel["support"]), places=12)
        self.assertLess(m["majority"]["macro_f1"], m["summary"]["macro_f1"])

    def test_detection(self):
        d = self.R["detect"]
        t = d["evaluation"][d["selected"]]["test"]
        for k, row in enumerate(self.M["detection"]["per_class"]):
            self.assertAlmostEqual(row["ap50"], t["ap50_per_class"][k], places=9, msg=row["name"])
            for key in ("f1", "precision", "recall"):
                self.assertAlmostEqual(row[key], t["best_f1"][k][key], places=9, msg=(row["name"], key))
        self.assertAlmostEqual(self.M["detection"]["map50"], t["map50"], places=9)

    def test_segmentation(self):
        sem = self.R["segment"]["evaluation"]["test"]["semantic"]
        m = self.M["segmentation"]
        self.assertEqual([x["iou"] for x in m["per_class"]], sem["iou"][1:])
        self.assertEqual([x["dice"] for x in m["per_class"]], sem["dice"][1:])
        self.assertAlmostEqual(m["miou"], sem["miou_classes"], places=12)
        self.assertAlmostEqual(m["pixel_accuracy"], sem["pixel_accuracy"], places=12)

    def test_forecast_errors(self):
        self.assertTrue(self.M["recomputed_forecasts"])
        stored = self.R["lstm"]["test"]
        names = {v: k for k, v in bd.LSTM_NAMES.items()}
        for row in self.M["forecast"]:
            s = stored[names[row["name"]]]
            self.assertAlmostEqual(row["mae"], s["purity_mae_points"], places=9)
            self.assertAlmostEqual(row["rmse"], s["purity_rmse_points"], places=9)
            self.assertAlmostEqual(row["bias"], s["purity_bias_points"], places=9)
            self.assertAlmostEqual(row["mse"], row["rmse"] ** 2, places=9)
            self.assertGreaterEqual(row["rmse"], row["mae"])                 # always: the root of the mean square

    def test_alerts(self):
        q = self.R["qc"]
        used = "per_class" if q["thresholds"]["adopted"] else "single"
        s = q["thresholds"]["purity"]["test"][used]
        a = self.M["alerts"]
        self.assertAlmostEqual(a["precision"], s["alert_precision"], places=12)
        self.assertAlmostEqual(a["recall"], s["alert_recall"], places=12)
        self.assertEqual(a["tp"] + a["fp"] + a["fn"] + a["tn"], s["windows"])


if __name__ == "__main__":
    unittest.main()
