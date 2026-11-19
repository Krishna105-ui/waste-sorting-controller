"""The sustainability estimate (wsc/quality_control/impact.py, configs/impact.yaml) against values worked out by hand
from the EPA WARM v15 tables, and its place in the dashboard's snapshot and class CSV.

The factors in configs/impact.yaml were copied from WARM v15 (November 2020): Exhibit 2-2 (recycling), 6-18
(landfilling, national average), 7-7 and 7-11 (energy). The test pins them, so a changed number is a decision.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.core import read_json  # noqa: E402
from wsc.dashboard import session as S  # noqa: E402
from wsc.quality_control import impact  # noqa: E402

SHORT_TON = 907.18474
MJ_PER_MMBTU = 1055.05585


class FactorsTest(unittest.TestCase):
    def test_warm_values_as_printed(self):
        m = impact.assumptions()["materials"]
        printed = {"aluminum_cans": (-9.13, 0.02, -152.76, 0.27), "steel_cans": (-1.83, 0.02, -19.97, 0.27),
                   "pet": (-1.04, 0.02, -28.59, 0.27), "hdpe": (-0.76, 0.02, -44.78, 0.27),
                   "pp": (-0.79, 0.02, -44.50, 0.27), "mixed_plastics": (-0.93, 0.02, -35.00, 0.27),
                   "corrugated_containers": (-3.14, 0.18, -15.10, -0.21), "mixed_paper_general": (-3.55, 0.07, -20.56, -0.17)}
        for name, values in printed.items():
            got = m[name]
            self.assertEqual((got["recycle_co2e"], got["landfill_co2e"], got["recycle_mmbtu"], got["landfill_mmbtu"]), values, name)

    def test_saving_per_kg_by_hand(self):
        # aluminium cans: 0.02 - (-9.13) = 9.15 t CO2e per short ton; 0.27 + 152.76 = 153.03 million Btu per short ton
        co2, mj = impact.per_kg("aluminum_cans")
        self.assertAlmostEqual(co2, 9.15 * 1000 / SHORT_TON, places=9)
        self.assertAlmostEqual(mj, 153.03 * MJ_PER_MMBTU / SHORT_TON, places=9)
        # landfilled cardboard emits, so its saving is larger than the recycling credit: 0.18 + 3.14 = 3.32
        self.assertAlmostEqual(impact.per_kg("corrugated_containers")[0], 3.32 * 1000 / SHORT_TON, places=9)
        self.assertEqual(impact.per_kg("no_factor"), (0.0, 0.0))

    def test_every_detector_class_is_covered(self):
        cfg = impact.assumptions()
        names = read_json(REPO / "models" / "detect" / "selected.json")["class_names"] \
            if (REPO / "models" / "detect" / "selected.json").exists() else list(cfg["classes"])
        for n in names:
            c = cfg["classes"][n]
            self.assertLess(0, c["mass_g"][0])
            self.assertLessEqual(c["mass_g"][0], c["mass_g"][1])
            for mat in c["materials"]:
                self.assertIn(mat, cfg["materials"])
            r = impact.class_ranges(n)
            self.assertLessEqual(r["co2e_per_kg"][0], r["co2e_per_kg"][1])
            self.assertLessEqual(r["mj_per_kg"][0], r["mj_per_kg"][1])

    def test_classes_without_a_warm_factor_claim_no_saving_at_the_low_end(self):
        for n in ("mixed_plastic_soft", "ecal"):
            r = impact.class_ranges(n)
            self.assertEqual((r["co2e_per_kg"][0], r["mj_per_kg"][0]), (0.0, 0.0))
            self.assertGreater(r["co2e_per_kg"][1], 0.0)


class EstimateTest(unittest.TestCase):
    NAMES = ["pet", "metal"]

    def test_one_pet_bottle_by_hand(self):
        est = impact.estimate(np.array([1, 3]), self.NAMES, [0], stream_seconds=1800)
        pet = (0.02 + 1.04) * 1000 / SHORT_TON                    # kg CO2e per kg
        self.assertEqual(est["objects_recovered"], 1)             # the 3 metal objects are contaminants here
        self.assertEqual(est["recovered_kg"], [0.010, 0.040])
        self.assertAlmostEqual(est["co2e_kg"][0], 0.010 * pet)
        self.assertAlmostEqual(est["co2e_kg"][1], 0.040 * pet)
        self.assertAlmostEqual(est["energy_mj"][1], 0.040 * (0.27 + 28.59) * MJ_PER_MMBTU / SHORT_TON)
        # half an hour of belt: twice as much per hour
        self.assertAlmostEqual(est["per_hour"]["co2e_kg"][1], 2 * est["co2e_kg"][1])
        self.assertIn("does not measure mass", est["note"])

    def test_metal_range_spans_steel_to_aluminium(self):
        est = impact.estimate(np.array([0, 2]), self.NAMES, [1])
        self.assertIsNone(est["per_hour"])                        # no stream time, no rate
        self.assertAlmostEqual(est["co2e_kg"][0], 2 * 0.010 * (0.02 + 1.83) * 1000 / SHORT_TON)
        self.assertAlmostEqual(est["co2e_kg"][1], 2 * 0.060 * (0.02 + 9.13) * 1000 / SHORT_TON)

    def test_nothing_counted(self):
        est = impact.estimate(None, self.NAMES, [0])
        self.assertEqual((est["recovered_kg"], est["co2e_kg"], est["objects_recovered"]), ([0.0, 0.0], [0.0, 0.0], 0))

    def test_csv_columns_empty_for_contaminants(self):
        rows = impact.estimate(np.array([1, 1]), self.NAMES, [0])["classes"]
        self.assertEqual(impact.csv_columns(rows[0])["est_recovered_kg_high"], 0.04)
        self.assertEqual(set(impact.csv_columns(rows[1]).values()), {""})


class DashboardTest(unittest.TestCase):
    def test_snapshot_and_class_csv_carry_the_estimate(self):
        s = S.SessionStats(["pet", "metal"], "pet", [0], window=2, alert_share=0.35, fps=5.0)
        for k in range(3):
            s.add({"objects": 1, "purity_window": 1.0, "alert": False, "classes": np.array([0])}, [k + 1, 1], 10.0)
        im = s.snapshot()["impact"]
        self.assertEqual(im["objects_recovered"], 3)              # the unique count at the last frame
        self.assertAlmostEqual(im["recovered_kg"][1], 0.120)
        rows = S.class_rows(s.table())
        self.assertEqual(set(impact.CSV_FIELDS) - set(rows[0]), set())
        self.assertEqual(rows[1]["est_co2e_saved_kg_high"], "")


if __name__ == "__main__":
    unittest.main()
