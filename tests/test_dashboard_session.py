"""The live dashboard's statistics (wsc/dashboard/session.py) on tables small enough to work out by hand,
a whole session on a scripted pipeline (no model needed), and a saved run read back and turned into the
CSV files and the PDF report.

Every number on the dashboard comes from these functions, so each one is checked against a value
written down here, not against the function's own output.
"""
import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.dashboard import session as S  # noqa: E402

NAMES = ["pet", "metal"]          # class 0 is the target stream, class 1 the contaminant


def table(alert, purity, counts=None, unique=None, forecast=None, horizon=0, finished=True, window=2):
    n = len(alert)
    return {"frame": list(range(n)), "t": [k / 5.0 for k in range(n)], "wall": None, "objects": [1] * n,
            "alert": list(alert), "purity": list(purity), "forecast": list(forecast or [None] * n),
            "counts": np.array(counts if counts is not None else [[1, 0]] * n, dtype=np.int64).reshape(-1, 2),
            "unique": None if unique is None else np.array(unique, dtype=np.int64).reshape(-1, 2),
            "chain_ms": None, "class_names": NAMES, "target": "pet", "target_ids": [0], "window": window,
            "alert_share": 0.35, "horizon": horizon, "finished": finished, "notes": []}


class RunsTest(unittest.TestCase):
    def test_runs_of_consecutive_frames(self):
        self.assertEqual(S.runs_of([0, 1, 1, 0, 1]), [(1, 3), (4, 5)])
        self.assertEqual(S.runs_of([1, 1]), [(0, 2)])
        self.assertEqual(S.runs_of([0, 0]), [])
        self.assertEqual(S.runs_of([]), [])

    def test_runs_close_together_are_merged(self):
        self.assertEqual(S.merge_runs([(0, 2), (4, 5), (10, 12)], 2), [(0, 5), (10, 12)])
        self.assertEqual(S.merge_runs([(0, 2), (5, 6)], 2), [(0, 2), (5, 6)])      # 3 frames apart: two events
        self.assertEqual(S.merge_runs([], 2), [])


class EventsTest(unittest.TestCase):
    def test_contamination_alerts(self):
        tb = table(alert=[0, 1, 1, 0, 1], purity=[0.9, 0.6, 0.5, 0.8, 0.6],
                   counts=[[2, 0], [1, 1], [1, 2], [2, 0], [1, 1]], finished=False)
        first, second = S.contamination_events(tb)
        self.assertEqual((first["frame"], first["frames"], first["frame_end"]), (1, 2, 2))
        self.assertEqual((first["purity_start"], first["purity_worst"], first["frame_worst"]), (0.6, 0.5, 2))
        # the window (2 frames) at the worst frame holds frames 1 and 2: 2 pet, 3 metal
        self.assertEqual(first["top_contaminants"], [{"class": "metal", "share": 0.6}])
        self.assertFalse(first["active"])
        # the last alert reaches the newest frame of a run still in progress: on now, no end yet
        self.assertTrue(second["active"])
        self.assertIsNone(second["frame_end"])
        tb["finished"] = True
        self.assertFalse(S.contamination_events(tb)[1]["active"])

    def test_forecast_warnings_merge_within_the_horizon_and_know_what_followed(self):
        # warning where the forecast is below 0.65 (alert share 0.35) and no alert is on
        forecast = [0.6, 0.6, None, 0.6, 0.9, 0.9, 0.9, 0.6, 0.9, 0.9]
        alert = [0] * 9 + [1]
        first, second = S.forecast_events(table(alert, [0.8] * 10, forecast=forecast, horizon=2))
        self.assertEqual((first["frame"], first["frames"]), (0, 4))           # frames 0-1 and 3, one apart: one warning
        self.assertFalse(first["followed_by_alert"])                          # no alert in frames 1-2
        self.assertEqual((second["frame"], second["frames"]), (7, 1))
        self.assertTrue(second["followed_by_alert"])
        self.assertEqual(second["frames_until_alert"], 2)                     # the alert is at frame 9
        self.assertEqual(S.forecast_events(table(alert, [0.8] * 10, forecast=forecast, horizon=0)), [])

    def test_what_followed_is_unknown_until_the_horizon_has_passed(self):
        tb = table([0, 0, 0], [0.8] * 3, forecast=[0.9, 0.9, 0.5], horizon=2, finished=False)
        self.assertIsNone(S.forecast_events(tb)[0]["followed_by_alert"])
        tb["finished"] = True
        self.assertFalse(S.forecast_events(tb)[0]["followed_by_alert"])

    def test_log_is_newest_first_and_the_csv_oldest_first(self):
        tb = table(alert=[0, 1, 0, 0], purity=[0.9, 0.6, 0.9, 0.9], forecast=[0.5, None, None, None], horizon=1)
        log = S.events(tb)
        self.assertEqual([e["kind"] for e in log], ["contamination", "forecast"])
        rows = S.event_rows(tb)
        self.assertEqual([r["kind"] for r in rows], ["forecast warning", "contamination alert"])
        self.assertEqual(rows[0]["followed_by_alert"], "yes")
        self.assertEqual(rows[1]["purity_at_start"], 0.6)


class SummaryNumbersTest(unittest.TestCase):
    def test_kpis(self):
        unique = [[1, 0], [2, 0], [2, 1], [3, 1]]
        tb = table(alert=[0, 0, 1, 0], purity=[1.0, None, 0.6, 0.8], unique=unique)
        tb["chain_ms"] = [10.0, 30.0, 20.0, 40.0]
        k = S.kpi(tb)
        self.assertEqual((k["frames"], k["objects_counted"], k["contaminants_counted"]), (4, 4, 1))
        self.assertAlmostEqual(k["efficiency"], 0.75)
        self.assertAlmostEqual(k["purity"], 0.8)
        self.assertAlmostEqual(k["purity_mean"], 0.8)                         # (1.0 + 0.6 + 0.8) / 3, the gap ignored
        self.assertEqual((k["frames_in_alert"], k["alerts_raised"]), (1, 1))
        self.assertAlmostEqual(k["alert_time_share"], 0.25)
        self.assertAlmostEqual(k["chain_ms_median"], 25.0)
        self.assertAlmostEqual(k["fps_processing"], 40.0)
        self.assertAlmostEqual(k["throughput_per_minute"], 60.0 * 4 / 0.6)    # 4 objects in 0.6 s of belt

    def test_empty_run(self):
        k = S.kpi(table([], []))
        self.assertEqual(k["frames"], 0)
        self.assertIsNone(k["purity"])
        self.assertEqual(S.series(table([], []))["t"], [])

    def test_lines_are_cut_into_buckets(self):
        n = 500
        tb = table([0] * n, [0.5] * n)
        se = S.series(tb, max_points=240)
        self.assertEqual(se["bucket_frames"], 3)                              # ceil(500 / 240)
        self.assertEqual(len(se["t"]), 167)
        self.assertEqual(se["t"][-1], tb["t"][-1])                           # each bucket ends at its last frame
        self.assertTrue(all(abs(v - 0.5) < 1e-12 for v in se["purity"]))

    def test_columns_per_window_never_go_negative(self):
        # frame 2: an object first counted as pet is relabelled metal, so pet loses one
        unique = [[1, 0], [2, 0], [1, 1], [1, 1]]
        tp = S.throughput(table([0] * 4, [1.0] * 4, unique=unique), max_bars=40)
        self.assertEqual(tp["bucket_frames"], 2)
        self.assertEqual((tp["target"], tp["contaminant"]), ([2, 0], [0, 1]))
        self.assertEqual(tp["partial"], [False, False])

    def test_materials(self):
        tb = table([0, 0, 0], [1.0] * 3, counts=[[1, 0], [0, 2], [3, 1]], unique=[[1, 0], [1, 2], [4, 3]])
        pet, metal = S.materials(tb)
        self.assertEqual((pet["counted"], pet["in_window"], pet["in_frame"], pet["target"]), (4, 3, 3, True))
        self.assertEqual((metal["counted"], metal["in_window"], metal["in_frame"], metal["target"]), (3, 3, 1, False))


class FakeDetector:
    run, score_threshold, device, amp = "fake_detector", 0.7, "cpu", False


class FakeTracker:
    motion = "belt"

    def __init__(self):
        self.total = np.zeros(2, dtype=np.int64)

    def counts(self):
        return self.total.copy()


class FakeMonitor:
    target, target_ids, window, alert_share = "pet", [0], 2, 0.35


class FakePipeline:
    """Plays a script of (classes in the frame, new objects counted) through the session."""

    class_names = NAMES
    count_threshold = 0.7
    forecaster = None

    def __init__(self, script):
        self.script, self.k = script, 0
        self.detector, self.tracker, self.monitor = FakeDetector(), FakeTracker(), FakeMonitor()
        self.history = []

    def process(self, frame):
        classes, new = self.script[self.k % len(self.script)]
        self.k += 1
        self.tracker.total += np.bincount(np.asarray(new, dtype=np.int64), minlength=2)
        self.history = (self.history + [classes])[-self.monitor.window:]
        seen = [c for f in self.history for c in f]
        purity = seen.count(0) / len(seen) if seen else float("nan")
        n = len(classes)
        return {"objects": n, "classes": np.array(classes, dtype=np.int64), "purity_window": purity,
                "window_full": len(self.history) == self.monitor.window, "alert": bool(seen) and 1 - purity > 0.35,
                "boxes": np.tile([10.0, 10.0, 30.0, 30.0], (n, 1)), "scores": np.full(n, 0.9),
                "track_ids": np.arange(n), "forecast_purity": None}

    def draw(self, frame, result):
        return frame


def frames(n):
    for _ in range(n):
        yield np.zeros((48, 64, 3), np.uint8)


class LiveSessionTest(unittest.TestCase):
    SCRIPT = [([0, 0], [0, 0]), ([0, 1], [1]), ([1, 1], [1]), ([0], [0])]

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="wsc_session_"))

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def run_session(self, n=4, speed=0.0):
        s = S.LiveSession("video", record=False, speed=speed, pipeline=FakePipeline(self.SCRIPT),
                          source=(frames(n), 5.0, n, "belt.mp4", None), outputs=self.out).start()
        s.join(20)
        return s

    def test_a_run_is_measured_and_saved(self):
        s = self.run_session()
        self.assertEqual(s.state, "finished", s.error)
        snap = s.snapshot()
        k = snap["kpi"]
        self.assertEqual((k["frames"], k["objects_counted"], k["contaminants_counted"]), (4, 5, 2))
        self.assertAlmostEqual(k["efficiency"], 0.6)
        # frames 3 and 4 (window of 2): classes [1, 1] and [0] -> one target object of three
        self.assertAlmostEqual(k["purity"], 1 / 3)
        self.assertEqual([e["kind"] for e in snap["events"]].count("contamination"), 1)
        self.assertTrue(s.out_dir.name.startswith("dashboard_video_belt_"))
        for name in ("summary.json", "frames.csv", "classes.csv", "alerts.csv", "preview.png"):
            self.assertTrue((s.out_dir / name).is_file(), name)
        summary = json.loads((s.out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["unique_objects_per_class"], {"pet": 3, "metal": 2})
        self.assertEqual((summary["made_by"], summary["state"], summary["detector"]), ("dashboard", "finished", "fake_detector"))

    def test_the_saved_run_reads_back_as_the_same_table(self):
        s = self.run_session()
        live, saved = s.stats.table(), S.load_saved(s.out_dir)
        for key in ("frame", "objects", "alert", "window_full"):
            self.assertEqual(live[key], saved[key], key)
        np.testing.assert_array_equal(live["counts"], saved["counts"])
        np.testing.assert_array_equal(live["unique"], saved["unique"])
        np.testing.assert_allclose(S.nan_array(live["purity"]), S.nan_array(saved["purity"]))
        self.assertEqual(saved["target_ids"], [0])
        live_kpi, saved_kpi = S.kpi(live), S.kpi(saved)
        for key in ("objects_counted", "efficiency", "purity_mean", "alerts_raised", "frames_in_alert"):
            self.assertEqual(live_kpi[key], saved_kpi[key], key)
        with open(s.out_dir / "classes.csv", newline="", encoding="utf-8") as f:
            rows = {r["class"]: r for r in csv.DictReader(f)}
        self.assertEqual((rows["pet"]["objects_counted"], rows["metal"]["in_target_stream"]), ("3", "no"))

    def test_history_lists_the_run_and_only_plain_names_are_accepted(self):
        s = self.run_session()
        runs = S.past_runs(self.out)
        self.assertEqual([r["id"] for r in runs], [s.out_dir.name])
        self.assertEqual((runs[0]["objects"], runs[0]["has_frames"], runs[0]["made_by"]), (5, True, "dashboard"))
        self.assertEqual(S.run_dir(s.out_dir.name, self.out), s.out_dir)
        for bad in ("..", ".", "", "a/b", "..\\outputs", s.out_dir.name + "/../x", "missing_run"):
            self.assertIsNone(S.run_dir(bad, self.out), bad)

    def test_stop_ends_a_paced_run(self):
        s = S.LiveSession("video", record=False, speed=1.0, pipeline=FakePipeline(self.SCRIPT),
                          source=(frames(10_000), 5.0, 10_000, "long.mp4", None), outputs=self.out).start()
        jid, jpeg = s.frame_jpeg(0, timeout=10)                  # wait for the first annotated frame
        self.assertGreater(jid, 0)
        self.assertEqual(bytes(jpeg[:2]), b"\xff\xd8")           # a JPEG
        s.stop()
        s.join(10)
        self.assertEqual(s.state, "stopped")
        self.assertLess(len(s.stats), 50)                         # at 5 frames per second it had no time for more
        self.assertTrue((s.out_dir / "frames.csv").is_file())     # a stopped run is saved too

    def test_a_failing_pipeline_is_reported_not_raised(self):
        class Broken(FakePipeline):
            def process(self, frame):
                raise RuntimeError("detector exploded")
        s = S.LiveSession("video", record=False, speed=0, pipeline=Broken(self.SCRIPT),
                          source=(frames(3), 5.0, 3, "x.mp4", None), outputs=self.out).start()
        s.join(10)
        self.assertEqual(s.state, "failed")
        self.assertIn("detector exploded", s.error)

    def test_pdf_report_of_a_saved_run(self):
        from wsc.dashboard.report import build_pdf
        s = self.run_session(n=12)
        path = build_pdf(s.out_dir)
        data = path.read_bytes()
        self.assertEqual(data[:5], b"%PDF-")
        self.assertEqual(data.count(b"/Type /Page") - data.count(b"/Type /Pages"), 3)


if __name__ == "__main__":
    unittest.main()
