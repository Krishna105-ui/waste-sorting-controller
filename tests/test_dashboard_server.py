"""The dashboard's local web server (wsc/dashboard/server.py): what it refuses and what it serves.

The server is started on a free port with a stand-in for the run (no model is loaded), so these tests
check the HTTP layer: requests that name another host, POSTs from another page or without JSON, paths
that try to leave the page's folder or the reports, and the exports of a saved run.
"""
import http.client
import json
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.dashboard import session as S  # noqa: E402
from wsc.dashboard.server import App, DashboardServer  # noqa: E402


class StandInSession:
    """Records how it was started; never runs anything."""

    started = []

    def __init__(self, mode, **kwargs):
        self.mode, self.kwargs, self.state = mode, kwargs, "running"
        self.stats = self.out_dir = self.last = None

    def start(self):
        StandInSession.started.append((self.mode, self.kwargs))
        return self

    @property
    def active(self):
        return self.state == "running"

    def stop(self):
        self.state = "stopped"

    def join(self, timeout=None):
        pass

    def snapshot(self):
        return {"state": self.state, "error": None, "session": {"mode": self.mode}, "frame_id": 0}


def saved_run(outputs, name="dashboard_video_belt_20261117_120000"):
    """A small run saved the way the dashboard saves one."""
    stats = S.SessionStats(["pet", "metal"], "pet", [0], window=2, alert_share=0.35, fps=5.0, source="belt.mp4")
    unique = np.zeros(2, dtype=np.int64)
    for classes, new in (([0, 0], [0, 0]), ([0, 1], [1]), ([1, 1], []), ([1], [])):
        unique += np.bincount(np.asarray(new, dtype=np.int64), minlength=2)
        purity = classes.count(0) / len(classes)
        stats.add({"objects": len(classes), "classes": np.array(classes), "purity_window": purity,
                   "window_full": True, "alert": purity < 0.65}, unique, chain_ms=20.0)
    stats.finish()
    return stats.save(Path(outputs) / name)


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = Path(tempfile.mkdtemp(prefix="wsc_server_"))
        cls.saved = saved_run(cls.outputs)
        cls.server = DashboardServer(0, App(outputs=cls.outputs, make_session=StandInSession, xai=object()))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.outputs, ignore_errors=True)

    def setUp(self):
        StandInSession.started.clear()
        self.server.app.session = None

    def request(self, method, path, body=None, headers=None, host=None):
        # 60 s, not 10: the first PDF export on a fresh machine also builds matplotlib's font cache.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        h = {"Host": host or f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, r.getheader("Content-Type") or "", data

    def post(self, path, payload, origin=None, ctype="application/json"):
        headers = {"Content-Type": ctype}
        if origin is not False:
            headers["Origin"] = origin or f"http://127.0.0.1:{self.port}"
        return self.request("POST", path, json.dumps(payload).encode(), headers)

    # ---- what is refused ---------------------------------------------------- #
    def test_another_host_name_is_refused(self):
        # a page on another site that resolves its own name to 127.0.0.1 sends its own Host header
        status, _, _ = self.request("GET", "/api/state", host=f"evil.example:{self.port}")
        self.assertEqual(status, 403)
        status, _, _ = self.request("GET", "/api/state", host=f"localhost:{self.port}")
        self.assertEqual(status, 200)

    def test_posts_from_another_page_or_without_json_are_refused(self):
        self.assertEqual(self.post("/api/start", {"mode": "demo"}, origin="http://evil.example")[0], 403)
        self.assertEqual(self.post("/api/start", {"mode": "demo"}, ctype="text/plain")[0], 415)
        self.assertEqual(StandInSession.started, [])
        status, _, _ = self.post("/api/start", {"mode": "demo"}, origin=False)     # same-origin fetches may omit it
        self.assertEqual(status, 200)
        self.assertEqual(StandInSession.started[0][0], "demo")

    def test_start_checks_its_inputs(self):
        for payload, word in (({"mode": "shell"}, "mode"), ({"mode": "video", "path": "Z:/no/such/file.mp4"}, "exists"),
                              ({"mode": "demo", "target": "gold"}, "target"), ({"mode": "demo", "speed": 1000}, "speed")):
            status, _, data = self.post("/api/start", payload)
            self.assertEqual(status, 400, payload)
            self.assertIn(word, json.loads(data)["error"], payload)
        self.assertEqual(StandInSession.started, [])

    def test_a_second_run_waits_for_the_first(self):
        self.assertEqual(self.post("/api/start", {"mode": "demo"})[0], 200)
        status, _, data = self.post("/api/start", {"mode": "demo"})
        self.assertEqual(status, 400)
        self.assertIn("in progress", json.loads(data)["error"])
        self.assertEqual(self.post("/api/stop", {})[0], 200)
        self.assertEqual(self.post("/api/start", {"mode": "demo", "speed": 0})[0], 200)
        self.assertEqual(StandInSession.started[-1][1]["speed"], 0.0)

    def test_paths_cannot_leave_the_page_or_the_reports(self):
        for path in ("/static/../server.py", "/static/..%2fserver.py", "/reports/../configs/acceptance.yaml",
                     "/reports/../wsc/dashboard/server.py", "/reports/../README.md", "/reports/../docs/REPORT.md",
                     "/reports/..\\README.md"):
            status, _, _ = self.request("GET", path)
            self.assertEqual(status, 404, path)
        status, ctype, data = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Waste Sorting Controller", data)
        self.assertEqual(self.request("GET", "/static/app.js")[1].split(";")[0], "text/javascript")

    def test_exports_name_only_saved_runs(self):
        for run in ("..", "../outputs", "current", "missing_run"):
            status, _, _ = self.request("GET", f"/api/export?run={run}&kind=frames")
            self.assertEqual(status, 400, run)
        status, _, _ = self.request("GET", f"/api/export?run={self.saved.name}&kind=passwords")
        self.assertEqual(status, 400)

    # ---- what is served ----------------------------------------------------- #
    def test_history_and_exports_of_a_saved_run(self):
        status, _, data = self.request("GET", "/api/history")
        self.assertEqual(status, 200)
        runs = json.loads(data)["runs"]
        self.assertEqual([r["id"] for r in runs], [self.saved.name])
        self.assertEqual(runs[0]["objects"], 3)

        status, ctype, data = self.request("GET", f"/api/export?run={self.saved.name}&kind=classes")
        self.assertEqual((status, ctype.split(";")[0]), (200, "text/csv"))
        lines = data.decode("utf-8").splitlines()
        self.assertEqual(lines[0], "class,in_target_stream,objects_counted,share_of_counted," + ",".join(S.impact.CSV_FIELDS))
        # 2 PET bottles of 10-40 g, WARM PET saving (0.02 + 1.04) t CO2e and (0.27 + 28.59) million Btu per short ton
        self.assertEqual(lines[1:], ["pet,yes,2,0.6667,0.02,0.08,0.0234,0.0935,0.6713,2.6851", "metal,no,1,0.3333,,,,,,"])

        status, _, data = self.request("GET", f"/api/export?run={self.saved.name}&kind=alerts")
        rows = data.decode("utf-8").splitlines()
        self.assertEqual(status, 200)
        self.assertEqual(len(rows), 2)                                         # header and the one alert (frames 1-3)
        self.assertTrue(rows[1].startswith("contamination alert,1,"), rows[1])

        status, ctype, data = self.request("GET", f"/api/export?run={self.saved.name}&kind=pdf")
        self.assertEqual((status, ctype), (200, "application/pdf"))
        self.assertEqual(data[:5], b"%PDF-")

    def test_state_without_a_run(self):
        status, _, data = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["state"], "idle")
        status, _, _ = self.request("GET", "/api/frame?after=0")
        self.assertEqual(status, 204)
        status, _, data = self.request("GET", "/api/xai/live")
        self.assertEqual(status, 400)
        self.assertIn("No frame yet", json.loads(data)["error"])


if __name__ == "__main__":
    unittest.main()
