"""The live dashboard's code map (configs/code_map.yaml, wsc/dashboard/codemap.py and its server routes).

Every place of the map must still point at a line that holds its text, so the map cannot go stale; the
source view must show the project's source files only (never data, weights, outputs or files outside the
repository); the editor is opened only for such a file and only from the page itself.
"""
import http.client
import json
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.dashboard import codemap as CM  # noqa: E402
from wsc.dashboard.server import App, DashboardServer  # noqa: E402


class CodeMapTest(unittest.TestCase):
    def test_every_place_points_at_its_text(self):
        topics = CM.load_map()
        self.assertGreaterEqual(len(topics), 30)
        self.assertEqual(len({t["id"] for t in topics}), len(topics))
        for t in topics:
            self.assertTrue(t["title"] and t["summary"] and t["places"], t["id"])
            for p in t["places"]:
                self.assertIsNotNone(p["line"], f"{t['id']}: '{p['find']}' is no longer in {p['path']}")
                self.assertIn(p["find"], CM.read_lines(p["path"])[p["line"] - 1], t["id"])

    def test_the_course_topics_are_there(self):
        text = " ".join(f"{t['title']} {' '.join(t.get('keys', []))}".lower() for t in CM.load_map())
        for word in ("forward", "backprop", "loss", "optimizer", "leakage", "augment", "f1", "confusion", "rmse",
                     "baseline", "seed", "checkpoint", "pretrained", "lstm", "cnn"):
            self.assertIn(word, text)

    def test_find_line_after_another_line(self):
        lines = ["class A:", "    def forward(self):", "class B:", "    def forward(self):"]
        self.assertEqual(CM.find_line(lines, "def forward"), 2)
        self.assertEqual(CM.find_line(lines, "def forward", after="class B"), 4)
        with self.assertRaises(LookupError):
            CM.find_line(lines, "def backward")
        with self.assertRaises(LookupError):
            CM.find_line(lines, "def forward", after="class C")

    def test_only_source_files_of_the_project(self):
        for rel in ("wsc/app/pipeline.py", "train.bat", "configs/detect.yaml", "requirements.txt", "docs/REPORT.md"):
            self.assertTrue(CM.source_path(rel).is_file(), rel)
        for rel in ("", "wsc", "../README.md", "wsc/../../README.md", str(REPO.parent / "x.py"), "C:/Windows/win.ini",
                    "models/detect/selected.json", "data/raw/x.py", ".git/config", "reports/dashboard.html",
                    "wsc/dashboard/static/app.js", "wsc/no_such_file.py"):
            with self.assertRaises(ValueError, msg=rel):
                CM.source_path(rel)

    def test_file_list_and_search(self):
        files = CM.all_files()
        self.assertIn("wsc/fundamentals/mlp.py", files)
        self.assertIn("train.bat", files)
        self.assertFalse([f for f in files if f.startswith(("data/", "models/", "outputs/", "reports/"))])
        hits = CM.search("def seed_everything")
        self.assertIn(("wsc/train/device.py", 10), [(h["path"], h["line"]) for h in hits])
        with self.assertRaises(ValueError):
            CM.search("x")

    def test_the_editor_gets_the_file_and_line_and_nothing_runs(self):
        with mock.patch.object(CM.subprocess, "Popen") as popen, mock.patch.object(CM.shutil, "which", return_value="code"):
            out = CM.open_in_editor("wsc/fundamentals/mlp.py", 54)
        args = popen.call_args[0][0]
        self.assertEqual(args[:2], ["code", "--goto"])
        self.assertTrue(args[2].endswith("mlp.py:54"))
        self.assertEqual(out["line"], 54)
        with mock.patch.object(CM.subprocess, "Popen") as popen, mock.patch.object(CM.shutil, "which", return_value=None):
            CM.open_in_editor("train.bat")
        self.assertEqual(popen.call_args[0][0][0], "notepad.exe")      # opened as text, never run


class CodeRoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outputs = Path(tempfile.mkdtemp(prefix="wsc_code_"))
        cls.server = DashboardServer(0, App(outputs=cls.outputs, make_session=None, xai=object()))
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.outputs, ignore_errors=True)

    def request(self, method, path, body=None, origin=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            headers.update({"Content-Type": "application/json", "Origin": origin or f"http://127.0.0.1:{self.port}"})
        conn.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=headers)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, json.loads(data)

    def test_map_file_and_search(self):
        status, data = self.request("GET", "/api/code/map")
        self.assertEqual(status, 200)
        self.assertTrue(data["topics"] and data["files"] and data["editor"])
        status, data = self.request("GET", "/api/code/file?path=wsc/core/__init__.py")
        self.assertEqual(status, 200)
        self.assertEqual(data["lines"], CM.read_lines("wsc/core/__init__.py"))
        status, data = self.request("GET", "/api/code/search?q=seed_everything")
        self.assertEqual(status, 200)
        self.assertTrue(data["hits"])

    def test_files_outside_the_sources_are_refused(self):
        for path in ("../README.md", "..%2fREADME.md", "models/detect/selected.json", "C:/Windows/win.ini"):
            status, data = self.request("GET", f"/api/code/file?path={path}")
            self.assertEqual(status, 400, path)
            self.assertIn("not a source file", data["error"])

    def test_open_only_from_the_page_and_only_a_source_file(self):
        with mock.patch.object(CM.subprocess, "Popen") as popen:
            self.assertEqual(self.request("POST", "/api/code/open", {"path": "train.bat", "line": 3},
                                          origin="http://evil.example")[0], 403)
            self.assertEqual(self.request("POST", "/api/code/open", {"path": "../README.md", "line": 1})[0], 400)
            self.assertEqual(self.request("POST", "/api/code/open", {"path": "train.bat", "line": "x"})[0], 400)
            popen.assert_not_called()
            status, data = self.request("POST", "/api/code/open", {"path": "train.bat", "line": 3})
        self.assertEqual(status, 200)
        self.assertEqual(data["path"], "train.bat")
        popen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
