"""The dashboard's local web server: the page (static/) and the JSON it reads.

Bound to 127.0.0.1 only. A request is answered only if its Host header names this server, and a request
that changes anything must be a JSON POST from the page itself (its Origin is checked), so another web
page open in the same browser cannot start runs or read the data.

    GET  /                      the page                    GET  /api/info      what is installed and how it is set
    GET  /api/state             the run, as numbers         GET  /api/frame     the newest annotated frame (waits for it)
    GET  /api/history           saved runs                  GET  /api/export    CSV, PDF, video of a run
    GET  /api/xai/cases|thumb|explain|live|live_explain     the "Explainable AI" page
    GET  /api/review, /api/review/crop                      the review queue (active learning)
    GET  /api/code/map|file|search                          the code map: topic -> file and line (read only)
    GET  /reports/...           the stage reports (read only)
    POST /api/start|stop|image|pick|open|shutdown|review/label|code/open
"""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..core import REPO, read_json, to_jsonable
from ..quality_control import review as RV
from . import codemap as CM
from . import session as S

STATIC = Path(__file__).resolve().parent / "static"
REPORT_TYPES = {".html", ".png", ".jpg", ".jpeg", ".md", ".json", ".csv", ".svg"}
PICK_SCRIPT = r"""
import sys, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
kind = sys.argv[1]
if kind == "folder":
    p = filedialog.askdirectory(title="Folder of frames")
elif kind == "image":
    p = filedialog.askopenfilename(title="Image of the belt", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
else:
    p = filedialog.askopenfilename(title="Video of the belt", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
sys.stdout.buffer.write((p or "").encode("utf-8"))
"""
DEFINITIONS = {
    "objects_counted": "Tracks the tracker confirmed, each object once.",
    "purity": "Count purity of the target stream: target objects / all objects seen in the last {window} frames "
              "(5 s of the 5-fps footage). The alert rule watches this number.",
    "efficiency": "Target-stream objects / all objects counted since the start, each object once. On a belt meant to carry "
                  "the target stream every other object is a sorting error. An image-count proxy, never a mass.",
    "fps": "1000 / median time of the chain per frame (detector, tracker, monitor, drawing) over the last 25 frames, as "
           "measured in this run. A GPU that waits between frames drops to a low-power state, so a stream played in real "
           "time shows a lower figure than one played as fast as possible; what counts is that it stays above the "
           "stream's own frame rate.",
    "alert": "The application's rule: contaminants above {alert}% of the objects in the last {window} frames.",
    "forecast": "The LSTM's forecast of the next 2 s puts the purity below the alert line while no alert is on.",
}


class BadRequest(Exception):
    pass


class App:
    """Everything the request threads share."""

    def __init__(self, cpu=False, outputs=None, make_session=None, xai=None):
        self.cpu, self.outputs = bool(cpu), Path(outputs or S.OUTPUTS)
        self.lock = threading.Lock()
        self.session = None
        self.image = None                    # the last single image: record, JPEG, frame and result
        self._make_session = make_session or S.LiveSession
        self._xai = xai
        self.last_request = time.time()
        self.started = time.time()
        self._info = None

    # ---- what is installed ------------------------------------------------ #
    @property
    def xai(self):
        if self._xai is None:
            from .explain import XaiService
            self._xai = XaiService(self.cpu)
        return self._xai

    def info(self):
        if self._info is None:
            import torch
            from ..app.pipeline import PALETTE
            cfg = S.stream_settings()
            detect = REPO / "models" / "detect" / "selected.json"
            names = read_json(detect)["class_names"] if detect.exists() else []
            demo = REPO / "demo" / "sortwaste_test_scene.json"
            cuda = torch.cuda.is_available()
            self._info = {
                "project": str(REPO), "detector": detect.exists(),
                "detector_run": read_json(detect).get("run") if detect.exists() else None,
                "forecaster": (REPO / "models" / "qc" / "selected.json").exists() or (REPO / "models" / "lstm" / "selected.json").exists(),
                "cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None, "cpu_only": self.cpu,
                "class_names": names, "colours": PALETTE, "streams": cfg["streams"]["sortwaste"],
                "default_target": cfg["default_target"]["sortwaste"], "window_frames": int(cfg["window_frames"]),
                "alert_share": float(cfg["alert_contaminant_share"]),
                "demo": read_json(demo) if demo.exists() else None,
                "demo_possible": (REPO / "demo" / "sortwaste_test_scene.mp4").exists()
                                 or (REPO / "data" / "processed" / "sortwaste" / "test.json").exists(),
                "reports": {name: (REPO / "reports" / rel).exists() for name, rel in
                            (("metrics", "dashboard.html"), ("explain", "explain/EXPLAIN_REPORT.md"))},
                "definitions": {k: v.format(window=int(cfg["window_frames"]), alert=round(100 * float(cfg["alert_contaminant_share"])))
                                for k, v in DEFINITIONS.items()}}
        out = dict(self._info)
        out["xai"] = self.xai.cases.describe()
        return out

    # ---- runs -------------------------------------------------------------- #
    def start(self, body):
        mode = body.get("mode")
        if mode not in ("demo", "video", "camera"):
            raise BadRequest("mode must be demo, video or camera")
        path = (body.get("path") or "").strip().strip('"') or None
        if mode == "video" and (not path or not Path(path).exists()):
            raise BadRequest("Choose a video file or a folder of frames that exists.")
        target = body.get("target") or None
        if target is not None and target not in S.stream_settings()["streams"]["sortwaste"]:
            raise BadRequest(f"unknown target stream {target}")
        speed = float(body.get("speed", 1.0))
        if not 0 <= speed <= 64:
            raise BadRequest("speed must be between 0 (as fast as possible) and 64")
        with self.lock:
            if self.session is not None and self.session.active:
                raise BadRequest("A run is in progress: stop it first.")
            self.session = self._make_session(mode, path=path, index=int(body.get("index", 0)), target=target,
                                              cpu=bool(body.get("cpu", self.cpu)), speed=speed, outputs=self.outputs).start()
            self.image = None
        return {"ok": True}

    def stop(self):
        if self.session is not None:
            self.session.stop()
        return {"ok": True}

    def state(self):
        s = self.session
        out = s.snapshot() if s is not None else {"state": "idle", "error": None, "session": None, "frame_id": 0}
        if self.image is not None:
            out["image"] = self.image["record"]
        return out

    def analyse_image(self, body):
        """One image through the chain, saved like the application's image mode."""
        from ..app.__main__ import run_image
        path = (body.get("path") or "").strip().strip('"')
        if not path or not Path(path).is_file():
            raise BadRequest("Choose an image file that exists.")
        with self.lock:
            if self.session is not None and self.session.active:
                raise BadRequest("A run is in progress: stop it first.")
        frame = cv2.imread(path)
        if frame is None:
            raise BadRequest(f"This file is not an image OpenCV can read: {path}")
        pipe = S.make_pipeline(body.get("target") or None, bool(body.get("cpu", self.cpu)))
        out = self.outputs / f"image_{Path(path).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)
        result, drawn, r = run_image(pipe, frame, path, out)
        ok, jpeg = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 88])
        names = pipe.class_names
        counts = np.bincount(np.asarray(r["classes"], dtype=np.int64), minlength=len(names))
        target = set(pipe.monitor.target_ids)
        record = {"path": path, "out_dir": str(out), "run": out.name, "objects": len(result["objects"]),
                  "purity": S.none_if_nan(r["purity_window"]), "target": pipe.monitor.target,
                  "contaminants": int(sum(counts[c] for c in range(len(names)) if c not in target)),
                  "materials": [{"class": names[c], "index": c, "target": c in target, "count": int(counts[c])}
                                for c in range(len(names))],
                  "threshold": pipe.count_threshold, "token": int(time.time() * 1000)}
        self.image = {"record": record, "jpeg": jpeg.tobytes() if ok else None, "frame": frame, "result": r, "names": names}
        return record

    def current_frame(self, after, timeout=1.0):
        """(id, JPEG) of the newest annotated frame of the run (or of the last single image)."""
        if self.image is not None and self.image["jpeg"]:
            token = self.image["record"]["token"]
            return (token, self.image["jpeg"]) if token != after else (after, None)
        s = self.session
        if s is None:
            return after, None
        return s.frame_jpeg(after, timeout)

    # ---- exports ----------------------------------------------------------- #
    def run_folder(self, run_id):
        if run_id == "current":
            s = self.session
            if s is None or s.stats is None or s.out_dir is None or not len(s.stats):
                raise BadRequest("There is no run to export yet.")
            if s.active:
                s.stats.save(s.out_dir)                      # the run so far
            return s.out_dir
        folder = S.run_dir(run_id, self.outputs)
        if folder is None:
            raise BadRequest("no such run")
        return folder

    def export(self, run_id, kind):
        """(file name, content type, bytes) of one export of a run."""
        folder = self.run_folder(run_id)
        name = folder.name
        if kind in ("frames", "video", "summary"):
            file, ctype = {"frames": ("frames.csv", "text/csv"), "video": ("annotated.mp4", "video/mp4"),
                           "summary": ("summary.json", "application/json")}[kind]
            if not (folder / file).is_file():
                raise BadRequest(f"this run has no {file}")
            return f"{name}_{file}", ctype, (folder / file).read_bytes()
        if kind in ("classes", "alerts", "pdf") and not (folder / "frames.csv").is_file():
            raise BadRequest("this run has no frames.csv to build the export from")
        if kind == "pdf":
            from .report import build_pdf
            return f"{name}_report.pdf", "application/pdf", build_pdf(folder).read_bytes()
        if kind in ("classes", "alerts"):
            tb = S.load_saved(folder)
            if kind == "alerts":
                text = S.csv_text(S.event_rows(tb), S.EVENT_FIELDS)
            else:
                counts = S.final_counts(tb)
                total = int(counts.sum()) if counts is not None else 0
                target = set(tb["target_ids"])
                est = S.impact_of(tb)["classes"]
                rows = [{"class": n, "in_target_stream": "yes" if c in target else "no",
                         "objects_counted": int(counts[c]) if counts is not None else "",
                         "share_of_counted": round(int(counts[c]) / total, 4) if total else "",
                         **S.impact.csv_columns(est[c])}
                        for c, n in enumerate(tb["class_names"])]
                text = S.csv_text(rows, S.CLASS_FIELDS)
            return f"{name}_{kind}.csv", "text/csv", text.encode("utf-8")
        raise BadRequest("kind must be frames, classes, alerts, pdf, video or summary")

    # ---- review queue (active learning) ----------------------------------- #
    def review_state(self):
        names = self.info()["class_names"]
        counts = {}
        for r in RV.verified_rows():
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        return {"items": RV.pending(limit=120), "queued": RV.queue_size(), "verified": counts,
                "labels": list(names) + list(RV.EXTRA_LABELS), "verified_folder": str(RV.VERIFIED)}

    def review_label(self, body):
        return RV.label(str(body.get("id", "")), str(body.get("label", "")), self.info()["class_names"])

    def open_folder(self, run_id):
        folder = self.run_folder(run_id) if run_id else self.outputs
        if os.name == "nt":
            os.startfile(str(folder))                        # noqa: S606 - a folder of this project, checked above
        return {"ok": True, "folder": str(folder)}

    def pick(self, kind):
        if kind not in ("image", "video", "folder"):
            raise BadRequest("kind must be image, video or folder")
        done = subprocess.run([sys.executable, "-c", PICK_SCRIPT, kind], capture_output=True, timeout=900)
        return {"path": done.stdout.decode("utf-8", "replace").strip() or None}

    # ---- explanations ------------------------------------------------------ #
    def live_objects(self):
        if self.image is not None:
            im = self.image
            return self.xai.freeze(im["frame"], im["result"], im["names"], f"image {Path(im['record']['path']).name}")
        s = self.session
        if s is None or s.last is None or s.stats is None:
            raise BadRequest("No frame yet: start a run or analyse an image first.")
        last = s.last
        # counted from 1, as on the page ("frame 195 of 195")
        return self.xai.freeze(last["frame"], last["result"], s.stats.class_names, f"frame {last['index'] + 1} of {s.source_name}")


def _int(query, key, default=None):
    value = query.get(key, [None])[0]
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError:
        raise BadRequest(f"{key} must be a whole number") from None


class Handler(BaseHTTPRequestHandler):
    server_version = "WasteSortingDashboard/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt, *args):                       # quiet: the console is for the server's own lines
        pass

    # ---- plumbing ---------------------------------------------------------- #
    def _host_ok(self):
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(to_jsonable(body), allow_nan=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") or ctype == "application/json" else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _error(self, status, message):
        self._send(status, {"error": message})

    def _file(self, path, root):
        try:
            full = path.resolve()
            full.relative_to(root.resolve())
        except (ValueError, OSError):
            return self._error(404, "not found")
        if not full.is_file():
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(full.name)[0] or "application/octet-stream"
        if full.suffix == ".js":
            ctype = "text/javascript"
        if full.suffix == ".md":
            ctype = "text/plain"
        self._send(200, full.read_bytes(), ctype)

    # ---- GET --------------------------------------------------------------- #
    def do_GET(self):                                        # noqa: N802 - the name http.server calls
        if not self._host_ok():
            return self._error(403, "this server answers only on 127.0.0.1")
        self.app.last_request = time.time()
        url = urlparse(self.path)
        q = parse_qs(url.query)
        route = url.path
        try:
            if route == "/":
                return self._file(STATIC / "index.html", STATIC)
            if route.startswith("/static/"):
                return self._file(STATIC / route[len("/static/"):], STATIC)
            if route.startswith("/reports/"):
                rel = Path(route[len("/reports/"):])
                if rel.suffix.lower() not in REPORT_TYPES:
                    return self._error(404, "not found")
                return self._file(REPO / "reports" / rel, REPO / "reports")
            if route == "/api/info":
                return self._send(200, self.app.info())
            if route == "/api/state":
                return self._send(200, self.app.state())
            if route == "/api/history":
                return self._send(200, {"runs": S.past_runs(self.app.outputs)})
            if route == "/api/frame":
                fid, jpeg = self.app.current_frame(_int(q, "after", 0), 1.0)
                if jpeg is None:
                    return self._send(204, b"", "image/jpeg", {"X-Frame-Id": str(fid)})
                return self._send(200, jpeg, "image/jpeg", {"X-Frame-Id": str(fid)})
            if route == "/api/export":
                name, ctype, data = self.app.export(q.get("run", ["current"])[0], q.get("kind", [""])[0])
                return self._send(200, data, ctype, {"Content-Disposition": f'attachment; filename="{name}"'})
            if route == "/api/xai/cases":
                cases = self.app.xai.cases
                if not cases.available:
                    raise BadRequest(cases.reason)
                return self._send(200, cases.select(q.get("model", [cases.groups[0]])[0], q.get("kind", ["errors"])[0],
                                                    _int(q, "true"), _int(q, "predicted"), q.get("order", [None])[0],
                                                    _int(q, "offset", 0), min(200, _int(q, "limit", 60))))
            if route == "/api/xai/thumb":
                cases = self.app.xai.cases
                i = _int(q, "i", -1)
                if not cases.available or not 0 <= i < cases.n:
                    return self._error(404, "no such case")
                return self._send(200, cases.thumb(i), "image/jpeg", {"Cache-Control": "max-age=3600"})
            if route == "/api/xai/explain":
                return self._send(200, self.app.xai.explain_case(_int(q, "i", -1), q.get("model", [""])[0],
                                                                 q.get("stage", ["last"])[0], _int(q, "class")))
            if route == "/api/review":
                return self._send(200, self.app.review_state())
            if route == "/api/review/crop":
                return self._send(200, RV.crop_path(q.get("id", [""])[0]).read_bytes(), "image/png")
            if route == "/api/code/map":
                return self._send(200, {"topics": CM.load_map(), "files": CM.all_files(), "editor": CM.editor()})
            if route == "/api/code/file":
                rel = q.get("path", [""])[0]
                return self._send(200, {"path": rel, "lines": CM.read_lines(rel)})
            if route == "/api/code/search":
                return self._send(200, {"hits": CM.search(q.get("q", [""])[0])})
            if route == "/api/xai/live":
                return self._send(200, self.app.live_objects())
            if route == "/api/xai/live_explain":
                return self._send(200, self.app.xai.explain_frozen(_int(q, "j", -1), q.get("model", [""])[0],
                                                                   q.get("stage", ["last"])[0], _int(q, "class")))
            return self._error(404, "not found")
        except (BadRequest, ValueError) as e:
            return self._error(400, str(e))
        except Exception as e:                               # the page shows it; the server keeps running
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- POST -------------------------------------------------------------- #
    def do_POST(self):                                       # noqa: N802
        if not self._host_ok():
            return self._error(403, "this server answers only on 127.0.0.1")
        origin = self.headers.get("Origin")
        port = self.server.server_address[1]
        if origin is not None and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            return self._error(403, "requests from other pages are refused")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self._error(415, "send JSON")
        self.app.last_request = time.time()
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1_000_000:
                return self._error(413, "too large")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise BadRequest("send a JSON object")
            route = urlparse(self.path).path
            if route == "/api/start":
                return self._send(200, self.app.start(body))
            if route == "/api/stop":
                return self._send(200, self.app.stop())
            if route == "/api/image":
                return self._send(200, self.app.analyse_image(body))
            if route == "/api/pick":
                return self._send(200, self.app.pick(body.get("kind")))
            if route == "/api/review/label":
                return self._send(200, self.app.review_label(body))
            if route == "/api/open":
                return self._send(200, self.app.open_folder(body.get("run")))
            if route == "/api/code/open":
                return self._send(200, CM.open_in_editor(body.get("path"), body.get("line")))
            if route == "/api/shutdown":
                self._send(200, {"ok": True})
                threading.Thread(target=self.server.stop, daemon=True).start()
                return None
            return self._error(404, "not found")
        except (BadRequest, ValueError) as e:
            return self._error(400, str(e))
        except Exception as e:
            return self._error(500, f"{type(e).__name__}: {e}")


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port=8765, app=None, tries=20):
        self.app = app or App()
        last = None
        for candidate in ([0] if port == 0 else range(port, port + tries)):
            try:
                super().__init__(("127.0.0.1", candidate), Handler)
                break
            except OSError as e:                             # the port is taken: try the next one
                last = e
        else:
            raise OSError(f"no free port from {port} to {port + tries - 1}: {last}")

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def stop(self):
        if self.app.session is not None:
            self.app.session.stop()
            self.app.session.join(10)
        self.shutdown()

    def watch_idle(self, seconds):
        """Stop the server once no page has asked for anything for `seconds` and no run is in progress."""
        def loop():
            while True:
                time.sleep(2.0)
                s = self.app.session
                if (s is None or not s.active) and time.time() - self.app.last_request > seconds:
                    print(f"[dashboard] no page has been open for {seconds:.0f} s: stopping", flush=True)
                    self.stop()
                    return
        threading.Thread(target=loop, name="wsc-idle", daemon=True).start()

