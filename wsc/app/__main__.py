"""Waste Sorting and Recycling Quality Controller: the application.

    python -m wsc.app image  PATH [--show]   one image -> annotated image + JSON (--show: in a window until closed)
    python -m wsc.app video  PATH [--show]   a video file or a folder of frames -> annotated MP4, CSVs, summary
    python -m wsc.app camera [--index 0]     the webcam, live in a window (Tkinter), recorded like a video
    python -m wsc.app demo   [--show]        a SortWaste test scene assembled into a video, then processed

Outputs go to outputs/<mode>_<name>_<time>/. Started by run.bat.

The models were trained on two industrial belts filmed from above. On anything else (a desk under a
webcam, say) the detections will mostly be wrong; the camera mode shows the chain working, not a
validated measurement.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from collections import Counter
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..core import REPO, read_json, to_jsonable

CAMERA_NOTE = ("[app] NOTE: the models were trained on two industrial conveyor belts filmed from above. On anything "
               "else (a desk under a webcam, say) most detections will be wrong: this mode shows the chain working, "
               "not a validated measurement. Count purity is an image-based proxy, never mass purity.")
from ..quality_control.tracker import motion_text
from .pipeline import Pipeline

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def out_dir(mode, name):
    d = REPO / "outputs" / f"{mode}_{Path(name).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def frames_of(path):
    """Frames of a video file or of a folder of images (sorted by name), with the frame rate."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise SystemExit(f"no images in {path}")
        return (cv2.imread(str(f)) for f in files), 5.0, len(files)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def gen():
        while True:
            ok, frame = cap.read()
            if not ok:
                cap.release()
                return
            yield frame
    return gen(), fps, n


class Viewer:
    """A minimal live window with Tkinter (standard library): the installed OpenCV build has no GUI."""

    def __init__(self, title):
        import tkinter as tk
        self.tk = tk
        self.root = tk.Tk()
        self.root.title(title)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda e: self.close())
        self.root.bind("q", lambda e: self.close())

    def close(self):
        self.closed = True

    def show(self, frame_bgr, max_width=1280):
        if self.closed:
            return False
        if frame_bgr.shape[1] > max_width:
            f = max_width / frame_bgr.shape[1]
            frame_bgr = cv2.resize(frame_bgr, (max_width, int(frame_bgr.shape[0] * f)))
        ok, png = cv2.imencode(".png", frame_bgr)
        photo = self.tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.label.configure(image=photo)
        self.label.image = photo
        self.root.update()
        return not self.closed

    def hold(self, poll_seconds=0.05):
        """Keep the last frame on screen until the window is closed (or Esc / q)."""
        while not self.closed:
            self.root.update()
            time.sleep(poll_seconds)

    def destroy(self):
        try:
            self.root.destroy()
        except Exception:
            pass


def run_stream(pipe, frames, fps, total, out, show=False, title="", limit=0):
    names = pipe.class_names
    writer, viewer = None, Viewer(title) if show else None
    frame_rows, det_rows = [], []
    preview, preview_objects = None, -1          # the annotated frame with the most objects -> preview.png
    t0 = time.perf_counter()
    for k, frame in enumerate(frames):
        if frame is None or (limit and k >= limit):
            break
        r = pipe.process(frame)
        img = pipe.draw(frame, r)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
        if r["objects"] > preview_objects:
            preview, preview_objects = img, r["objects"]
        counts = np.bincount(r["classes"].astype(int), minlength=len(names))
        frame_rows.append({"frame": k, "objects": r["objects"], **{f"count_{n}": int(c) for n, c in zip(names, counts)},
                           "purity_window": r["purity_window"], "alert": int(r["alert"]),
                           "forecast_purity": r["forecast_purity"], "unknown_flagged": r["unknown_flagged"]})
        for b, s, c, t, u in zip(r["boxes"], r["scores"], r["classes"], r["track_ids"], r["unknown"]):
            det_rows.append({"frame": k, "track_id": int(t), "class": names[int(c)], "score": round(float(s), 4),
                             "unknown_inspect": int(u),
                             "x1": round(float(b[0]), 1), "y1": round(float(b[1]), 1), "x2": round(float(b[2]), 1),
                             "y2": round(float(b[3]), 1)})
        if viewer and not viewer.show(img):
            break
        if total and k % 50 == 0:
            print(f"[app] frame {k + 1}/{total}", flush=True)
    seconds = time.perf_counter() - t0
    if writer:
        writer.release()
    if viewer:
        viewer.destroy()
    if preview is not None:
        cv2.imwrite(str(out / "preview.png"), preview)
    for name, rows in (("frames.csv", frame_rows), ("detections.csv", det_rows)):
        if rows:
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    counts = pipe.tracker.counts()
    purities = [r["purity_window"] for r in frame_rows if not np.isnan(r["purity_window"])]
    summary = {"frames": len(frame_rows), "seconds": round(seconds, 2),
               "frames_per_second_end_to_end": round(len(frame_rows) / seconds, 2) if seconds else None,
               "detector": pipe.detector.run, "score_threshold": pipe.count_threshold,
               "target_stream": pipe.monitor.target, "unique_objects_per_class": dict(zip(names, counts.tolist())),
               "unique_objects": int(counts.sum()),
               "unique_object_purity": float(counts[pipe.monitor.target_ids].sum() / counts.sum()) if counts.sum() else None,
               "mean_window_purity": float(np.mean(purities)) if purities else None,
               "frames_in_alert": int(sum(r["alert"] for r in frame_rows)),
               "unknown_flagged": frame_rows[-1]["unknown_flagged"] if frame_rows else 0,
               "preview": {"file": "preview.png", "objects": int(preview_objects)} if preview is not None else None,
               "median_ms": {k: float(np.median([t[k] for t in pipe.timing])) for k in pipe.timing[0]} if pipe.timing else {},
               "note": "count purity from detections: an image-based proxy, not the mass purity of the stream"}
    (out / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    print(f"[app] {summary['frames']} frames, {summary['frames_per_second_end_to_end']} frames per second; "
          f"{summary['unique_objects']} objects counted; outputs in {out}", flush=True)
    return summary


def run_image(pipe, frame, path, out):
    """One image through the chain: annotated.png and result.json in `out`. Returns the stored record, the
    annotated image and the chain's own result."""
    r = pipe.process(frame)
    drawn = pipe.draw(frame, r, single_image=True)
    cv2.imwrite(str(out / "annotated.png"), drawn)
    names = pipe.class_names
    result = {"image": str(path), "detector": pipe.detector.run, "score_threshold": pipe.count_threshold,
              "objects": [{"class": names[int(c)], "score": float(s), "box": [float(v) for v in b]}
                          for b, s, c in zip(r["boxes"], r["scores"], r["classes"])],
              "count_purity": r["purity_window"], "target_stream": pipe.monitor.target}
    (out / "result.json").write_text(json.dumps(to_jsonable(result), indent=2), encoding="utf-8")
    return result, drawn, r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m wsc.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["image", "video", "camera", "demo"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--show", action="store_true", help="show the annotated frames in a window")
    ap.add_argument("--index", type=int, default=0, help="camera index")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU even if a GPU is present")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--target", help="target stream (configs/streams.yaml); default from that file")
    ap.add_argument("--detect-dir", help="folder with the detector's selected.json (default models/detect)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many frames")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    detect_dir = Path(args.detect_dir) if args.detect_dir else REPO / "models" / "detect"
    if not (detect_dir / "selected.json").exists():
        raise SystemExit(f"[app] no trained detector in {detect_dir}: run 'train.bat detect' first")
    pipe = Pipeline(device, detect_dir, precision=args.precision, target=args.target)
    if pipe.qc and pipe.qc.get("threshold_source") == "per class":
        thr = f"per-class score thresholds {', '.join(f'{t:g}' for t in pipe.thresholds)} (stage qc)"
    else:
        thr = f"score threshold {pipe.count_threshold:g}" + (" (stage qc)" if pipe.qc else "")
    if pipe.qc:
        thr += f", tracker motion {motion_text(pipe.tracker.motion)}"
    print(f"[app] detector {pipe.detector.run} on {device}, {thr}, "
          f"forecaster {'on' if pipe.forecaster else 'off (run train.bat lstm)'}", flush=True)

    if args.mode == "image":
        if not args.path:
            raise SystemExit("image mode needs a PATH")
        frame = cv2.imread(args.path)
        if frame is None:
            raise SystemExit(f"cannot read {args.path}")
        out = out_dir("image", args.path)
        result, drawn, r = run_image(pipe, frame, args.path, out)
        names = pipe.class_names
        per_class = Counter(names[int(c)] for c in r["classes"])
        purity = r["purity_window"]
        print(f"[app] {len(result['objects'])} objects"
              + (f" ({', '.join(f'{n} {k}' for n, k in per_class.most_common())})" if per_class else "")
              + (f"; {pipe.monitor.target} purity {100 * purity:.0f}%" if not np.isnan(purity) else ""), flush=True)
        print(f"[app] annotated image and result.json in {out}", flush=True)
        if args.show:
            print("[app] close the window, or press q, to finish", flush=True)
            viewer = Viewer(f"Waste sorting: {Path(args.path).name}")
            try:
                viewer.show(drawn)
                viewer.hold()
            finally:
                viewer.destroy()
        return 0
    if args.mode == "video":
        if not args.path:
            raise SystemExit("video mode needs a PATH (video file or folder of frames)")
        frames, fps, total = frames_of(args.path)
        run_stream(pipe, frames, fps, total, out_dir("video", args.path), args.show, "Waste sorting: video", args.limit)
        return 0
    if args.mode == "camera":
        print(CAMERA_NOTE, flush=True)
        cap = cv2.VideoCapture(args.index)
        if not cap.isOpened():
            raise SystemExit(f"camera {args.index} cannot be opened")

        def gen():
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        print("[app] camera: close the window or press q to stop", flush=True)
        try:
            run_stream(pipe, gen(), 10.0, 0, out_dir("camera", f"cam{args.index}"), True, "Waste sorting: camera", args.limit)
        finally:
            cap.release()
        return 0
    if args.mode == "demo":
        video = REPO / "demo" / "sortwaste_test_scene.mp4"
        if not video.exists():
            sys.path.insert(0, str(REPO / "tools"))
            import make_demo_video
            make_demo_video.main([])
        frames, fps, total = frames_of(video)
        summary = run_stream(pipe, frames, fps, total, out_dir("demo", video.name), args.show, "Waste sorting: demo",
                             args.limit)
        meta = read_json(REPO / "demo" / "sortwaste_test_scene.json")
        print(f"[app] annotated objects in this scene (ground truth): {meta['objects']} "
              f"({', '.join(f'{k} {v}' for k, v in meta['objects_per_class'].items() if v)}); "
              f"counted by the application: {summary['unique_objects']}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
