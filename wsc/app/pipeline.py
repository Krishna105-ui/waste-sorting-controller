"""The application's processing chain, one frame at a time:

    frame -> detector -> tracker -> stream monitor (purity window, alert, LSTM forecast) -> drawing

Everything is loaded from what the training stages chose and saved (models/<stage>/selected.json),
so the application never re-decides a threshold. With the stage "qc" run (models/qc/selected.json,
made for the same detector): its score thresholds (one per class, or the single threshold of the
stage "detect": the student's decision, Q-02), the cross-class duplicate rule and the tracker
settings chosen there on validation (motion off, per track or by the belt's shift), and the
forecaster it names. Without it: the single
score threshold chosen on validation by the stage "detect", the default tracker, and the LSTM seed
chosen on validation by the stage "lstm".

Frames of any size are shrunk to fit a 640x384 canvas (the training canvas), centred, grey bands;
boxes are mapped back to the frame's own pixels.

With the stage "openset" run (models/openset/selected.json): the unknown-object check. Each box is cut out as the
training crops were, scored by the crop classifier, and a track whose mean score is above the threshold is drawn
and counted as "unknown - inspect". Flag only: purity, alerts and counts do not change.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ..core import REPO, read_json
from ..data.augment import normalize
from ..data.detection import PAD_GREY
from ..models.detection import RetinaNet, WasteYOLO, decode_retina, decode_yolo, retina_anchors
from ..models.sequence import StreamForecaster
from ..quality_control.filtering import select_detections
from ..quality_control.openset import UnknownCheck
from ..quality_control.purity import stream_class_ids
from ..quality_control.tracker import IoUTracker

CANVAS = (640, 384)                         # width, height
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
UNKNOWN_BGR = (255, 255, 255)               # flagged by the unknown-object check: white box, dark label


def bgr(hex_colour):
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def text_colour(colour_bgr):
    """Dark text on light label colours, white text on dark ones."""
    b, g, r = colour_bgr
    return (20, 20, 20) if 0.114 * b + 0.587 * g + 0.299 * r > 140 else (255, 255, 255)


def draw_label(img, text, x1, y1, colour_bgr, s=1.0):
    """A label on a filled box of the class colour, so it reads on any background: above the object's box,
    or just inside its top when there is no room above; shifted left to stay inside the image. Returns the
    label's rectangle (x1, y1, x2, y2)."""
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, max(1, int(s))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad = max(2, int(2 * s))
    w, h = tw + 2 * pad, th + base + 2 * pad
    lx = int(min(max(0, x1), max(0, img.shape[1] - w)))
    ly = int(y1 - h if y1 - h >= 0 else max(0, y1))
    cv2.rectangle(img, (lx, ly), (lx + w, ly + h), colour_bgr, -1)
    cv2.putText(img, text, (lx + pad, ly + pad + th), font, scale, text_colour(colour_bgr), thick, cv2.LINE_AA)
    return lx, ly, lx + w, ly + h


class Detector:
    def __init__(self, device, model_dir=None, precision="fp16", score_threshold=None):
        model_dir = Path(model_dir or REPO / "models" / "detect")
        sel = read_json(model_dir / "selected.json")
        self.kind, self.class_names = sel["kind"], sel["class_names"]
        self.score_threshold = float(score_threshold if score_threshold is not None else sel["score_threshold"])
        self.nms_iou = float(sel["config"]["nms_iou"])
        nc = len(self.class_names)
        self.model = WasteYOLO(nc) if self.kind == "yolo" else RetinaNet(nc)
        state = torch.load(model_dir / sel["weights"], map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.device = device
        self.model = self.model.to(device).eval()
        self.amp = precision == "fp16" and device.type == "cuda"
        self.anchors = None
        self.run = sel["run"]
        self.weights_mib = (model_dir / sel["weights"]).stat().st_size / 2**20

    @torch.no_grad()
    def __call__(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        scale = min(CANVAS[0] / w, CANVAS[1] / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        px, py = (CANVAS[0] - nw) // 2, (CANVAS[1] - nh) // 2
        small = cv2.cvtColor(cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.full((1, 3, CANVAS[1], CANVAS[0]), PAD_GREY, device=self.device)
        x[0, :, py:py + nh, px:px + nw] = torch.from_numpy(small).to(self.device).permute(2, 0, 1).float() / 255.0
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            out = self.model(normalize(x))
        if self.kind == "yolo":
            boxes, scores, classes = decode_yolo(out, self.model.nc, self.model.reg_max, conf=self.score_threshold,
                                                 iou=self.nms_iou)[0]
        else:
            if self.anchors is None:
                self.anchors = retina_anchors(out["shapes"], device=self.device)
            boxes, scores, classes = decode_retina(out, self.anchors, conf=self.score_threshold, iou=self.nms_iou)[0]
        boxes = boxes.float().cpu().numpy()
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / scale).clip(0, w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / scale).clip(0, h)
        return boxes, scores.float().cpu().numpy(), classes.cpu().numpy()


class Forecaster:
    """The LSTM chosen by the stage "lstm", fed with the same 24 features per frame."""

    def __init__(self, device, model_dir=None):
        model_dir = Path(model_dir or REPO / "models" / "lstm")
        sel = read_json(model_dir / "selected.json")
        a = sel["architecture"]
        self.model = StreamForecaster(sel["n_features"], len(sel["class_names"]), a["hidden"], a["layers"], a["dropout"],
                                      a["cell"])
        self.model.load_state_dict(torch.load(model_dir / sel["weights"], map_location="cpu", weights_only=True))
        self.model = self.model.to(device).eval()
        st = np.load(model_dir / sel["standardizer"])
        self.mean, self.std, self.n = st["mean"], st["std"], int(st["n_scaled"])
        self.input_len, self.horizon = int(sel["windows"]["input_len"]), int(sel["windows"]["horizon"])
        self.device = device

    @torch.no_grad()
    def __call__(self, features):
        x = np.array(features, dtype=np.float64)
        x[:, :self.n] = (x[:, :self.n] - self.mean) / self.std
        out = self.model(torch.as_tensor(x[None], dtype=torch.float32, device=self.device))
        return out["composition"].softmax(-1)[0].cpu().numpy(), float(torch.sigmoid(out["alert"])[0])


class StreamMonitor:
    """Count purity over the last `window` frames, the alert rule, and the forecast of the next frames."""

    def __init__(self, class_names, target=None, forecaster=None):
        cfg = yaml.safe_load((REPO / "configs" / "streams.yaml").read_text(encoding="utf-8"))
        self.class_names = class_names
        self.target = target or cfg["default_target"]["sortwaste"]
        self.target_ids = stream_class_ids(cfg["streams"]["sortwaste"], class_names, self.target)
        self.window = int(cfg["window_frames"])
        self.alert_share = float(cfg["alert_contaminant_share"])
        self.history = deque(maxlen=self.window)
        self.features = deque(maxlen=forecaster.input_len if forecaster else 1)
        self.forecaster = forecaster

    def update(self, classes, new_classes):
        n = len(self.class_names)
        counts = np.bincount(np.asarray(classes, int), minlength=n).astype(np.float64)
        new = np.bincount(np.asarray(new_classes, int), minlength=n).astype(np.float64)
        self.history.append(counts)
        total = counts.sum()
        self.features.append(np.concatenate([counts, new, counts / total if total else np.zeros(n)]))
        summed = np.sum(self.history, axis=0)
        purity = float(summed[self.target_ids].sum() / summed.sum()) if summed.sum() else float("nan")
        out = {"objects": int(total), "purity_window": purity, "window_full": len(self.history) == self.window,
               "alert": bool(not np.isnan(purity) and (1 - purity) > self.alert_share),
               "forecast_purity": float("nan"), "forecast_alert_probability": float("nan")}
        if self.forecaster and len(self.features) == self.forecaster.input_len:
            comp, p_alert = self.forecaster(list(self.features))
            out["forecast_purity"] = float(comp[self.target_ids].sum())
            out["forecast_alert_probability"] = p_alert
        return out


def load_qc(detect_dir, detector_run, qc_dir=None):
    """The stage-"qc" settings made for this detector (models/qc next to models/detect), or None."""
    detect_dir = Path(detect_dir or REPO / "models" / "detect")
    path = Path(qc_dir or detect_dir.parent / detect_dir.name.replace("detect", "qc"), "selected.json")
    if not path.exists():
        return None
    qc = read_json(path)
    return qc if qc.get("detector_run") == detector_run else None


class Pipeline:
    def __init__(self, device, detect_dir=None, lstm_dir=None, precision="fp16", target=None, score_threshold=None,
                 qc_dir=None, openset_dir=None, review_low=None):
        self.detector = Detector(device, detect_dir, precision, score_threshold)
        names = self.detector.class_names
        self.qc = None if score_threshold is not None else load_qc(detect_dir, self.detector.run, qc_dir)
        if self.qc is not None:
            self.thresholds = np.asarray(self.qc["thresholds"], dtype=np.float64)
            self.detector.score_threshold = float(self.thresholds.min())      # decode down to the lowest class threshold
            if lstm_dir is None:
                lstm_dir = REPO / self.qc["forecaster_dir"]
        else:
            self.thresholds = np.full(len(names), self.detector.score_threshold)
        # the review queue (configs/active.yaml) needs the detections below the thresholds too: decoding lower keeps
        # every detection above them unchanged (the detector's NMS lets a box suppress only lower-scoring ones)
        self.review_low = review_low
        if review_low is not None:
            self.detector.score_threshold = min(float(review_low), self.detector.score_threshold)
        trk = (self.qc or {}).get("tracker", {})
        self.agnostic_iou = trk.get("agnostic_iou")
        lstm_ok = Path(lstm_dir or REPO / "models" / "lstm", "selected.json").exists()
        self.forecaster = Forecaster(device, lstm_dir) if lstm_ok else None
        self.tracker = IoUTracker(len(names), iou_match=trk.get("iou_match", 0.3), max_age=trk.get("max_age", 2),
                                  min_hits=trk.get("min_hits", 2), motion=trk.get("motion", False))
        self.monitor = StreamMonitor(names, target, self.forecaster)
        openset_dir = Path(openset_dir or REPO / "models" / "openset")
        self.unknown = UnknownCheck(device, openset_dir) if (openset_dir / "selected.json").exists() else None
        self.min_hits = trk.get("min_hits", 2)
        self.unknown_logged = set()
        self.class_names = names
        self.frame_index = -1
        self.timing = []

    @property
    def count_threshold(self):
        """The lowest score a detection needs to count (the detector may decode lower for the review queue)."""
        return float(self.thresholds.min())

    def process(self, frame_bgr):
        t0 = time.perf_counter()
        self.frame_index += 1
        boxes, scores, classes = self.detector(frame_bgr)
        below = scores < self.thresholds[classes.astype(int)] if len(scores) else np.zeros(0, bool)
        uncertain = (boxes[below], scores[below], classes[below])
        boxes, scores, classes = select_detections(boxes, scores, classes, self.thresholds, self.agnostic_iou)
        t1 = time.perf_counter()
        before = self.tracker.next_id
        ids = self.tracker.update(boxes, scores, classes)
        new_classes = classes[ids >= before]
        state = self.monitor.update(classes, new_classes)
        t2 = time.perf_counter()
        unknown, flagged_new = np.zeros(len(boxes), bool), []
        if self.unknown is not None:
            from ..dashboard.explain import object_crops
            before_flagged = self.unknown.flagged(self.min_hits)
            crops, kept = object_crops(frame_bgr, boxes)
            unknown[kept] = self.unknown.update(ids[kept], self.unknown.scores(crops))
            now_flagged = self.unknown.flagged(self.min_hits)
            flagged_new = sorted(now_flagged - before_flagged - self.unknown_logged)   # one event per track
            self.unknown_logged.update(flagged_new)
        t3 = time.perf_counter()
        self.timing.append({"detector_ms": 1000 * (t1 - t0), "track_monitor_ms": 1000 * (t2 - t1),
                            "unknown_ms": 1000 * (t3 - t2)})
        return {"frame": self.frame_index, "boxes": boxes, "scores": scores, "classes": classes, "track_ids": ids,
                "new_classes": new_classes, "unknown": unknown, "unknown_new": flagged_new, "uncertain": uncertain,
                "unknown_flagged": len(self.unknown.flagged(self.min_hits)) if self.unknown is not None else 0, **state}

    def status_text(self, result, single_image=False):
        """The top bar. One image has no time window and no tracks (a track counts after `min_hits` frames), so
        it states the purity of the image and the objects in it instead."""
        p = result["purity_window"]
        purity = "--" if np.isnan(p) else f"{100 * p:.0f}%"
        if single_image:
            return f"{self.monitor.target} purity of this image: {purity}   objects in this image: {result['objects']}"
        return (f"{self.monitor.target} purity (last {self.monitor.window} frames): {purity}"
                + (f"   forecast next 2 s: {100 * result['forecast_purity']:.0f}%" if not np.isnan(result["forecast_purity"]) else "")
                + f"   objects counted: {sum(self.tracker.counts())}"
                + (f"   unknown, inspect: {result.get('unknown_flagged', 0)}" if self.unknown is not None else ""))

    def draw(self, frame_bgr, result, single_image=False):
        img = frame_bgr.copy()
        s = max(1.0, img.shape[1] / 960)
        unknown = result.get("unknown", np.zeros(len(result["boxes"]), bool))
        for b, sc, c, t, u in zip(result["boxes"], result["scores"], result["classes"], result["track_ids"], unknown):
            colour = UNKNOWN_BGR if u else bgr(PALETTE[int(c) % len(PALETTE)])
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, max(1, int(2 * s)))
            text = f"UNKNOWN - inspect #{int(t)} ({self.class_names[int(c)]}?)" if u else f"{self.class_names[int(c)]} #{int(t)} {sc:.2f}"
            draw_label(img, text, x1, y1, colour, s)
        bar_h = int(34 * s)
        cv2.rectangle(img, (0, 0), (img.shape[1], bar_h), (30, 30, 30), -1)
        cv2.putText(img, self.status_text(result, single_image), (int(8 * s), int(23 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (255, 255, 255), max(1, int(s)))
        if result["alert"]:
            cv2.rectangle(img, (0, bar_h), (img.shape[1], 2 * bar_h), (40, 40, 200), -1)
            cv2.putText(img, f"CONTAMINATION ALERT: contaminants above {100 * self.monitor.alert_share:.0f}% of objects",
                        (int(8 * s), int(bar_h + 23 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (255, 255, 255), max(1, int(s)))
        return img
