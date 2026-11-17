"""The "Explainable AI" page: which test crops can be inspected, Grad-CAM on demand, and a second opinion on
the objects of the frame the application is looking at.

Two sources of crops, the same interface:
  the test split   every prepared test crop, where data/processed/ is present (rows of reports/explain/data/test_cases.npz)
  the case bank    the difficult and reference cases the stage "explain" stored with the models (models/explain/case_bank.npz)

Heatmaps are never stored: each one is computed with the stored weights when a crop is opened.
"""
from __future__ import annotations

import base64
import threading

import cv2
import numpy as np
import yaml

from ..core import REPO, read_json
from ..data import crops as crop_data
from ..explain.gradcam import GROUPS, STAGE_NAMES, Explainer, available_groups, heat_overlay

TAGS = {1: "confident error", 2: "uncertain", 4: "correct, for reference"}
KINDS = ("errors", "uncertain", "disagree", "correct", "all")
UNCERTAIN_BELOW = 0.5          # "uncertain": the top probability is below one half


def data_url(rgb, fmt=".png"):
    ok, buf = cv2.imencode(fmt, np.ascontiguousarray(rgb[..., ::-1]))
    if not ok:
        raise ValueError("image could not be encoded")
    mime = "image/png" if fmt == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def cut_square(img, cx, cy, side, out_size):
    """The crop window of the stage "prepare" (tools/prepare_data.py, square_crop): a square of `side` pixels
    centred on (cx, cy), border pixels repeated outside the image, resized to out_size. tests/test_dashboard_explain.py
    checks that the two functions agree."""
    s = max(2, int(round(side)))
    x0, y0 = int(round(cx - s / 2.0)), int(round(cy - s / 2.0))
    x1, y1 = x0 + s, y0 + s
    h, w = img.shape[:2]
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    patch = img[iy0:iy1, ix0:ix1]
    if (ix0, iy0, ix1, iy1) != (x0, y0, x1, y1):
        patch = cv2.copyMakeBorder(patch, iy0 - y0, y1 - iy1, ix0 - x0, x1 - ix1, cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA if s > out_size else cv2.INTER_LINEAR)


def object_crops(frame_bgr, boxes, size=None, margin=None):
    """One crop per box (x1, y1, x2, y2), cut as the training crops were: (N, size, size, 3) uint8 RGB, and
    which boxes gave a crop."""
    if size is None or margin is None:
        cfg = yaml.safe_load((REPO / "configs" / "prepare.yaml").read_text(encoding="utf-8"))["crops"]
        size, margin = int(cfg["size"]) if size is None else size, float(cfg["margin"]) if margin is None else margin
    out, kept = [], []
    for j, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, dtype=np.float64).reshape(-1, 4)):
        side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
        crop = cut_square(frame_bgr, (x1 + x2) / 2.0, (y1 + y2) / 2.0, side, size)
        if crop is not None:
            out.append(crop[..., ::-1])
            kept.append(j)
    return (np.stack(out) if out else np.zeros((0, size, size, 3), np.uint8)), kept


class CaseStore:
    """The crops the page can show, with what the stage "explain" recorded about each."""

    def __init__(self, suffix=""):
        self.suffix, self.source, self.n, self.reason = suffix, None, 0, None
        self.table, self.images, self.selected = None, None, {}
        table = REPO / "reports" / f"explain{suffix}" / "data" / "test_cases.npz"
        bank = REPO / "models" / f"explain{suffix}" / "case_bank.npz"
        selected = REPO / "models" / f"explain{suffix}" / "selected.json"
        crops = crop_data.CROP_DIR / "crops_test.npy"
        if selected.exists():
            self.selected = read_json(selected)
        if table.exists() and crops.exists():
            t = dict(np.load(table))
            images = np.load(crops, mmap_mode="r")
            if len(t["crop_id"]) and int(t["crop_id"].max()) < len(images):
                self.table, self._images, self._rows, self.source = t, images, t["crop_id"], "test split"
        if self.table is None and bank.exists():
            b = dict(np.load(bank))
            self._images, self._rows = b.pop("images"), None
            self.table, self.source = b, "case bank"
        if self.table is None:
            self.reason = "the stage 'explain' has not been run: run 'train.bat explain'"
            return
        self.n = int(len(self.table["label"]))
        self.class_names = self.selected.get("class_names") or crop_data.class_names()
        on_disk = set(available_groups(suffix))
        self.groups = [g for g in GROUPS if f"probs_{g}" in self.table and g in on_disk]
        if not self.groups:
            self.source, self.reason = None, "the classifiers' weights are missing (models/classify): run 'train.bat classify'"

    @property
    def available(self):
        return self.source is not None

    def image(self, i):
        return np.asarray(self._images[int(i) if self._rows is None else int(self._rows[int(i)])])

    def describe(self):
        if not self.available:
            return {"available": False, "reason": self.reason}
        return {"available": True, "source": self.source, "n": self.n, "class_names": self.class_names,
                "models": [{"id": g, "title": GROUPS[g], "run": self.selected.get("models", {}).get(g, {}).get("run")}
                           for g in self.groups],
                "stages": list(self.selected.get("stages", STAGE_NAMES)), "default_stage": self.selected.get("default_stage", "last"),
                "headline_fraction": self.selected.get("headline_fraction"), "kinds": list(KINDS),
                "uncertain_below": UNCERTAIN_BELOW}

    def row(self, i, model):
        t, i = self.table, int(i)
        p = t[f"probs_{model}"][i]
        label, pred = int(t["label"][i]), int(p.argmax())
        tags = int(t[f"tags_{model}"][i]) if f"tags_{model}" in t else 0
        return {"i": i, "crop_id": int(t["crop_id"][i]), "object": str(t["object"][i]), "frame": str(t["frame"][i]),
                "label": label, "predicted": pred, "confidence": float(p[pred]), "p_true": float(p[label]),
                "correct": pred == label, "tags": [name for bit, name in TAGS.items() if tags & bit]}

    def select(self, model, kind="errors", true=None, predicted=None, order=None, offset=0, limit=60):
        """Rows that pass the filters, ordered by confidence: {total, items}."""
        if model not in self.groups:
            raise ValueError(f"unknown model {model!r}")
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        t = self.table
        probs = t[f"probs_{model}"]
        pred, conf, label = probs.argmax(1), probs.max(1), t["label"]
        keep = np.ones(self.n, dtype=bool)
        if kind == "errors":
            keep &= pred != label
        elif kind == "correct":
            keep &= pred == label
        elif kind == "uncertain":
            keep &= conf < UNCERTAIN_BELOW
        elif kind == "disagree":
            for g in self.groups:
                if g != model:
                    keep &= t[f"probs_{g}"].argmax(1) != pred
        if true is not None:
            keep &= label == int(true)
        if predicted is not None:
            keep &= pred == int(predicted)
        rows = np.flatnonzero(keep)
        ascending = (order == "asc") if order in ("asc", "desc") else kind == "uncertain"
        rows = rows[np.argsort(conf[rows] if ascending else -conf[rows], kind="stable")]
        return {"total": int(len(rows)), "offset": int(offset),
                "items": [self.row(i, model) for i in rows[int(offset):int(offset) + int(limit)]]}

    def thumb(self, i):
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(self.image(i)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return buf.tobytes() if ok else None

    def masking(self, i, model, stage):
        """What replacing the heatmap's region did to this crop in the stage's deletion test, if recorded."""
        t, i = self.table, int(i)
        a, b = f"delete_cam_{model}_{stage}", f"delete_random_{model}_{stage}"
        if a not in t or b not in t:
            return None
        return {"fraction": self.selected.get("headline_fraction"), "before": float(t[f"probs_{model}"][i].max()),
                "after_heatmap_region": float(t[a][i]), "after_random_region": float(t[b][i])}


class XaiService:
    """Grad-CAM on demand. The classifiers are loaded when first used and kept; one request at a time."""

    def __init__(self, cpu=False, suffix=""):
        self.cpu, self.suffix = cpu, suffix
        self.lock = threading.Lock()
        self.explainers, self._cases, self.frozen = {}, None, None

    @property
    def cases(self):
        if self._cases is None:
            self._cases = CaseStore(self.suffix)
        return self._cases

    def explainer(self, group):
        if group not in self.explainers:
            import torch
            device = torch.device("cuda" if torch.cuda.is_available() and not self.cpu else "cpu")
            self.explainers[group] = Explainer(group, device, self.suffix)
        return self.explainers[group]

    def explain_crop(self, crop_rgb, model, stage="last", label=None, extra_class=None):
        """Probabilities of every available classifier for one crop, and the chosen classifier's heatmaps: for
        the class it predicts, for the true class when that is another one, and for one more class on request."""
        groups = self.cases.groups if self.cases.available else available_groups(self.suffix)
        if model not in groups:
            raise ValueError(f"unknown model {model!r}")
        if stage not in STAGE_NAMES:
            raise ValueError(f"unknown stage {stage!r}")
        crop = np.asarray(crop_rgb, dtype=np.uint8)
        with self.lock:
            ex = self.explainer(model)
            probs = {g: self.explainer(g).probabilities(crop[None])[0] for g in groups}
            pred = int(probs[model].argmax())
            wanted = [("predicted", pred)]
            if label is not None and int(label) != pred:
                wanted.append(("true", int(label)))
            if extra_class is not None and int(extra_class) not in [c for _k, c in wanted]:
                wanted.append(("chosen", int(extra_class)))
            out = ex.explain(np.repeat(crop[None], len(wanted), axis=0), [c for _k, c in wanted], stage)
        names = ex.class_names
        maps = []
        for k, (role, cls) in enumerate(wanted):
            raw = out["raw"][k]
            maps.append({"role": role, "class": cls, "class_name": names[cls], "probability": float(probs[model][cls]),
                         "overlay": data_url(heat_overlay(crop, out["cam"][k])),
                         "no_positive_evidence": bool(raw.max() <= 0), "grid": list(raw.shape)})
        return {"model": model, "stage": stage, "class_names": names, "predicted": pred, "label": None if label is None else int(label),
                "probabilities": {g: [float(v) for v in p] for g, p in probs.items()},
                "titles": {g: GROUPS[g] for g in groups}, "maps": maps, "crop": data_url(crop)}

    def explain_case(self, i, model, stage="last", extra_class=None):
        cases = self.cases
        if not cases.available:
            raise ValueError(cases.reason)
        if not 0 <= int(i) < cases.n:
            raise ValueError("no such case")
        out = self.explain_crop(cases.image(i), model, stage, int(cases.table["label"][int(i)]), extra_class)
        out["case"] = cases.row(i, model)
        out["masking"] = cases.masking(i, model, stage)
        return out

    def freeze(self, frame_bgr, result, class_names, origin):
        """Keep one frame and its detections for inspection, and return its objects with their crops."""
        crops, kept = object_crops(frame_bgr, result["boxes"])
        objects = [{"j": n, "class": int(result["classes"][j]), "class_name": class_names[int(result["classes"][j])],
                    "score": float(result["scores"][j]), "track_id": int(result["track_ids"][j]),
                    "box": [float(v) for v in result["boxes"][j]], "thumb": data_url(crops[n], ".jpg")}
                   for n, j in enumerate(kept)]
        self.frozen = {"crops": crops, "objects": objects, "class_names": list(class_names), "origin": origin}
        return {"origin": origin, "objects": objects}

    def explain_frozen(self, j, model, stage="last", extra_class=None):
        if self.frozen is None or not 0 <= int(j) < len(self.frozen["objects"]):
            raise ValueError("no such object: load the objects of a frame first")
        obj = self.frozen["objects"][int(j)]
        out = self.explain_crop(self.frozen["crops"][int(j)], model, stage, None, extra_class)
        out["detector"] = {k: obj[k] for k in ("class", "class_name", "score", "track_id")}
        out["agrees_with_detector"] = out["predicted"] == obj["class"]
        return out

