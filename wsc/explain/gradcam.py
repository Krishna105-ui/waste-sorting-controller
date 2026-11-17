"""Grad-CAM (Selvaraju et al., 2017) for the crop classifiers, written out with one forward hook.

For a class c with score y_c (the logit, before the softmax) and the K feature maps A_k (h x w) that
a chosen stage of the network puts out:

    alpha_k = (1 / hw) * sum_ij  d y_c / d A_k[i, j]      how strongly the score reacts to map k
    L_c     = relu( sum_k alpha_k * A_k )                  where the evidence FOR class c lies

The map has the stage's resolution: for a 128 x 128 crop the last stage of ResNet-18 and of GoogLeNet
is 4 x 4, the stage before it 8 x 8. It is enlarged to the crop for display, so a heatmap can say
"this quarter of the crop", never "this pixel".

Every classifier of this project ends in "global average pooling -> linear layer". For the LAST
stage the gradient is therefore the same at every position, d y_c / d A_k[i, j] = w_ck / hw, which
makes Grad-CAM equal to the class activation map of Zhou et al. (2016) divided by hw, and makes the
map before the ReLU add up to the score itself:

    sum_ij sum_k alpha_k A_k[i, j] = y_c - b_c

tests/test_gradcam.py checks both identities on all three architectures. For an earlier stage
Grad-CAM is a first-order approximation and no such identity holds; whether its finer map still
points at what the network uses is measured, not assumed (tools/run_explain.py, deletion test).

What a heatmap is and is not: it shows where this network found evidence for one class in this
crop. It does not say the evidence is right, and it explains the crop classifiers of week 4, not the
detector that labels the objects in the application.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..core import REPO, read_json
from ..data.augment import eval_transform
from ..models.classifiers import build_classifier

# The stage whose output feeds the global average pooling ("last"), and the stage before the last
# reduction of resolution ("previous").
STAGES = {
    "resnet18": {"last": "layer4", "previous": "layer3"},
    "googlenet": {"last": "inception5b", "previous": "inception4e"},
    "wastecnn": {"last": "stages.3", "previous": "stages.2"},
}
STAGE_NAMES = ("last", "previous")


def stage_module(model, arch, stage="last"):
    if arch not in STAGES:
        raise ValueError(f"no Grad-CAM stages defined for architecture {arch!r}")
    if stage not in STAGE_NAMES:
        raise ValueError(f"unknown stage {stage!r}; choose from {STAGE_NAMES}")
    module = model
    for part in STAGES[arch][stage].split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def grad_cam(model, x, module, classes=None):
    """Grad-CAM of every image of a batch.

    x        (N, 3, H, W) float tensor, normalised as for the model
    module   the stage whose output is explained (see `stage_module`)
    classes  (N,) class index per image; None explains each image's own prediction

    Returns a dict of CPU tensors:
      raw      (N, h, w)  sum_k alpha_k A_k before the ReLU (signed: negative = evidence against)
      logits   (N, C)
      classes  (N,)       the explained class of each image
    The model must be in eval mode (batch-norm statistics and dropout fixed).

    Only the part of the network after the stage is differentiated: the hook hands the stage's output
    on as a new starting point, and the weights are switched off as variables for the duration of the
    call. The layers before the stage then run as in plain inference, which keeps a batch of 128 crops
    well inside a 4 GB GPU (with the whole graph kept, the same batch peaked at 2.9 GB).
    """
    if model.training:
        raise RuntimeError("grad_cam needs the model in eval mode")
    kept = {}

    def hook(_module, _inputs, out):
        kept["a"] = out.detach().requires_grad_(True)
        return kept["a"]

    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    handle = module.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(x.float())
            a = kept["a"]
            cls = logits.argmax(1) if classes is None else torch.as_tensor(classes, device=logits.device).long()
            score = logits.gather(1, cls[:, None]).sum()
            grads = torch.autograd.grad(score, a)[0]
    finally:
        handle.remove()
        for p in params:
            p.requires_grad_(True)
    alpha = grads.mean(dim=(2, 3), keepdim=True)
    raw = (alpha * a).sum(dim=1)
    return {"raw": raw.detach().float().cpu(), "logits": logits.detach().float().cpu(), "classes": cls.detach().cpu()}


def to_unit(raw):
    """relu, then each map divided by its own maximum: (N, h, w) in [0, 1]. A map with no positive
    evidence stays all zero."""
    cam = np.clip(np.asarray(raw, dtype=np.float32), 0.0, None)
    if not len(cam):
        return cam
    peak = cam.reshape(len(cam), -1).max(axis=1)
    return cam / np.where(peak > 0, peak, 1.0)[:, None, None]


def enlarge(cam, size):
    """(N, h, w) -> (N, size, size), bilinear, as the maps are shown."""
    t = torch.as_tensor(np.asarray(cam, dtype=np.float32))[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def heat_overlay(rgb, cam01, strength=0.65):
    """The crop with the heat laid over it: uint8 RGB (H, W, 3).

    The heat colour (the "inferno" ramp, dark to bright with rising importance) replaces the crop only
    in proportion to the importance, so unimportant areas stay the plain crop.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    cam = np.clip(np.asarray(cam01, dtype=np.float32), 0.0, 1.0)
    if cam.shape != rgb.shape[:2]:
        cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
    w = (strength * cam)[..., None]
    return np.uint8(np.clip((1.0 - w) * rgb.astype(np.float32) + w * heat, 0, 255))


def pixel_ranks(cam_full):
    """(N, H, W) integer ranks: 0 for each map's highest pixel, 1 for the next (ties broken by position)."""
    cam_full = np.asarray(cam_full, dtype=np.float32)
    flat = cam_full.reshape(cam_full.shape[0], -1)
    order = np.argsort(-flat, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(flat.shape[1])[None, :], axis=1)
    return ranks.reshape(cam_full.shape)


def top_fraction_mask(cam_full, fraction, ranks=None):
    """Boolean (N, H, W): for each map, its `fraction` highest-valued pixels. `ranks` (from
    `pixel_ranks`) can be passed to mark several fractions of the same maps without sorting again."""
    ranks = pixel_ranks(cam_full) if ranks is None else ranks
    return ranks < int(round(fraction * ranks.shape[1] * ranks.shape[2]))


# --------------------------------------------------------------------------- #
# The trained classifiers
# --------------------------------------------------------------------------- #
GROUPS = {"resnet18_imagenet": "ResNet-18", "googlenet_imagenet": "GoogLeNet"}


def classifier_spec(group, suffix=""):
    """Where the run that the stage "classify" selected for `group` lives, and how it was configured."""
    results = read_json(REPO / "reports" / f"classify{suffix}" / "results.json")
    run = results["selection"][group]
    cfg = read_json(REPO / "experiments" / f"classify{suffix}" / run / "config.json")
    return {"group": group, "title": GROUPS.get(group, group), "run": run, "arch": cfg["arch"],
            "input_size": int(cfg["input_size"]), "config": cfg, "class_names": results["class_names"],
            "weights": REPO / "models" / f"classify{suffix}" / run / "best.pt"}


def available_groups(suffix=""):
    """The classifiers that can be explained here: selected by "classify" and with their weights on disk."""
    out = []
    if not (REPO / "reports" / f"classify{suffix}" / "results.json").exists():
        return out
    for group in GROUPS:
        try:
            spec = classifier_spec(group, suffix)
        except (KeyError, FileNotFoundError):
            continue
        if Path(spec["weights"]).exists():
            out.append(group)
    return out


def load_classifier(spec, device):
    cfg = spec["config"]
    model = build_classifier(cfg["arch"], cfg["num_classes"], pretrained=cfg["pretrained"],
                             batch_norm=cfg.get("batch_norm", True), dropout=cfg.get("dropout"), init=cfg.get("init", "he"))
    state = torch.load(spec["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class Explainer:
    """One trained classifier with its Grad-CAM: crops in (uint8 RGB), probabilities and heatmaps out."""

    def __init__(self, group, device, suffix=""):
        self.spec = classifier_spec(group, suffix)
        self.device = device
        self.model = load_classifier(self.spec, device)
        self.arch, self.size = self.spec["arch"], self.spec["input_size"]
        self.class_names = self.spec["class_names"]

    def tensor(self, crops):
        # a copy: the crops may be a read-only memory map, which torch.from_numpy must not wrap
        x = torch.from_numpy(np.array(crops, dtype=np.uint8, copy=True)).to(self.device)
        return eval_transform(x, self.size)

    @torch.no_grad()
    def probabilities(self, crops, batch_size=256):
        out = []
        for start in range(0, len(crops), batch_size):
            out.append(self.model(self.tensor(crops[start:start + batch_size])).float().softmax(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.class_names)), np.float32)

    def explain(self, crops, classes=None, stage="last"):
        """crops (N, S, S, 3) uint8 RGB -> dict with `probabilities` (N, C), `classes` (N,), `raw`
        (N, h, w) and `cam` (N, S, S) in [0, 1] at the crops' own size."""
        crops = np.asarray(crops)
        out = grad_cam(self.model, self.tensor(crops), stage_module(self.model, self.arch, stage), classes)
        raw = out["raw"].numpy()
        return {"probabilities": out["logits"].softmax(1).numpy(), "classes": out["classes"].numpy(), "raw": raw,
                "cam": enlarge(to_unit(raw), crops.shape[1])}
