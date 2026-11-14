"""Trainer for the two detectors (kind "yolo" or "retina").

SGD with Nesterov momentum, linear warm-up then a cosine learning rate down to `final_lr_fraction`,
float16 autocast with gradient scaling, gradient-norm clipping, weight decay on kernels only, and an
exponential moving average (EMA) of the weights: the EMA copy is the one evaluated and kept, as is
usual for YOLO-style detectors. Every `eval_every` epochs (and every epoch of the last
`eval_last`), the EMA model is scored on the validation frames by COCO-style mAP; the epoch with
the best mAP@0.5:0.95 is kept, and training stops early after `patience` epochs without a better one.

Files of a run
    <run_dir>/metrics.csv    one row per epoch (loss parts; validation scores where evaluated)
    <run_dir>/run.json       configuration, parameters, timings, peak memory, outcome
    <ckpt_dir>/best.pt       EMA weights of the selected epoch
    <ckpt_dir>/last.pt       full state for resuming; deleted when the run finishes
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..data.detection import BatchLoader, DetectionAugment
from ..evaluation.detection import evaluate_detections
from ..models.classifiers import count_parameters
from ..models.detection import decode_retina, decode_yolo, retina_anchors
from .classifier import parameter_groups
from .detection_losses import RetinaLoss, YoloLoss


class ModelEMA:
    """w_ema <- d w_ema + (1 - d) w, with d rising from 0 towards `decay` (time constant `tau` updates)."""

    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, updates

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def lr_factor(step, warmup_steps, total_steps, final_fraction):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def predict(model, kind, dataset, device, cfg, batch_size=16, indices=None):
    """Detections of `model` on `dataset`, in 960x540 frame coordinates, one dict per image."""
    model.eval()
    aug = DetectionAugment(None)
    loader = BatchLoader(dataset, batch_size, shuffle=False, threads=int(cfg.get("threads", 6)))
    anchors = None
    preds = []
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    for frames, boxes, classes, idx in loader.epoch(0):
        x, _, _ = aug(frames.to(device, non_blocking=True), boxes, classes, dataset, None, train=False)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        if kind == "yolo":
            dets = decode_yolo(out, model.nc, model.reg_max, conf=cfg["conf"], iou=cfg["nms_iou"], max_det=cfg["max_det"])
        else:
            if anchors is None:
                anchors = retina_anchors(out["shapes"], device=device)
            dets = decode_retina(out, anchors, conf=cfg["conf"], iou=cfg["nms_iou"], max_det=cfg["max_det"])
        for bx, sc, cl in dets:
            preds.append({"boxes": dataset.to_frame(bx).cpu().numpy(), "scores": sc.cpu().numpy(),
                          "classes": cl.cpu().numpy()})
    return preds


def ground_truth(dataset):
    return [{"boxes": b, "classes": c} for b, c in zip(dataset.frame_boxes, dataset.classes)]


def _write_metrics(path, history):
    keys = []
    for row in history:
        keys += [k for k in row if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def _save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_detector(model, kind, data, cfg, run_dir, ckpt_dir, device, log=print):
    """data: {"train": DetectionSet, "val": DetectionSet}. Returns the summary written to run.json."""
    run_dir, ckpt_dir = Path(run_dir), Path(ckpt_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds = data["train"], data["val"]
    nc = len(train_ds.class_names)
    seed, epochs, batch = int(cfg["seed"]), int(cfg["epochs"]), int(cfg["batch_size"])
    loader = BatchLoader(train_ds, batch, shuffle=True, seed=seed, drop_last=True, threads=int(cfg.get("threads", 6)))
    steps_per_epoch = len(loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(100, int(cfg["warmup_epochs"] * steps_per_epoch))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    criterion = YoloLoss(nc) if kind == "yolo" else RetinaLoss(nc)
    optimizer = torch.optim.SGD(parameter_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]),
                                momentum=float(cfg["momentum"]), nesterov=bool(cfg["nesterov"]))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    ema = ModelEMA(model, float(cfg.get("ema_decay", 0.9999)))
    augment = DetectionAugment(cfg.get("augmentation"))
    gen = torch.Generator(device=device)
    anchors = None

    history, best, start_epoch, train_seconds = [], {"map50_95": -1.0, "epoch": 0}, 0, 0.0
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.ema.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, start_epoch, train_seconds = state["history"], state["best"], state["epoch"], state["train_seconds"]
        log(f"resuming after epoch {start_epoch}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    stopped_early = False
    for epoch in range(start_epoch, epochs):
        model.train()
        gen.manual_seed(seed * 1000 + epoch)
        sums = {"loss": 0.0, "box": 0.0, "cls": 0.0, "dfl": 0.0, "positives": 0.0}
        skipped = 0
        t0 = time.perf_counter()
        for b, (frames, boxes, classes, _) in enumerate(loader.epoch(epoch)):
            step = epoch * steps_per_epoch + b
            for group in optimizer.param_groups:
                group["lr"] = float(cfg["lr"]) * lr_factor(step, warmup_steps, total_steps,
                                                           float(cfg.get("final_lr_fraction", 0.01)))
            x, targets, mask = augment(frames.to(device, non_blocking=True), boxes, classes, train_ds, gen, train=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            if kind == "yolo":
                loss, parts = criterion(out, targets, mask)
            else:
                if anchors is None:
                    anchors = retina_anchors(out["shapes"], device=device)
                loss, parts = criterion(out, anchors, targets, mask)
            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("clip_grad_norm", 10.0)))
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            sums["loss"] += float(loss.detach())
            for k, v in parts.items():
                sums[k] += v
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - t0
        train_seconds += epoch_seconds
        n = max(1, steps_per_epoch - skipped)
        row = {"epoch": epoch + 1, "lr_end": optimizer.param_groups[0]["lr"],
               **{f"train_{k}": round(v / n, 5) for k, v in sums.items()}, "nonfinite_steps": skipped,
               "train_seconds": round(epoch_seconds, 1), "images_per_second": round(n * batch / epoch_seconds, 1)}
        evaluate_now = ((epoch + 1) % int(cfg["eval_every"]) == 0 or epoch + 1 > epochs - int(cfg["eval_last"])
                        or epoch + 1 == epochs)
        if evaluate_now:
            t1 = time.perf_counter()
            preds = predict(ema.ema, kind, val_ds, device, cfg)
            m = evaluate_detections(preds, ground_truth(val_ds), nc, max_detections=int(cfg["max_det"]))
            row.update({"val_map50": round(m["map50"], 5), "val_map50_95": round(m["map50_95"], 5),
                        "eval_seconds": round(time.perf_counter() - t1, 1)})
            if m["map50_95"] > best["map50_95"]:
                best = {"map50_95": m["map50_95"], "map50": m["map50"], "epoch": epoch + 1}
                _save({"model": ema.ema.state_dict(), "epoch": epoch + 1, "val": best}, best_path)
        history.append(row)
        _write_metrics(run_dir / "metrics.csv", history)
        _save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
               "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history, "best": best,
               "epoch": epoch + 1, "train_seconds": train_seconds}, last_path)
        log(f"epoch {epoch + 1:3d}/{epochs}  loss {row['train_loss']:.3f} (box {row['train_box']:.3f} cls {row['train_cls']:.3f}"
            + (f" dfl {row['train_dfl']:.3f}" if kind == "yolo" else "") + f")  {epoch_seconds:.0f}s "
            f"{row['images_per_second']:.0f} img/s"
            + (f"  val mAP50 {row['val_map50']:.3f} mAP50-95 {row['val_map50_95']:.3f}" if evaluate_now else "")
            + (f"  ({skipped} non-finite steps)" if skipped else ""))
        if epoch + 1 - best["epoch"] >= int(cfg["patience"]) and best["epoch"] > 0:
            log(f"no better validation mAP for {cfg['patience']} epochs: stopping after epoch {epoch + 1}")
            stopped_early = True
            break

    summary = {
        "status": "finished", "kind": kind, "config": cfg, "parameters": count_parameters(model),
        "steps_per_epoch": steps_per_epoch, "epochs_run": len(history), "stopped_early": stopped_early,
        "best": best, "last": history[-1], "train_minutes": round(train_seconds / 60.0, 2),
        "images_per_second_mean": round(float(np.mean([h["images_per_second"] for h in history])), 1),
        "peak_gpu_memory_allocated_mib": int(torch.cuda.max_memory_allocated(device) // 2**20) if device.type == "cuda" else 0,
        "peak_gpu_memory_reserved_mib": int(torch.cuda.max_memory_reserved(device) // 2**20) if device.type == "cuda" else 0,
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    last_path.unlink(missing_ok=True)
    return summary
