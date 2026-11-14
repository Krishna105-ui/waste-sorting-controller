"""Trainer and predictor of the multi-task WasteYOLO-R18 (boxes, instance masks, semantic map).

Same recipe as wsc/train/detector.py (SGD Nesterov, warm-up and cosine, float16 autocast, gradient
clipping, EMA weights evaluated and kept). Validation score: the mean of mask mAP@0.5:0.95 and the
mIoU of the material classes, so that both heads count in the choice of the epoch.

Evaluation resolution: masks and semantic maps are compared at 640x360 (two thirds of the stored
960x540 frame); boxes in 960x540 frame coordinates.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.detection import BatchLoader
from ..data.segmentation import SegmentationAugment
from ..evaluation.detection import evaluate_detections
from ..evaluation.segmentation import area_purity, confusion_torch, mask_iou, scores
from ..models.classifiers import count_parameters
from ..models.detection import decode_yolo
from .classifier import parameter_groups
from .detection_losses import SegmentationLoss
from .detector import ModelEMA, _save, _write_metrics, ground_truth, lr_factor


@torch.no_grad()
def instance_masks_from_output(out, b, dets, ds, nc, reg_max):
    """Binary masks (n, 360, 640) of image b's detections: sigmoid(coef . prototypes) > 0.5, upsampled
    to the canvas, cut to the frame and to each detection's box."""
    boxes, _, _, anchors = dets
    proto = out["proto"][b].float()                                          # (nm, h, w)
    coef = out["pred"][b, 4 * reg_max + nc:].float()[:, anchors]             # (nm, n)
    H, W = ds.canvas[1], ds.canvas[0]
    if anchors.numel() == 0:
        return torch.zeros((0, ds.height, ds.width), dtype=torch.bool, device=proto.device)
    logits = (coef.T @ proto.reshape(proto.shape[0], -1)).reshape(-1, *proto.shape[1:])
    logits = F.interpolate(logits[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    masks = logits[:, ds.pad_top:ds.pad_top + ds.height] > 0                # sigmoid > 0.5
    xs = torch.arange(ds.width, device=masks.device)[None, None, :] + 0.5
    ys = torch.arange(ds.height, device=masks.device)[None, :, None] + 0.5 + ds.pad_top
    bx = boxes[:, :, None, None]
    inside = (xs >= bx[:, 0]) & (xs <= bx[:, 2]) & (ys >= bx[:, 1]) & (ys <= bx[:, 3])
    return masks & inside


@torch.no_grad()
def predict_segmentation(model, ds, device, cfg, target_labels=(), keep=(), batch_size=8):
    """Detections with mask IoUs against the ground truth, semantic confusion, area purity per frame.

    keep: indices of frames whose predicted masks and semantic maps are returned (for drawing)."""
    model.eval()
    aug = SegmentationAugment(None)
    nc = model.nc
    n_labels = nc + 1
    loader = BatchLoader(ds, batch_size, shuffle=False, threads=int(cfg.get("threads", 6)))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    preds, ious, purity, kept = [], [], [], {}
    cm = np.zeros((n_labels, n_labels), dtype=np.int64)
    for frames, boxes, classes, idx, extras in loader.epoch(0):
        x, _, _, _, _ = aug(frames.to(device, non_blocking=True), boxes, classes, extras, ds, None, train=False)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        dets = decode_yolo(out, nc, model.reg_max, conf=cfg["conf"], iou=cfg["nms_iou"], max_det=cfg["max_det"],
                           with_index=True)
        sem = F.interpolate(out["semantic"].float(), size=(ds.canvas[1], ds.canvas[0]), mode="bilinear",
                            align_corners=False)[:, :, ds.pad_top:ds.pad_top + ds.height].argmax(1)
        for b, i in enumerate(idx):
            gt_sem = torch.from_numpy(ds.semantic(i, (ds.width, ds.height))).to(device)
            cm += confusion_torch(sem[b], gt_sem, n_labels)
            if len(target_labels):
                purity.append((area_purity(sem[b].cpu().numpy(), target_labels),
                               area_purity(gt_sem.cpu().numpy(), target_labels)))
            masks = instance_masks_from_output(out, b, dets[b], ds, nc, model.reg_max)
            gt_masks = torch.from_numpy(ds.instance_masks(i, (ds.width, ds.height))).to(device).bool()
            ious.append(mask_iou(masks, gt_masks))
            bx, sc, cl, _ = dets[b]
            preds.append({"boxes": ds.to_frame(bx).cpu().numpy(), "scores": sc.cpu().numpy(), "classes": cl.cpu().numpy()})
            if i in keep:
                kept[int(i)] = {"masks": masks.cpu().numpy(), "semantic": sem[b].cpu().numpy().astype(np.uint8),
                                **preds[-1]}
    return {"predictions": preds, "mask_ious": ious, "confusion": cm, "purity": purity, "kept": kept}


def evaluate_segmentation(result, ds, nc, max_det):
    gt = ground_truth(ds)
    box = evaluate_detections(result["predictions"], gt, nc, max_detections=max_det)
    mask = evaluate_detections(result["predictions"], gt, nc, max_detections=max_det, ious=result["mask_ious"])
    sem = scores(result["confusion"])
    return {"box": box, "mask": mask, "semantic": sem, "score": 0.5 * (mask["map50_95"] + sem["miou_classes"])}


def train_segmenter(model, data, cfg, run_dir, ckpt_dir, device, log=print):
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
    criterion = SegmentationLoss(nc, mask_gain=float(cfg.get("mask_gain", 7.5)),
                                 semantic_gain=float(cfg.get("semantic_gain", 1.0)))
    optimizer = torch.optim.SGD(parameter_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]),
                                momentum=float(cfg["momentum"]), nesterov=bool(cfg["nesterov"]))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    ema = ModelEMA(model, float(cfg.get("ema_decay", 0.9999)))
    augment = SegmentationAugment(cfg.get("augmentation"))
    gen = torch.Generator(device=device)

    history, best, start_epoch, train_seconds = [], {"score": -1.0, "epoch": 0}, 0, 0.0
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
    keys = ("loss", "box", "cls", "dfl", "mask", "semantic", "positives")
    for epoch in range(start_epoch, epochs):
        model.train()
        gen.manual_seed(seed * 1000 + epoch)
        sums = dict.fromkeys(keys, 0.0)
        skipped = 0
        t0 = time.perf_counter()
        for b, (frames, boxes, classes, _, extras) in enumerate(loader.epoch(epoch)):
            step = epoch * steps_per_epoch + b
            for group in optimizer.param_groups:
                group["lr"] = float(cfg["lr"]) * lr_factor(step, warmup_steps, total_steps,
                                                           float(cfg.get("final_lr_fraction", 0.01)))
            x, targets, mask, sem, inst = augment(frames.to(device, non_blocking=True), boxes, classes, extras,
                                                  train_ds, gen, train=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss, parts = criterion(out, targets, mask, sem, inst)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                continue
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
            m = evaluate_segmentation(predict_segmentation(ema.ema, val_ds, device, cfg), val_ds, nc, int(cfg["max_det"]))
            row.update({"val_box_map50": round(m["box"]["map50"], 5), "val_box_map50_95": round(m["box"]["map50_95"], 5),
                        "val_mask_map50": round(m["mask"]["map50"], 5), "val_mask_map50_95": round(m["mask"]["map50_95"], 5),
                        "val_miou": round(m["semantic"]["miou_classes"], 5), "val_score": round(m["score"], 5),
                        "eval_seconds": round(time.perf_counter() - t1, 1)})
            if m["score"] > best["score"]:
                best = {"score": m["score"], "epoch": epoch + 1, "mask_map50_95": m["mask"]["map50_95"],
                        "mask_map50": m["mask"]["map50"], "box_map50": m["box"]["map50"],
                        "miou": m["semantic"]["miou_classes"]}
                _save({"model": ema.ema.state_dict(), "epoch": epoch + 1, "val": best}, best_path)
        history.append(row)
        _write_metrics(run_dir / "metrics.csv", history)
        _save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
               "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history, "best": best,
               "epoch": epoch + 1, "train_seconds": train_seconds}, last_path)
        log(f"epoch {epoch + 1:3d}/{epochs}  loss {row['train_loss']:.3f} (box {row['train_box']:.3f} cls {row['train_cls']:.3f} "
            f"mask {row['train_mask']:.3f} sem {row['train_semantic']:.3f})  {epoch_seconds:.0f}s {row['images_per_second']:.0f} img/s"
            + (f"  val mask mAP50 {row['val_mask_map50']:.3f} mIoU {row['val_miou']:.3f}" if evaluate_now else "")
            + (f"  ({skipped} non-finite steps)" if skipped else ""))
        if epoch + 1 - best["epoch"] >= int(cfg["patience"]) and best["epoch"] > 0:
            log(f"no better validation score for {cfg['patience']} epochs: stopping after epoch {epoch + 1}")
            stopped_early = True
            break

    summary = {
        "status": "finished", "kind": "seg", "config": cfg, "parameters": count_parameters(model),
        "steps_per_epoch": steps_per_epoch, "epochs_run": len(history), "stopped_early": stopped_early,
        "best": best, "last": history[-1], "train_minutes": round(train_seconds / 60.0, 2),
        "images_per_second_mean": round(float(np.mean([h["images_per_second"] for h in history])), 1),
        "peak_gpu_memory_allocated_mib": int(torch.cuda.max_memory_allocated(device) // 2**20) if device.type == "cuda" else 0,
        "peak_gpu_memory_reserved_mib": int(torch.cuda.max_memory_reserved(device) // 2**20) if device.type == "cuda" else 0,
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    last_path.unlink(missing_ok=True)
    return summary
