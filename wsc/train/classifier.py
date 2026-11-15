"""Trainer for the crop classifiers: SGD with Nesterov momentum, warm-up then cosine learning rate,
mixed precision, label smoothing, class-balanced loss, resumable checkpoints.

Data stay on the host as uint8 arrays (memory-mapped .npy files are fine); each minibatch is
copied to the device and augmented there. After every epoch the model is evaluated, without
augmentation, on the validation crops and on a fixed sample of training crops of the same size;
the gap between the two is the overfitting measure. The weights of the epoch with the best
validation macro-F1 are kept.

Files of a run
    <run_dir>/metrics.csv    one row per epoch, rewritten after every epoch
    <run_dir>/run.json       configuration, parameter count, timings, peak memory, outcome
    <ckpt_dir>/best.pt       weights of the selected epoch
    <ckpt_dir>/last.pt       full state for resuming; deleted when the run finishes
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..data.augment import CropAugment, eval_transform
from ..evaluation.classification import evaluate
from ..models.classifiers import count_parameters


def lr_factor(step, warmup_steps, total_steps):
    """Linear warm-up from 1/warmup_steps to 1, then half a cosine down to 0 at total_steps."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def parameter_groups(model, weight_decay):
    """Weight decay on weight matrices and kernels only, not on biases and batch-norm parameters."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def balanced_class_weights(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes)
    present = counts > 0
    weights[present] = len(labels) / (present.sum() * counts[present])
    return weights


@torch.no_grad()
def predict_logits(model, images, size, device, indices=None, batch_size=256, amp=True):
    """Logits (float32 numpy) for images[indices] (all images if indices is None), in that order."""
    model.eval()
    order = np.arange(len(images)) if indices is None else np.asarray(indices)
    out = []
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        x = torch.from_numpy(np.ascontiguousarray(images[np.sort(chunk)])).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(eval_transform(x, size)).float()
        # rows were read in sorted order; put them back into the requested order
        out.append(logits.cpu().numpy()[np.argsort(np.argsort(chunk))])
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def split_scores(logits, labels, n_classes):
    p = softmax(logits.astype(np.float64))
    scores = evaluate(labels, p.argmax(axis=1), n_classes)
    loss = float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    return loss, scores["accuracy"], scores["macro_f1"]


def _write_metrics(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_classifier(model, data, cfg, run_dir, ckpt_dir, device, log=print):
    """Train `model` (already on `device`) with the settings in `cfg`.

    data: {"train": (images, labels), "val": (images, labels), "probe": indices of training crops}
    cfg keys: input_size, epochs, batch_size, lr, momentum, nesterov, weight_decay, warmup_epochs,
              label_smoothing, class_weighting ("balanced" | "none"), augmentation (mode), amp, seed;
              optional class_weight_scale (one factor per class, multiplies the balanced weights)
    Returns the summary written to run.json.
    """
    run_dir, ckpt_dir = Path(run_dir), Path(ckpt_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    probe = np.asarray(data["probe"])
    n_classes = int(cfg["num_classes"])
    seed, size = int(cfg["seed"]), int(cfg["input_size"])
    batch, epochs = int(cfg["batch_size"]), int(cfg["epochs"])
    steps_per_epoch = len(train_y) // batch                      # the last incomplete batch is dropped
    total_steps, warmup_steps = epochs * steps_per_epoch, max(1, int(cfg["warmup_epochs"] * steps_per_epoch))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    weights = balanced_class_weights(train_y, n_classes) if cfg["class_weighting"] == "balanced" else None
    if weights is not None and cfg.get("class_weight_scale") is not None:     # control runs of the VAE study (V-01)
        weights = weights * np.asarray(cfg["class_weight_scale"], dtype=np.float64)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=float(cfg["label_smoothing"]))
    optimizer = torch.optim.SGD(parameter_groups(model, float(cfg["weight_decay"])), lr=float(cfg["lr"]),
                                momentum=float(cfg["momentum"]), nesterov=bool(cfg["nesterov"]))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    augment = CropAugment(size, cfg["augmentation"])
    gen = torch.Generator(device=device)

    history, best, start_epoch, train_seconds = [], {"val_macro_f1": -1.0, "epoch": 0}, 0, 0.0
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"]
        train_seconds = state["train_seconds"]
        log(f"resuming after epoch {start_epoch}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    labels_t = torch.from_numpy(np.asarray(train_y, dtype=np.int64))
    for epoch in range(start_epoch, epochs):
        model.train()
        order = np.random.default_rng([seed, epoch]).permutation(len(train_y))
        gen.manual_seed(seed * 1000 + epoch)
        loss_sum = torch.zeros((), device=device)
        nonfinite = torch.zeros((), device=device)
        t0 = time.perf_counter()
        for b in range(steps_per_epoch):
            idx = np.sort(order[b * batch:(b + 1) * batch])
            x = torch.from_numpy(np.ascontiguousarray(train_x[idx])).to(device)
            y = labels_t[torch.from_numpy(idx)].to(device)
            step = epoch * steps_per_epoch + b
            for group in optimizer.param_groups:
                group["lr"] = float(cfg["lr"]) * lr_factor(step, warmup_steps, total_steps)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(augment(x, gen))
            loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            finite = torch.isfinite(loss.detach())
            loss_sum += torch.where(finite, loss.detach(), torch.zeros_like(loss))
            nonfinite += (~finite).float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - t0
        train_seconds += epoch_seconds

        t1 = time.perf_counter()
        val_loss, val_acc, val_f1 = split_scores(predict_logits(model, val_x, size, device), val_y, n_classes)
        probe_loss, probe_acc, probe_f1 = split_scores(
            predict_logits(model, train_x, size, device, indices=probe), np.asarray(train_y)[probe], n_classes)
        bad_steps = int(nonfinite.item())
        row = {"epoch": epoch + 1, "lr_end": optimizer.param_groups[0]["lr"],
               "train_loss_augmented": float(loss_sum.item()) / max(1, steps_per_epoch - bad_steps),
               "nonfinite_steps": bad_steps,
               "train_loss": probe_loss, "train_accuracy": probe_acc, "train_macro_f1": probe_f1,
               "val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1,
               "train_seconds": round(epoch_seconds, 2), "eval_seconds": round(time.perf_counter() - t1, 2),
               "images_per_second": round(steps_per_epoch * batch / epoch_seconds, 1)}
        history.append(row)
        if val_f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": val_f1, "epoch": epoch + 1, "val_accuracy": val_acc, "val_loss": val_loss,
                    "train_macro_f1": probe_f1}
            _save({"model": model.state_dict(), "epoch": epoch + 1, "val_macro_f1": val_f1}, best_path)
        _write_metrics(run_dir / "metrics.csv", history)
        _save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
               "history": history, "best": best, "epoch": epoch + 1, "train_seconds": train_seconds}, last_path)
        log(f"epoch {epoch + 1:3d}/{epochs}  loss {row['train_loss_augmented']:.4f}  train F1 {probe_f1:.3f}  "
            f"val F1 {val_f1:.3f}  val acc {val_acc:.3f}  {epoch_seconds:.1f}s  {row['images_per_second']:.0f} img/s"
            + (f"  ({bad_steps} non-finite steps)" if bad_steps else ""))

    summary = {
        "status": "finished", "config": cfg, "parameters": count_parameters(model),
        "class_weights": None if weights is None else weights.tolist(),
        "steps_per_epoch": steps_per_epoch, "best": best, "last": history[-1],
        "train_minutes": round(train_seconds / 60.0, 2),
        "images_per_second_mean": round(float(np.mean([h["images_per_second"] for h in history])), 1),
        "diverged": bool(not np.isfinite(history[-1]["train_loss"]) or history[-1]["nonfinite_steps"] == steps_per_epoch),
        "peak_gpu_memory_allocated_mib": int(torch.cuda.max_memory_allocated(device) // 2**20) if device.type == "cuda" else 0,
        "peak_gpu_memory_reserved_mib": int(torch.cuda.max_memory_reserved(device) // 2**20) if device.type == "cuda" else 0,
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    last_path.unlink(missing_ok=True)
    return summary
