"""Trainer of the stream forecasters (wsc/models/sequence.py).

Loss: cross-entropy of the predicted composition against the observed composition of the next
frames (soft targets), plus binary cross-entropy of the alert logit against the alert rule applied
to those frames. Adam with the learning rate halved when the validation loss stops improving;
the epoch with the lowest validation composition error is kept; early stop after `patience` epochs.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F


def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, -1)).sum(-1).mean()


def train_forecaster(model, data, cfg, device, log=print):
    """data: {"train": (X, Y, alert), "val": (X, Y, alert)} as float32 arrays. Returns (best model, history, summary)."""
    torch.manual_seed(int(cfg["seed"]))
    gen = np.random.default_rng(int(cfg["seed"]))
    tensors = {k: tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in v) for k, v in data.items()}
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=int(cfg["plateau_patience"]))
    x_tr, y_tr, a_tr = tensors["train"]
    x_va, y_va, a_va = tensors["val"]
    batch, history = int(cfg["batch_size"]), []
    best, best_state = {"val_composition_mae": np.inf, "epoch": 0}, None
    t0 = time.perf_counter()
    for epoch in range(int(cfg["epochs"])):
        model.train()
        order = torch.as_tensor(gen.permutation(len(x_tr)), device=device)
        total = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            out = model(x_tr[idx])
            loss = soft_cross_entropy(out["composition"], y_tr[idx]) + \
                float(cfg["alert_weight"]) * F.binary_cross_entropy_with_logits(out["alert"], a_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            out = model(x_va)
            val_loss = float(soft_cross_entropy(out["composition"], y_va)
                             + float(cfg["alert_weight"]) * F.binary_cross_entropy_with_logits(out["alert"], a_va))
            mae = 100 * float((out["composition"].softmax(-1) - y_va).abs().mean())
        sched.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": total / len(x_tr), "val_loss": val_loss,
                        "val_composition_mae": mae, "lr": opt.param_groups[0]["lr"]})
        if mae < best["val_composition_mae"]:
            best = {"val_composition_mae": mae, "val_loss": val_loss, "epoch": epoch + 1}
            best_state = copy.deepcopy(model.state_dict())
        if epoch + 1 - best["epoch"] >= int(cfg["patience"]):
            break
    model.load_state_dict(best_state)
    summary = {"best": best, "epochs_run": len(history), "seconds": round(time.perf_counter() - t0, 1),
               "parameters": int(sum(p.numel() for p in model.parameters()))}
    log(f"{cfg.get('name', 'model')}: {len(history)} epochs, kept {best['epoch']}, "
        f"val composition error {best['val_composition_mae']:.2f} points, {summary['seconds']} s")
    return model, history, summary


@torch.no_grad()
def forecast(model, x, device):
    model.eval()
    out = model(torch.as_tensor(x, dtype=torch.float32, device=device))
    return out["composition"].softmax(-1).cpu().numpy().astype(np.float64), out["alert"].cpu().numpy()
