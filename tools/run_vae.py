#!/usr/bin/env python3
"""Stage "vae": week 6, PyTorch on the GPU. Conditional VAE on 64x64 SortWaste crops.

    1. Train the conditional VAE (beta warmed up from 0); keep the epoch with the lowest validation loss
    2. Reconstructions, class-conditional samples, a 2-D map of the latent means (the project's own PCA)
       and an interpolation inside the latent space
    3. Are the samples recognisable? The WasteCNN chosen by the stage "classify" labels them
    4. Rare-class study: WasteCNN trained with and without VAE samples of metal, cardboard and
       pet_oleo; validation and test on real crops only

Writes reports/vae/VAE_REPORT.md, results.json, data/*.npz; experiments/vae/; models/vae/.
Figures: tools/plot_vae.py.

Usage:
    python tools/run_vae.py            # about 30 minutes
    python tools/run_vae.py --smoke    # small subset, 2 epochs
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsc.core import read_json, to_jsonable, write_csv, write_json  # noqa: E402
from wsc.data import crops as crop_data  # noqa: E402
from wsc.data.augment import resize, to_unit_float  # noqa: E402
from wsc.evaluation.classification import evaluate_probabilities, paired_bootstrap_by_group  # noqa: E402
from wsc.models.classifiers import build_classifier  # noqa: E402
from wsc.models.vae import ConditionalVAE, vae_loss  # noqa: E402
from wsc.tensor_math.svd import PCA  # noqa: E402
from wsc.train.classifier import predict_logits, softmax, train_classifier  # noqa: E402
from wsc.train.device import seed_everything, setup_cuda  # noqa: E402


def log(message):
    print(f"[vae] {message}", flush=True)


def as_input(x_uint8, device):
    """(N, 128, 128, 3) uint8 -> (N, 3, 64, 64) float in [0, 1]."""
    return resize(to_unit_float(torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device)), 64)


def to_crop(x):
    """(N, 3, 64, 64) float in [0, 1] -> (N, 128, 128, 3) uint8, the format of the prepared crops."""
    up = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
    return (up.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class Concat:
    """Real crops (memory-mapped) followed by synthetic ones, indexable like one array by sorted indices."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.shape = (len(a) + len(b),) + tuple(a.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        first, second = idx[idx < len(self.a)], idx[idx >= len(self.a)] - len(self.a)
        return np.concatenate([np.asarray(self.a[first]), self.b[second]])


def beta_at(epoch, cfg):
    return float(cfg["beta"]) * min(1.0, epoch / max(1, int(cfg["beta_warmup_epochs"])))


def train_vae(model, train, val, cfg, device, seed):
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    history, best, best_state = [], {"val_loss": np.inf, "epoch": 0}, None
    yv = torch.as_tensor(val["labels"], device=device)
    t0 = time.perf_counter()
    for epoch in range(int(cfg["epochs"])):
        model.train()
        beta = beta_at(epoch, cfg)
        order = rng.permutation(len(train["labels"]))
        sums = np.zeros(3)
        for s in range(0, len(order) - int(cfg["batch_size"]) + 1, int(cfg["batch_size"])):
            idx = np.sort(order[s:s + int(cfg["batch_size"])])
            x = as_input(train["x"][idx], device)
            flip = torch.rand(len(idx), generator=gen, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            y = torch.as_tensor(train["labels"][idx], device=device)
            loss, rec, kl = vae_loss(model(x, y), x, beta)
            if not torch.isfinite(loss):                # stop before a NaN step corrupts the weights
                raise FloatingPointError(f"non-finite VAE loss at epoch {epoch + 1} (reconstruction "
                                         f"{float(rec.detach())}, KL {float(kl.detach())}, beta {beta})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += [float(loss.detach()) * len(idx), float(rec.detach()) * len(idx), float(kl.detach()) * len(idx)]
        n = (len(order) // int(cfg["batch_size"])) * int(cfg["batch_size"])
        model.eval()
        with torch.no_grad():
            vs = np.zeros(2)
            for s in range(0, len(yv), 512):
                x = as_input(val["x"][s:s + 512], device)
                _, rec, kl = vae_loss(model(x, yv[s:s + 512], sample=False), x, 0.0)
                vs += [float(rec) * len(x), float(kl) * len(x)]
            vs /= len(yv)
        val_loss = vs[0] + float(cfg["beta"]) * vs[1]
        history.append({"epoch": epoch + 1, "beta": beta, "train_loss": sums[0] / n, "train_reconstruction": sums[1] / n,
                        "train_kl": sums[2] / n, "val_reconstruction": vs[0], "val_kl": vs[1], "val_loss": val_loss})
        if epoch + 1 >= int(cfg["beta_warmup_epochs"]) and val_loss < best["val_loss"]:
            best = {"val_loss": float(val_loss), "val_reconstruction": float(vs[0]), "val_kl": float(vs[1]), "epoch": epoch + 1}
            best_state = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"epoch {epoch + 1:3d}  beta {beta:.2f}  train {sums[0] / n:.1f} (rec {sums[1] / n:.1f}, KL {sums[2] / n:.1f})  "
                f"val rec {vs[0]:.1f} KL {vs[1]:.1f}")
        if best["epoch"] and epoch + 1 - best["epoch"] >= int(cfg["patience"]):
            log(f"no lower validation loss for {cfg['patience']} epochs: stopping after epoch {epoch + 1}")
            break
    if best_state is None:                      # shorter than the warm-up (smoke runs)
        best = {"val_loss": float(history[-1]["val_loss"]), "val_reconstruction": float(history[-1]["val_reconstruction"]),
                "val_kl": float(history[-1]["val_kl"]), "epoch": len(history)}
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history, {"best": best, "epochs_run": len(history), "minutes": round((time.perf_counter() - t0) / 60, 2)}


def wastecnn_from_classify(device):
    """The WasteCNN run chosen on validation by the stage "classify", or None if that stage has not run."""
    res = REPO / "reports" / "classify" / "results.json"
    if not res.exists():
        return None, None
    run = read_json(res)["selection"]["wastecnn"]
    cfg = read_json(REPO / "experiments" / "classify" / run / "config.json")
    model = build_classifier("wastecnn", cfg["num_classes"], batch_norm=cfg.get("batch_norm", True),
                             dropout=cfg.get("dropout"), init=cfg.get("init", "he"))
    model.load_state_dict(torch.load(REPO / "models" / "classify" / run / "best.pt", map_location="cpu",
                                     weights_only=True)["model"])
    return model.to(device).eval(), run


REAL, SAMPLES, CONTROL = "real only", "real + VAE samples", "real only, rare-class weights as with samples"
VARIANTS = ((REAL, "real"), (SAMPLES, "synthetic"), (CONTROL, "reweight"))


def _direction(diffs):
    above = sum(d["ci"][0] > 0 for d in diffs)
    below = sum(d["ci"][1] < 0 for d in diffs)
    return above, below, len(diffs), float(np.mean([d["difference"] for d in diffs]))


def control_reading(control, reweight):
    """Samples minus the reweighting control (what the samples add at equal weighting of the real crops), and
    the control minus real only (what the reweighting alone does)."""
    a, b, n, m = _direction(control)
    if a == n:
        first = (f"The samples beat the reweighting control with every seed (mean {m:+.3f}): their content adds "
                 "something the reweighting alone does not.")
    elif b == n:
        first = f"The reweighting control beat the samples with every seed (mean {m:+.3f})."
    elif a == 0 and b == 0:
        first = (f"Against the reweighting control every interval includes zero (mean {m:+.3f}): at equal weighting "
                 "of the real crops, the samples add nothing measurable.")
    else:
        first = f"Against the reweighting control the seeds disagree (mean {m:+.3f}): no clear effect of the samples' content."
    a, b, n, m = _direction(reweight)
    if a == n:
        second = f" The reweighting alone raised test macro-F1 over real only with every seed (mean {m:+.3f})."
    elif b == n:
        second = f" The reweighting alone lowered test macro-F1 with every seed (mean {m:+.3f})."
    elif a == 0 and b == 0:
        second = f" The reweighting alone did not clearly change test macro-F1 (mean {m:+.3f}; every interval includes zero)."
    else:
        second = f" The reweighting alone had no consistent effect (mean {m:+.3f})."
    return first + second


def rare_study_reading(diffs):
    """One sentence on the paired differences (with minus without VAE samples), one per seed."""
    n = len(diffs)
    above = sum(d["ci"][0] > 0 for d in diffs)
    below = sum(d["ci"][1] < 0 for d in diffs)
    mean_d = float(np.mean([d["difference"] for d in diffs]))
    if above == n:
        return (f"With every seed the interval of the difference lies above zero (mean {mean_d:+.3f}): adding the "
                "samples raised test macro-F1.")
    if below == n:
        return (f"With every seed the interval of the difference lies below zero (mean {mean_d:+.3f}): adding the "
                "samples lowered test macro-F1.")
    if above == 0 and below == 0:
        return (f"Every interval includes zero (mean difference {mean_d:+.3f}): on this test set the VAE samples "
                "neither clearly help nor clearly hurt.")
    return (f"The seeds disagree: the interval lies above zero for {above}, below zero for {below} and includes zero "
            f"for {n - above - below} of {n} seeds (mean difference {mean_d:+.3f}). No clear effect.")


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def f3(v):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_report(path, R, cfg, smoke):
    names = R["class_names"]
    L = []
    add = L.append
    add("# Conditional VAE and the rare-class study (week 6)")
    add("")
    add(f"Generated by `tools/run_vae.py` on {R['generated']}, seed {R['seed']}, {R['device'].get('device', 'cpu')}"
        + (" (**SMOKE RUN: the numbers mean nothing**)" if smoke else "") + f". Stage time {R['seconds'] / 60:.1f} minutes. "
        "Figures: `tools/plot_vae.py`.")
    add("")
    v = R["vae"]
    add("## 1. The model")
    add("")
    add(f"`wsc/models/vae.py`: {v['parameters']:,} parameters, latent dimension {cfg['model']['latent']}, the class given "
        "to encoder and decoder. Trained on the {0:,} real training crops at 64x64 (mirror flips only), Adam, beta "
        "warmed up from 0 to {1} over {2} epochs. Kept: epoch {3} of {4}, validation reconstruction loss {5:.1f} "
        "(binary cross-entropy summed over the 12,288 values of a crop), KL {6:.1f}.".format(
            R["data"]["train"], cfg["train"]["beta"], cfg["train"]["beta_warmup_epochs"], v["best"]["epoch"],
            v["epochs_run"], v["best"]["val_reconstruction"], v["best"]["val_kl"]))
    add("")
    add("![training](vae_training.png)")
    add("")
    add("![reconstructions](vae_reconstructions.png)")
    add("")
    add("![samples per class](vae_samples.png)")
    add("")
    add(f"The latent means of the validation crops, projected on their first two principal components (the project's "
        f"own PCA, `wsc/tensor_math/svd.py`), which hold {100 * R['latent']['explained_2d']:.0f}% of their variance:")
    add("")
    add("![latent space](vae_latent.png)")
    add("")
    add("Because the class is given to the decoder separately, the latent code does not need to carry it; a latent "
        "map in which the classes overlap is the expected outcome for a conditional VAE, not a failure.")
    add("")
    c = R.get("conditional_check")
    add("## 2. Do the samples look like their class?")
    add("")
    if c:
        add(f"The WasteCNN chosen by the stage \"classify\" (`{c['classifier']}`) labelled {c['per_class']} samples per "
            f"class. Share labelled as the class they were drawn for, against that classifier's recall on real "
            "validation crops of the class:")
        add("")
        add(md_table(["class", "samples labelled as their class", "recall on real validation crops"],
                     [[n, f3(c["agreement"][i]), f3(c["real_recall"][i])] for i, n in enumerate(names)]))
        add("")
        add(f"Mean over classes: {c['mean_agreement']:.3f} (chance: {1 / len(names):.3f}).")
        if c["mean_agreement"] < 2.0 / len(names):
            known = [f"`{n}`: {c['agreement'][i]:.3f}" for i, n in enumerate(names) if c["agreement"][i] >= 0.5]
            add("")
            add("**Reading.** Near chance: this classifier does not recognise the samples as the class they were "
                "drawn for" + (f" (more than half only for {', '.join(known)})" if known else "") + ". The samples carry rough "
                "shape and colour (figure above), not features that tell the classes apart for this classifier.")
    else:
        add("Not measured: the stage \"classify\" has not been run.")
    add("")
    s = R["rare_study"]
    add("## 3. Rare-class study")
    add("")
    add(f"WasteCNN with the reference settings of `configs/classify.yaml`, {cfg['rare_study']['epochs']} epochs, "
        f"{len(s['seeds'])} seed{'' if len(s['seeds']) == 1 else 's'}; with and without "
        f"{cfg['rare_study']['synthetic_per_real']:g} synthetic crop per real "
        f"crop of {', '.join(cfg['rare_study']['classes'])}:")
    add("")
    cws = s.get("control_weight_scale")
    add(md_table(["class", "real training crops", "synthetic crops added"]
                 + (["control: loss weight per real crop"] if cws else []),
                 [[n, s["real_counts"][n], s["synthetic_counts"][n]] + ([f"x{cws[n]:.2f}"] if cws else [])
                  for n in cfg["rare_study"]["classes"]]))
    add("")
    if cws:
        add(f"Control (\"{CONTROL}\"): adding the samples also lowers the balanced loss weight of every real crop of "
            "a rare class relative to the other classes (the class's weight is shared with its samples). The control "
            "trains on the real crops only with exactly that lower weight, so it differs from the run with samples "
            "only by the samples themselves.")
        add("")
    rows = []
    for r in s["runs"]:
        rows.append([r["variant"], r["seed"], f3(r["val_macro_f1"]), f3(r["test"]["per_crop"]["macro_f1"]),
                     f3(r["test"]["per_object"]["macro_f1"])]
                    + [f3(r["test"]["per_crop"]["f1"][names.index(n)]) for n in cfg["rare_study"]["classes"]])
    add(md_table(["training crops", "seed", "val macro-F1", "test macro-F1 per crop", "per object"]
                 + [f"test F1 {n}" for n in cfg["rare_study"]["classes"]], rows))
    add("")
    for p in s["paired"]:
        lo, hi = p["macro_f1"]["ci"]
        add(f"- Seed {p['seed']}: with minus without, test macro-F1 {p['macro_f1']['difference']:+.3f} "
            f"(95% interval {lo:+.3f} to {hi:+.3f}, objects resampled).")
    add("")
    add("**Reading.** " + s["reading"])
    add("")
    if s.get("paired_control"):
        for key, label in (("paired_control", "samples minus control"), ("paired_reweight", "control minus real only")):
            for p in s[key]:
                lo, hi = p["macro_f1"]["ci"]
                add(f"- Seed {p['seed']}: {label}, test macro-F1 {p['macro_f1']['difference']:+.3f} "
                    f"(95% interval {lo:+.3f} to {hi:+.3f}).")
        add("")
        add("**Reading of the control.** " + s["reading_control"])
    else:
        add("What the design does not separate: adding samples also changes the balanced loss weights (a rare class "
            "with twice the crops gets about half the weight per real crop), and this network's macro-F1 is known to "
            "depend on class weighting (experiment log C-02 and C-04: +0.080 without it). The study measures the whole "
            "intervention, as it would be used; it does not show that the content of the samples is what helps (see "
            "also section 2).")
    add("")
    add("![rare-class study](vae_rare_study.png)")
    add("")
    add("## 4. Limits")
    add("")
    add("- The samples are blurry, as VAE samples with a pixel-wise loss are; they can add variation of shape and "
        "colour, not new detail.")
    objects = s["runs"][0]["test"]["per_object"]["support"] if s["runs"] else None
    if objects is not None:
        rare_counts = ", ".join(f"{n} {objects[names.index(n)]}" for n in cfg["rare_study"]["classes"])
        n_seeds = len(s["seeds"])
        add(f"- The rare classes have few test objects ({rare_counts}); {n_seeds} seed{'' if n_seeds == 1 else 's'} "
            "per variant. Small differences are noise.")
    if c and "no_class_weighting" in c["classifier"]:
        add("- The study trains with the reference settings, which weight the loss by class. The best WasteCNN of the "
            f"stage \"classify\" (`{c['classifier']}`) was trained without class weighting; whether synthetic crops "
            "help such an unweighted network was not tested.")
    add("- Synthetic crops are used for training only; no validation or test number involves one.")
    add("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "vae.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ccfg = yaml.safe_load((REPO / "configs" / "classify.yaml").read_text(encoding="utf-8"))
    seed = int(yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))["seed"])
    suffix = "_smoke" if args.smoke else ""
    report_dir, exp_dir, model_dir = (REPO / "reports" / f"vae{suffix}", REPO / "experiments" / f"vae{suffix}",
                                      REPO / "models" / f"vae{suffix}")
    for p in (report_dir / "data", exp_dir, model_dir):
        p.mkdir(parents=True, exist_ok=True)
    device, device_info = setup_cuda()
    log(f"device: {device_info}")
    names = crop_data.class_names()
    nc = len(names)
    limits = {"train": 1200, "val": 400, "test": 400} if args.smoke else {"train": 0, "val": 0, "test": 0}
    data = {}
    for split in ("train", "val"):
        d = crop_data.load_split(split, limit=limits[split], seed=seed)
        d["x"] = d["images"] if len(d["index"]) == len(d["images"]) else np.ascontiguousarray(d["images"][d["index"]])
        data[split] = d
    tcfg = dict(cfg["train"])
    if args.smoke:
        tcfg.update({"epochs": 2, "beta_warmup_epochs": 1})

    # 1. the VAE (skipped if a finished run with the same configuration exists)
    seed_everything(seed)
    vae = ConditionalVAE(nc, int(cfg["model"]["latent"]), cfg["model"]["widths"]).to(device)
    state_path, run_path = model_dir / "cvae.pt", exp_dir / "cvae_run.json"
    run_cfg = {"model": cfg["model"], "train": tcfg, "seed": seed, "train_crops": int(len(data["train"]["labels"]))}
    if state_path.exists() and run_path.exists() and read_json(run_path)["config"] == to_jsonable(run_cfg):
        vae.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
        summary = read_json(run_path)["summary"]
        log("VAE finished earlier, not trained again")
    else:
        history, summary = train_vae(vae, data["train"], data["val"], tcfg, device, seed)
        summary["parameters"] = int(sum(p.numel() for p in vae.parameters()))
        write_csv(exp_dir / "cvae_metrics.csv", history)
        torch.save(vae.state_dict(), state_path)
        write_json(run_path, {"config": run_cfg, "summary": summary})
    vae.eval()

    # 2. figures' data
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    yv = data["val"]["labels"]
    picks = [int(rng.choice(np.flatnonzero(yv == c))) for c in range(nc) if (yv == c).any()]
    with torch.no_grad():
        xo = as_input(data["val"]["x"][sorted(picks)], device)
        yo = torch.as_tensor(yv[sorted(picks)], device=device)
        recon = vae(xo, yo, sample=False)["recon"]
        k = int(cfg["figures"]["samples_per_class"])
        ys = torch.arange(nc, device=device).repeat_interleave(k)
        samples = vae.sample(ys, gen)
        mus = []
        for s in range(0, len(yv), 512):
            mu, _ = vae.encode(as_input(data["val"]["x"][s:s + 512], device), torch.as_tensor(yv[s:s + 512], device=device))
            mus.append(mu.cpu().numpy())
        mus = np.concatenate(mus).astype(np.float64)
        # interpolation between two validation crops of the most frequent class, in latent space
        common = int(np.bincount(yv).argmax())
        a, b = rng.choice(np.flatnonzero(yv == common), 2, replace=False)
        xa = as_input(data["val"]["x"][[min(a, b), max(a, b)]], device)
        ya = torch.full((2,), common, device=device)
        mu_ab, _ = vae.encode(xa, ya)
        steps = torch.linspace(0, 1, 8, device=device)[:, None]
        interp = vae.decode(mu_ab[0] * (1 - steps) + mu_ab[1] * steps, torch.full((8,), common, device=device))
    pca = PCA().fit(mus)
    coords = pca.transform(mus, 2)
    np.savez_compressed(report_dir / "data" / "vae_images.npz", originals=xo.cpu().numpy(), recon=recon.cpu().numpy(),
                        original_classes=yo.cpu().numpy(), samples=samples.cpu().numpy(), sample_classes=ys.cpu().numpy(),
                        interpolation=interp.cpu().numpy(), interpolation_ends=xa.cpu().numpy(),
                        latent_2d=coords, latent_classes=yv)
    R = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": seed, "smoke": args.smoke, "config": cfg,
         "device": device_info, "class_names": names, "vae": summary,
         "data": {s: int(len(data[s]["labels"])) for s in data},
         "latent": {"explained_2d": float(np.sum(pca.explained_variance_ratio[:2])), "interpolation_class": names[common]}}

    # 3. conditional check with the classify stage's WasteCNN
    clf, clf_run = wastecnn_from_classify(device)
    if clf is not None and not args.smoke:
        per = 64
        ys = torch.arange(nc, device=device).repeat_interleave(per)
        crops = to_crop(vae.sample(ys, gen))
        pred = predict_logits(clf, crops, 64, device).argmax(1)
        truth = ys.cpu().numpy()
        agreement = [float(np.mean(pred[truth == c] == c)) for c in range(nc)]
        bench = next(b for b in read_json(REPO / "reports" / "classify" / "results.json")["benchmark"] if b["group"] == "wastecnn")
        R["conditional_check"] = {"classifier": clf_run, "per_class": per, "agreement": agreement,
                                  "mean_agreement": float(np.mean(agreement)),
                                  "real_recall": bench["val"]["per_crop"]["recall"]}
        log(f"samples labelled as their class: {np.mean(agreement):.3f} on average")
        del clf

    # 4. rare-class study
    rs = cfg["rare_study"]
    rare = [names.index(n) for n in rs["classes"]]
    ytr = data["train"]["labels"]
    counts = {n: int((ytr == names.index(n)).sum()) for n in rs["classes"]}
    synth_counts = {n: int(round(float(rs["synthetic_per_real"]) * counts[n])) for n in rs["classes"]}
    synth_x, synth_y = [], []
    with torch.no_grad():
        for n in rs["classes"]:
            m = synth_counts[n]
            for s in range(0, m, 256):
                yb = torch.full((min(256, m - s),), names.index(n), device=device)
                synth_x.append(to_crop(vae.sample(yb, gen)))
                synth_y.append(yb.cpu().numpy())
    synth_x = np.concatenate(synth_x) if synth_x else np.zeros((0, 128, 128, 3), np.uint8)
    synth_y = np.concatenate(synth_y).astype(np.int64) if synth_y else np.zeros(0, np.int64)
    test = crop_data.load_split("test", limit=limits["test"], seed=seed)
    test_x = test["images"] if len(test["index"]) == len(test["images"]) else np.ascontiguousarray(test["images"][test["index"]])
    ref = {k: v for k, v in ccfg["common"].items() if k != "probe_crops"}
    ref.update(ccfg["wastecnn"]["reference"])
    ref.update({"arch": "wastecnn", "num_classes": nc, "pretrained": False, "epochs": 2 if args.smoke else int(rs["epochs"])})
    probe = np.sort(np.random.default_rng(seed).choice(len(ytr), min(len(ytr), 300 if args.smoke else 3384), replace=False))
    # Control (V-01): adding s synthetic crops to a rare class of n real crops scales the balanced loss weight of
    # each of its real crops by n / (n + s) relative to the other classes. The control trains on the real crops
    # only with exactly that scaling, so "samples minus control" is what the samples add at equal weighting.
    scale = np.ones(nc)
    for n in rs["classes"]:
        scale[names.index(n)] = counts[n] / (counts[n] + synth_counts[n])
    study = {"real_counts": counts, "synthetic_counts": synth_counts,
             "control_weight_scale": {n: float(scale[names.index(n)]) for n in rs["classes"]},
             "seeds": [], "runs": [], "paired": [], "paired_control": [], "paired_reweight": []}
    n_boot = 200 if args.smoke else 2000
    for k in range(1 if args.smoke else int(rs["seeds"])):
        run_seed = seed + k
        study["seeds"].append(run_seed)
        preds = {}
        for variant, tag in VARIANTS:
            tx = Concat(data["train"]["x"], synth_x) if tag == "synthetic" else data["train"]["x"]
            ty = np.concatenate([ytr, synth_y]) if tag == "synthetic" else ytr
            name = f"rare_{tag}_seed{run_seed}"
            run_cfg = {**ref, "seed": run_seed}
            if tag == "reweight":
                run_cfg["class_weight_scale"] = scale.tolist()
            seed_everything(run_seed)
            model = build_classifier("wastecnn", nc, batch_norm=ref["batch_norm"], dropout=ref["dropout"], init=ref["init"]).to(device)
            done = exp_dir / name / "run.json"
            same = json.loads(json.dumps(to_jsonable(run_cfg)))
            if done.exists() and (model_dir / name / "best.pt").exists() and read_json(done).get("status") == "finished" \
                    and read_json(done)["config"] == same:
                summary_c = read_json(done)
                log(f"{name}: finished earlier with the same configuration, not trained again")
            else:
                summary_c = train_classifier(model, {"train": (tx, ty), "val": (data["val"]["x"], yv), "probe": probe},
                                             run_cfg, exp_dir / name, model_dir / name, device,
                                             log=lambda m: log(f"{name}: {m}") if "epoch  40" in m or "epoch   1/" in m else None)
            model.load_state_dict(torch.load(model_dir / name / "best.pt", map_location=device, weights_only=True)["model"])
            p = softmax(predict_logits(model, test_x, 64, device).astype(np.float64))
            preds[variant] = p.argmax(1)
            ev = evaluate_probabilities(p, test["labels"], test["objects"], nc, n_boot, seed)
            study["runs"].append({"variant": variant, "seed": run_seed, "run": name,
                                  "val_macro_f1": summary_c["best"]["val_macro_f1"], "best_epoch": summary_c["best"]["epoch"],
                                  "test": ev})
            log(f"{name}: val {summary_c['best']['val_macro_f1']:.3f}, test {ev['per_crop']['macro_f1']:.3f}, "
                + ", ".join(f"{names[c]} {ev['per_crop']['f1'][c]:.2f}" for c in rare))
            del model
        for key, a, b in (("paired", SAMPLES, REAL), ("paired_control", SAMPLES, CONTROL), ("paired_reweight", CONTROL, REAL)):
            comp = paired_bootstrap_by_group(test["labels"], preds[a], preds[b], test["objects"], nc, n_boot, seed)
            study[key].append({"seed": run_seed, **comp})
    study["reading"] = rare_study_reading([p["macro_f1"] for p in study["paired"]])
    study["reading_control"] = control_reading([p["macro_f1"] for p in study["paired_control"]],
                                               [p["macro_f1"] for p in study["paired_reweight"]])
    R["rare_study"] = study
    R["seconds"] = round(time.time() - t_start, 1)
    write_json(report_dir / "results.json", R)
    write_report(report_dir / "VAE_REPORT.md", R, cfg, args.smoke)
    log(f"done in {R['seconds'] / 60:.1f} minutes -> {report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
