#!/usr/bin/env python3
"""Stage "dashboard": week 8. One page with the headline numbers of every stage (requirement CT10d).

Reads only what the stages stored (reports/<stage>/results.json, configs/acceptance.yaml) and writes a
self-contained HTML page: no network, no scripts from elsewhere, so it opens from the submitted folder.

    reports/dashboard.html          the dashboard (links to every stage report and figure)
    python tools/build_dashboard.py --smoke   the same from the *_smoke results -> reports/dashboard_smoke/

The values shown are also embedded in the page as JSON (id "dashboard-data"); tests/test_dashboard.py
recomputes them from the stored results, so a dashboard that no longer matches the results fails the tests.
Nothing is chosen here. Every number is copied from a stage's results, except the section "Model metrics":
it recomputes accuracy, precision, recall, F1, confusion matrices, AP, IoU, Dice, MAE, MSE and RMSE from the
stored predictions with the project's own metric code (model_metrics), and the tests check that they equal
what the stages reported.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsc.core import read_json  # noqa: E402
from wsc.data.stream import forecast_scores  # noqa: E402
from wsc.evaluation.classification import evaluate as classification_scores  # noqa: E402
from wsc.evaluation.detection import interpolated_ap  # noqa: E402
from wsc.evaluation.segmentation import scores as segmentation_scores  # noqa: E402

STAGES = ("fundamentals", "classify", "detect", "segment", "lstm", "qc", "vae", "benchmarks", "robustness", "explain", "openset",
          "active")
SCORE_NAMES = {"msp": "low confidence (max softmax)", "energy": "energy", "mahalanobis": "Mahalanobis distance",
               "knn": "nearest-neighbour distance"}
STAGE_WORDS = {"last": "last stage", "previous": "stage before it"}
CLASSIFY_NAMES = {"googlenet_imagenet": "GoogLeNet, ImageNet, fine-tuned", "resnet18_imagenet": "ResNet-18, ImageNet, fine-tuned",
                  "wastecnn": "WasteCNN, from scratch", "resnet18_scratch": "ResNet-18, from scratch"}
DETECT_NAMES = {"wasteyolo_r18": "WasteYOLO-R18", "retinanet_r18": "RetinaNet-R18", "wasteyolo_r18_e60": "WasteYOLO-R18, 60 epochs"}
LSTM_NAMES = {"lstm": "stacked LSTM (2 x 64)", "rnn": "tanh RNN (1 x 64)", "persistence": "persistence",
              "moving_average": "moving average"}
MOTION_NAMES = {"off": "off", "per_track": "per track", "belt": "belt shift"}


def log(message):
    print(f"[dashboard] {message}", flush=True)


# --------------------------------------------------------------------------- #
# model metrics: recomputed from the stored test predictions
# --------------------------------------------------------------------------- #
def ratio(a, b):
    return a / b if b else float("nan")


def model_metrics(R, sfx):
    """Classification, detection, segmentation, forecast and alert metrics of the test split, recomputed from
    what the stages stored (predictions, precision-recall curves, confusion counts) with the project's own
    metric code. tests/test_dashboard.py checks every one against the value the stage reported."""
    rep = REPO / "reports"
    c, d, s, l, q = R["classify"], R["detect"], R["segment"], R["lstm"], R["qc"]

    names = c["class_names"]
    labels = np.load(rep / f"classify{sfx}" / "data" / "labels.npz")["test"]
    models = []
    for group in [x["group"] for x in c["benchmark"]] + ["baseline"]:
        proba = np.load(rep / f"classify{sfx}" / "data" / f"predictions_{group}.npz")["test"]
        e = classification_scores(labels, proba.argmax(1), len(names))
        e["weighted_f1"] = float(np.dot(e["f1"], e["support"]) / sum(e["support"]))   # F1 weighted by class size
        e.update(name=CLASSIFY_NAMES.get(group, "baseline MLP (NumPy)"), selected=group == c["selected_overall"])
        models.append(e)
    sel = next(x for x in models if x["selected"])
    cm = np.asarray(sel["confusion"])
    weak = int(np.argmin(sel["f1"]))
    off = cm[weak].copy()
    off[weak] = -1
    majority = int(np.bincount(labels, minlength=len(names)).argmax())
    always = classification_scores(labels, np.full_like(labels, majority), len(names))
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
    classification = {
        "names": names, "n": sel["n"], "model": sel["name"], "summary": {k: sel[k] for k in keys},
        "per_class": [{"name": n, "support": sel["support"][i], "precision": sel["precision"][i], "recall": sel["recall"][i],
                       "f1": sel["f1"][i]} for i, n in enumerate(names)],
        "confusion": sel["confusion"],
        "weakest": {"name": names[weak], "f1": sel["f1"][weak], "to": names[int(off.argmax())], "count": int(off.max()),
                    "of": int(cm[weak].sum())},
        "majority": {"name": names[majority], "accuracy": always["accuracy"], "macro_f1": always["macro_f1"]},
        "models": sorted([{"name": x["name"], "selected": x["selected"], **{k: x[k] for k in keys}} for x in models],
                         key=lambda x: -x["macro_f1"])}

    # detection: AP@0.5 and the best-F1 point of each class from its stored precision-recall curve (IoU 0.5)
    run = d["selected"]
    stored = d["evaluation"][run]["test"]
    curves = np.load(rep / f"detect{sfx}" / "data" / "pr_curves_test.npz")
    rows = []
    for k, n in enumerate(d["class_names"]):
        n_gt = int(stored["n_gt"][k])
        key = f"{run}__{k}__recall"
        rec = curves[key] if key in curves.files else np.zeros(0)
        tp = np.round(np.diff(np.concatenate([[0.0], rec * n_gt])))   # back to the true-positive flags, in score order
        ap, rec, pre = interpolated_ap(tp, n_gt)
        f1 = 2 * pre * rec / np.maximum(pre + rec, 1e-12) if len(rec) else np.zeros(1)
        j = int(f1.argmax())
        rows.append({"name": n, "boxes": n_gt, "ap50": ap, "precision": float(pre[j]) if len(pre) else 0.0,
                     "recall": float(rec[j]) if len(rec) else 0.0, "f1": float(f1[j]),
                     "score": stored["best_f1"][k]["score_threshold"], "max_recall": float(rec[-1]) if len(rec) else 0.0})
    detection = {"model": DETECT_NAMES.get(run, run), "per_class": rows,
                 "map50": float(np.nanmean([x["ap50"] for x in rows])),
                 "map75": stored["map75"], "map50_95": stored["map50_95"]}     # these two need every IoU threshold: as stored

    seg = segmentation_scores(s["evaluation"]["test"]["confusion"])
    segmentation = {"per_class": [{"name": n, "iou": seg["iou"][i + 1], "dice": seg["dice"][i + 1]}
                                  for i, n in enumerate(s["class_names"])],
                    "background_iou": seg["iou"][0], "miou": seg["miou_classes"], "mdice": seg["mdice_classes"],
                    "pixel_accuracy": seg["pixel_accuracy"], "pixels": seg["pixels"]}

    path = rep / f"lstm{sfx}" / "data" / "forecasts_test.npz"
    z = np.load(path) if path.exists() else None                     # smoke runs keep no forecasts: then as stored
    forecast = []
    for m in ("lstm", "rnn", "persistence", "moving_average"):
        f = forecast_scores(z[m], z["truth"], z["target_ids"], l["alert_share"]) if z is not None else l["test"][m]
        forecast.append({"name": LSTM_NAMES[m], "selected": m == "lstm", "mae": f["purity_mae_points"],
                         "mse": f["purity_rmse_points"] ** 2, "rmse": f["purity_rmse_points"], "bias": f["purity_bias_points"],
                         "alert_precision": f["alert_precision"], "alert_recall": f["alert_recall"], "alert_f1": f["alert_f1"],
                         "windows": f["windows"]})

    used = "per_class" if q["thresholds"]["adopted"] else "single"
    pt = q["thresholds"]["purity"]["test"][used]
    tp, fp = pt["alerts_found"], pt["false_alerts"]
    fn = pt["true_alerts"] - tp
    p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
    alerts = {"windows": pt["windows"], "tp": tp, "fp": fp, "fn": fn, "tn": pt["windows"] - tp - fp - fn,
              "precision": p, "recall": r, "f1": ratio(2 * p * r, p + r), "purity_mae": pt["mae_points"],
              "purity_bias": pt["bias_points"], "purity_max": pt["max_error_points"]}

    return {"recomputed_forecasts": z is not None, "classification": classification, "detection": detection,
            "segmentation": segmentation, "forecast": forecast, "alerts": alerts}


# --------------------------------------------------------------------------- #
# collect: every number the page shows, copied from the stored results
# --------------------------------------------------------------------------- #
def collect(smoke=False):
    sfx = "_smoke" if smoke else ""
    R = {s: read_json(REPO / "reports" / f"{s}{sfx}" / "results.json") for s in STAGES}
    acc_cfg = yaml.safe_load((REPO / "configs" / "acceptance.yaml").read_text(encoding="utf-8"))
    c, d, s, q, b, r = R["classify"], R["detect"], R["segment"], R["qc"], R["benchmarks"], R["robustness"]
    names = d["class_names"]

    sel_cls = next(x for x in c["benchmark"] if x["group"] == c["selected_overall"])
    det_test = d["evaluation"][d["selected"]]["test"]
    used = "per_class" if q["thresholds"]["adopted"] else "single"
    purity = q["thresholds"]["purity"]
    gpu = [x for x in b["speed"] if x["device"] == "cuda"]
    measured = {"detection": det_test["map50"], "classification": sel_cls["test"]["per_crop"]["macro_f1"],
                "purity": purity["test"][used]["mae_points"],
                "speed": max((x["fps"] for x in gpu), default=None),
                "memory": max((x.get("peak_gpu_memory_mib", 0) for x in gpu), default=None)}
    acceptance = []
    for t in acc_cfg["targets"]:
        v = measured[t["id"]]
        if "at_least" in t:
            target, met, word = t["at_least"], (v is not None and v >= t["at_least"]), "at least"
        else:
            target, met, word = t["at_most"], (v is not None and v <= t["at_most"]), "at most"
        shown = f"{target:.2f}" if target < 1 else f"{target:g}"
        acceptance.append({"id": t["id"], "need": t["need"], "measure": t["measure"], "target": target,
                           "target_text": f"{word} {shown}", "value": v, "digits": t["digits"], "met": bool(met),
                           "source": t["source"]})

    ptest = purity["test"][used]
    tq = q["tracker"]["test"]["chosen"]
    seg_t = s["evaluation"]["test"]
    context = [
        {"label": "Contamination alerts (test, 28 windows)", "value": f"{ptest['alerts_found']} of {ptest['true_alerts']}",
         "note": f"due alerts raised; {ptest['false_alerts']} false", "source": "Q-02"},
        {"label": "Objects counted once (test)", "value": f"{tq['counted']} of {tq['annotated']}",
         "note": f"{tq['broken_tracks']} counted twice, {tq['objects_missed']} missed", "source": "Q-02"},
        {"label": "Segmentation mIoU (ZeroWaste-f)", "value": f"{seg_t['semantic']['miou_classes']:.3f}",
         "note": "no target set before the run", "source": "S-01"},
    ]

    classify = [{"name": CLASSIFY_NAMES.get(x["group"], x["group"]), "run": x["run"],
                 "value": x["test"]["per_crop"]["macro_f1"], "lo": x["test"]["per_crop"]["ci95"]["macro_f1"][0],
                 "hi": x["test"]["per_crop"]["ci95"]["macro_f1"][1], "selected": x["group"] == c["selected_overall"]}
                for x in c["benchmark"]]
    bt = c["baseline"]["test"]["per_crop"]
    classify.append({"name": "baseline MLP (NumPy)", "run": "mlp_baseline", "value": bt["macro_f1"],
                     "lo": bt["ci95"]["macro_f1"][0], "hi": bt["ci95"]["macro_f1"][1], "selected": False})
    classify.sort(key=lambda x: -x["value"])

    detect_runs = [{"name": DETECT_NAMES.get(k, k), "val50": d["evaluation"][k]["val"]["map50"],
                    "test50": d["evaluation"][k]["test"]["map50"], "test75": d["evaluation"][k]["test"]["map75"],
                    "test5095": d["evaluation"][k]["test"]["map50_95"], "minutes": d["runs"][k]["train_minutes"],
                    "selected": k == d["selected"]} for k in d["evaluation"]]
    objects = d["data"]["test"].get("objects_per_class", [None] * len(names))
    detect_cls = sorted([{"name": n, "value": det_test["ap50_per_class"][i], "objects": objects[i]}
                         for i, n in enumerate(names)], key=lambda x: -x["value"])

    seg_names = s["class_names"]
    seg_iou = seg_t["semantic"]["iou"]
    segment = {"per_class": sorted([{"name": n, "value": seg_iou[i + 1]} for i, n in enumerate(seg_names)],
                                   key=lambda x: -x["value"]),
               "mask_map50": seg_t["mask"]["map50"], "mask_map50_95": seg_t["mask"]["map50_95"],
               "miou": seg_t["semantic"]["miou_classes"], "dice": seg_t["semantic"]["mdice_classes"],
               "area_mae": s["area_purity"]["mae_points"], "area_median": s["area_purity"]["median_points"]}

    lt = R["lstm"]["test"]
    lstm = sorted([{"name": LSTM_NAMES.get(k, k), "value": v["purity_mae_points"], "composition": v["composition_mae_points"],
                    "alert_f1": v["alert_f1"], "selected": k == "lstm"} for k, v in lt.items()], key=lambda x: x["value"])
    forecast = [{"features": x["features"], "model": x["model"], "purity": x["purity_mae_points"], "alert_f1": x["alert_f1"]}
                for x in b["forecast"]]

    rs = R["vae"]["rare_study"]
    vae = {"agreement": R["vae"].get("conditional_check", {}).get("mean_agreement"),   # older results lack the parts
           "runs": [{"variant": x["variant"], "seed": x["seed"], "value": x["test"]["per_crop"]["macro_f1"]} for x in rs["runs"]],
           "control": [{"seed": x["seed"], "diff": x["macro_f1"]["difference"], "lo": x["macro_f1"]["ci"][0],
                        "hi": x["macro_f1"]["ci"][1]} for x in rs.get("paired_control", [])]}

    fam = q["tracker"]["families"]
    qc = {"thresholds": [{"label": lab, "used": key == used, "val": purity["val"][key], "test": purity["test"][key]}
                         for lab, key in (("single 0.7", "single"), ("per class", "per_class"))],
          "families": [{"motion": MOTION_NAMES.get(k, k), "val": f["val"]["uncancelled"],
                        "chosen": f["setting"] == q["tracker"]["chosen"], **{m: q["tracker"]["test"][f"best_{k}"][m] for m in
                        ("counted", "annotated", "broken_tracks", "tracks_on_nothing", "objects_missed")}}
                       for k, f in fam.items()],
          "per_class": [{"name": n, "annotated": b["counting"]["true_per_class"][i], "counted": b["counting"]["counted_per_class"][i]}
                        for i, n in enumerate(b["class_names"])]}

    speed = [{"device": x["device"], "precision": x["precision"], "fps": x["fps"], "p50": x["ms_p50"], "p99": x["ms_p99"],
              "memory": x.get("peak_gpu_memory_mib")} for x in b["speed"]]

    cls_by_title = {x["title"]: x["macro_f1"] for x in r["classifier"]["conditions"]}
    robust = {"conditions": [{"name": x["title"], "value": x["map50"], "classifier": cls_by_title.get(x["title"])}
                             for x in r["detector"]["conditions"]],
              "cross": [{"name": r["cross_dataset"][k]["dataset"], "value": r["cross_dataset"][k]["map50"]}
                        for k in ("sortwaste", "zerowaste_f")]}

    f = R["fundamentals"]
    fundamentals = {"gradcheck_max": max(x["max_relative_error"] for x in f["gradcheck"]["cases"]),
                    "gradcheck_cases": len(f["gradcheck"]["cases"]), "baseline": bt["macro_f1"]}

    e = R["explain"]
    j, split = e["headline_index"], e["config"]["selection"]["report_split"]
    explain = {"fraction": e["config"]["deletion"]["fractions"][j], "default_stage": e["selection"]["default_stage"],
               "crops": e["splits"][split]["n"], "objects": e["splits"][split]["objects"], "case_bank": e["case_bank"]["n"],
               "rows": [{"model": e["models"][g]["title"], "stage": st, "grid": e["deletion"][g][st][split]["grid"],
                         "cam": e["deletion"][g][st][split]["delete"]["drop_cam"][j],
                         "random": e["deletion"][g][st][split]["delete"]["drop_random"][j],
                         "difference": e["deletion"][g][st][split]["delete"]["difference"][j],
                         "lo": e["deletion"][g][st][split]["delete"]["interval"][j][0],
                         "hi": e["deletion"][g][st][split]["delete"]["interval"][j][1]}
                        for g in e["groups"] for st in e["stages"]]}

    o = R["openset"]
    best = o["selection"]["score"]
    openset = {"score": best, "threshold": o["full"]["threshold"], "runs": len(o["loco"]),
               "loco": [{"name": SCORE_NAMES[k], "value": o["selection"]["mean_test_auroc"][k], "val": o["selection"]["mean_val_auroc"][k],
                         "selected": k == best}
                        for k in SCORE_NAMES],
               "taco": {x: o["taco"]["auroc"][best][x]["auroc"] for x in "abc"},
               "frr_crops": o["full"]["test_false_rejection_crops"], "frr_objects": o["full"]["test_false_rejection_objects"],
               "taco_flagged": o["taco"]["at_threshold"], "ms": o["speed"]["ms_median"]}
    a = R["active"]
    active = {"budget": a["budget"], "before": a["before"]["per_crop"]["macro_f1"], "simulated": a["simulated_operator"],
              "conditions": [{"name": a["condition_text"][k], "values": [x["per_crop"]["macro_f1"] for x in a["results"][k]]}
                             for k in a["conditions"]],
              "paired": {k: [[d_["macro_f1"]["difference"]] + d_["macro_f1"]["ci"] for d_ in v] for k, v in a["paired"].items()}}

    return {"smoke": smoke, "sources": {k: R[k].get("generated") for k in STAGES}, "acceptance": acceptance,
            "context": context, "classify": classify, "detect_runs": detect_runs, "detect_classes": detect_cls,
            "segment": segment, "lstm": lstm, "forecast": forecast, "vae": vae, "qc": qc, "speed": speed,
            "robust": robust, "fundamentals": fundamentals, "explain": explain, "openset": openset, "active": active,
            "metrics": model_metrics(R, sfx)}


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
E = html.escape


def num(v, digits):
    return "n/a" if v is None else f"{v:,.{digits}f}"


def hbar(rows, vmax, digits=3, ticks=(0, 0.25, 0.5, 0.75, 1.0), label_w=210, unit=""):
    """Horizontal bars, one per row: thin bars (16 px), rounded data end, square at the baseline, value at the tip.
    rows: name, value, optional selected (emphasis: the selected bar in the accent, the rest grey when any is
    selected), optional lo / hi (an interval drawn as a thin line), optional note (appended to the name)."""
    row_h, bar_h, plot_w, pad_r = 30, 16, 420, 70
    width, height = label_w + plot_w + pad_r, len(rows) * row_h + 26
    emphasis = any(x.get("selected") for x in rows)
    x0 = label_w
    sx = lambda v: x0 + plot_w * max(0.0, min(v, vmax)) / vmax  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" preserveAspectRatio="xMinYMin meet">']
    for t in ticks:
        x = sx(t)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{height - 22}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{t:g}{unit}</text>')
    out.append(f'<line class="base" x1="{x0}" y1="0" x2="{x0}" y2="{height - 22}"/>')
    for i, row in enumerate(rows):
        y = i * row_h + (row_h - bar_h) / 2
        v = row["value"]
        x1 = sx(v if v is not None else 0)
        w = max(0.0, x1 - x0)
        r = min(4.0, w / 2, bar_h / 2)
        cls = "bar" if (not emphasis or row.get("selected")) else "bar muted"
        name = row["name"] + (f" ({row['note']})" if row.get("note") else "")
        tip = f"{name}: {num(v, digits)}{unit}" + (f" (95% interval {num(row['lo'], digits)} to {num(row['hi'], digits)})"
                                                    if row.get("lo") is not None else "")
        out.append(f'<g><title>{E(tip)}</title>')
        out.append(f'<text class="label" x="{x0 - 8}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end">{E(name)}</text>')
        if w > 0:
            out.append(f'<path class="{cls}" d="M{x0},{y:.1f} H{x1 - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y + r:.1f} '
                       f'V{y + bar_h - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1 - r:.1f},{y + bar_h:.1f} H{x0} Z"/>')
        end = x1
        if row.get("lo") is not None:
            lo, hi, yc = sx(row["lo"]), sx(row["hi"]), y + bar_h / 2
            out.append(f'<line class="ci" x1="{lo:.1f}" y1="{yc:.1f}" x2="{hi:.1f}" y2="{yc:.1f}"/>')
            out.append(f'<line class="ci" x1="{lo:.1f}" y1="{yc - 4:.1f}" x2="{lo:.1f}" y2="{yc + 4:.1f}"/>')
            out.append(f'<line class="ci" x1="{hi:.1f}" y1="{yc - 4:.1f}" x2="{hi:.1f}" y2="{yc + 4:.1f}"/>')
            end = max(end, hi)
        out.append(f'<text class="value" x="{end + 6:.1f}" y="{y + bar_h / 2 + 4:.1f}">{num(v, digits)}{unit}</text></g>')
    out.append("</svg>")
    return "".join(out)


def table(header, rows, numeric_from=1):
    h = "".join(f'<th{" class=num" if i >= numeric_from else ""}>{E(c)}</th>' for i, c in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td{" class=num" if i >= numeric_from else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def table_view(header, rows, numeric_from=1):
    return f"<details><summary>Table view</summary>{table(header, rows, numeric_from)}</details>"


def meter(value, whole):
    share = 0.0 if not whole else min(1.0, value / whole)
    return (f'<span class="meter" role="img" aria-label="{value} of {whole}"><span class="fill" '
            f'style="width:{100 * share:.1f}%"></span></span>')


def status(met):
    icon = ('<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="8" class="good"/>'
            '<path d="M4.5 8.3 7 10.6 11.6 5.6" class="tick-mark"/></svg>' if met else
            '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="8" class="critical"/>'
            '<path d="M5.2 5.2 10.8 10.8 M10.8 5.2 5.2 10.8" class="tick-mark"/></svg>')
    return f'<span class="status">{icon}{"Met" if met else "Not met"}</span>'


CSS = """
:root { color-scheme: light; --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --base:#c3c2b7; --accent:#2a78d6; --track:#cde2fb; --deemph:#c3c2b7; --good:#0ca30c;
  --critical:#d03b3b; --ring:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#1a1a19; --page:#0d0d0d; --ink:#f0efec;
  --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --base:#383835; --accent:#3987e5; --track:#184f95; --deemph:#52514e;
  --ring:rgba(255,255,255,0.10); } }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1120px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:19px; margin:36px 0 8px; } h3 { font-size:15px; margin:18px 0 6px; }
p, .note { color:var(--ink2); margin:4px 0 10px; } .small { font-size:13px; color:var(--ink2); }
a { color:var(--accent); }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:16px 0; }
.tile { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:12px 14px; }
.tile .label { font-size:13px; color:var(--ink2); }
.tile .value { font-size:28px; font-weight:600; line-height:1.2; margin:4px 0; }
.tile .sub { font-size:13px; color:var(--ink2); }
.card { background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:14px 16px; margin:12px 0; overflow-x:auto; }
.status { display:inline-flex; align-items:center; gap:6px; font-size:13px; font-weight:600; color:var(--ink); }
.status svg { width:16px; height:16px; } .status .good { fill:var(--good); } .status .critical { fill:var(--critical); }
.status .tick-mark { fill:none; stroke:#ffffff; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }
table { border-collapse:collapse; width:100%; font-size:14px; margin:6px 0; }
th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--grid); vertical-align:top; }
th { color:var(--ink2); font-weight:600; } td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
tr.sel td { font-weight:600; }
details summary { cursor:pointer; color:var(--ink2); font-size:13px; margin-top:6px; }
svg.chart { width:100%; max-width:700px; height:auto; display:block; }
svg.chart .grid { stroke:var(--grid); stroke-width:1; } svg.chart .base { stroke:var(--base); stroke-width:1; }
svg.chart .bar { fill:var(--accent); } svg.chart .bar.muted { fill:var(--deemph); }
svg.chart .ci { stroke:var(--ink); stroke-width:1.5; }
svg.chart text { font:12px system-ui,-apple-system,"Segoe UI",sans-serif; fill:var(--ink2); }
svg.chart text.label { fill:var(--ink); } svg.chart text.tick { fill:var(--muted); font-size:11px; }
.meter { display:inline-block; width:140px; height:8px; border-radius:4px; background:var(--track); vertical-align:middle; overflow:hidden; }
.meter .fill { display:block; height:100%; background:var(--accent); border-radius:4px; }
.grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }
ul.links { columns:2; padding-left:18px; } @media (max-width:640px) { ul.links { columns:1; } }
table.cmt { width:auto; font-size:13px; } table.cmt th { font-size:12px; }
table.cmt td.cm { position:relative; min-width:44px; padding:5px 7px; }
.cmfill { position:absolute; inset:1px; background:var(--accent); border-radius:3px; }
.cmv { position:relative; } td.diag .cmv { font-weight:700; }
"""


METRIC_CHOICE = [
    ("Material of each crop (8 very unequal classes)", "accuracy, precision, recall, F1, macro-F1, confusion matrix",
     "PET and cartons are common, metal and cardboard rare: accuracy is carried by the common classes, macro-F1 "
     "counts every class the same, and the recall of the rare contaminants is what an operator needs.",
     "wsc/evaluation/classification.py"),
    ("Objects in a frame (box and class)", "IoU, precision-recall curve, AP, mAP@0.5, mAP@0.5:0.95",
     "A detection must be in the right place (IoU at least 0.5) and of the right class; AP sums up precision over "
     "every recall level, so it does not depend on one score threshold.", "wsc/evaluation/detection.py"),
    ("Material of each pixel", "IoU and Dice per class, pixel accuracy",
     "90% of the pixels are background, so pixel accuracy looks good even for a poor model; IoU per class does not.",
     "wsc/evaluation/segmentation.py"),
    ("Purity of the next 2 s (a number)", "MAE, MSE, RMSE, bias (percentage points)",
     "A regression: MAE is the typical miss, RMSE weighs large misses more, bias shows a forecast that is "
     "always too high or too low.", "wsc/data/stream.py"),
    ("Contamination alert per 5 s window (yes / no)", "precision, recall, F1 of the alerts",
     "A missed alert lets a dirty bale through (recall); a false alert costs an operator's time (precision).",
     "wsc/quality_control/purity.py"),
    ("Object of a class never taught (unknown)", "AUROC, false-rejection rate",
     "AUROC measures how well a score separates known from unknown at every threshold (0.5 is chance); the "
     "false-rejection rate is what the check costs on normal objects.", "wsc/quality_control/openset.py"),
]


def confusion_html(cm, names):
    """Rows: the true class, columns: the predicted one; each cell shaded by its share of the row (its recall)."""
    cm = np.asarray(cm)
    head = "".join(f'<th class="num" title="{E(n)}">{E(n)}</th>' for n in names)
    rows = []
    for i, n in enumerate(names):
        total = int(cm[i].sum())
        cells = []
        for j in range(len(names)):
            share = cm[i, j] / total if total else 0.0
            ink = ' style="color:#fff"' if share > 0.45 else ""
            cells.append(f'<td class="num cm{" diag" if i == j else ""}" title="{E(n)} predicted as {E(names[j])}: {cm[i, j]} of '
                         f'{total} ({100 * share:.0f}%)"><span class="cmfill" style="opacity:{0.9 * share:.3f}"></span>'
                         f'<span class="cmv"{ink}>{cm[i, j]}</span></td>')
        rows.append(f"<tr><th>{E(n)}</th>{''.join(cells)}<td class=\"num\">{total}</td></tr>")
    return (f'<table class="cmt"><thead><tr><th>true \\ predicted</th>{head}<th class="num">crops</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def render_metrics(M, add):
    c, dt, sg, al = M["classification"], M["detection"], M["segmentation"], M["alerts"]
    s = c["summary"]
    add("<h2>Model metrics, recomputed from the stored predictions</h2>")
    add("<p>Every number in this section is calculated again when the page is built, from the test predictions the "
        "stages saved (<code>reports/classify/data/</code>, <code>reports/detect/data/</code>, <code>reports/lstm/data/</code>, "
        "the segmentation confusion counts) with the project's own metric code; <code>tests/test_dashboard.py</code> checks "
        "that each equals what the stage reported. TP, FP, FN: true positives, false positives, false negatives.</p>")
    add('<div class="card">' + table(["Task", "Metrics", "Why these", "Calculated in"],
        [[E(a), E(b), E(w), f"<code>{E(f)}</code>"] for a, b, w, f in METRIC_CHOICE], numeric_from=9) + "</div>")

    add(f"<h3>Classification: {E(c['model'])}, {c['n']:,} test crops</h3><div class=\"tiles\">")
    for label, key, how in (("Accuracy", "accuracy", "correct crops / all crops"),
                            ("Macro precision", "macro_precision", "mean over classes of TP / (TP + FP)"),
                            ("Macro recall", "macro_recall", "mean over classes of TP / (TP + FN)"),
                            ("Macro-F1", "macro_f1", "mean over classes of 2PR / (P + R)"),
                            ("Weighted F1", "weighted_f1", "F1 weighted by the crops of each class")):
        add(f'<div class="tile"><div class="label">{label}</div><div class="value">{num(s[key], 3)}</div>'
            f'<div class="sub">{E(how)}</div></div>')
    mj = c["majority"]
    add(f'</div><p class="note"><b>Why accuracy alone misleads:</b> always answering "{E(mj["name"])}" scores accuracy '
        f'{num(mj["accuracy"], 3)} but macro-F1 {num(mj["macro_f1"], 3)}. Weakest class: <b>{E(c["weakest"]["name"])}</b> '
        f'(F1 {num(c["weakest"]["f1"], 3)}); {c["weakest"]["count"]} of its {c["weakest"]["of"]} crops are called '
        f'<b>{E(c["weakest"]["to"])}</b>.</p><div class="card">')
    add(table(["Class", "Test crops", "Precision", "Recall", "F1"],
              [[E(x["name"]), f'{x["support"]:,}', num(x["precision"], 3), num(x["recall"], 3), num(x["f1"], 3)]
               for x in c["per_class"]]))
    add('</div><div class="card"><p class="small">Confusion matrix (rows: true class, columns: predicted; shading: share '
        'of the row, so the diagonal is each class\'s recall).</p>' + confusion_html(c["confusion"], c["names"]) + "</div>")
    add('<div class="card"><p class="small">Every classifier on the same test crops (the baseline is the NumPy MLP of '
        'week 2):</p>' + table(["Model", "Accuracy", "Macro precision", "Macro recall", "Macro-F1", "Weighted F1"],
        [[E(x["name"]) + (" (selected)" if x["selected"] else ""), *(num(x[k], 3) for k in
          ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"))] for x in c["models"]]) + "</div>")

    add(f"<h3>Detection: {E(dt['model'])}, test frames</h3>")
    add(f'<p>mAP@0.5 <b>{num(dt["map50"], 3)}</b> (recomputed: the mean of the AP@0.5 below), mAP@0.75 {num(dt["map75"], 3)}, '
        f'mAP@0.5:0.95 {num(dt["map50_95"], 3)} (these two need all ten IoU thresholds and are as the stage stored them). '
        'AP = area under the precision-recall curve, sampled at 101 recall points. The best-F1 point is the score '
        'threshold where 2PR / (P + R) is highest.</p><div class="card">')
    add(table(["Class", "Test boxes", "AP@0.5", "Precision at best F1", "Recall at best F1", "Best F1", "Score threshold",
               "Recall at score 0.001"],
              [[E(x["name"]), f'{x["boxes"]:,}', num(x["ap50"], 3), num(x["precision"], 3), num(x["recall"], 3), num(x["f1"], 3),
                num(x["score"], 2), num(x["max_recall"], 3)] for x in dt["per_class"]]))
    w = sorted(dt["per_class"], key=lambda x: x["ap50"])[:2]
    weakest = " and ".join("<b>%s</b> (AP %s, %s boxes)" % (E(x["name"]), num(x["ap50"], 3), f'{x["boxes"]:,}') for x in w)
    found = " and ".join("%.0f%%" % (100 * x["max_recall"]) for x in w)
    add(f'<p class="note">Weakest classes: {weakest}; even at the lowest score the detector finds {found} of their '
        'boxes.</p></div>')

    add("<h3>Segmentation (ZeroWaste-f), test pixels</h3><div class=\"card\">")
    add(table(["Class", "IoU = TP / (TP + FP + FN)", "Dice = 2TP / (2TP + FP + FN)"],
              [[E(x["name"]), num(x["iou"], 3), num(x["dice"], 3)] for x in sg["per_class"]]
              + [["mean over the 4 classes", num(sg["miou"], 3), num(sg["mdice"], 3)]]))
    add(f'<p class="note">Pixel accuracy {num(sg["pixel_accuracy"], 3)} over {sg["pixels"]:,} pixels, background IoU '
        f'{num(sg["background_iou"], 3)}: high because most pixels are belt, which is why the classes are scored by IoU.</p></div>')

    src = "recomputed from the saved forecasts" if M["recomputed_forecasts"] else "as stored (this run saved no forecasts)"
    add(f"<h3>Regression: purity of the next 2 s, {M['forecast'][0]['windows']} test windows ({src})</h3>")
    add('<p>error = forecast purity - true purity, in percentage points. MAE = mean |error|; MSE = mean error&sup2;; '
        'RMSE = &radic;MSE, back in points, and larger than MAE when some misses are large; bias = mean error. The '
        'alert columns apply the alert rule to the forecast and to the truth.</p><div class="card">')
    add(table(["Forecaster", "MAE", "MSE", "RMSE", "Bias", "Alert precision", "Alert recall", "Alert F1"],
              [[E(x["name"]) + (" (used)" if x["selected"] else ""), num(x["mae"], 2), num(x["mse"], 1), num(x["rmse"], 2),
                f'{x["bias"]:+.2f}', num(x["alert_precision"], 3), num(x["alert_recall"], 3), num(x["alert_f1"], 3)]
               for x in M["forecast"]]))
    add("</div>")

    add(f"<h3>The whole chain: contamination alerts on the {al['windows']} test windows of 5 s</h3><div class=\"grid2\"><div class=\"card\">")
    add(table(["", "Alert due", "No alert due"], [["Alert raised", f'{al["tp"]} (TP)', f'{al["fp"]} (FP)'],
                                                 ["No alert", f'{al["fn"]} (FN)', f'{al["tn"]} (TN)']]))
    add('</div><div class="card">' + table(["Measure", "Value"], [
        ["Precision = TP / (TP + FP)", num(al["precision"], 3)], ["Recall = TP / (TP + FN)", num(al["recall"], 3)],
        ["F1", num(al["f1"], 3)], ["Purity MAE per window (points)", num(al["purity_mae"], 2)],
        ["Purity bias (points)", f'{al["purity_bias"]:+.2f}'], ["Largest purity error (points)", num(al["purity_max"], 2)]]))
    low = al["purity_bias"] < 0
    why = ("the chain misses target-stream objects more often than contaminants, so contaminants look more common" if low
           else "the chain misses contaminants more often than target-stream objects")
    add(f'<p class="note">{al["tp"]} of {al["tp"] + al["fn"]} due alerts raised, {al["fp"]} false. Purity reads '
        f'{"low" if low else "high"} on average (bias {al["purity_bias"]:+.2f} points): {why}.</p></div></div>')


def render(D, out_path, commit):
    rel = lambda p: os.path.relpath(REPO / p, out_path.parent).replace("\\", "/")  # noqa: E731
    sfx = "_smoke" if D["smoke"] else ""
    A = D["acceptance"]
    L = []
    add = L.append
    add('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Metric dashboard</title><style>{CSS}</style></head><body><main>')
    add("<h1>Waste Sorting and Recycling Quality Controller: metric dashboard</h1>")
    add(f'<p class="small">Generated by <code>tools/build_dashboard.py</code> on {E(time.strftime("%Y-%m-%d %H:%M"))}'
        f'{", commit " + E(commit) if commit else ""}, from the stored results of every stage'
        f'{" (<strong>SMOKE RUN: the numbers mean nothing</strong>)" if D["smoke"] else ""}. Test splits; every model and '
        'setting was chosen on validation data before the test split was scored. Full account: '
        f'<a href="{rel("docs/REPORT.md")}">docs/REPORT.md</a>.</p>')

    add("<h2>Acceptance targets</h2>")
    add('<p>Set before any training (<code>configs/acceptance.yaml</code>, <code>docs/DESIGN.md</code> section 8).</p><div class="tiles">')
    for a in A:
        add(f'<div class="tile"><div class="label">{E(a["measure"])}</div><div class="value">{num(a["value"], a["digits"])}</div>'
            f'<div class="sub">target {E(a["target_text"])}</div>{status(a["met"])}</div>')
    add('</div><div class="tiles">')
    for x in D["context"]:
        add(f'<div class="tile"><div class="label">{E(x["label"])}</div><div class="value">{E(x["value"])}</div>'
            f'<div class="sub">{E(x["note"])} ({E(x["source"])})</div></div>')
    add("</div>")
    add('<div class="card">' + table(["Need", "Measure", "Target", "Measured", "Status", "Evidence"],
        [[E(a["need"]), E(a["measure"]), E(a["target_text"]), num(a["value"], a["digits"]), status(a["met"]), E(a["source"])]
         for a in A], numeric_from=9) + "</div>")

    render_metrics(D["metrics"], add)

    add("<h2>Material classification (object crops, 8 classes)</h2>")
    add('<p>Test macro-F1 per crop with 95% intervals from resampling whole objects; the selected model in colour.</p><div class="card">')
    add(hbar(D["classify"], 1.0, 3))
    add(table_view(["Model", "Run", "Test macro-F1", "95% interval"],
                   [[E(x["name"]), f"<code>{E(x['run'])}</code>", num(x["value"], 3), f"{num(x['lo'], 3)} to {num(x['hi'], 3)}"]
                    for x in D["classify"]], numeric_from=2))
    add("</div>")

    add("<h2>Object detection (SortWaste)</h2><div class=\"card\">")
    add(table(["Run", "Validation mAP@0.5", "Test mAP@0.5", "Test mAP@0.75", "Test mAP@0.5:0.95", "Train minutes"],
              [[E(x["name"]) + (" (selected)" if x["selected"] else ""), num(x["val50"], 3), num(x["test50"], 3), num(x["test75"], 3),
                num(x["test5095"], 3), num(x["minutes"], 0)] for x in D["detect_runs"]]))
    add("<h3>Test AP@0.5 per class, selected detector (test objects in brackets)</h3>")
    add(hbar([{"name": x["name"], "value": x["value"], "note": f"{x['objects']}" if x["objects"] is not None else None}
              for x in D["detect_classes"]], 1.0, 3))
    add(table_view(["Class", "Test objects", "AP@0.5"], [[E(x["name"]), str(x["objects"]), num(x["value"], 3)]
                                                         for x in D["detect_classes"]]))
    add("</div>")

    sg = D["segment"]
    add("<h2>Segmentation (ZeroWaste-f, 4 classes)</h2><div class=\"card\">")
    add(f'<p>mask mAP@0.5 <strong>{num(sg["mask_map50"], 3)}</strong>, mask mAP@0.5:0.95 {num(sg["mask_map50_95"], 3)}, '
        f'mIoU <strong>{num(sg["miou"], 3)}</strong>, mean Dice {num(sg["dice"], 3)}; area-purity error per frame '
        f'{num(sg["area_mae"], 1)} points (median {num(sg["area_median"], 1)}).</p><h3>Test IoU per class</h3>')
    add(hbar(sg["per_class"], 1.0, 3))
    add(table_view(["Class", "IoU"], [[E(x["name"]), num(x["value"], 3)] for x in sg["per_class"]]))
    add("</div>")

    add("<h2>Stream monitor: purity of the next 2 s</h2>")
    add('<p>Purity error in percentage points on the test scenes (lower is better); features from the annotations. '
        'The application uses the stacked LSTM, shown in colour.</p><div class="card">')
    add(hbar(D["lstm"], max(10.0, max(x["value"] for x in D["lstm"]) * 1.1), 2, ticks=(0, 2.5, 5, 7.5, 10), unit=""))
    add(table_view(["Model", "Purity error", "Composition error", "Alert F1"],
                   [[E(x["name"]), num(x["value"], 2), num(x["composition"], 2), num(x["alert_f1"], 2)] for x in D["lstm"]]))
    add("<h3>On the detector's output (the deployed situation)</h3>")
    add(table(["Input", "Forecaster", "Purity error", "Alert F1"],
              [[E(x["features"]), E(x["model"]), num(x["purity"], 2), num(x["alert_f1"], 2)] for x in D["forecast"]], numeric_from=2))
    add("</div>")

    v = D["vae"]
    add("<h2>Conditional VAE and the rare-class study</h2><div class=\"card\">")
    agree = "n/a" if v["agreement"] is None else f'{100 * v["agreement"]:.1f}%'
    add(f'<p>Samples labelled as the class they were drawn for: {agree} (chance 12.5%). WasteCNN test '
        'macro-F1 with and without the samples, and with the reweighting control:</p>')
    add(table(["Training crops", "Seed", "Test macro-F1"], [[E(x["variant"]), str(x["seed"]), num(x["value"], 3)] for x in v["runs"]],
              numeric_from=1))
    add(table(["Samples minus control, seed", "Difference", "95% interval"],
              [[str(x["seed"]), f"{x['diff']:+.3f}", f"{x['lo']:+.3f} to {x['hi']:+.3f}"] for x in v["control"]]))
    add("</div>")

    qc = D["qc"]
    add("<h2>Quality control: purity, alerts and counting (test scenes)</h2><div class=\"card\">")
    add("<h3>Score thresholds (the application uses the one marked)</h3>")
    add(table(["Thresholds", "Validation: due alerts found / false", "Test purity error (bias)", "Test: due alerts found / false"],
              [[E(x["label"]) + (" (used)" if x["used"] else ""), f'{x["val"]["alerts_found"]} of {x["val"]["true_alerts"]} / '
                f'{x["val"]["false_alerts"]}', f'{num(x["test"]["mae_points"], 2)} ({x["test"]["bias_points"]:+.1f})',
                f'{x["test"]["alerts_found"]} of {x["test"]["true_alerts"]} / {x["test"]["false_alerts"]}'] for x in qc["thresholds"]]))
    add("<h3>Tracker: best setting of each motion option</h3>")
    add(table(["Motion", "Validation errors that cannot cancel", "Test: counted / annotated", "Broken tracks", "Tracks on nothing",
               "Objects missed"],
              [[E(x["motion"]) + (" (chosen)" if x["chosen"] else ""), str(x["val"]), f'{x["counted"]} / {x["annotated"]}',
                str(x["broken_tracks"]), str(x["tracks_on_nothing"]), str(x["objects_missed"])] for x in qc["families"]]))
    add("<h3>Objects counted per class by the application</h3>")
    add(table(["Class", "", "Counted / annotated", "Share"],
              [[E(x["name"]), meter(x["counted"], x["annotated"]), f'{x["counted"]} / {x["annotated"]}',
                f'{100 * x["counted"] / x["annotated"]:.0f}%' if x["annotated"] else "n/a"] for x in qc["per_class"]], numeric_from=2))
    add("</div>")

    add("<h2>Speed and memory of the whole chain</h2><div class=\"card\">")
    add(table(["Device", "Precision", "Frames per second", "Median ms", "99th percentile ms", "Peak GPU MiB"],
              [[E(x["device"]), E(x["precision"]), num(x["fps"], 1), num(x["p50"], 1), num(x["p99"], 1),
                "" if x["memory"] is None else str(x["memory"])] for x in D["speed"]], numeric_from=2))
    add('<p class="note">The footage has 5 frames per second. JPEG read, detector, tracker, monitor, forecast and drawing, '
        'one frame at a time.</p></div>')

    rb = D["robust"]
    add("<h2>Robustness</h2><div class=\"card\"><h3>Detector mAP@0.5 under image corruptions (test frames)</h3>")
    add(hbar(rb["conditions"], 0.6, 3, ticks=(0, 0.2, 0.4, 0.6), label_w=170))
    add(table_view(["Condition", "Detector mAP@0.5", "Classifier macro-F1"],
                   [[E(x["name"]), num(x["value"], 3), num(x["classifier"], 3)] for x in rb["conditions"]]))
    add("<h3>Another plant (coarse classes plastic, cardboard, metal)</h3>")
    add(table(["Test frames", "Coarse mAP@0.5"], [[E(x["name"]), num(x["value"], 3)] for x in rb["cross"]]))
    add("</div>")

    ex = D["explain"]
    add("<h2>Explainable AI: can the Grad-CAM heatmaps be trusted?</h2>")
    add(f'<p>Deletion test on {ex["crops"]:,} test crops of {ex["objects"]:,} objects: the {100 * ex["fraction"]:.0f}% of each crop '
        'the heatmap of the predicted class ranks highest is replaced by grey, and the probability of that class is read '
        'again; the control replaces a random region of the same area. A heatmap that points at what the network uses '
        'costs more probability than the random region. 95% intervals from resampling whole objects. The live dashboard '
        f'shows the {E(STAGE_WORDS.get(ex["default_stage"], ex["default_stage"]))} first (chosen on validation).</p><div class="card">')
    add(table(["Classifier", "Heatmap of", "Map", "Probability lost: heatmap region", "Probability lost: random region",
               "Difference (95% interval)"],
              [[E(x["model"]), E(STAGE_WORDS.get(x["stage"], x["stage"])) + (" (shown first)" if x["stage"] == ex["default_stage"] else ""),
                " x ".join(str(v) for v in x["grid"]), num(x["cam"], 3), num(x["random"], 3),
                f'{x["difference"]:+.3f} ({x["lo"]:+.3f} to {x["hi"]:+.3f})'] for x in ex["rows"]], numeric_from=3))
    add(f'<p class="note">The heatmaps explain the two fine-tuned crop classifiers, not the detector. The dashboard\'s case bank '
        f'holds {ex["case_bank"]} test crops (models/explain/case_bank.npz).</p></div>')

    os_ = D["openset"]
    add("<h2>Unknown objects: can the check tell a new object from a known one?</h2>")
    add(f'<p>{os_["runs"]} GoogLeNet runs, each trained without one SortWaste class: how well each score separates the left-out '
        'class (unknown) from the other seven, on the test crops (mean AUROC; 0.5 is chance). The application uses the score '
        f'with the best validation AUROC: <b>{E(SCORE_NAMES[os_["score"]])}</b>, with the threshold that rejects 5% of the known '
        'validation crops. Flag only: purity and alerts do not change.</p><div class="card">')
    add(hbar(os_["loco"], 1.0, 3, label_w=230))
    add(table_view(["Score", "Mean validation AUROC", "Mean test AUROC"],
                   [[E(x["name"]), num(x["val"], 3), num(x["value"], 3)] for x in os_["loco"]]))
    t = os_["taco"]
    add(table(["TACO (outdoor photos), chosen score", "AUROC"],
              [["(a) SortWaste test against TACO unknowns", num(t["a"], 3)], ["(b) TACO known classes against TACO unknowns (same background)", num(t["b"], 3)],
               ["(c) SortWaste test against TACO known classes (background only)", num(t["c"], 3)]]))
    add(f'<p class="note">Known test objects wrongly flagged: {100 * os_["frr_objects"]:.1f}% of objects ({100 * os_["frr_crops"]:.1f}% of crops). '
        f'TACO unknowns flagged {100 * os_["taco_flagged"]["unknown"]:.1f}%, TACO known classes {100 * os_["taco_flagged"]["known"]:.1f}%. '
        f'The check adds {os_["ms"]:.1f} ms per frame.</p></div>')

    ac = D["active"]
    add("<h2>Active learning: what are corrected uncertain crops worth?</h2>")
    add(f'<p>Detections the detector scores below its counting threshold are queued for an operator. Here the operator is '
        f'<b>simulated by the annotations</b> on the validation scenes: {ac["budget"]} uncertain objects, one crop each, against '
        'as many objects drawn at random. Each condition fine-tunes the selected GoogLeNet for the same epochs; test macro-F1 '
        f'(the selected model before: {num(ac["before"], 3)}).</p><div class="card">')
    add(table(["Condition", "Test macro-F1 per seed"], [[E(x["name"]), ", ".join(num(v, 3) for v in x["values"])] for x in ac["conditions"]]))
    add(table(["Paired difference", "Per seed (95% interval)"],
              [[E(k.replace("_minus_", " - ")), "; ".join(f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})" for v in vals)]
               for k, vals in ac["paired"].items()]))
    add("</div>")

    fd = D["fundamentals"]
    add("<h2>Fundamentals (NumPy only)</h2><div class=\"card\">")
    add(f'<p>Backpropagation against finite differences: largest relative error {fd["gradcheck_max"]:.1e} over '
        f'{fd["gradcheck_cases"]} networks. Baseline MLP on 64 SVD features: test macro-F1 {num(fd["baseline"], 3)}.</p></div>')

    add("<h2>Reports and figures</h2><ul class=\"links\">")
    for name, folder, report in (("Fundamentals", "fundamentals", "FUNDAMENTALS_REPORT.md"), ("Learning rules", "learning", "LEARNING_REPORT.md"),
                                 ("Classification", "classify", "CLASSIFY_REPORT.md"), ("Detection", "detect", "DETECT_REPORT.md"),
                                 ("Segmentation", "segment", "SEGMENT_REPORT.md"), ("Stream monitor", "lstm", "LSTM_REPORT.md"),
                                 ("Quality control", "qc", "QC_REPORT.md"), ("VAE", "vae", "VAE_REPORT.md"),
                                 ("Whole chain", "benchmarks", "BENCHMARK_REPORT.md"), ("Robustness", "robustness", "ROBUSTNESS_REPORT.md"),
                                 ("Explainable AI", "explain", "EXPLAIN_REPORT.md"), ("Unknown objects", "openset", "OPENSET_REPORT.md"),
                                 ("Active learning", "active", "ACTIVE_REPORT.md")):
        d = REPO / "reports" / f"{folder}{sfx}"
        figs = sorted(p.name for p in d.glob("*.png")) if d.exists() else []
        links = ", ".join(f'<a href="{rel(f"reports/{folder}{sfx}/{fn}")}">{E(fn[:-4])}</a>' for fn in figs)
        add(f'<li><a href="{rel(f"reports/{folder}{sfx}/{report}")}">{name}</a>{": " + links if links else ""}</li>')
    add("</ul>")
    data = json.dumps(D).replace("</", "<\\/")
    add(f'<script type="application/json" id="dashboard-data">{data}</script>')
    add("</main></body></html>")
    out_path.write_text("".join(L), encoding="utf-8")


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sfx = "_smoke" if args.smoke else ""
    missing = [s for s in STAGES if not (REPO / "reports" / f"{s}{sfx}" / "results.json").exists()]
    if missing:
        log(f"ERROR: no results yet for {', '.join(missing)}: run those stages first ('train.bat help')")
        return 1
    D = collect(args.smoke)
    out = REPO / "reports" / ("dashboard_smoke/dashboard.html" if args.smoke else "dashboard.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    render(D, out, git_commit())
    met = sum(a["met"] for a in D["acceptance"])
    log(f"{met} of {len(D['acceptance'])} acceptance targets met -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
