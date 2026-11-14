#!/usr/bin/env python3
"""Hardware feasibility probe.

Measures, on THIS machine, whether each planned network fits in GPU memory and
how long one optimisation step takes at the planned resolution and batch size.
It trains nothing: inputs are random tensors and the loss is a placeholder, so
the numbers cover network compute only (no data loading, no loss assignment).

Output: reports/hardware/hardware_probe.json and a printed table.

Usage:
    python tools/hardware_probe.py
    python tools/hardware_probe.py --quick       # fewer timing iterations
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_prototypes as mp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def placeholder_loss(out):
    if isinstance(out, dict):
        return sum(v.float().pow(2).mean() for v in out.values())
    return out.float().pow(2).mean()


def make_inputs(spec, batch, device):
    kind = spec["input"]
    if kind == "image":
        h, w = spec["size"]
        return (torch.randn(batch, 3, h, w, device=device),)
    if kind == "sequence":
        return (torch.randn(batch, spec["steps"], spec["features"], device=device),)
    if kind == "cvae":
        h, w = spec["size"]
        return (torch.rand(batch, 3, h, w, device=device),
                torch.randint(0, spec["classes"], (batch,), device=device))
    raise ValueError(kind)


SLOW_STEP_SECONDS = 6.0  # a step this slow means the configuration is not usable; stop measuring it


def train_probe(spec, batch, amp, iters, device):
    """Forward + backward + SGD step. Returns ms/step and peak memory, or an OOM marker."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = opt = scaler = None
    try:
        model = spec["build"]().to(device).train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        times = []
        for i in range(iters + 3):
            inputs = make_inputs(spec, batch, device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = placeholder_loss(model(*inputs))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            if i >= 3:
                times.append(elapsed * 1000.0)
            elif i >= 1 and elapsed > SLOW_STEP_SECONDS:
                return {"too_slow": True, "seconds_per_step": round(elapsed, 1)}
        res = {
            "ms_per_step": round(statistics.median(times), 1),
            "images_per_second": round(batch * 1000.0 / statistics.median(times), 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20),
        }
    except torch.OutOfMemoryError:
        res = {"out_of_memory": True}
    finally:
        model = opt = scaler = None
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def infer_probe(spec, device, half, iters):
    torch.cuda.empty_cache() if device == "cuda" else None
    model = spec["build"]().to(device).eval()
    inputs = make_inputs(spec, 1, device)
    times = []
    for i in range(iters + 5):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and device == "cuda"):
            model(*inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 5:
            times.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times)
    return {"ms_per_frame": round(med, 2), "fps_network_only": round(1000.0 / med, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(REPO / "reports" / "hardware" / "hardware_probe.json"))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA is not available to PyTorch on this machine; the GPU probe cannot run.")
        return 1
    sys.stdout.reconfigure(line_buffering=True)
    iters = 6 if args.quick else 15
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    free, total = torch.cuda.mem_get_info()
    # On Windows the NVIDIA driver silently spills into shared system RAM when dedicated VRAM
    # runs out, which is 10-100x slower instead of an error. Capping this process at the VRAM
    # that is actually free turns that into a clean out-of-memory result.
    budget = max(256 * 2 ** 20, free - 200 * 2 ** 20)
    torch.cuda.set_per_process_memory_fraction(min(0.97, budget / total))

    # (classes) ZeroWaste-f has 4, SortWaste has 8.
    specs = [
        dict(name="WasteCNN (from scratch)", task="classification", input="image", size=(64, 64),
             build=lambda: mp.WasteCNN(8), batches=[128], cpu_infer=False),
        dict(name="ResNet-18 classifier", task="classification", input="image", size=(128, 128),
             build=lambda: mp.ResNet18Classifier(8), batches=[64, 128], cpu_infer=False),
        dict(name="ResNet-18 classifier", task="classification", input="image", size=(224, 224),
             build=lambda: mp.ResNet18Classifier(8), batches=[64], cpu_infer=False),
        dict(name="GoogLeNet classifier", task="classification", input="image", size=(128, 128),
             build=lambda: mp.GoogLeNet(8), batches=[64, 128], cpu_infer=False),
        dict(name="GoogLeNet classifier", task="classification", input="image", size=(224, 224),
             build=lambda: mp.GoogLeNet(8), batches=[64], cpu_infer=False),
        dict(name="WasteYOLO-R18 detector", task="detection", input="image", size=(384, 640),
             build=lambda: mp.WasteYOLO(8), batches=[8, 16], cpu_infer=True),
        dict(name="WasteYOLO-R18 detector", task="detection", input="image", size=(544, 960),
             build=lambda: mp.WasteYOLO(8), batches=[4, 8], cpu_infer=True),
        dict(name="WasteYOLO-R18 multi-task (det + instance masks + semantic)", task="detection+segmentation",
             input="image", size=(384, 640), build=lambda: mp.WasteYOLO(4, instance_masks=True, semantic=True),
             batches=[8, 16], cpu_infer=True),
        dict(name="WasteYOLO-R18 multi-task (det + instance masks + semantic)", task="detection+segmentation",
             input="image", size=(544, 960), build=lambda: mp.WasteYOLO(4, instance_masks=True, semantic=True),
             batches=[4, 8], cpu_infer=False),
        dict(name="RetinaNet-R18-FPN detector", task="detection", input="image", size=(384, 640),
             build=lambda: mp.RetinaNet(8), batches=[8, 16], cpu_infer=True),
        dict(name="RetinaNet-R18-FPN detector", task="detection", input="image", size=(544, 960),
             build=lambda: mp.RetinaNet(8), batches=[4, 8], cpu_infer=False),
        dict(name="Stream LSTM (2 layers, hidden 64)", task="sequence", input="sequence", steps=60, features=24,
             build=lambda: mp.StreamLSTM(24, 8), batches=[64], cpu_infer=False),
        dict(name="Conditional VAE (latent 64)", task="generative", input="cvae", size=(64, 64), classes=8,
             build=lambda: mp.ConditionalVAE(8), batches=[128], cpu_infer=False),
    ]

    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Random inputs and a placeholder loss: network compute only. Real training steps add data "
                "loading, augmentation and loss/assignment cost on top of these figures.",
        "machine": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_memory_total_mib": total // 2 ** 20,
            "gpu_memory_free_at_start_mib": free // 2 ** 20,
            "gpu_memory_budget_for_probe_mib": budget // 2 ** 20,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cpu": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "python": platform.python_version(),
        },
        "models": [],
    }
    print(f"GPU: {report['machine']['gpu']}  free {free // 2 ** 20} / {total // 2 ** 20} MiB"
          f"  (probe capped at {budget // 2 ** 20} MiB)")
    header = f"{'model':<58}{'input':>10}{'batch':>6}{'prec':>6}{'ms/step':>9}{'img/s':>8}{'peakMiB':>9}"
    print(header)
    print("-" * len(header))
    for spec in specs:
        params = mp.count_parameters(spec["build"]())
        size = "x".join(str(v) for v in spec["size"][::-1]) if "size" in spec else f"T={spec['steps']}"
        entry = {"name": spec["name"], "task": spec["task"], "input": size, "parameters": params,
                 "weights_mb_fp32": round(params * 4 / 2 ** 20, 1), "training": [], "inference": {}}
        gave_up = set()  # precisions that already failed at a smaller batch
        for batch in sorted(spec["batches"]):
            for amp in (False, True):
                if amp in gave_up:
                    continue
                res = train_probe(spec, batch, amp, iters, device)
                res.update(batch=batch, precision="fp16-amp" if amp else "fp32")
                entry["training"].append(res)
                if res.get("out_of_memory") or res.get("too_slow"):
                    gave_up.add(amp)
                    why = "OUT OF MEMORY" if res.get("out_of_memory") else f"TOO SLOW ({res['seconds_per_step']} s/step)"
                    print(f"{spec['name']:<58}{size:>10}{batch:>6}{'amp' if amp else 'fp32':>6}{why:>26}")
                else:
                    print(f"{spec['name']:<58}{size:>10}{batch:>6}{'amp' if amp else 'fp32':>6}"
                          f"{res['ms_per_step']:>9}{res['images_per_second']:>8}{res['peak_reserved_mib']:>9}")
        entry["inference"]["gpu_fp32"] = infer_probe(spec, "cuda", False, iters * 2)
        entry["inference"]["gpu_fp16"] = infer_probe(spec, "cuda", True, iters * 2)
        if spec.get("cpu_infer"):
            entry["inference"]["cpu_fp32"] = infer_probe(spec, "cpu", False, 5)
        print(f"{'  inference, batch 1 (network only)':<58}{size:>10}{'':>6}{'':>6}  "
              + "  ".join(f"{k}: {v['ms_per_frame']} ms ({v['fps_network_only']} fps)" for k, v in entry["inference"].items()))
        print(f"{'  parameters':<58}{params:>16,}  ({entry['weights_mb_fp32']} MB as fp32)")
        report["models"].append(entry)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
