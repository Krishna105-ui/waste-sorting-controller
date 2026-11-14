#!/usr/bin/env python3
"""Environment check behind setup.bat: Python, packages, GPU, datasets, disk space.

Prints one line per item. Exit code 0 means every REQUIRED item is present; warnings do not fail.
It installs nothing and writes nothing.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# pip name -> module name
MODULES = {"numpy": "numpy", "opencv-python-headless": "cv2", "PyYAML": "yaml", "matplotlib": "matplotlib",
           "torch": "torch"}


def line(status, name, detail):
    print(f"  [{status:^4}]  {name:<26} {detail}")


def main():
    failed = False
    print("Environment check\n")
    ok = sys.version_info[:2] >= (3, 10)
    line("ok" if ok else "FAIL", "Python", sys.version.split()[0] + ("" if ok else "  (3.10 or newer is required)"))
    failed |= not ok

    pinned = {}
    for raw in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", raw.strip())
        if m:
            pinned[m.group(1)] = m.group(2)
    for pip_name, module in MODULES.items():
        try:
            importlib.import_module(module)
            version = importlib.metadata.version(pip_name)
        except Exception as exc:  # noqa: BLE001 - any import problem is a failed requirement
            line("FAIL", pip_name, f"not usable: {exc}")
            failed = True
            continue
        want = pinned.get(pip_name)
        same = want is None or version.split("+")[0] == want.split("+")[0]
        line("ok" if same else "warn", pip_name, version + ("" if same else f"  (tested with {want})"))

    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            line("ok", "GPU (CUDA)", f"{torch.cuda.get_device_name(0)}, {total / 2**30:.1f} GB, "
                                     f"{free / 2**30:.1f} GB free")
            if free < 3.0 * 2**30:
                line("warn", "GPU memory", "under 3 GB free: close the browser before training")
        else:
            line("warn", "GPU (CUDA)", "not available: training would run on the CPU and take days")
    except Exception as exc:  # noqa: BLE001
        line("FAIL", "GPU check", str(exc))
        failed = True

    try:
        import yaml
        cfg = yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
        for key, d in cfg["datasets"].items():
            root = (REPO / d["root"]).resolve()
            missing = [s for s, sc in d["splits"].items()
                       if not (root / sc["coco"]).is_file() or not (root / sc["images"]).is_dir()]
            if missing:
                line("FAIL", f"dataset {key}", f"missing {', '.join(missing)} under {root}")
                failed = True
            else:
                line("ok", f"dataset {key}", str(root))
    except Exception as exc:  # noqa: BLE001
        line("FAIL", "datasets", str(exc))
        failed = True

    free_gb = shutil.disk_usage(REPO).free / 2**30
    line("ok" if free_gb >= 5 else "warn", "free disk space",
         f"{free_gb:.0f} GB" + ("" if free_gb >= 5 else "  (the pipeline writes about 4 GB)"))
    prepared = (REPO / "data" / "processed" / "manifest.json").exists()
    line("ok" if prepared else "info", "prepared data", "data/processed exists" if prepared
         else "not yet: run train.bat prepare")

    print("\n" + ("Something required is missing. See README.md, section Setup." if failed
                  else "Everything required is present."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
