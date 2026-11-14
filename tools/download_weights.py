#!/usr/bin/env python3
"""Download the ImageNet weights that ResNet-18 and GoogLeNet are fine-tuned from (about 95 MB).

The files are the official PyTorch releases, plain state dictionaries. Their names end in the
first eight hex digits of the file's SHA-256 (the PyTorch convention), which is checked after every
download and for files already present. Nothing is downloaded when valid files exist.

Also fetches the list of the 1,000 ImageNet class names from the official PyTorch Hub repository
(10 KB), used only to make the sanity check of the loaded weights readable.

    python tools/download_weights.py          # into models/pretrained/
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "models" / "pretrained"
WEIGHTS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "googlenet": "https://download.pytorch.org/models/googlenet-1378be20.pth",
}
CLASS_NAMES_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
USER_AGENT = "wsc-setup/1.0 (python urllib)"


def expected_hash_prefix(url):
    """'resnet18-f37072fd.pth' -> 'f37072fd'"""
    return Path(url).stem.rsplit("-", 1)[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, destination):
    part = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    part.replace(destination)


def weight_path(name):
    return TARGET / Path(WEIGHTS[name]).name


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, url in WEIGHTS.items():
        path = weight_path(name)
        want = expected_hash_prefix(url)
        if path.exists() and sha256(path).startswith(want):
            print(f"[weights] {name}: present and verified ({path.stat().st_size / 2**20:.1f} MiB)")
            continue
        print(f"[weights] {name}: downloading {url}", flush=True)
        try:
            fetch(url, path)
        except OSError as exc:
            print(f"[weights] {name}: download FAILED: {exc}")
            failed = True
            continue
        digest = sha256(path)
        if not digest.startswith(want):
            print(f"[weights] {name}: SHA-256 {digest[:16]}... does not start with {want}; file deleted")
            path.unlink()
            failed = True
            continue
        print(f"[weights] {name}: downloaded and verified ({path.stat().st_size / 2**20:.1f} MiB, sha256 {digest[:16]}...)")

    names = TARGET / "imagenet_classes.txt"
    if not names.exists():
        try:
            fetch(CLASS_NAMES_URL, names)
        except OSError as exc:
            print(f"[weights] ImageNet class names not downloaded ({exc}); the sanity check will show indices only")
    if names.exists():
        lines = names.read_text(encoding="utf-8").splitlines()
        if len(lines) != 1000 or lines[0].strip() != "tench":
            print("[weights] imagenet_classes.txt is not the expected 1,000-line list; deleted")
            names.unlink()
        else:
            print("[weights] ImageNet class names: present (1,000)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
