#!/usr/bin/env python3
"""The submission zip (the student's decision of 2026-11-16: the repository with all trained weights).

    python tools/package_submission.py            -> dist/WasteSortingController_<date>_<commit>.zip
    python tools/package_submission.py --check    list what would go in, write nothing

Contents, all under one top folder WasteSortingController/:
    every file Git tracks (code, configurations, tests, documents, reports, figures, split lists)
    the markers of the finished stages (reports/.stages/*.done), so train.bat status shows them as done
    the Git history (.git), so the commits and their dates can be read
    every trained weight file under models/ (the selected models and all compared runs)
    demo/sortwaste_test_scene.mp4, the demo scene (run.bat demo uses it)
    gui/WasteSortingGUI.exe, the built graphical front end (gui.bat starts it without Rust)
    MANIFEST.txt: what is inside, what was left out and why
Left out: the raw and prepared datasets (licences; train.bat prepare rebuilds the prepared data from the
raw datasets), application outputs, smoke-run copies, detection caches, the ImageNet starting weights
(models/pretrained/*.pth: third-party; tools/download_weights.py fetches them) and the Rust build folder.
Every file Git tracks goes in, so an unpacked copy shows a clean `git status` (apart from MANIFEST.txt).

Refuses to run with uncommitted changes, so the zip is exactly a commit plus its weights.
"""
from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOP = "WasteSortingController"

EXTRA = ["demo/sortwaste_test_scene.mp4", "gui/WasteSortingGUI.exe"]
REQUIRED = ["models/detect/selected.json", "models/qc/selected.json", "models/lstm_det/selected.json",
            "run.bat", "train.bat", "test.bat", "dashboard.bat", "docs/REPORT.md", "reports/dashboard.html",
            # the live dashboard's explanations without the prepared data (git-ignored, packed from models/)
            "models/explain/selected.json", "models/explain/case_bank.npz",
            # the unknown-object check: with selected.json and no statistics the application would not start
            "models/openset/selected.json", "models/openset/stats.npz"]
# never packed, even if Git tracks a match (it does not today)
EXCLUDE = ["data/processed/*", "data/processed_smoke/*", "outputs/*", "dist/*", "models/*_smoke/*",
           # the ImageNet starting weights only: the tracked class list next to them goes in, or an unpacked copy
           # would show it as deleted in git status
           "models/qc/detections_*.npz", "models/pretrained/*.pth", "gui/src-tauri/target/*", "gui/src-tauri/gen/*",
           "reports/*_smoke/*", "experiments/*_smoke/*", "*/__pycache__/*", "*.pyc"]
STORED = {".mp4", ".png", ".jpg", ".jpeg", ".npz", ".exe", ".zip"}      # already compressed


def log(message):
    print(f"[package] {message}", flush=True)


def git(*args):
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[package] git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def excluded(rel):
    return any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE)


def select_files():
    """Relative paths (with /) of everything that goes into the zip, sorted, and the notes on what is missing."""
    files = {p for p in git("ls-files", "-z").split("\0") if p}
    files |= {p.relative_to(REPO).as_posix() for p in (REPO / "models").rglob("*") if p.is_file()}
    files |= {p.relative_to(REPO).as_posix() for p in (REPO / ".git").rglob("*") if p.is_file()}
    # which stages have finished (train.bat status; train.bat skips them): not in Git, but part of the state
    files |= {p.relative_to(REPO).as_posix() for p in (REPO / "reports" / ".stages").glob("*.done")}
    notes = []
    for extra in EXTRA:
        if (REPO / extra).is_file():
            files.add(extra)
        else:
            notes.append(f"missing {extra}" + (" (run gui.bat once to build it)" if extra.endswith(".exe")
                                              else " (run.bat demo makes it from the prepared test frames)"))
    files = sorted(f for f in files if not excluded(f) and (REPO / f).is_file())
    return files, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="list what would go in, write nothing")
    args = ap.parse_args()
    dirty = [l for l in git("status", "--porcelain").splitlines() if l.strip()]
    if dirty and not args.check:
        log("ERROR: there are uncommitted changes; commit them first, so the zip is exactly one commit:")
        for line in dirty[:10]:
            log(f"   {line}")
        return 1
    missing = [r for r in REQUIRED if not (REPO / r).is_file()]
    if missing:
        log(f"ERROR: required files are missing: {', '.join(missing)} (run train.bat first)")
        return 1
    files, notes = select_files()
    sizes = {f: (REPO / f).stat().st_size for f in files}
    total = sum(sizes.values())
    weights = [f for f in files if f.startswith("models/") and f.endswith((".pt", ".npz"))]
    commit = git("rev-parse", "--short", "HEAD").strip()
    log(f"{len(files)} files, {total / 2**20:.0f} MiB before compression; {len(weights)} weight files "
        f"({sum(sizes[f] for f in weights) / 2**20:.0f} MiB); commit {commit}")
    for n in notes:
        log(f"note: {n}")
    if args.check:
        return 0

    out = REPO / "dist" / f"{TOP}_{time.strftime('%Y%m%d')}_{commit}.zip"
    out.parent.mkdir(exist_ok=True)
    manifest = [f"Waste Sorting and Recycling Quality Controller: submission archive",
                f"Built {time.strftime('%Y-%m-%d %H:%M')} from commit {commit} by tools/package_submission.py (package.bat).",
                "",
                f"Files: {len(files)}, {total / 2**20:.0f} MiB before compression.",
                f"Trained weights: {len(weights)} files under models/ (the selected models and every compared run).",
                "Start with README.md; the report is docs/REPORT.md, the dashboard reports/dashboard.html.",
                "Run the application: run.bat (command prompt) or gui.bat (window); the user guide is docs/USER_GUIDE.md.",
                "test.bat runs all tests here too; the ones that need the prepared data skip, each with a message.",
                "",
                "Not included, and why:",
                "  raw datasets (ZeroWaste-f, SortWaste) and the prepared data: their licences (docs/DATASET_CARD.md section 2);",
                "    with the raw datasets next to this folder, 'train.bat prepare' rebuilds the prepared data",
                "  ImageNet starting weights (models/pretrained/*.pth): third-party; tools/download_weights.py fetches them",
                "  application outputs, smoke-run copies, detection caches, the Rust build folder: generated",
                ""] + [f"  note: {n}" for n in notes] + ["", "Contents:"] + [f"  {sizes[f]:>12,d}  {f}" for f in files]
    t0 = time.time()
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        z.writestr(f"{TOP}/MANIFEST.txt", "\n".join(manifest) + "\n", compress_type=zipfile.ZIP_DEFLATED)
        for i, f in enumerate(files):
            ct = zipfile.ZIP_STORED if Path(f).suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            z.write(REPO / f, f"{TOP}/{f}", compress_type=ct, compresslevel=6 if ct == zipfile.ZIP_DEFLATED else None)
            if (i + 1) % 500 == 0:
                log(f"{i + 1} of {len(files)} files")
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        names = set(z.namelist())
    if bad:
        log(f"ERROR: the archive is damaged at {bad}")
        return 1
    lost = [f for f in files if f"{TOP}/{f}" not in names]
    if lost:
        log(f"ERROR: {len(lost)} files did not reach the archive, e.g. {lost[0]}")
        return 1
    log(f"written and verified in {time.time() - t0:.0f} s: {out} ({out.stat().st_size / 2**20:.0f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
