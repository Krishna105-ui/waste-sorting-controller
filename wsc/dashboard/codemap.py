"""The dashboard's code map: course topics (forward pass, backpropagation, F1, ...) -> the files and lines
that implement them (configs/code_map.yaml), and a read-only view of the project's own source files.

Only text files of the project's source folders can be shown or opened: never data, weights or outputs.
"""
from __future__ import annotations

import shutil
import subprocess

import yaml

from ..core import REPO

MAP = REPO / "configs" / "code_map.yaml"
ROOTS = ("wsc", "tools", "tests", "configs", "scripts", "docs")    # plus the files at the top of the repository
SUFFIXES = {".py", ".yaml", ".bat", ".txt", ".md"}
MAX_BYTES = 500_000


def source_path(rel):
    """The project file `rel` (relative to the repository) names; ValueError for anything else."""
    root = REPO.resolve()
    try:
        p = (root / str(rel or "").strip()).resolve()
        parts = p.relative_to(root).parts
    except (ValueError, OSError):
        raise ValueError(f"not a source file of the project: {rel}") from None
    if (not parts or not p.is_file() or p.suffix.lower() not in SUFFIXES or "__pycache__" in parts
            or not (len(parts) == 1 or parts[0] in ROOTS)):
        raise ValueError(f"not a source file of the project: {rel}")
    return p


def rel_of(p):
    return p.resolve().relative_to(REPO.resolve()).as_posix()


def read_lines(rel):
    p = source_path(rel)
    if p.stat().st_size > MAX_BYTES:
        raise ValueError(f"{rel} is too large to show here")
    return p.read_text(encoding="utf-8", errors="replace").splitlines()


def find_line(lines, find, after=None):
    """1-based number of the first line holding `find` (after the first line holding `after`, if given)."""
    start = 0
    if after:
        start = next((i for i, line in enumerate(lines) if after in line), None)
        if start is None:
            raise LookupError(f"'{after}' not found")
    hit = next((i for i in range(start, len(lines)) if find in lines[i]), None)
    if hit is None:
        raise LookupError(f"'{find}' not found")
    return hit + 1


def load_map():
    """Every topic with its places resolved to line numbers; a place whose text is gone gets line None."""
    topics = yaml.safe_load(MAP.read_text(encoding="utf-8"))["topics"]
    cache = {}
    for t in topics:
        for place in t["places"]:
            try:
                if place["path"] not in cache:
                    cache[place["path"]] = read_lines(place["path"])
                place["line"] = find_line(cache[place["path"]], place["find"], place.get("after"))
            except (ValueError, LookupError, OSError):
                place["line"] = None
    return topics


def all_files():
    found = [p for root in ROOTS if (REPO / root).is_dir() for p in (REPO / root).rglob("*")]
    found += list(REPO.glob("*"))
    out = set()
    for p in found:
        try:
            out.add(rel_of(source_path(rel_of(p))))
        except ValueError:
            pass
    return sorted(out, key=lambda r: (r.count("/") == 0, r.lower()))


def search(query, limit=150):
    """Lines of the .py, .yaml and .bat files that contain `query` (case ignored)."""
    q = str(query or "").strip().lower()
    if len(q) < 2:
        raise ValueError("type at least two characters")
    hits = []
    for rel in all_files():
        if not rel.endswith((".py", ".yaml", ".bat")):
            continue
        for n, line in enumerate(read_lines(rel), 1):
            if q in line.lower():
                hits.append({"path": rel, "line": n, "text": line.strip()[:200]})
                if len(hits) >= limit:
                    return hits
    return hits


def editor():
    return "Visual Studio Code" if shutil.which("code") else "Notepad"


def open_in_editor(rel, line=1):
    """Open one source file at a line in VS Code (Notepad if it is not installed); never runs the file."""
    p, line = source_path(rel), max(1, int(line or 1))
    code = shutil.which("code")
    if code:
        subprocess.Popen([code, "--goto", f"{p}:{line}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen(["notepad.exe", str(p)])
    return {"ok": True, "editor": editor(), "path": rel_of(p), "line": line}
