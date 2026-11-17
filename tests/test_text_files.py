"""Every text file of the repository is clean text.

Found on 2026-11-17: three paths in README.md and docs/USER_GUIDE.md had a backspace character where
"\\b" was meant (`wasteyolo_r18\\best.pt` read as `wasteyolo_r18` + backspace + `est.pt`), so the
documented weight file did not exist. This test fails on any such control character, in documents,
code, configurations and batch files alike.
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUFFIXES = {".md", ".py", ".bat", ".yaml", ".yml", ".json", ".js", ".html", ".css", ".rs", ".toml", ".txt", ".csv"}
CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")          # everything but tab, newline, carriage return
SKIP_PARTS = {".git", "data", "outputs", "dist", "target", "gen", "__pycache__", "experiments"}


def text_files():
    try:
        listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO, capture_output=True,
                                text=True, timeout=60, check=True).stdout.splitlines()
        paths = [REPO / p for p in listed]
    except (OSError, subprocess.SubprocessError):                 # an unpacked copy without Git
        paths = [p for p in REPO.rglob("*") if p.is_file()]
    return [p for p in paths if p.suffix.lower() in SUFFIXES and p.is_file()
            and not SKIP_PARTS.intersection(p.relative_to(REPO).parts)]


class TextFilesTest(unittest.TestCase):
    def test_no_control_characters(self):
        files = text_files()
        self.assertGreater(len(files), 100)                          # the scan found the repository
        bad = []
        for path in files:
            for n, line in enumerate(path.read_bytes().split(b"\n"), 1):
                m = CONTROL.search(line)
                if m:
                    bad.append(f"{path.relative_to(REPO)}:{n}: byte 0x{m.group()[0]:02x}")
        self.assertEqual(bad, [], "control characters in text files:\n" + "\n".join(bad[:20]))


if __name__ == "__main__":
    sys.exit(unittest.main())
