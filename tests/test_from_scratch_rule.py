"""The from-scratch packages must not use a deep-learning library.

wsc.fundamentals, wsc.tensor_math and wsc.learning_rules are the part of the project that the
course requires to be written directly. This test fails if any of them imports PyTorch (or another
framework), either in the source text or when the modules are actually loaded.
"""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ["fundamentals", "tensor_math", "learning_rules"]
FORBIDDEN = {"torch", "torchvision", "tensorflow", "keras", "jax", "sklearn", "scipy", "autograd"}
ALLOWED_THIRD_PARTY = {"numpy"}


def imported_modules(path):
    """Top-level names of everything a source file imports (relative imports are skipped)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


class FromScratchRuleTest(unittest.TestCase):
    def source_files(self):
        files = [p for pkg in PACKAGES for p in sorted((REPO / "wsc" / pkg).glob("**/*.py"))]
        self.assertGreater(len(files), 8, "the from-scratch packages were not found")
        return files

    def test_source_imports_only_numpy_and_the_standard_library(self):
        stdlib = set(sys.stdlib_module_names)
        for path in self.source_files():
            third_party = imported_modules(path) - stdlib - {"wsc"}
            self.assertEqual(third_party & FORBIDDEN, set(), f"{path.name} imports a forbidden library")
            self.assertTrue(third_party <= ALLOWED_THIRD_PARTY,
                            f"{path.name} imports {sorted(third_party - ALLOWED_THIRD_PARTY)}")

    def test_loading_the_modules_does_not_load_a_framework(self):
        modules = [".".join(p.relative_to(REPO).with_suffix("").parts) for p in self.source_files()
                   if p.name != "__init__.py"]
        code = ("import importlib, sys\n"
                f"for name in {modules!r}:\n"
                "    importlib.import_module(name)\n"
                f"loaded = sorted(set(sys.modules) & set({sorted(FORBIDDEN)!r}))\n"
                "print(','.join(loaded))\n")
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "", f"frameworks loaded: {result.stdout.strip()}")


if __name__ == "__main__":
    unittest.main()
