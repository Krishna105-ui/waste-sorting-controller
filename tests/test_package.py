"""The submission zip's file selection (tools/package_submission.py): what goes in and what never does."""
import shutil
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))


@unittest.skipUnless(shutil.which("git") and (REPO / ".git").is_dir(), "no Git repository")
class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import package_submission
        cls.pkg = package_submission
        cls.files, cls.notes = package_submission.select_files()
        cls.set = set(cls.files)

    def test_code_documents_and_history_go_in(self):
        for f in ("run.bat", "train.bat", "wsc/app/pipeline.py", "docs/REPORT.md", "configs/acceptance.yaml"):
            self.assertIn(f, self.set, f)
        self.assertTrue(any(f.startswith(".git/") for f in self.files))

    def test_trained_weights_go_in(self):
        for p in (REPO / "models").rglob("*.pt"):
            rel = p.relative_to(REPO).as_posix()
            if "_smoke/" not in rel and not rel.startswith("models/pretrained/"):
                self.assertIn(rel, self.set, rel)

    def test_the_dashboards_case_bank_goes_in(self):
        # git-ignored (dataset crops), but the live dashboard's explanations need it without the prepared data
        bank = REPO / "models" / "explain" / "case_bank.npz"
        if bank.is_file():
            self.assertIn("models/explain/case_bank.npz", self.set)
        self.assertIn("models/explain/case_bank.npz", self.pkg.REQUIRED)

    def test_finished_stage_markers_go_in(self):
        for p in (REPO / "reports" / ".stages").glob("*.done"):
            self.assertIn(p.relative_to(REPO).as_posix(), self.set)

    def test_data_outputs_and_generated_files_never_go_in(self):
        for f in self.files:
            for bad in ("data/processed/", "outputs/", "dist/", "_smoke/", "models/pretrained/", "src-tauri/target/",
                        "__pycache__/"):
                self.assertNotIn(bad, f)
            self.assertFalse(f.startswith("models/qc/detections_"), f)

    def test_patterns(self):
        self.assertTrue(self.pkg.excluded("data/processed/sortwaste/x.jpg"))
        self.assertTrue(self.pkg.excluded("models/detect_smoke/a/best.pt"))
        self.assertFalse(self.pkg.excluded("models/detect/wasteyolo_r18/best.pt"))
        self.assertFalse(self.pkg.excluded("data/splits/sortwaste_train.txt"))


if __name__ == "__main__":
    unittest.main()
