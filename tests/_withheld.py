"""Files the public repository leaves out on purpose.

The artifact checks use this to tell "left out of the repository" from "missing after a run":

- Trained weights and caches (*.pt, models/explain/case_bank.npz) are too large for Git (.gitignore).
- Images from the SortWaste dataset (sample sheets, crops, Grad-CAM and VAE images, dashboard
  screenshots, the slide deck) are not published: the dataset states no licence, and
  docs/DATASET_CARD.md rules out redistributing its images. The pipeline stages write them again on a
  machine that has the dataset.

When these files are present (a full local run), every check applies to them as before.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SORTWASTE_IMAGES = frozenset({
    "docs/PRESENTATION.pptx",
    "docs/figures/app_frame_120.jpg",
    "docs/figures/live_dashboard_overview.jpg",
    "docs/figures/live_dashboard_review.jpg",
    "docs/figures/live_dashboard_xai.jpg",
    "reports/classify/conv3d.png",
    "reports/classify/data/conv3d.npz",
    "reports/classify/feature_maps.png",
    "reports/classify/data/feature_maps.npz",
    "reports/dataset_audit/samples_sortwaste.jpg",
    "reports/detect/sample_0008_1882_5.jpg",
    "reports/detect/sample_0008_2542_5.jpg",
    "reports/detect/sample_0019_2317_5.jpg",
    "reports/detect/sample_0019_2401_5.jpg",
    "reports/explain/data/figures.npz",
    "reports/explain/gradcam_difficult.png",
    "reports/explain/gradcam_examples.png",
    "reports/fundamentals/data/jacobi_crop.npz",
    "reports/fundamentals/svd_jacobi_crop.png",
    "reports/fundamentals/data/svd_reconstructions.npz",
    "reports/fundamentals/svd_reconstructions.png",
    "reports/fundamentals/data/tensor_ops.npz",
    "reports/fundamentals/tensor_operations.png",
    "reports/learning/data/rbm_images.npz",
    "reports/learning/rbm_images.png",
    "reports/learning/data/hopfield_example.npz",
    "reports/learning/hopfield.png",
    "reports/prepare/check_crops_sortwaste.jpg",
    "reports/prepare/check_labels_sortwaste.jpg",
    "reports/robustness/failure_0008_2425_5.jpg",
    "reports/robustness/failure_0008_2426_5.jpg",
    "reports/robustness/failure_0008_2427_5.jpg",
    "reports/robustness/failure_0008_2594_5.jpg",
    "reports/vae/data/vae_images.npz",
    "reports/vae/vae_reconstructions.png",
    "reports/vae/vae_samples.png",
})


def withheld(path) -> bool:
    """True when `path` is absent and is one of the files the public repository leaves out."""
    path = Path(path)
    if path.exists():
        return False
    try:
        rel = path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return False
    return path.suffix == ".pt" or rel == "models/explain/case_bank.npz" or rel in SORTWASTE_IMAGES
