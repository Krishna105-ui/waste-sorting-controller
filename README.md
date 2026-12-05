# Waste Sorting and Recycling Quality Controller

[![CI](https://github.com/Krishna105-ui/waste-sorting-controller/actions/workflows/ci.yml/badge.svg)](https://github.com/Krishna105-ui/waste-sorting-controller/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)
![Tests](https://img.shields.io/badge/tests-381-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

By **Krishna Anand Patel**.

Deep Learning PBL, Project 07 (CSAI3027P). Industry domain: circular economy.

A system that looks at a conveyor-belt image, video or camera feed and reports which waste
materials are present, where they are (boxes and masks), how many there are, how pure the selected
recycling stream looks, and how the stream is changing over time.

> **Status (2026-11-16): every pipeline stage has run in full; the technical report, model card and
> user guide are written.** Material classification: GoogLeNet, test macro-F1 0.655. Detection:
> WasteYOLO-R18, test mAP@0.5 0.455. The whole chain runs at 44.2 frames per second on a 4 GB laptop
> GPU, reads stream purity within 5.0 points per 5 s window, raised every due contamination alert in
> the test footage (with false ones too), and counts 713 of 839 objects with a tracker that follows
> the belt. Start with [`docs/REPORT.md`](docs/REPORT.md) (summary) or
> [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) (how to run it); state and next steps in
> [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md).

> **About missing images in this public repository.** The SortWaste dataset states no licence, so
> its images are not redistributed here (see [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)). Sample
> sheets, detection and failure frames, Grad-CAM and VAE images, crop-based figures, three dashboard
> screenshots and the slide deck are therefore left out, and the reports show them as missing images.
> Every pipeline stage writes them again on a machine that has the dataset. All code, metrics, charts,
> ZeroWaste-f samples (CC BY-NC 4.0) and the full development history are included.

## Setup

Python 3.11 with the packages in `requirements.txt`, and the raw datasets in the folders named in
`configs/datasets.yaml`. Nothing has to be compiled.

```bat
setup.bat           :: check Python, packages, GPU, datasets, disk space
setup.bat install   :: install the packages first (about 2.5 GB if PyTorch is missing), then check
```

## What works today

```bat
train.bat           :: run every pipeline stage that has not finished yet
train.bat status    :: which stages have finished
train.bat help      :: list stages

train.bat audit         :: read-only audit of both datasets            -> reports\dataset_audit\
train.bat prepare       :: resized frames, clean splits, labels, crops -> data\processed\, reports\prepare\   (about 2 minutes)
train.bat fundamentals  :: NumPy only: neurons, MLP, gradient checks, SVD, baseline classifier
                        ::                                             -> reports\fundamentals\               (about 7 minutes)
train.bat learning      :: NumPy only: optimizer, activation and initialization studies, Hebb, Oja,
                        :: competitive learning, delta rule, RBM, Hopfield -> reports\learning\               (about 1 minute)
train.bat classify      :: GPU: WasteCNN + ablations, ResNet-18 and GoogLeNet fine-tuned, 2D/3D convolution
                        ::                                             -> reports\classify\                   (145 minutes)
train.bat detect        :: GPU: WasteYOLO-R18 and RetinaNet-R18, purity and alerts -> reports\detect\         (about 4.5 hours)
train.bat segment       :: GPU: multi-task WasteYOLO-R18 on ZeroWaste-f -> reports\segment\                   (about 2.5 hours)
train.bat lstm          :: CPU: stream monitor, LSTM vs tanh RNN vs baselines -> reports\lstm\                (about 2 minutes)
train.bat qc            :: quality-control settings chosen on validation: thresholds, belt-motion tracker,
                        :: LSTM on detector features                   -> reports\qc\, models\qc\            (about 3 minutes)
train.bat vae           :: GPU: conditional VAE, rare-class study      -> reports\vae\                        (about 30 minutes)
train.bat evaluate      :: the whole chain on the test scenes: speed, counting -> reports\benchmarks\         (about 1 minute)
train.bat robustness    :: GPU: corruptions, another plant, error analysis -> reports\robustness\            (about 5 minutes)
train.bat explain       :: GPU: Grad-CAM for the crop classifiers, deletion test, case bank
                        ::                                             -> reports\explain\, models\explain\   (about 9 minutes)
train.bat openset       :: GPU: unknown-object check; 8 classifiers each without one class, TACO as unknowns
                        ::                                             -> reports\openset\, models\openset\   (about 100 minutes)
train.bat active        :: GPU: active learning; uncertain detections relabelled, fine-tuning before/after
                        ::                                             -> reports\active\   (about 20 minutes)
train.bat dashboard     :: one page with the headline numbers of every stage -> reports\dashboard.html (seconds)
train.bat smoke         :: optional: every stage on a small subset     -> *_smoke folders                     (about 15 minutes)
train.bat probe         :: optional: GPU memory / speed feasibility    -> reports\hardware\                   (about 25 minutes)

package.bat             :: the submission zip -> dist\ (repository, history, all trained weights, demo video, GUI)
test.bat                :: all unit tests (366; the checks of a stage's results are skipped until it has run)
```

Every training stage is resumable: an interrupted run continues from its last epoch, and finished
runs are not trained again. Run one GPU stage at a time; two processes on the 4 GB GPU push memory
into shared system RAM and both slow down several times.

## The application

With a window instead of the command prompt: `gui.bat` (a Tauri app; the first start builds it, see
[`gui/README.md`](gui/README.md)). Choose an image, the demo scene, a video or the webcam, press Run, and the
marked image with the objects per material and the purity appears in the window.

**The live plant dashboard:** `dashboard.bat` (or **Live dashboard** in the GUI). A local page that
runs the chain on the demo scene, a video, a folder of frames, the webcam or one image and shows, as
they are measured, the objects counted, the purity and sorting efficiency, the processing speed,
contamination alerts and LSTM forecast warnings, the run over time and every saved run, Grad-CAM
explanations of the crop classifiers, and exports (PDF report, CSV files, annotated video). Added on
2026-11-18: a **sustainability impact estimate** (ranges from assumed item masses and EPA WARM factors,
never a measured mass), objects flagged **UNKNOWN - inspect** by the unknown-object check, and a
**Review** page where an operator labels the detections the detector was unsure of. It listens on
127.0.0.1 only.

From the command prompt:

```bat
run.bat                 :: menu
run.bat demo --show     :: a SortWaste test scene as a video: detections, tracking, purity, alerts, forecast
run.bat video PATH      :: a video file or a folder of frames   -> outputs\video_...\ (annotated MP4, CSVs, summary)
run.bat image PATH      :: one image
run.bat camera          :: the webcam, live (works technically; the models only know two industrial belts)
run.bat dashboard       :: the live plant dashboard in the browser (same as dashboard.bat)
```

Trained weight files (`*.pt`) are not in Git. The application needs `models\detect\wasteyolo_r18\best.pt`
and `models\lstm_det\` (about 59 MB) with the `selected.json` files; `train.bat` makes them. Details,
options and the output files: [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

## Documents

| File | Content |
|---|---|
| [`reports/dashboard.html`](reports/dashboard.html) | **Metric dashboard**: the acceptance targets with their status and the headline numbers of every stage, in one page (open it in a browser) |
| [`docs/REPORT.md`](docs/REPORT.md) | **The technical report**: summary, acceptance tests with measured values, every model and experiment, evaluation, robustness, responsible use, go / no-go recommendation |
| [`docs/CONTRIBUTION.md`](docs/CONTRIBUTION.md) | Individual contribution record, with the declaration of AI assistance |
| [`docs/PRESENTATION.md`](docs/PRESENTATION.md) | Content of the final presentation: 17 slides with figures and speaker notes |
| [`demo/DEMO_PLAN.md`](demo/DEMO_PLAN.md) | Plan and shot list for the demonstration video |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Model card of the deployed detector and forecaster, with the other trained models |
| [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) | Installing, running, reading the window and the output files, training again, troubleshooting |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Language decision, hardware assessment, measured feasibility, model designs, architecture, automation, data preparation, evaluation plan, open gaps |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | What the two datasets are, licences, audit findings, decisions, prepared-data counts |
| [`reports/dataset_audit/DATASET_AUDIT.md`](reports/dataset_audit/DATASET_AUDIT.md) | Full generated audit with charts and sample sheets |
| [`reports/prepare/PREPARE_REPORT.md`](reports/prepare/PREPARE_REPORT.md) | Generated report of the preparation stage with check sheets |
| [`reports/fundamentals/FUNDAMENTALS_REPORT.md`](reports/fundamentals/FUNDAMENTALS_REPORT.md) | Generated report of week 2: neurons, tensor sandbox, gradient checks, SVD, baseline classifiers, 14 figures |
| [`reports/learning/LEARNING_REPORT.md`](reports/learning/LEARNING_REPORT.md) | Generated report of week 3: optimizers, activations, initialization, Hebb and Oja, competitive learning, perceptron and delta rule, RBM, Hopfield memory, and how these rules differ from error-correction learning; 11 figures |
| [`reports/classify/CLASSIFY_REPORT.md`](reports/classify/CLASSIFY_REPORT.md) | Generated report of week 4: ImageNet weight check, benchmark of four CNNs against the baseline, per-class results, 11 one-factor experiments, feature maps, 3D convolution; 10 figures |
| [`reports/detect/DETECT_REPORT.md`](reports/detect/DETECT_REPORT.md) | Generated report of week 5: two detectors trained on SortWaste, benchmark, per-class AP, speed, count purity and contamination alerts on the test scenes; 4 figures and sample frames |
| [`reports/lstm/LSTM_REPORT.md`](reports/lstm/LSTM_REPORT.md) | Generated report of the stream monitor: LSTM against tanh RNN, persistence and moving average; 3 figures |
| [`reports/segment/SEGMENT_REPORT.md`](reports/segment/SEGMENT_REPORT.md) | Generated report of the multi-task segmentation network on ZeroWaste-f |
| [`reports/vae/VAE_REPORT.md`](reports/vae/VAE_REPORT.md) | Generated report of the conditional VAE and the rare-class study with its control |
| [`reports/qc/QC_REPORT.md`](reports/qc/QC_REPORT.md) | Generated report of the quality-control settings: thresholds, tracker diagnosis, belt tracker, forecaster on detector features |
| [`reports/benchmarks/BENCHMARK_REPORT.md`](reports/benchmarks/BENCHMARK_REPORT.md) | Generated report of the whole chain: speed, memory, counting, forecaster |
| [`reports/robustness/ROBUSTNESS_REPORT.md`](reports/robustness/ROBUSTNESS_REPORT.md) | Generated report of the corruption tests, the cross-plant test and the error analysis |
| [`reports/explain/EXPLAIN_REPORT.md`](reports/explain/EXPLAIN_REPORT.md) | Generated report of the Grad-CAM stage: method, the deletion and keep tests against a random region, examples and confident errors with their heatmaps |
| [`reports/openset/OPENSET_REPORT.md`](reports/openset/OPENSET_REPORT.md) | Generated report of the unknown-object check: four scores on held-out SortWaste classes, the TACO test with its background control, false rejections, cost |
| [`reports/active/ACTIVE_REPORT.md`](reports/active/ACTIVE_REPORT.md) | Generated report of the active-learning experiment: the review queue on the validation scenes (operator simulated by the annotations), fine-tuning with uncertain against random crops |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Every experiment in the order it was run, with what was decided from it |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Eight-week plan with weekly exit checks |
| [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md) | Every university requirement mapped to code, test, evidence and status |
| [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md) | What is done, what was measured, what is next |

## Language

Everything is Python 3.11. The deep models (CNN classifiers, detector, segmentation, LSTM, VAE) are
defined, trained and evaluated with PyTorch by code in this repository; no pretrained detector or
external training framework is wrapped. The fundamentals (neurons, MLP, backpropagation, optimizers,
SVD, learning rules) are written from scratch on NumPy arrays and do not import PyTorch; a unit
test enforces that.

The course compendium names C, C++ or Java. Python is used on the student's statement of
2026-11-13 that it is permitted; see `docs/DESIGN.md`, section 0.

## Data

The raw datasets (ZeroWaste-f and SortWaste, about 18 GB) are not part of this repository and are
never modified. See the dataset card for sources, licences and citation.

## License

Code: MIT, see [LICENSE](LICENSE). The ZeroWaste and TACO datasets are not
included and keep their own licences; see [docs/DATASET_CARD.md](docs/DATASET_CARD.md).
