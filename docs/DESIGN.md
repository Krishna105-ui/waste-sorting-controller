# Design

Waste Sorting and Recycling Quality Controller. First written at the end of the assessment phase
(2026-11-12). **Revised 2026-11-13: the implementation language is now Python** (section 0);
sections 4 to 6 were rewritten for that, and section 6 describes the preparation stage as built.
Sections 1, 2 and 6 are measurements or working code; sections 3, 7 and 8 were the plan, built as
described except where the experiment log records a change. **Revised 2026-11-16:** sections 4 and 5
show the architecture and the automation as built.

Contents: 0 Language · 1 Environment · 2 Measured feasibility · 3 Models · 4 Software architecture ·
5 Automation · 6 Data preparation · 7 Quality-control definitions · 8 Evaluation and acceptance ·
9 Gaps and preparation needed

---

## 0. Language

The first version of this design was C++ (LibTorch, Eigen, CMake), because the compendium asks for
"C, C++ or Java". On 2026-11-13 the student stated that the project may be written in Python. From
that date everything is Python 3.11: PyTorch for the deep models, NumPy for the from-scratch
fundamentals. The model designs, the measurements of section 2 (taken with PyTorch in the first
place) and the evaluation plan are unchanged. The switch removes the 7 to 9 GB compiler installation
and the hand-written substitutes for things LibTorch lacks (gradient scaler, weight import).

**The written compendium still names only C, C++ and Java.** The permission to use Python should be
confirmed in writing by the course instructor and kept with the submission
(`REQUIREMENTS_TRACEABILITY.md`, row L1).

Two compendium rules are kept in spirit, by construction:

- *"Baseline MLP ... directly ... without delegating the entire computation to a high-level
  script"*: the fundamentals packages work on NumPy arrays only. They do not import PyTorch, and a
  unit test fails if they ever do.
- *"Train or fine-tune the main deep model ...; deployment-only wrappers are insufficient"*: every
  deep model is defined, trained and evaluated by code in this repository. No pretrained detector
  and no external training framework is wrapped.

---

## 1. Environment

### 1.1 Hardware (detected)

| Item | Value | Consequence |
|---|---|---|
| Laptop | Dell G15 5515, Windows 11 Home 64-bit | |
| CPU | AMD Ryzen 5 5600H, 6 cores / 12 threads | enough for data loading; CPU-only detector inference is 4 to 8 fps (section 2) |
| RAM | 15.35 GB installed; **1 to 3 GB free** during the assessment (browser 1.9 GB, WebView 1.1 GB, other apps) | close the browser and chat apps before long training runs; the trainer needs about 4 to 5 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop, **4 GB**; 3.3 GB free with the browser open, about 3.9 GB with it closed | the binding constraint. Mixed precision is required for the detectors |
| Second GPU | AMD Radeon integrated | drives the desktop; not used for training |
| Disk | 477 GB NVMe SSD, **37 GB free** | enough (about 13 GB needed). 22 GB more can be reclaimed, see dataset card 1.2 |
| Camera | Integrated webcam, working | live-camera mode is possible |
| Power plan | Balanced | plug in and switch to the performance profile for training |

### 1.2 Software (detected)

| Found | Version | Use |
|---|---|---|
| Python | 3.11.9 (also 3.14, unused) | the whole project |
| PyTorch | 2.11.0, CUDA 12.8 build, cuDNN 9.19; `torch.cuda.is_available()` is true | every deep model: definition, training, inference |
| numpy, OpenCV (headless build), matplotlib, PyYAML | present | from-scratch fundamentals (numpy), image I/O, plots, configuration |
| Git | present | version control |
| Java JDK | 17 | not used |
| g++ | MinGW GCC 6.3.0, 32-bit | not used |

Not found, and no longer needed: Microsoft C++ compiler, CMake, Ninja, OpenCV C++ SDK, Eigen, CUDA
toolkit. Also not installed and not required: torchvision, pytest.

### 1.3 What still has to be installed

Nothing, for everything up to week 3. `setup.bat` checks the environment; it installs packages only
when called as `setup.bat install`.

| Component | Why | Source | Size | When |
|---|---|---|---|---|
| ImageNet weights for ResNet-18 and GoogLeNet | transfer learning | download.pytorch.org, into `models/pretrained/` | about 95 MB | **downloaded** 2026-11-14 after approval; SHA-256 checked by `tools/download_weights.py` |
| ~~A window-capable OpenCV build~~ | live views of the application | | | **not needed**: decided 2026-11-14 to show frames with Tkinter (standard library); the headless OpenCV reads and writes videos itself |

`torchvision` is not needed: ResNet-18 and GoogLeNet are written in this repository, and their
ImageNet weights are plain state dictionaries.

---

## 2. Measured feasibility

`train.bat probe` builds each planned network in PyTorch, feeds random tensors and measures one
optimisation step. It covers
network compute only: real steps add data loading, augmentation and loss assignment, so expect real
epochs to take roughly 1.5x longer than these figures imply. Full output:
`reports/hardware/hardware_probe.json`. The probe ran with the browser open and capped itself at
3.1 GB of GPU memory.

Training step (forward + backward + update). Each cell: milliseconds per step / images per second / peak GPU memory reserved in MiB.

| Network | Input | Parameters | Batch | FP32 | FP16 autocast |
|---|---|---|---|---|---|
| WasteCNN | 64x64 | 1,175,272 | 128 | 54.5 / 2,349 / 1,422 | 34.9 / 3,668 / 606 |
| ResNet-18 classifier | 128x128 | 11,180,616 | 64 | 63.8 / 1,003 / 1,880 | 39.8 / 1,608 / 488 |
| | | | 128 | 120.1 / 1,066 / 2,614 | **72.8 / 1,759 / 820** |
| | 224x224 | | 64 | 184.4 / 347 / 2,850 | 110.3 / 580 / 1,116 |
| GoogLeNet classifier | 128x128 | 5,608,104 | 64 | 84.2 / 760 / 1,832 | 57.9 / 1,105 / 742 |
| | | | 128 | 162.1 / 790 / 2,884 | **102.2 / 1,252 / 1,422** |
| | 224x224 | | 64 | 237.3 / 270 / 3,100 | 147.6 / 434 / 2,006 |
| WasteYOLO-R18 detector | 640x384 | 14,870,680 | 8 | 171.1 / 46.8 / 3,050 | 105.5 / 75.8 / 1,108 |
| | | | 16 | out of memory | **201.5 / 79.4 / 2,142** |
| | 960x544 | | 4 | 180.9 / 22.1 / 3,062 | 111.0 / 36.0 / 1,214 |
| | | | 8 | out of memory | 209.4 / 38.2 / 2,242 |
| WasteYOLO-R18 multi-task (detection + instance masks + semantic) | 640x384 | 15,565,105 | 8 | 210.8 / 37.9 / 3,030 | 131.3 / 60.9 / 1,336 |
| | | | 16 | out of memory | **252.9 / 63.3 / 2,516** |
| | 960x544 | | 4 | 223.7 / 17.9 / 2,962 | 138.5 / 28.9 / 1,472 |
| | | | 8 | out of memory | 261.8 / 30.6 / 2,644 |
| RetinaNet-R18-FPN detector | 640x384 | 19,916,460 | 8 | 329.9 / 24.2 / 2,824 | **202.4 / 39.5 / 1,058** |
| | | | 16 | 696.6 / 23.0 / 3,104 | 392.5 / 40.8 / 1,896 |
| | 960x544 | | 4 | 346.4 / 11.5 / 2,772 | 212.9 / 18.8 / 1,210 |
| | | | 8 | out of memory | 416.9 / 19.2 / 1,924 |
| Stream LSTM | 60 steps x 24 features | 56,905 | 64 | 3.2 / 19,694 / 62 | not needed |
| Conditional VAE | 64x64 | 2,208,963 | 128 | 19.1 / 6,701 / 514 | 14.0 / 9,166 / 242 |

Bold marks the configuration planned for training.

Inference, one frame at a time, network only (frames per second):

| Network | Input | GPU FP32 | GPU FP16 | CPU FP32 |
|---|---|---|---|---|
| WasteYOLO-R18 detector | 640x384 | 103.0 | 79.6 | 8.0 |
| WasteYOLO-R18 detector | 960x544 | 67.3 | 79.7 | 4.0 |
| WasteYOLO-R18 multi-task | 640x384 | 80.4 | 56.6 | 6.0 |
| WasteYOLO-R18 multi-task | 960x544 | 55.4 | 60.3 | not measured |
| RetinaNet-R18-FPN | 640x384 | 57.2 | 73.8 | 3.6 |
| ResNet-18 classifier | 128x128 | 279.5 | 114.2 | not measured |
| GoogLeNet classifier | 128x128 | 98.0 | 75.6 | not measured |

At batch 1 these small networks are limited by per-layer overhead rather than arithmetic, which is
why FP16 is sometimes slower than FP32 here. FP16 pays off in training, where it cuts memory by
2 to 3x and step time by about 1.6x.

### Reading the numbers

- **Everything planned fits on this laptop**, but the detectors only with mixed precision (FP16
  autocast). In FP32, batch 16 at 640x384 runs out of memory for WasteYOLO; with mixed precision the
  same batch needs 2.1 to 2.5 GB.
- **Training resolution 640x384** (the 16:9 frames letterboxed) is the default. At that size 88% of
  SortWaste objects are "medium" and under 3% "small" by the COCO definition, so little is lost.
  960x544 fits at batch 8 and is kept as an optional accuracy run.
- **Real-time looks comfortable on the GPU**: the detector network alone runs at 55 to 100 fps
  depending on heads and resolution, and the belt footage is 5 fps. The end-to-end figure (decode,
  NMS, masks, tracking, drawing) will be measured by the application benchmark in week 7.
- **CPU-only fallback**: 6 to 8 fps network-only for WasteYOLO at 640x384. That is above the
  footage's 5 fps but leaves little margin once the rest of the pipeline is added.
- **Shared-memory trap.** The first probe run had no memory cap. It stalled: no result after 13
  minutes, GPU memory at its limit, system RAM nearly exhausted, and it had to be stopped. The most
  likely cause is the Windows driver moving tensors into shared system RAM when dedicated memory
  runs out, instead of raising an error. With a cap, over-large configurations fail at once with a
  clear out-of-memory error, as the table shows. The trainer will set the same cap
  (`torch.cuda.set_per_process_memory_fraction`).
- Mixed precision: `torch.autocast` together with `torch.amp.GradScaler`, the mechanism the probe used.

### Estimated cost of the full pipeline on this laptop

Estimates, to be replaced by measured values as stages run.

| Stage | Work | GPU time |
|---|---|---|
| `prepare` | resize 9,644 frames, cut 21,923 crops | **100 seconds, measured** (CPU, 6 processes) |
| `fundamentals` | NumPy neurons, MLP, gradient checks, SVD, baseline grid | **6.5 minutes, measured** (CPU; 49 small training runs) |
| `learning` | optimizer, activation and initialization studies; Hebb, Oja, competitive, delta rule, RBM, Hopfield | **1 minute, measured** (CPU) |
| `classify` | 3 models + about 20 ablation runs | 2 to 3 hours |
| `detect` | WasteYOLO-R18 and RetinaNet-R18 on SortWaste, 100 and 60 epochs | 4.5 to 5.5 hours |
| `segment` | multi-task WasteYOLO-R18 on ZeroWaste-f, 100 epochs | 2 to 2.5 hours |
| `lstm`, `vae` | small models | under 1 hour |
| `evaluate` | all test sets, benchmarks | about 20 minutes |
| **Total** | | **about 10 to 12 hours**, in resumable pieces |

Arithmetic behind the detector rows: images per epoch / measured images per second x 1.5 for data
loading and loss, x epochs. Example: 3,590 SortWaste frames / 79.4 = 45 s, x 1.5 = 68 s per epoch,
x 100 epochs = 1.9 hours, plus validation passes.

Disk: 2.1 GB of resized frames and crops (measured), under 1 GB of weights and logs.

---

## 3. Models

### 3.1 Overview

| Task | Model(s) | Trained on | Headline metric | Role |
|---|---|---|---|---|
| Baseline classification | MLP, hand-written with NumPy (no deep-learning library), on SVD features | SortWaste crops | macro-F1 | mandatory from-scratch baseline (CT1) |
| Classification | **WasteCNN** (scratch), **ResNet-18**, **GoogLeNet** (fine-tuned) | SortWaste crops, 8 classes | macro-F1 | classification benchmark; WasteCNN carries the ablations |
| Detection | **WasteYOLO-R18** vs **RetinaNet-R18** | SortWaste, 8 classes | mAP@0.5, mAP@0.5:0.95 | detection benchmark; WasteYOLO-R18 is the main model |
| Instance + semantic segmentation | **WasteYOLO-R18 multi-task** | ZeroWaste-f, 4 classes | mask AP, mIoU | segmentation demonstration |
| Stream monitoring | tanh RNN vs **stacked LSTM** | SortWaste scenes | forecast MAE vs persistence | sequential component |
| Rare-class generation | **conditional VAE** | SortWaste crops | reconstruction loss; classifier F1 with and without samples | generative component |

Two comparisons are run and kept apart: **classification** architectures are compared by macro-F1
on the same crops, **detection** architectures by mAP on the same frames. Accuracy and mAP are never
placed in one ranking.

Four families from the university's list are covered: ResNet, GoogLeNet, YOLO, RetinaNet.

### 3.2 WasteYOLO-R18: the main model

The compendium asks for "YOLO with ResNet/GoogLeNet". This is exactly that: a YOLO-family
single-stage, anchor-free detector whose backbone is ResNet-18, written module by module in PyTorch
in this repository: label assignment, losses and decoding are the project's own code, not a wrapped
detection library.

| Part | Layout | Output | Parameters |
|---|---|---|---|
| Backbone | ResNet-18 (7x7 stem, 4 stages of 2 basic blocks), ImageNet initialisation | C3 128 ch at 1/8, C4 256 ch at 1/16, C5 512 ch at 1/32 | 11,176,512 |
| Neck | SPPF on C5, then top-down and bottom-up fusion with C2f blocks (PAN) | P3 128 ch, P4 192 ch, P5 256 ch | 2,128,000 |
| Detection head | per level, decoupled: box branch (2 conv 3x3, then 4x16 distribution bins), class branch (2 conv 3x3, then one logit per class) | 5,040 anchor points at 640x384 | 1,566,168 (8 classes) |
| Mask branch (optional) | 32 mask coefficients per anchor point + prototype network on P3 giving 32 prototype masks at 1/4 | instance mask = sigmoid(coefficients · prototypes), cropped to the box | about 0.3 M |
| Semantic head (optional) | P3 + upsampled P4, P5, fused, upsampled to 1/4 | 5 logits per pixel (4 classes + background) | 369,477 |
| **Total** | detector only (8 classes): **14,870,680**. Multi-task (4 classes): **15,565,105** | | 57 to 59 MB as FP32 |

Losses: task-aligned label assignment (top-10 candidates per object); complete-IoU loss and
distribution focal loss for boxes; binary cross-entropy for classes; for masks, binary cross-entropy
on the box-cropped mask; for the semantic head, cross-entropy plus Dice.
Inference: decode distributions to boxes, class-wise NMS, assemble masks, optional tracker.

One network yields boxes, instance masks and a semantic map in a single pass, which is what keeps
the application real-time.

### 3.3 RetinaNet-R18: the second detection architecture

Same backbone and data; a different detection paradigm, which is what makes the comparison
informative: **anchor-based** (9 anchors per position on a five-level feature pyramid P3 to P7,
46,035 anchors at 640x384), IoU-threshold assignment, **focal loss** for classes and smooth-L1 for
box offsets. 19,916,460 parameters. About half the training throughput of WasteYOLO-R18 (measured),
because of its four-layer 256-channel head towers.

### 3.4 Classifiers

| Model | Input | Parameters | Notes |
|---|---|---|---|
| WasteCNN | 64x64 | 1,175,272 | four stages of two 3x3 conv layers + max-pool, global average pool, dropout, linear. Batch norm and dropout are switches, so one network serves every ablation |
| ResNet-18 | 128x128 | 11,180,616 | ImageNet weights, all layers fine-tuned |
| GoogLeNet | 128x128 | 5,608,104 | Inception-v1 with batch norm, nine inception modules, no auxiliary heads, ImageNet weights |

128x128 matches the objects: the median SortWaste box is about 178 px across in the 1080p frame.

### 3.5 Baseline MLP (no deep-learning library)

Input: 32x32 RGB crops (3,072 values), projected onto the top 64 right-singular vectors computed by
the project's own SVD step. Network 64 → 128 → 64 → 8 with ReLU, softmax cross-entropy. Forward
pass, loss, backpropagation and the four optimizers are written by hand on NumPy arrays and
verified by numerical gradient checks.

As built (2026-11-13, `reports/fundamentals/FUNDAMENTALS_REPORT.md`): the 64 components keep 83.8%
of the pixel variance and are whitened; the network has 17,096 parameters; learning rate 0.005,
weight decay 0.01 and class-balanced loss were chosen on validation. **Test macro-F1 0.252**
(95% interval 0.231 to 0.273; majority class 0.051; softmax regression on the same features 0.215).

### 3.6 Stream monitor

Per frame (5 fps), a feature vector: object count per class, objects newly entering per class,
count-based purity for the selected stream, mean detection confidence. Input window 30 frames (6 s);
target: class composition and purity over the next 10 frames (2 s), plus a contamination-alert logit.
Stacked LSTM, 2 layers, hidden size 64: 56,905 parameters. Compared against a single-layer tanh RNN
and against two no-learning baselines (persistence, moving average). If the LSTM does not beat
persistence, the report says so.

As built (2026-11-14, experiment log T-01): both learned models beat both baselines, and the tanh RNN
beats the LSTM (test purity error 5.74 against 6.37 points). The student decided on 2026-11-14 to
keep the stacked LSTM in the application, because the compendium asks for a deep RNN or LSTM.

### 3.7 Conditional VAE

64x64 crops with the class label given to both encoder and decoder. Encoder: four stride-2
convolutions (32, 64, 128, 256 channels) to a 64-dimensional Gaussian latent; decoder mirrors it.
2,208,963 parameters. Loss: reconstruction + β·KL with β warmed up from 0. The log-variance is
bounded to [-10, 10] (added 2026-11-15 after the first full run diverged; `PROJECT_PROGRESS.md`,
problem 20). Outputs: reconstructions,
class-conditional samples for the rare classes, a 2-D projection of the latent means coloured by class.

### 3.8 Choices that were rejected, and why

| Option | Reason for not using it |
|---|---|
| Ultralytics YOLO (v8/v11) | It hides the parts the course wants shown (label assignment, losses, decoding) behind one `train()` call, which is the kind of wrapper the compendium rules out for the main model. It would also be a new dependency under the AGPL licence. |
| Faster R-CNN / Mask R-CNN written from scratch | Needs region proposal, RoI-align and a second-stage head written from scratch; not credible inside week 5 next to the YOLO-style model. RetinaNet gives a second listed family at a fraction of the risk. |
| Larger backbones (ResNet-50) | Roughly 2.5x the memory at the same resolution; would force batch 4 on this GPU. |
| Merging both datasets into one label set | The taxonomies do not correspond (dataset card 5.6); merging would invent labels. |
| A GAN instead of the VAE | Harder to train stably on a few hundred rare-class objects, and the VAE gives the latent space the compendium asks to visualise. |

### 3.9 Planned training settings (starting points, tuned on validation only)

| Model | Optimizer | LR schedule | Batch, precision | Resolution | Epochs | Extras |
|---|---|---|---|---|---|---|
| WasteYOLO-R18 | SGD, Nesterov momentum 0.937, weight decay 5e-4 | 3 warm-up epochs, cosine from 0.01 | 16, FP16 autocast | 640x384 | 100, early stop patience 20 | weight EMA, flips, colour and scale jitter |
| RetinaNet-R18 | SGD, momentum 0.9, weight decay 1e-4 | warm-up, cosine from 0.005 | 8, FP16 | 640x384 | 60 | focal α 0.25, γ 2 |
| ResNet-18, GoogLeNet | SGD, momentum 0.9 | cosine from 0.01 | 128, FP16 | 128x128 | 40 | label smoothing 0.1, class-balanced sampling |
| WasteCNN | varies by ablation | cosine | 128 | 64x64 | 40 | one factor changed per run |
| LSTM | Adam 1e-3 | reduce on plateau | 64 | 30-frame windows | 100 | dropout 0.2 |
| VAE | Adam 1e-3 | constant | 128 | 64x64 | 100 | β warm-up |

Every run stores: architecture, parameter count, dataset version and split files, class mapping,
all hyperparameters, seed, wall time, peak GPU memory and final metrics.

---

## 4. Software architecture

As built (2026-11-16). The design-stage diagram of 2026-11-12 is in the Git history (commit
`282f6c3`); what changed while building is listed under the diagrams.

### Pipeline: from raw data to reports

Every box on the left is a stage of `train.bat`; each reads only what earlier stages wrote.

```mermaid
flowchart LR
  RAW[("raw datasets<br/>ZeroWaste-f, SortWaste<br/>read-only")] --> AUD["audit"]
  RAW --> PREP["prepare"]
  PREP --> PROC[("data/processed<br/>data/splits")]
  PROC --> NP["fundamentals<br/>learning<br/>(NumPy only)"]
  PROC --> CLS["classify"]
  PROC --> DET["detect"]
  PROC --> SEG["segment"]
  PROC --> LSTM["lstm"]
  CLS --> VAE["vae"]
  DET --> QC["qc: thresholds, tracker,<br/>forecaster on detections"]
  LSTM --> QC
  QC --> EVAL["evaluate"]
  DET --> ROB["robustness"]
  CLS --> ROB
  CLS --> XAI["explain: Grad-CAM,<br/>deletion test, case bank"]
  CLS --> OS["openset: unknown-object check,<br/>leave one class out, TACO"]
  TACO[("TACO, read-only<br/>(test only)")] --> OS
  CLS --> AL["active: review queue simulated<br/>on val, fine-tuning A/B/C"]
  DET --> AL
  CLS --> MOD[("models/")]
  DET --> MOD
  SEG --> MOD
  LSTM --> MOD
  VAE --> MOD
  QC --> MOD
  XAI --> MOD
  OS --> MOD
  NP --> REP[("reports/ one folder per stage:<br/>report, results.json, figures")]
  CLS --> REP
  DET --> REP
  SEG --> REP
  LSTM --> REP
  QC --> REP
  VAE --> REP
  EVAL --> REP
  ROB --> REP
  XAI --> REP
  OS --> REP
  AL --> REP
  REP --> DASH["dashboard<br/>reports/dashboard.html"]
  REP --> TEST["test.bat: artifact tests"]
```

### Runtime: the application chain (`run.bat`, `wsc/app/`)

```mermaid
flowchart LR
  IN["frame: demo video, video file,<br/>folder of frames, image, camera"] --> DET["Detector: WasteYOLO-R18<br/>models/detect"]
  DET --> SEL["select_detections: score threshold,<br/>cross-class duplicates (models/qc)"]
  SEL --> TRK["IoUTracker, motion = belt:<br/>one shift per frame"]
  TRK --> MON["StreamMonitor: count purity of<br/>the last 25 frames, alert rule"]
  TRK --> FC["Forecaster: LSTM,<br/>models/lstm_det"]
  FC --> MON
  TRK --> UNK["UnknownCheck: crop, GoogLeNet features,<br/>score vs threshold (models/openset)"]
  UNK --> OUT
  MON --> OUT["window (Tkinter), annotated MP4,<br/>frames.csv, detections.csv, summary.json"]
```

The unknown-object check (stage `openset`, O-01) is **flag only**: it adds the white `UNKNOWN - inspect`
box and a count, and changes neither the counts nor the purity nor the alerts (the student's decision of
2026-11-18). Without `models/openset/selected.json` it is off.

The live dashboard (`dashboard.bat`, `wsc/dashboard/`) runs the same chain in a worker thread and
serves what it measures to a page in the browser (or in the GUI's second window):

```mermaid
flowchart LR
  SRC["demo scene, video, folder,<br/>webcam, one image"] --> CHAIN["the chain above<br/>(wsc.app.pipeline)"]
  CHAIN --> SES["LiveSession: per-frame columns,<br/>events, KPIs (session.py)"]
  SES --> SAVE[("outputs/dashboard_...:<br/>summary.json, frames.csv,<br/>classes.csv, alerts.csv, MP4")]
  SAVE --> PDF["report.py: PDF report"]
  CHAIN --> CROP["objects cut as the training<br/>crops were (explain.py)"]
  CROP --> GC["Grad-CAM of the crop classifiers<br/>(wsc.explain, models/explain)"]
  SES --> SRV["HTTP server on 127.0.0.1<br/>(server.py): JSON, frames, exports"]
  SAVE --> SRV
  PDF --> SRV
  GC --> SRV
  CHAIN --> RQ["ReviewQueue: detections scored 0.3 to<br/>the threshold (wsc.quality_control.review)"]
  RQ --> QF[("outputs/review/queue")]
  QF --> SRV
  SRV --> VER[("data/verified: operator labels,<br/>labels.csv (git-ignored)")]
  VER --> ACT["train.bat active: fine-tuning<br/>with the operator's crops"]
  SES --> IMP["impact estimate: counts x assumed<br/>mass x EPA WARM (configs/impact.yaml)"]
  IMP --> SRV
  SRV --> PAGE["page (static/): overview, live,<br/>alerts, analytics, explainable AI,<br/>review, reports, model metrics"]
```

### Packages and what they import

```mermaid
flowchart TB
  subgraph NP["NumPy only (a test forbids PyTorch here)"]
    FUND["wsc.fundamentals"]
    TM["wsc.tensor_math"]
    LR["wsc.learning_rules"]
  end
  CORE["wsc.core<br/>configuration, JSON and CSV, paths"]
  DATA["wsc.data"]
  MODELS["wsc.models"]
  TRAIN["wsc.train"]
  EVALP["wsc.evaluation"]
  QCP["wsc.quality_control"]
  APP["wsc.app"]
  XP["wsc.explain<br/>Grad-CAM"]
  DB["wsc.dashboard<br/>live dashboard"]
  TOOLS["tools/: one run_ and one plot_ script per stage,<br/>audit, preparation, probe, dashboard"]
  DATA --> CORE
  DATA --> MODELS
  TRAIN --> DATA
  TRAIN --> MODELS
  TRAIN --> EVALP
  APP --> CORE
  APP --> DATA
  APP --> MODELS
  APP --> QCP
  XP --> CORE
  XP --> MODELS
  XP --> DATA
  DB --> APP
  DB --> XP
  DB --> QCP
  DB --> DATA
  DB --> CORE
  TOOLS --> NP
  TOOLS --> TRAIN
  TOOLS --> EVALP
  TOOLS --> QCP
  TOOLS --> APP
  TOOLS --> XP
```

Arrows point from a package to what it imports (`wsc.models`, `wsc.evaluation` and
`wsc.quality_control` import no other project package). Changes from the design-stage diagram:
- the application gained a `demo` mode and a tracker that follows the belt (experiment log Q-02),
  and reads its settings from the stage `qc`, which did not exist in the design;
- `wsc.quality_control` gained `filtering` (score thresholds and cross-class duplicates);
- the stages `qc` and `dashboard` were added; the dashboard is built from the stored results, not by
  the plotting scripts;
- on the student's request of 2026-11-17: the stage `explain` (Grad-CAM, X-01) with the package
  `wsc.explain`, and the live plant dashboard `wsc.dashboard` (`dashboard.bat`), which runs the
  application chain and serves its measurements, exports and explanations to a local page.

### 4.1 Packages

| Package | May import | Contents |
|---|---|---|
| `wsc.core` | NumPy, PyYAML | configuration, logging, seeding, timers, CSV and JSON writers, run folders |
| `wsc.fundamentals` | **NumPy only** | McCulloch-Pitts and sigmoid neurons, dense layers, MLP, losses, backpropagation, GD / SGD / Momentum / Nesterov, gradient checker |
| `wsc.tensor_math` | **NumPy only** | tensor creation, reshape, broadcasting, inner products, a small expression graph with reverse-mode gradients, SVD utilities |
| `wsc.learning_rules` | **NumPy only** | Hebb, Oja, competitive learning, perceptron and delta rule, RBM, Hopfield associative memory |
| `wsc.data` | PyTorch, OpenCV | crop, detection, segmentation and sequence datasets; augmentation; batching |
| `wsc.models` | PyTorch | WasteCNN, ResNet-18, GoogLeNet, WasteYOLO (backbone, neck, heads), RetinaNet, RNN/LSTM, VAE |
| `wsc.train` | PyTorch | training loop, autocast and gradient scaler, schedules, EMA, checkpoints, early stopping |
| `wsc.evaluation` | NumPy, PyTorch | classification metrics, COCO-style box and mask AP, mIoU, Dice, forecast metrics, benchmarks |
| `wsc.quality_control` | NumPy | stream taxonomy, IoU tracker (with belt-motion compensation, Q-02), count and area purity, contamination alerts |
| `wsc.app` | everything | `image`, `video`, `camera`, `demo` modes (`python -m wsc.app`), started by `run.bat`; the processing chain in `pipeline.py` |
| `tools/` | | one entry script per pipeline stage (`run_<stage>.py`) plus one figure script per stage (`plot_<stage>.py`), each driven by a YAML config |
| `tests/` | | `unittest` modules, run by `test.bat` |

The three NumPy-only packages never import PyTorch. A unit test scans their source for the import
and fails if it appears, so the from-scratch requirement is enforced by the test suite, not by a promise.

As built (2026-11-14), every package of the table exists:

| Package | Modules |
|---|---|
| `wsc.data` | `crops` (NumPy), `augment` (GPU crop augmentation), `detection` (frames, boxes, threaded loader, GPU affine augmentation that moves the boxes with the pixels), `segmentation` (polygon and semantic masks through the same map), `stream` (NumPy windows over the per-frame stream table) |
| `wsc.models` | `classifiers` (WasteCNN, ResNet-18, GoogLeNet, ImageNet weight import), `convolution` (fixed 2D/3D kernels), `boxes` (IoU, complete IoU, greedy NMS: torchvision is not used), `detection` (WasteYOLO-R18 with optional mask and semantic heads, RetinaNet-R18, anchors, decoding), `sequence` (LSTM / tanh RNN forecaster and the gate equations by hand), `vae` |
| `wsc.train` | `device` (memory cap), `classifier`, `detection_losses` (task-aligned assignment, CIoU, distribution focal loss, focal loss, mask and semantic losses), `detector`, `segmenter`, `sequence` |
| `wsc.evaluation` | `classification` (metrics, bootstrap over objects, paired bootstrap), `detection` (COCO-style AP, also from mask IoUs), `segmentation` (confusion, IoU, Dice, mask IoU, area purity) |
| `wsc.quality_control` | `purity` (stream membership, count purity per window, alert rule, comparison), `filtering` (score thresholds, cross-class duplicates), `tracker` (IoU tracker; the expected position of a track is its last box, its box moved by its own velocity, or its box moved by the belt's shift, one shift per frame estimated from the boxes of two frames, Q-02) |
| `wsc.app` | `pipeline` (detector, forecaster, stream monitor, drawing), `__main__` (modes, Tkinter live view) |
| `wsc.explain` (2026-11-17) | `gradcam` (Grad-CAM on a chosen stage, the classifiers the stage `classify` selected, heatmap scaling, enlarging, overlay, top-fraction masks) |
| `wsc.dashboard` (2026-11-17) | `session` (the chain in a worker thread; per-frame columns, alert and forecast events, KPIs, lines and columns for the page; saving and reading back a run), `server` (HTTP on 127.0.0.1 with host, origin and path checks; JSON, frames, exports), `report` (the PDF report of a saved run), `explain` (crops cut as in `prepare`, the case store, Grad-CAM on demand), `static/` (the page: HTML, CSS, JavaScript, no external files) |

One design point changed while building: the live window of the application uses Tkinter from the
standard library, because the installed OpenCV build is headless (section 1.3); no download was needed.

### 4.2 Repository layout

```text
WasteSortingController/
  setup.bat  train.bat  run.bat  dashboard.bat  test.bat  gui.bat  package.bat   batch entry points (section 5)
  requirements.txt                              pinned Python packages
  configs/          one YAML file per stage, streams.yaml, acceptance.yaml
  wsc/              the project's Python package (section 4.1)
  tools/            run_<stage>.py and plot_<stage>.py per stage; audit, preparation, probe, dashboard
  tests/            unittest modules (unit tests and artifact tests)
  scripts/          env.bat, used by every batch file
  data/             processed/ (generated, not in Git) and splits/ (frame lists, in Git)
  models/           selected.json per stage (in Git) and trained weights (not in Git)
  experiments/      one folder or file per training run: configuration and metrics per epoch
  reports/          one folder per stage (report, results.json, figures) and dashboard.html
  docs/             DESIGN, DATASET_CARD, MODEL_CARD, USER_GUIDE, REPORT, EXPERIMENT_LOG, ROADMAP, figures/
  demo/             the demo scene as a video (not in Git) and its ground-truth counts
  gui/              the graphical front end: Tauri (Rust, src-tauri/) and its page (ui/); gui/README.md
  outputs/          what run.bat and the live dashboard write (not in Git)
```

### 4.3 Conventions

- One YAML config per run; the config is copied into the run folder, so any result can be reproduced.
- One seed per run, applied to Python, NumPy and PyTorch (CPU and CUDA).
- Structured log lines to console and to `experiments/<run>/train.log`; metrics to `metrics.csv`.
- A failure returns a non-zero exit code; the batch pipeline stops at the first failed stage.
- Metrics are computed by `wsc.evaluation` and written to CSV and JSON. Plotting scripts only read
  those files; they never compute a metric.
- Plain scripts and modules, no notebooks: every result must be reproducible from a batch file.

---

## 5. Automation: everything through batch files

| File | Purpose |
|---|---|
| `setup.bat` | Environment check: Python, packages, GPU, datasets, disk space. `setup.bat install` installs the pinned packages first. Safe to rerun. |
| `test.bat` | Runs every unit test and artifact test. Artifact tests of a stage are skipped, with a message, until the stage has run. |
| `train.bat` | Runs the 16 pipeline stages in order: `audit`, `prepare`, `fundamentals`, `learning`, `classify`, `detect`, `segment`, `lstm`, `qc`, `vae`, `evaluate`, `robustness`, `explain`, `openset`, `active`, `dashboard`. No argument: every stage not yet finished. `train.bat STAGE` runs one; `--force` repeats finished stages; `status` lists them. Each finished stage leaves a marker in `reports/.stages/`, so an interrupted run resumes where it stopped, and it halts at the first failure (including crashes, which return negative exit codes). Optional stages, run only when named: `smoke` (every stage on a small subset, about 15 minutes) and `probe` (GPU feasibility, 25 minutes). |
| `run.bat` | Starts the application: a menu, or the modes `demo`, `video`, `image`, `camera` directly (`docs/USER_GUIDE.md`). |
| `package.bat` | Builds the submission zip (`dist/`): every tracked file, the Git history, every trained weight file, the demo video and the built GUI, with a manifest; refuses to run with uncommitted changes. |
| `gui.bat` | Starts the graphical front end (`gui/`, a Tauri app); builds it first with `cargo` if it is missing. It runs the same Python application as `run.bat` and shows its results. |

There is no build step: the project is pure Python.

Each training stage resumes inside itself: an interrupted run continues from its last finished
epoch, and finished runs are not trained again. Before a long run, its smoke pass, the heaviest real
batch and the first full-data epochs are tried (`PROJECT_PROGRESS.md`, problems 18 and 20).

Two practical details found while building the runner:
- The project path contains parentheses, which break naive batch `if ( ... )` blocks. The scripts
  avoid expanding paths inside blocks.
- Batch files must have Windows line endings; `.gitattributes` enforces this.
- A batch file must not be edited while it runs: `cmd` reads it incrementally and resumes at the
  wrong line. (This happened once during the assessment and restarted the probe.)

---

## 6. Data preparation (stage `prepare`, implemented)

`tools/prepare_data.py`, settings in `configs/prepare.yaml`. Counts of the full run:
`reports/prepare/PREPARE_REPORT.md`. The stage takes about 100 seconds and writes 2.1 GB.

1. Reads `configs/datasets.yaml`; never writes into the raw folders.
2. Applies the dataset-card decisions as rules, and stops if the outcome differs from the counts
   the audit predicted: drops the 115 SortWaste training frames that share an object with val or
   test, the three ZeroWaste-f frames listed in two splits and the two `-2` second copies;
   recomputes ZeroWaste-f boxes from the polygons.
3. Writes resized frames (960x540 JPEG, quality 92: an exact halving) and, for ZeroWaste-f,
   nearest-neighbour-resized semantic masks. Decoding a 1080p PNG costs tens of milliseconds;
   training from the PNGs would starve the GPU.
4. Writes one cleaned COCO-style JSON per split (`data/processed/<dataset>/<split>.json`): class
   indices from 0, boxes in pixels of the resized frame, track id and keyframe flag (SortWaste),
   scaled polygons (ZeroWaste-f), and the video, frame and scene of every image.
5. Cuts object crops for classification and the VAE: a square window around the box with a 10%
   margin, stored as 128x128 RGB, at most four per object, taken at evenly spaced moments of its
   track. One `uint8` array per split plus an index CSV with class, track, frame and box.
6. Writes the per-frame stream table for the LSTM (`stream_frames.csv`): objects per class and newly
   appearing objects per class, frame by frame, grouped into the 28 scenes.
7. Writes `data/splits/*.txt` (frames kept, frames dropped with the reason) and a manifest with every
   count and the seed.
8. Draws check sheets from the *processed* files (labels over resized frames, masks, crops) for
   visual verification.

`tests/test_prepared_data.py` re-derives the important properties from the files on disk: no frame
and no object in two splits; boxes equal the raw boxes after scaling back; stored frames equal the
resized raw frames; masks agree with the scaled polygons; stored crops are bit-identical to a fresh
cut from the raw frame; the stream table matches the annotations.

Normalisation (ImageNet mean and standard deviation, required by the pretrained backbones) and
augmentation happen at load time in `wsc.data`, on training data only.

---

## 7. Quality-control definitions

The user picks a **target stream** (`configs/streams.yaml`; mapping in dataset card 5.6).
A detection whose class is outside the target stream and whose confidence passes the threshold is a
**potential contaminant**.

| Quantity | Definition | Reference used for evaluation |
|---|---|---|
| Count purity | target objects / all objects, over a frame or, with the tracker, over unique objects in a time window | the same formula on ground-truth annotations (track ids on SortWaste) |
| Area purity | target mask area / all object mask area. On the ZeroWaste-f paper line: 1 − contaminant pixels / all pixels | the same formula on ground-truth masks |
| Contamination alert | contaminant share of a window above a configurable threshold | the same rule on ground truth |
| Unique-object count | objects counted once by the tracker | number of ground-truth tracks in the scene |

Three things with the same name are kept apart in every output:
**count purity** and **area purity** are image-based proxies; **mass purity**, the figure a recycling
contract is written on, cannot be measured from these datasets and is never reported.
The system reports the apparent material of an object. It does not decide recyclability, which also
depends on contamination, local rules and markets.

The **sustainability impact** on the live dashboard (added 2026-11-18, REPORT 7.4) follows the same rule:
it is a low-high range from objects counted x an assumed mass per item x a published saving per tonne
(`configs/impact.yaml`), labelled as an estimate everywhere it appears, never a measured mass.

An object flagged **unknown, inspect** (stage `openset`) is a prompt for the operator and nothing else: it
stays in the counts and the purity, under the detector's class.

There are no human-labelled contamination events in either dataset. The contamination module is
therefore rule-based, and it is evaluated as (a) detection precision and recall restricted to
non-target classes and (b) agreement of the alert with the same rule applied to ground truth.

---

## 8. Evaluation and acceptance

| Area | Metrics | Computed by |
|---|---|---|
| Classification | accuracy, per-class precision and recall, macro-F1, confusion matrix | `wsc.evaluation` |
| Detection | mAP@0.5, mAP@0.5:0.95, per-class AP, precision and recall | `wsc.evaluation`, cross-checked once against pycocotools |
| Segmentation | mask AP, mIoU, per-class IoU, Dice | `wsc.evaluation` |
| Quality control | purity error in percentage points, contaminant precision and recall, false alerts per minute, counting error | `wsc.evaluation` |
| Temporal | MAE and RMSE of forecast composition, F1 of rule-derived alert events | `wsc.evaluation` |
| Performance | end-to-end FPS, latency percentiles, peak GPU and CPU memory, model size, FP32 vs FP16, GPU vs CPU | `wsc.evaluation` |
| Robustness | change in mAP and macro-F1 under brightness, blur, noise, compression; cross-dataset with the coarse taxonomy | `wsc.evaluation.robustness` + `tools/run_robustness.py` |

**Provisional acceptance targets.** They translate the use case into numbers; they are set before
any training and will be revisited once the first baselines exist. None is a result.

| Stakeholder need | Measure | Provisional target | Basis |
|---|---|---|---|
| Find the objects on the belt | mAP@0.5, SortWaste test | at least 0.45 | published baselines on this test set: 0.57 to 0.59 mAP@0.5 with larger models (Faster R-CNN, RetinaNet, YOLOv11) |
| Name the material | macro-F1 on crops | at least 0.15 above the MLP baseline: **0.40**, now that the baseline is measured at 0.252 | relative target; no published reference |
| Outline the objects | mIoU, ZeroWaste-f test | set after the first run | no verified reference at hand |
| Purity reading an operator can use | count-purity MAE per 5 s window | 8 percentage points or less | design choice |
| Keep up with the belt | end-to-end FPS on this laptop GPU | 15 or more | footage is 5 fps; network-only probe gives 55 to 100 |
| Run on a 4 GB GPU | peak GPU memory at inference | 1.5 GB or less | hardware limit |

The final report ends with an evidence-based go / no-go recommendation built from these rows.

---

## 9. Gaps and preparation needed

### Can start immediately (no missing data)
- All fundamentals: neurons, MLP, optimizers, SVD, tensor maths, learning rules (weeks 2 and 3).
- Data preparation, classification, detection on both datasets, segmentation on ZeroWaste-f.
- LSTM on SortWaste scenes (real temporal order and track ids exist).
- VAE on object crops.
- Rule-based contamination and purity, evaluated against ground-truth-derived references.

### Needs preparation first
| Item | What is needed |
|---|---|
| Transfer learning | download of two ImageNet weight files (about 95 MB) |
| Video mode demo | assemble SortWaste test frames into an `.mp4` (planned tool), or download the authors' original videos (size unknown; only with permission) |
| Live-camera demo | works technically; the models were trained on two industrial belts, so on desk objects under a webcam the predictions will mostly be wrong. The demo should show this honestly or use printed/replayed belt footage |

### Cannot be done with the data on disk
- Glass stream; segmentation on SortWaste; mass-based purity; human-validated contamination events
  (dataset card 4.7).
- Broad claims about temporal behaviour: two videos from one facility.

### Open questions for the student
1. Is this an individual project or a team? (The contribution record depends on it.) *Answered
   2026-11-16: individual.*
2. What is the submission date? (The roadmap dates are indicative.) *Answered 2026-11-16: 2026-11-21.*
3. May the redundant archives (22 GB) be deleted?
4. SortWaste has no stated licence: is the repository going to be public? If so, the sample sheet
   with SortWaste frames should be removed, or the authors asked.
