# Waste Sorting and Recycling Quality Controller: Technical Report

Project 07 of the Deep Learning project compendium (CSAI3027P), circular-economy domain.

Author: *[student name and roll number]* · Individual project · Submitted 2026-11-21 · Status:
**complete draft of 2026-11-16, for the author's review** · Repository state described: commit
`f2b881a` and later.

Every number in this report is copied from a file a pipeline stage wrote; the file or the
experiment-log entry (`docs/EXPERIMENT_LOG.md`, IDs such as D-01) is named next to it. Model
choices were made on validation data; the test split was scored once, afterwards.

## Summary

**What was built.** A quality controller for a waste-sorting belt. One camera above the belt; for every
frame the system finds each object and names its apparent material, counts each object once as the
belt carries it past, reports the count purity of a chosen target stream over the last 5 seconds,
raises a contamination alert when contaminants pass 35% of the objects, and forecasts the next 2
seconds. It is written in Python (PyTorch for the deep models, NumPy for the from-scratch
fundamentals; a deviation from the compendium's C, C++ or Java, section 1.6), trained and run on one
laptop with a 4 GB GPU, and operated entirely through batch files.

**Data.** SortWaste (two videos of a Portuguese sorting plant, 8 material classes, objects followed by
track ids) and ZeroWaste-f (a second plant, with polygon masks). An audit before any modelling found
that SortWaste's official splits shared 140 objects; the 115 training frames that showed them were
removed (chapter 2).

**Models** (all defined, trained and evaluated by the project's own code):

| Component | Result on the test split |
|---|---|
| From-scratch MLP, backpropagation, optimizers, SVD, learning rules (NumPy) | gradients agree with finite differences to 2.1e-10 over 17,096 parameters; baseline macro-F1 0.252 |
| Material classification, 4 CNNs | GoogLeNet fine-tuned from ImageNet **0.655** macro-F1 (+0.404 over the baseline); transfer learning worth +0.137 |
| Detection, YOLO-style against RetinaNet, both on ResNet-18 | WasteYOLO-R18 **0.455** mAP@0.5 (target 0.45), RetinaNet-R18 0.438 |
| Instance and semantic segmentation (multi-task network) | mask mAP@0.5 0.418, mIoU 0.367 |
| Stream monitor (LSTM against tanh RNN and baselines) | both learned models beat persistence; on detector output the LSTM's purity error is 7.12 points against 8.27 |
| Conditional VAE for the rare classes | samples recognised only at chance; a control showed they add nothing to the classifier |

**The whole system.** 44.2 frames per second on the laptop GPU (the camera gives 5) in 110 MiB of GPU
memory; purity error 4.99 points per 5 s window (target 8); every due contamination alert raised (4
of 4) but about 2.6 false alerts per minute of footage. A tracker that estimates the belt's shift
from the boxes, built after the first tracker was found to lose objects that move 60 px per frame,
counts 867 of 866 annotated objects and 713 of 839 test objects from detections. Metal, a key
contaminant, is counted once in 16: the detector misses it or takes it for a carton.

**Robustness.** Blur is the largest risk (mAP 0.455 to 0.179 at sigma 3); on another plant the
detector does not transfer (coarse mAP 0.323 to 0.057).

**Added on the student's request of 2026-11-18.** (1) A **sustainability impact estimate** on the
live dashboard: recovered material, CO2e and energy saved, as ranges from assumed item masses and the
published EPA WARM factors, labelled an estimate because the camera weighs nothing (section 7.4).
(2) An **unknown-object check** that flags objects unlike the training crops for inspection, flag only
(section 9.6, O-01). A feature-space distance (kNN) beats low confidence on held-out SortWaste classes
(mean test AUROC 0.679 against 0.641) and wrongly flags 3.2% of known objects, but it is weak: on TACO
photos most of its separation is the change of background (0.765 for known objects against 0.809 for
unknown ones), and the detector boxes almost no litter on the ground. (3) **Active learning**: the
detector's uncertain detections are queued for an operator on a Review page (section 7.5, A-01). Half
of them are misclassified, so the queue finds the weak spots, but with the operator simulated by the
annotations, 704 corrected crops did not measurably improve the crop classifier (-0.002 and +0.003
macro-F1, intervals include zero); the model that would profit is the detector, which needs corrected
boxes.

**Recommendation** (chapter 11). **No-go** for autonomous use: grading or pricing bales, stopping a
line, reporting purity to a buyer. **Go** for a supervised pilot at one plant, as an aid that tells an
operator when to take a manual sample, after retraining on that plant's own footage and with alerts
checked against human-labelled contamination events.

**How the evidence was produced.** Every model and setting was chosen on validation data, under a
decision rule written down before its run; the test split was scored once, afterwards. 366 tests,
run by `test.bat`, include artifact tests that re-derive every choice and every stated result from
the stored numbers. Results that did not hold, and first claims that had to be corrected, are
reported with the rest.

## Contents

| Chapter | Rubric criterion (weight) | Requirements (`REQUIREMENTS_TRACEABILITY.md`) | State |
|---|---|---|---|
| Summary | all | | written |
| 1. Problem, stakeholders and acceptance tests | problem framing and dataset governance (10%) | P1 | written |
| 2. Data and its governance | problem framing and dataset governance (10%) | P2, CT8a-e | written |
| 3. Neural-network fundamentals and tensor mathematics | fundamentals and tensor mathematics (20%) | CT1, CT2, U1, U2 | written |
| 4. Optimization, learning rules and controlled experiments | optimization, learning rules, regularization, rigor (15%) | CT3, CT4, U1.4, U3 | written |
| 5. Vision: classification, detection, segmentation | CNN classification, segmentation and detection (20%) | CT5, CT6a-e, U3.8, U4, P7b | written |
| 6. Sequence and generative models | RNN/LSTM plus VAE/GAN (15%) | CT7a-b, U5.1-U5.2, P9a-b | written |
| 7. The quality controller and the application | software engineering, testing, performance, usability (10%) | P7a, CT9e | written |
| 8. Evaluation of the whole system | software engineering, testing, performance, usability (10%) | P10a, CT9g | written |
| 9. Robustness and error analysis | report, reproducibility, responsible use (10%) | P10b, CT8f | written |
| 10. Responsible use and limits | report, reproducibility, responsible use (10%) | P10c | written |
| 11. Deployment recommendation (go / no-go) | industry readiness (acceptance criterion) | MA4 | written |
| 12. Alternatives not built: GANs, transformers, C/C++ libraries | breadth (Unit V) | U5.3, U5.4 | written |
| 13. Engineering and reproducibility | software engineering; reproducibility | CT9a-d, CT9f, S1-S4 | written |

---

## 1. Problem, stakeholders and acceptance tests

### 1.1 The use case

A sorting plant separates mixed packaging waste on conveyor belts into material streams: plastics,
liquid-food cartons, metal, cardboard. A sorted stream is sold on its purity, and contamination lowers
its price or gets a bale rejected. Purity is usually checked by people taking samples, after the
material has already passed.

The controller built here watches the belt through one camera mounted above it and reports, while the
belt runs:

- every object it sees, with its apparent material, and each object counted once as it passes;
- the **count purity** of a chosen target stream over the last 5 seconds: objects of the stream
  divided by all objects;
- a **contamination alert** when the share of non-target objects in that window is above a set
  limit (35% for the plastic stream, `configs/streams.yaml`);
- a forecast of the purity of the next 2 seconds (an LSTM).

The footage that defines the problem is SortWaste: the mixed packaging belt of a
mechanical-biological treatment plant in Portugal, filmed from about 1 m above at 5 frames per second
(dataset card, section 2). Its target stream here is **plastic** (PET, HDPE, flexible and rigid
plastics, PET oil containers); cartons, metal and cardboard are the contaminants. A second plant,
ZeroWaste-f, provides polygon masks for segmentation and a test of how the detector transfers to an
unseen line (chapter 9).

### 1.2 Stakeholders and their needs

| Stakeholder | Needs | How the system answers |
|---|---|---|
| Line operator | a live reading of what is on the belt and an alert that is worth reacting to | the application window: boxes and labels, purity bar, forecast, red alert banner (chapter 7) |
| Quality manager | a record of composition and purity over a shift | per-frame and per-detection CSV files and a summary (objects counted per class, purity) written by every run of `run.bat` |
| Plant engineer | something that runs on hardware already available, offline, started by one command | trained and run on one laptop with a 4 GB GPU; `train.bat`, `run.bat`, `test.bat` (chapter 13) |
| Buyer of the sorted material | **mass** purity, the figure contracts are written on | not measurable from images; never reported (section 1.5) |

### 1.3 Requirements as measures, and the acceptance tests

The targets were set before any model was trained (`docs/DESIGN.md` section 8); the measured values
are from the test split, scored once after every choice was made on validation.

| Need | Measure | Target (set before training) | Measured on test | Met | Evidence |
|---|---|---|---|---|---|
| Find the objects on the belt | detection mAP@0.5, SortWaste | at least 0.45 | **0.455** (WasteYOLO-R18) | yes, narrowly | D-01, `reports/detect/` |
| Name the material | macro-F1 over 8 classes on object crops | at least 0.40 (the from-scratch MLP baseline 0.252 plus 0.15) | **0.655** (GoogLeNet, fine-tuned) | yes | C-01 to C-04, `reports/classify/` |
| Outline the objects | mIoU over 4 classes, ZeroWaste-f | none set before the run | 0.367 (becomes the reference) | n/a | S-01, `reports/segment/` |
| A purity reading an operator can use | mean absolute error of count purity per 5 s window | 8 percentage points or less | **4.99** points | yes | Q-02, `reports/qc/` |
| Keep up with the belt | frames per second of the whole application chain | 15 or more (the footage is 5) | **44.2** (laptop GPU, float32); 8.1 on the CPU | yes on the GPU | E-01, `reports/benchmarks/` |
| Run on a 4 GB GPU | peak GPU memory at inference | 1.5 GB or less | **110 MiB** | yes | E-01 |

Two measures were added during the project, without a target fixed in advance, because the
controller's purpose depends on them:

| Measure | Measured on test | Evidence |
|---|---|---|
| Contamination alerts, 5 s windows (28 windows, 4 due) | all 4 due alerts raised, 6 false ones | Q-02 |
| Objects counted once each (839 annotated) | 713 counted (-15%), 22 counted twice | Q-02 |

Reading: every target is met, the detection target only just. The SortWaste authors report baselines
of 0.57 to 0.59 mAP@0.5 with larger detectors (recorded at the design stage, `docs/DESIGN.md`
section 8; the figure is to be checked against their paper before submission). The alerts are reliable
in one direction only: no due alert was missed, but more than half of the raised alerts were false.
Chapter 11 weighs these numbers into a recommendation.

**How the acceptance tests are run.** Each target is a test in code: the stage that produces the
number writes it to `reports/<stage>/results.json`, and an artifact test in `tests/` re-derives every
choice and every "met / not met" statement from the stored numbers (`test.bat`, 366 tests). A caveat
on independence: 13 of the 839 SortWaste test objects also appear in the validation split, because
the published validation and test splits are kept as they are (section 2.3).

### 1.4 Deployment constraints

| Constraint | Value | Consequence for the design |
|---|---|---|
| Training and inference hardware | one laptop: NVIDIA RTX 3050 Laptop GPU with **4 GB**, AMD Ryzen 5 5600H (6 cores), 15.35 GB RAM, Windows 11 | mixed precision for every detector; model and batch sizes chosen from a measured GPU probe (`reports/hardware/`); one GPU job at a time |
| Frame rate of the footage | 5 frames per second | the belt moves an object about 60 px (of 960) between frames, which shaped the tracker (chapter 7) |
| Operation | offline, no cloud service, no hand-typed commands | every step runs from a batch file: `setup.bat`, `train.bat`, `run.bat`, `test.bat` |
| Data | the two downloaded datasets only, read-only; no further large downloads without permission | the only download added was the ImageNet weights for two backbones (95 MB) |

### 1.5 What the system does not claim

- **Count purity is not mass purity.** Count purity (and area purity on ZeroWaste-f) are proxies
  computed from images. Mass purity cannot be measured from these datasets and is never reported.
- **Apparent material, not recyclability.** The labels are annotators' visual judgements; whether an
  object can be recycled also depends on dirt, local rules and markets.
- **Contamination is a rule, not a learned event.** Neither dataset has human-labelled contamination
  events. An alert is a rule over the detected classes, and its reference is the same rule applied to
  the annotations.
- **No glass stream.** Neither dataset has a glass class; it is not offered.
- **Narrow evidence base.** SortWaste is two videos from one plant (28 scenes of 40 s); ZeroWaste-f
  is a second plant. Nothing is claimed about other belts, cameras or lighting beyond the robustness
  tests of chapter 9.

### 1.6 Deviation from the compendium: Python

The compendium asks for an implementation in C, C++ or Java. This project is written in Python 3.11
(PyTorch for the deep models, NumPy for the from-scratch fundamentals), on the student's statement of
2026-11-13 that Python is permitted (`REQUIREMENTS_TRACEABILITY.md`, row L1). The two compendium rules
behind the language requirement are kept by construction: the fundamentals packages use NumPy only
and a unit test fails if they import PyTorch; every deep model is defined, trained and evaluated by
code in this repository, with no pretrained detector or external training framework wrapped.
Chapter 12 compares the C++ libraries the compendium names with the Python stack used.

---

## 2. Data and its governance

### 2.1 The datasets

| | ZeroWaste-f | SortWaste |
|---|---|---|
| Source | Bashkirova et al., CVPR 2022; Zenodo, DOI 10.5281/zenodo.6412647 (v1.2.1) | Inácio, Proença, Neves, arXiv:2601.02299 (WACV 2026 workshop); sortwaste.di.ubi.pt |
| Images | 4,503 frames, 1920x1080, from 12 conveyor videos | 5,261 consecutive frames, 1920x1080, 5 fps, from 2 videos |
| Annotation | box, instance polygon and semantic mask per object | box per object, with a track id that follows the object across frames |
| Classes | 4: `cardboard`, `soft_plastic`, `rigid_plastic`, `metal` | 8: `pead`, `ecal`, `pet`, `mixed_plastic_soft`, `mixed_plastic_rigid`, `cardboard`, `metal`, `pet_oleo` |
| Used for | segmentation; cross-plant robustness test | classification (object crops), detection, stream monitoring, counting, the VAE |

The brief expected RealWaste, an image-classification dataset; the folder holds SortWaste instead
(dataset card 1.1). With no classification dataset on disk, classification is done on object crops
cut from the annotated SortWaste boxes, with the annotation's own labels. In exchange, SortWaste
brings real temporal data: consecutive frames with track ids, which the LSTM and the object counter
need.

Both datasets are imbalanced. In SortWaste the largest class has 21 times the boxes of the smallest;
the test split holds only **16 `metal`, 14 `cardboard` and 9 `pet_oleo` objects**, so scores for those
classes move by several points with a single object. In ZeroWaste-f, `cardboard` has 46 times the
training objects of `metal`.

### 2.2 Provenance, licences and ethics

- **ZeroWaste-f**: the dataset project's README says CC BY-NC 4.0, the Zenodo record this copy came
  from says CC BY 4.0. This project follows the stricter one: attribution, non-commercial use.
- **SortWaste**: no licence is stated for the data (the paper itself is CC BY 4.0; the data is
  described as "publicly available"). The project uses it for coursework with citation and does not
  redistribute it: neither dataset is in the repository; only statistics, figures and a few sample
  frames in `reports/` are. If the repository is made public, the SortWaste sample frames should be
  removed or the authors asked first.
- **Personal data**: no people or faces were seen in the sampled frames, but waste can carry printed
  personal information, so frames are not published beyond the sample sheets.
- **Labels are judgements**: annotators labelled the apparent material; the system inherits their
  errors (two ZeroWaste-f frames were annotated twice, with 10 against 12 and 9 against 4 objects;
  section 2.3).

### 2.3 What the audit found, and what was decided

`tools/dataset_audit.py` (stage `audit`) measured both datasets before any model was designed
(`reports/dataset_audit/`); the decisions are in `docs/DATASET_CARD.md` section 4 and were applied
by the preparation stage.

| Finding | Consequence and decision |
|---|---|
| SortWaste's 87,525 boxes are only 5,511 physical objects (each followed for a median of 16 frames) | the object, not the box, is the unit: at most 4 crops per object for classification; confidence intervals bootstrapped over objects; counts compared with the number of tracks |
| 41% of SortWaste boxes are interpolated between hand-drawn keyframes | strict-IoU mAP is capped by label precision; mAP@0.5 is the headline detection measure |
| 140 SortWaste objects appear in two official splits (6.9% of validation and 8.1% of test objects were also seen in training) | the 115 training frames (3.1%) that show such an object were removed; validation and test stay as published, so results remain comparable. 13 objects remain shared between validation and test, which is stated wherever test results appear |
| 3 ZeroWaste-f frames sit in two splits; 2 more are second copies inside training, annotated again differently | each frame is used once (3 training and 2 validation frames dropped); the double annotations are kept as evidence of label noise |
| 194 ZeroWaste-f boxes disagree with their polygons (IoU below 0.9, mostly at the image border) | boxes are recomputed from the polygons, which agree with the semantic masks on 99.8% of pixels |
| `pead` is 27% of SortWaste training boxes but 38% of validation boxes | validation is a noisy guide; early stopping uses patience, and class weighting is studied (C-04) |

### 2.4 The prepared data

`tools/prepare_data.py` (stage `prepare`, `configs/prepare.yaml`, 100 s) writes everything the models
read; the raw folders are never modified (`reports/prepare/PREPARE_REPORT.md`).

| Prepared set | Train / validation / test |
|---|---|
| ZeroWaste-f frames (960x540) | 2,999 / 570 / 929 |
| SortWaste frames (960x540) | 3,590 / 780 / 776 |
| SortWaste object crops (128x128, at most 4 per object) | 15,225 / 3,384 / 3,314 crops of 3,824 / 854 / 839 objects |
| SortWaste stream table (objects per class and new objects per class, per frame) | 28 scenes: 20 / 4 / 4 (5,146 frames) |

The crops are cut as squares around the annotated box with a 10% margin, at the midpoints of four
equal parts of each object's track, so an object entering or leaving the picture is not used. The
stream table drives the LSTM; its windows never cross a scene boundary, so the official split also
separates the sequences.

**Checks.** The preparation code has round-trip unit tests (boxes, frames, masks and crops against the
raw data), and `tests/test_prepared_data.py` fails if any frame or any object is shared between the
training split and validation or test. Seed for every sampling decision: `20261112`.

### 2.5 What the data cannot support

| Wanted | Missing | Consequence |
|---|---|---|
| Glass stream | no glass class | not offered |
| Segmentation of the SortWaste belt | boxes only | segmentation is trained and evaluated on ZeroWaste-f |
| Mass purity | no weights or bale composition | count and area purity only, named as proxies |
| Contamination events | no human labels | a rule over detected classes, checked against the same rule on the annotations |
| Image-level classification | no classification dataset | object crops from the annotated boxes |
| Broad temporal claims | two videos from one plant | the LSTM is shown to forecast this belt, nothing wider |

---

## 3. Neural-network fundamentals and tensor mathematics

### 3.1 Built from scratch, and how that is enforced

The fundamentals live in three packages that use **NumPy only**: `wsc/fundamentals/` (neurons, dense
layers, MLP, losses, backpropagation, optimizers, gradient checker), `wsc/tensor_math/` (tensor
sandbox, a reverse-mode expression graph, SVD) and `wsc/learning_rules/` (chapter 4).
`tests/test_from_scratch_rule.py` scans their source and fails if any of them imports PyTorch, so the
compendium's rule against delegating the computation to a high-level library is checked by the test
suite on every run. Everything in this chapter ran on the CPU (`train.bat fundamentals`, about 6
minutes; `reports/fundamentals/FUNDAMENTALS_REPORT.md`, experiment log F-01 to F-03).

### 3.2 Neurons, and why one is not enough

A McCulloch-Pitts neuron with hand-set weights computes AND, OR, NAND, NOR and NOT. A search over
4,913 combinations of two weights and a threshold (each from -4 to 4 in steps of 0.5) finds 84
neurons that compute AND, 204 for OR, and **none for XOR**: no single threshold unit separates XOR's
two classes with one line. Three neurons in two layers, AND(OR(a, b), NAND(a, b)), compute it.

The same holds for a trained sigmoid neuron: it learns AND and OR (loss 0.0087 and 0.0046) but ends at
loss 0.6931 on XOR, which is log 2: it answers 0.5 for every input. A 2-4-2 network with tanh hidden
units (22 parameters) reaches loss 0.0001 and solves it. On the two-moons toy problem the neuron
reaches 90.0% held-out accuracy and a 2-16-16-2 MLP 97.0%.

![Decision boundaries of a sigmoid neuron and an MLP](../reports/fundamentals/neuron_decision_boundaries.png)

### 3.3 The MLP and backpropagation, checked numerically

`wsc/fundamentals/mlp.py` holds dense layers, step, sigmoid, tanh and ReLU activations, squared-error,
cross-entropy and class-weighted cross-entropy losses, weight decay, and backpropagation written out
layer by layer. Every gradient is compared with central finite differences over **every** parameter;
the test requires a relative error below 1e-6.

| Network and loss | Parameters checked | Largest relative error |
|---|---|---|
| 5-7-6-4, sigmoid / tanh / ReLU, cross-entropy | 118 each | 1.3e-09 / 1.2e-10 / 1.7e-10 |
| 5-8-4, tanh, weighted cross-entropy and weight decay | 84 | 1.0e-10 |
| 5-6-2, tanh, squared error | 50 | 6.6e-11 |
| 64-128-64-8, ReLU, the baseline network on 16 real crops, weighted loss and weight decay | 17,096 | **2.1e-10** |

The step size matters: the error is smallest at 1e-5; larger steps suffer from truncation, smaller
ones from rounding (figure below). An independent route agrees as well: the expression graph of
`wsc/tensor_math/autodiff.py` (21 nodes for the same network and loss) gives the same gradient as the
hand-written backpropagation to within 2.8e-17.

The first version of the check failed: an element-wise relative error punishes rounding noise on
tiny gradient entries. The check now compares whole arrays by their norms (problem 6 of
`PROJECT_PROGRESS.md`).

![Gradient-check error against the finite-difference step](../reports/fundamentals/gradient_check_epsilon.png)

### 3.4 Tensor mathematics

`wsc/tensor_math/sandbox.py` works through 12 examples on real object crops: tensor creation,
reshaping, broadcasting, inner, outer and matrix products, and reductions. Each example checks itself
against an explicit Python loop (`reports/fundamentals/tensor_sandbox.md`). `autodiff.py` builds
expressions as a graph and computes gradients by reverse-mode accumulation; its gradients equal
finite differences and the hand-written backpropagation (section 3.3).

![Tensor operations on crops](../reports/fundamentals/tensor_operations.png)

### 3.5 Singular value decomposition

A hand-written one-sided Jacobi SVD (`jacobi_svd`) matches LAPACK's singular values on a 32x32 crop
to 6.4e-14 and reconstructs it to 7.2e-15. Its rank-k truncation error equals the error predicted from
the discarded singular values at every rank.

On the whole training set (15,225 crops of 32x32 RGB, 3,072 values each) the spectrum is steep: 7
components hold 50% of the variance, 45 hold 80%, and **64 components keep 83.8%**, compressing each
crop 48-fold. The compression generalises: at 64 components the mean squared reconstruction error is
0.00974 on training crops and 0.01016 on validation crops the SVD never saw. These 64 whitened
components are the input of the baseline classifier.

![Singular-value spectrum of the crops](../reports/fundamentals/svd_spectrum.png)

![Reconstructions at increasing rank](../reports/fundamentals/svd_reconstructions.png)

### 3.6 The baseline classifier

The baseline is an MLP 64-128-64-8 (ReLU, He initialisation, momentum) on the 64 SVD features. Its
learning rate, weight decay and class weighting were chosen on validation from a grid of 24 settings
(F-03); every run keeps its best validation epoch. Test macro-F1 over the 8 classes, per crop, with a
95% interval from resampling whole objects:

| Model | Test macro-F1 | Test accuracy |
|---|---|---|
| majority class (`pead`) | 0.051 (0.047 to 0.056) | 0.258 |
| softmax regression on the same features | 0.215 (0.194 to 0.235) | 0.300 |
| **MLP 64-128-64-8** | **0.252 (0.231 to 0.273)** | 0.358 |

Five seeds of the chosen setting give 0.246 to 0.264 (standard deviation 0.007). The hidden layers are
worth about 0.04 over softmax regression. The rare classes are barely recognised (F1 0.075 for
`metal`, 0.092 for `cardboard`, 0.072 for `pet_oleo`). This baseline fixed the classification target of
chapter 1: 0.252 + 0.15, rounded to 0.40.

### 3.7 Parameters and hyperparameters

Training changes **17,096 parameters** in the baseline: 64 x 128 + 128, 128 x 64 + 64 and 64 x 8 + 8
weights and biases. The hyperparameters are set outside training. Fixed in advance: the input (64
whitened components), the layer sizes, ReLU, He initialisation, momentum 0.9, batch size 64 and the
seed. Chosen on validation: the learning rate (0.005 of 0.002, 0.005, 0.02), weight decay (0.01 of
0.001, 0.01, 0.03, 0.1), class weighting (balanced of none, balanced) and the training length (epoch
36 of 60). Every run folder in `experiments/` stores both kinds in its `run.json`; the classifiers'
tables are in `reports/classify/` section 3.

---

## 4. Optimization, learning rules and controlled experiments

`train.bat learning` (NumPy, about 1 minute; `reports/learning/LEARNING_REPORT.md`, L-01 to L-10)
and the one-factor experiments of `train.bat classify` (PyTorch; `reports/classify/` section 5,
C-02). Only training and validation data are used in this chapter.

### 4.1 Gradient descent, SGD, momentum and Nesterov

On a ravine, f(w) = (w1² + 50 w2²) / 2, started at (-4, 1.5) with learning rate 0.025 for all four
methods (SGD imitated by gradient noise of standard deviation 1):

| Optimizer | f after 10 steps | after 100 steps | first step with f below 0.01 |
|---|---|---|---|
| gradient descent | 4.82 | 0.051 | never |
| SGD | 4.77 | 0.040 | never |
| momentum (0.9) | 26.7 | 0.0022 | 70 |
| Nesterov (0.9) | 0.85 | 0.0000066 | 31 |

Gradient descent removes the steep direction in a few steps and then crawls along the valley floor.
Momentum moves faster along the floor but swings across the valley first (worse than gradient
descent after 10 steps, 23 times better after 100); Nesterov's look-ahead damps the swinging.

**A setting that failed taught the stability limits.** The first version of this comparison used
curvature 25 and learning rate 0.07; Nesterov diverged (f = 3e42 after 80 steps) while the others
converged. That is the correct behaviour: on a quadratic, the product of learning rate and curvature
must stay below 2 for gradient descent, 2(1 + μ) = 3.8 for momentum and 2(1 + μ)/(1 + 2μ) = 1.36 for
Nesterov (μ = 0.9), and the setting had 1.75. The limits are now code with a unit test
(`wsc/fundamentals/optimizers.py`); at curvature 50 they allow learning rates up to 0.040, 0.076 and
0.027, and the comparison uses 0.025.

On the real task (the baseline MLP, the same initial weights, learning rate 0.005, 30 epochs),
full-batch gradient descent takes one step per epoch and is far behind; the minibatch methods take
238:

| Optimizer | training loss after epoch 1 / 10 / 30 | best validation macro-F1 |
|---|---|---|
| gradient descent (full batch) | 2.938 / 2.755 / 2.541 | 0.101 |
| SGD | 2.155 / 1.853 / 1.709 | 0.228 |
| momentum | 1.904 / 1.491 / 1.361 | 0.260 |
| Nesterov | 1.909 / 1.493 / 1.344 | 0.267 |

![Optimizer paths on the ravine](../reports/learning/optimizer_paths.png)

### 4.2 Activation functions and initialisation

A deep MLP (five hidden layers of 64) was trained for 15 epochs with one thing changed at a time. The
gradient that reaches the first layer shows why some settings cannot learn:

| Change | weight gradient, first against last hidden layer | best validation macro-F1 |
|---|---|---|
| step activation | 0 and 0: only the output layer learns | 0.120 |
| sigmoid | ratio 7.1e-4: the gradient vanishes | 0.069, the majority-class score: it learned nothing |
| tanh | ratio 0.81 | 0.221 |
| ReLU, Xavier initialisation | ratio 0.44 | 0.223 |
| ReLU, all-zero initialisation | 0 and 0: every unit identical | 0.069 |
| ReLU, small normal initialisation | 3.0e-9 and 5.5e-9: the signal dies in the forward pass | 0.069 |
| ReLU, He initialisation | ratio 0.51; output spread 0.80 against Xavier's 0.16 | 0.221 (training macro-F1 0.431 against 0.354: it learns faster) |

![Activation study](../reports/learning/activation_study.png)

### 4.3 Regularisation, augmentation and overfitting

**Weight decay on the baseline MLP** (after 60 epochs):

| Weight decay | training macro-F1 | validation macro-F1 | gap |
|---|---|---|---|
| 0.001 | 0.870 | 0.227 | **0.643**: it memorises the training crops |
| 0.01 (chosen) | 0.515 | 0.260 | 0.255 |
| 0.03 | 0.203 | 0.186 | 0.017: it underfits |
| 0.1 | 0.026 | 0.019 | it stops learning |

**One-factor experiments on WasteCNN** (a 1.2-million-parameter CNN trained from scratch, C-02). Each
run changes one setting of the reference and keeps everything else, the seed included. The reference
trained with three seeds spans 0.477 to 0.496 in validation macro-F1, so only changes larger than
that spread (0.018) are read as effects:

| Change | validation macro-F1 against the reference | train - validation gap (reference 0.039) | reading |
|---|---|---|---|
| batch normalisation off | **-0.180** | -0.002 | the largest effect: the network trains far worse without it |
| no augmentation | -0.033 | **0.573** | it memorises the training crops (training macro-F1 1.000) |
| geometric augmentation only (no colour) | +0.002 | 0.070 | no measurable effect |
| weight decay 0 / 0.005 | -0.032 / -0.047 | 0.039 / 0.025 | the reference value is near the best |
| learning rate 0.01 / 0.2 | -0.051 / -0.020 | 0.022 / 0.033 | both directions are worse |
| dropout 0 / 0.5 | -0.008 / -0.015 | 0.077 / 0.028 | inside the seed spread |
| Xavier instead of He initialisation | -0.014 | 0.038 | inside the seed spread |
| no class weighting | **+0.080** | 0.134 | see below |

![Overfitting and generalisation curves](../reports/classify/overfitting_curves.png)

**Class weighting is a requirement question, not a tuning one.** Without class weighting WasteCNN
scores a higher macro-F1, and C-04 shows where it comes from: unweighted, it finds only 32% of the
validation `metal` crops and 16% of the `cardboard` ones (74% and 41% weighted), while the frequent
classes gain recall. `metal` and `cardboard` are contaminants of the plastic stream, so the student
decided on 2026-11-15 to keep the balanced weighting for the deployed classifiers: catching
contaminants is the controller's purpose. The benchmark of chapter 5 is still selected on macro-F1,
and its WasteCNN entry is the unweighted run.

### 4.4 Tuning protocol

Every setting is chosen on validation and the test split is scored once, afterwards. The baseline
grid was moved once (F-02 to F-03) because both winners sat in a corner of the first grid; the move
was decided from the validation table, but the test scores of F-02 had been seen, which the log
states. From week 4 on, every decision rule was written into the configuration and the experiment
log before its run (Q-01 and Q-02, for example), and the artifact tests re-derive each choice from the
stored validation numbers.

### 4.5 Learning without a teacher, and with one

| Experiment | Setup | Result |
|---|---|---|
| Hebb's rule (L-05) | one linear neuron on the 3,072-value centred crops, 20,000 updates | finds the first principal direction (cosine 0.996 to the SVD's), but the weight length grows to 1.4e29 |
| Oja's rule (L-05) | the same, with Oja's decay term | the same direction (cosine 0.996) at length 1.003; output variance 38.32 against the largest covariance eigenvalue 38.56 |
| Competitive learning (L-06) | 8 winner-take-all units on 6 colour features, no labels | quantisation error 2.83 to 1.35; the clusters carry little information about the classes (normalised mutual information 0.078 on validation, 0.004 with shuffled labels): colour alone does not name the material |
| Perceptron (L-07) | AND and XOR; then `pet` against `pead` on 64 SVD features | AND learned in 4 epochs; XOR and the crop task never converge (2,496 corrections in the last epoch; validation 0.701, below the 0.713 of always answering the larger class) |
| Delta rule (L-07) | the same crop task | validation accuracy 0.777; squared error 0.1847 against the exact least-squares minimum 0.1832 (largest weight difference 0.012) |
| Restricted Boltzmann machine (L-08) | 256 binary visible units (16x16 thresholded crops), 64 hidden, contrastive divergence with 1 Gibbs step | wrong pixels in validation reconstructions fall from 33.2% to 10.9% (always answering the most frequent value: 33.2%); real crops get a free energy 126.4 below scrambled patterns with the same pixel statistics |
| Hopfield memory (L-09) | 256 units, Hebbian storage in one step, recall from 10% flipped units | exact recall up to 16 random patterns but only 4 crop patterns: crop patterns overlap more (0.204 against 0.049), and correlated memories interfere |
| Function approximation (L-10) | MLP 1-32-32-1, tanh, on sin(2πx) + 0.3x with noise 0.1 | error against the true function 0.042, against 0.660 for a straight line; the training loss (0.0055) reaches the noise floor (0.0050) |

**How these rules differ from error-correction learning.** The perceptron, the delta rule and
backpropagation need a teacher: each weight moves in proportion to the error between a target and
the output. Hebb, Oja, competitive learning, contrastive divergence and Hopfield storage use only the
inputs and the units' own activity, so they find structure of the data (a direction of variance,
clusters, probable patterns) whether or not it matches the classes; the cluster scores above show it
mostly does not. Every rule except backpropagation is local: a weight changes using quantities
available at its own connection. Backpropagation sends the error back through the hidden layers,
which is what lets it train them, and it is the rule every deep model of chapters 5 and 6 uses.

![Hebb against Oja](../reports/learning/hebb_oja.png)

---

## 5. Vision: classification, detection and segmentation

Every network in this chapter is defined in this repository (`wsc/models/`) and trained by its own
code (`wsc/train/`) on PyTorch; no detection or segmentation library is used, and torchvision is not
installed. The ImageNet weights of two backbones are the only outside parameters. All training ran on
the laptop's 4 GB GPU with float16 autocast and gradient scaling, augmentation on the GPU, and
selection on validation (stages `classify`, `detect`, `segment`).

### 5.1 Material classification on object crops

**Networks** (`wsc/models/classifiers.py`):

| Network | Input | Parameters | Start |
|---|---|---|---|
| WasteCNN: four stages of two 3x3 convolutions and max-pooling, global average pooling, dropout | 64x64 | 1,175,272 | random |
| ResNet-18 | 128x128 | 11,180,616 | random, or ImageNet weights |
| GoogLeNet (Inception-v1 with batch normalisation, no auxiliary heads) | 128x128 | 5,608,104 | ImageNet weights |

**Were the ImageNet weights loaded correctly?** Every tensor of the released files was matched by
name and shape (11,689,512 values for ResNet-18, 6,624,904 for GoogLeNet). A first check that trusted
confident answers was wrong, because GoogLeNet with random weights is confident too (mean top
probability 1.000). The check that stands (C-03): with ImageNet weights the two independently trained
networks give 8 different crops 5 different answers each and share their top label (within the
other's top five) on 81% of the crops; with random weights, 1 to 2 different answers and 0% agreement.

**Benchmark** (C-01; training: SGD with Nesterov momentum, cosine schedule, label smoothing 0.1,
balanced class weighting; 40 epochs for WasteCNN, 30 for the others, whose learning rate was chosen
on validation from 0.003, 0.01 and 0.03; the best validation epoch kept). Test macro-F1 over the
8 classes, with 95% intervals from resampling whole objects:

| Model | Validation | Test, per crop | Test, per object | Train time |
|---|---|---|---|---|
| **GoogLeNet, ImageNet, fine-tuned (selected)** | **0.648** | **0.655 (0.606 to 0.694)** | 0.698 | 9.2 min |
| ResNet-18, ImageNet, fine-tuned | 0.611 | 0.614 (0.570 to 0.651) | 0.650 | 7.5 min |
| WasteCNN, from scratch (best of its one-factor group: no class weighting) | 0.576 | 0.569 (0.508 to 0.615) | 0.596 | 4.4 min |
| ResNet-18, from scratch | 0.487 | 0.477 (0.436 to 0.511) | 0.491 | 6.9 min |
| baseline MLP on 64 SVD features (chapter 3) | | 0.252 (0.231 to 0.273) | 0.242 | |

Paired differences, both models scored on the same resampled objects in every bootstrap round:
- **Transfer learning**: ResNet-18 from ImageNet minus ResNet-18 from scratch, **+0.137** (+0.103 to
  +0.169). Pre-training matters more than any setting studied in chapter 4.
- **GoogLeNet against ResNet-18**, both fine-tuned: GoogLeNet is better by 0.041 (0.010 to 0.072)
  with half the parameters.
- **Selected model against the baseline**: +0.404 (+0.358 to +0.442), so the target of 0.40 is met
  with a wide margin.

Per class (selected GoogLeNet, test): F1 0.864 `pet`, 0.831 `ecal`, 0.767 `pead`, 0.631 `metal`,
0.616 `mixed_plastic_soft`, 0.600 `pet_oleo`, 0.586 `mixed_plastic_rigid` and 0.348 `cardboard`. The
rare classes are far better than the baseline's (0.075, 0.092, 0.072 for `metal`, `cardboard`,
`pet_oleo`), but `cardboard`, with 53 test crops of 14 objects, stays weak.

![Test macro-F1 with intervals](../reports/classify/benchmark_test_f1.png)

![Confusion matrix of the selected classifier](../reports/classify/confusion_matrix.png)

**Where the classifier sits in the product.** The live application uses the detector's own class
head (section 5.3), which names the material of each box in the same pass that finds it. The
crop classifiers answer the compendium's classification and architecture-benchmark requirements
(CT6a, CT6e) and give the material-recognition ceiling on clean, centred crops: 0.655 macro-F1,
against which the detector's class decisions can be read.

### 5.2 What the convolutions compute, in 2D and 3D

**2D feature maps.** The four stages of the trained WasteCNN turn a crop into 32 maps of 32x32, then
64 of 16x16, 128 of 8x8 and 256 of 4x4; no channel is dead on the crops shown. Fine-tuning ResNet-18
moved its first-stage kernels by 12.0% of their norm and its last-stage kernels by 15.1%: the early,
generic edge and colour filters change least (`reports/classify/` section 6).

![Feature maps of WasteCNN](../reports/classify/feature_maps.png)

**3D convolution over time.** Four hand-set 3x3x3 kernels were run over 8 consecutive frames of a
validation scene (C-03); `conv3d` equals the definition written as a loop to 2.2e-16. A spatial edge
kernel responds 3.8 times more strongly on objects than elsewhere; a temporal-difference kernel,
(frame t+1 - frame t-1) / 2, shows where objects arrived and left (2.3 times); a temporal mean
smears the moving objects along the direction of travel; a moving-edge kernel keeps only the edges
that move. No single frame contains direction or speed of travel; the temporal kernels show both,
which no 2D kernel can. On this belt, though, motion does not single out objects better than edges
do, because everything on the belt moves together. That observation returned in week 7: one shared
motion for every object is exactly what the final tracker exploits (chapter 7).

![3D convolution over consecutive frames](../reports/classify/conv3d.png)

### 5.3 Object detection: WasteYOLO-R18 against RetinaNet-R18

The compendium asks for "YOLO with ResNet/GoogLeNet" and a benchmark of at least two architectures.
Two detectors were built on the same ResNet-18 backbone, so the comparison is between detection
paradigms:

| | WasteYOLO-R18 (main model) | RetinaNet-R18 |
|---|---|---|
| Paradigm | single stage, anchor-free (YOLO family) | single stage, anchor-based |
| Neck | SPPF and a PAN of C2f blocks (P3 to P5) | feature pyramid P3 to P7 |
| Head | decoupled box and class branches; boxes as distributions over 16 bins | 9 anchors per position (46,035 at 640x384); four-layer towers |
| Assignment and losses | task-aligned assignment (top 10 per object); complete-IoU and distribution focal loss for boxes; binary cross-entropy for classes | IoU-threshold assignment; focal loss for classes, smooth-L1 for boxes |
| Parameters | 14,870,680 | 19,916,460 |

Label assignment, losses, decoding, non-maximum suppression and the COCO-style evaluator
(`wsc/evaluation/detection.py`) are the project's own code and are unit-tested on hand-computed
cases. **Before the long runs** both detectors were trained on small subsets (D-00): RetinaNet's class
loss stayed flat for about 120 steps, as a focal loss with a 0.01 prior does, so it was also trained
and evaluated on 32 frames to rule out an encoding bug (loss and mAP moved together; no bug).

**Results** (D-01, D-02; 3,590 training frames, the epoch with the best validation mAP@0.5:0.95 kept):

| Run | Epochs run (kept) | Validation mAP@0.5 | **Test mAP@0.5** | Test mAP@0.75 | Test mAP@0.5:0.95 | Train time |
|---|---|---|---|---|---|---|
| **WasteYOLO-R18 (selected)** | 55 of 100, early stop (30) | 0.454 | **0.455** | 0.383 | 0.332 | 78 min |
| RetinaNet-R18 | 60 of 60 (60) | 0.419 | 0.438 | 0.310 | 0.284 | 167 min |
| WasteYOLO-R18, rerun with a 60-epoch schedule | 60 of 60 (25) | 0.452 | 0.452 | 0.377 | 0.331 | 100 min |

- The two paradigms are close at IoU 0.5; WasteYOLO's boxes are tighter (mAP@0.75 0.383 against
  0.310), it trains in half the time and it runs faster (75 against 29 frames per second for the
  network with decoding, float32).
- **The rerun (D-02)** asked whether the first run's early stop, with the learning rate still at 45%
  of its start, cut off a gain. It did not: with the schedule allowed to finish, validation mAP
  peaked at epoch 25 and then fell while the training loss kept falling.
- **Per class** (test AP@0.5): `pet` 0.764, `pet_oleo` 0.727, `ecal` 0.660, `pead` 0.541,
  `mixed_plastic_rigid` 0.438, `mixed_plastic_soft` 0.279, `metal` 0.198, `cardboard` 0.038. The two
  weakest classes are contaminants of the plastic stream, and they have 16 and 14 test objects; a
  single object moves their AP by several points.
- The target (0.45) is met only just. The SortWaste authors' published baselines with larger
  detectors are higher (0.57 to 0.59, section 1.3); the gap is the price of a model that trains and
  runs on a 4 GB laptop GPU.

![Per-class AP of the detectors](../reports/detect/detect_per_class_ap.png)

![A test frame: annotations and detections](../reports/detect/sample_0008_1882_5.jpg)

### 5.4 Semantic and instance segmentation

Segmentation uses ZeroWaste-f, the dataset with polygons. The detector became a multi-task network
(15,565,105 parameters, 4 classes): a **prototype branch** (32 prototype masks at a quarter of the
input; an object's mask is the sigmoid of its own 32 coefficients times the prototypes, cut to its
box) gives instance masks, and a **semantic head** on the fused pyramid gives a class for every
pixel. One forward pass yields boxes, instance masks and the semantic map.

**A memory failure at full scale** (S-00): the first full run stopped on its first step, out of GPU
memory, because the mask loss copied the image's 32 prototype maps once per positive point (760
positives, 1.6 GiB). The smoke run had too few objects per batch to show it. The loss is now
computed one image at a time and checkpointed (same value and gradients, unit-tested to 1e-10), and
one step on the 16 heaviest real training frames was tried before restarting: 2.3 GB of the 3.1 GB
budget.

**Results** (S-01, test, 929 frames):

| Measure | Value |
|---|---|
| mask mAP@0.5 / mAP@0.5:0.95 | 0.418 / 0.261 |
| box mAP@0.5 | 0.406 |
| mIoU over the 4 classes / with background | 0.367 / 0.474 |
| mean Dice over the 4 classes | 0.508 |
| IoU per class | `soft_plastic` 0.561, `cardboard` 0.547, `metal` 0.208, `rigid_plastic` 0.152 |
| area purity of the cardboard stream, error per frame | mean 12.1 points, median 6.2, 95th percentile 46.7 |

No mIoU target was set before the run, so these numbers are the project's reference. The weak
classes are the same kind as in detection: small, rare objects (`metal`, 63 test objects). Area
purity is skewed: half the frames are within 6.2 points, but frames with a few large objects swing
it by tens of points, because one flat piece of cardboard outweighs many small items.

![Segmentation: per-class IoU and AP](../reports/segment/segment_per_class.png)

### 5.5 What the classifiers look at: Grad-CAM, and a test of it

Added on the student's request (2026-11-17) for the live dashboard, as the stage `explain` (X-01,
`reports/explain/`). **Grad-CAM** weights each feature map of a stage by the mean gradient of a class
score with respect to it, adds the weighted maps and keeps the positive part: a coarse map of where
the network found evidence for that class. It is computed for the two fine-tuned classifiers on two
stages: the last (4 x 4 for a 128 x 128 crop) and the one before it (8 x 8). Both networks end in
global average pooling and one linear layer, so on the last stage Grad-CAM is exactly the class
activation map, and the map before the ReLU adds up to the class score minus its bias; a unit test
checks both on the three architectures and works a two-map network by hand.

**Does the heatmap point at what the network uses?** A heatmap always looks plausible, so it was
tested before it was shown. For every test crop, the 20% of pixels the heatmap of the predicted class
ranks highest were replaced by grey and the probability of that class read again; the control
replaced a region of the same area and shape placed at random. The rule that picks the stage the
dashboard shows first was fixed before the run and applied to the validation crops.

| Classifier | Heatmap of | Probability lost: heatmap region | Random region | Difference (95% interval) |
|---|---|---|---|---|
| ResNet-18 | last stage (shown first) | 0.221 | 0.084 | +0.137 (+0.126 to +0.149) |
| ResNet-18 | stage before | 0.250 | 0.151 | +0.098 (+0.088 to +0.110) |
| GoogLeNet | last stage (shown first) | 0.291 | 0.108 | +0.183 (+0.170 to +0.197) |
| GoogLeNet | stage before | 0.230 | 0.188 | +0.043 (+0.031 to +0.054) |

Every heatmap costs the network more than a random region of the same size, and every interval
excludes zero: the heatmaps point at evidence the networks use. The coarse last-stage maps beat the
finer ones, most clearly for GoogLeNet; finer is not more faithful here. On validation the last
stage won by +0.139 against +0.057, so the dashboard shows it first and offers both.

![Deletion test: probability lost against the share of the crop replaced](../reports/explain/deletion.png)

**What the errors look like.** Among ResNet-18's eight most confident test errors, two are printed
soft-plastic packets taken for cardboard, with the evidence spread over the printed surface; the maps
for the true class of these errors are nearly empty (`reports/explain/gradcam_difficult.png`).

**Limits.** The test compares with chance, not with the best possible explanation; grey patches are
unlike anything in training (the random control shares the flaw, so the difference stands); a map of
4 x 4 values marks a part of the crop, not an edge or a pixel; and a confident error has a confident
heatmap. The heatmaps explain the crop classifiers: the application labels objects with the detector,
so on the belt they are a second opinion, cut from the frame exactly as the training crops were (a
test re-cuts stored crops from their raw frames pixel for pixel).


### 6.1 The stream monitor: forecasting the belt

**Task** (T-01, stage `lstm`, CPU, under 2 minutes). From the last 30 frames (6 s) of a scene, forecast
the class composition of the next 10 frames (2 s); purity and the alert follow from it. Each frame
has 24 features: objects per class, objects appearing for the first time per class, and each class's
share. Windows never cross a scene; train, validation and test have 19, 4 and 4 scenes (2,828, 624 and
620 overlapping windows).

**Models.** A stacked LSTM (2 layers of 64, 56,905 parameters) and a single-layer tanh RNN (64 units,
6,345 parameters), each with a composition head and an alert head, three seeds each; against two
baselines without learning: persistence (the next 2 s look like the last frame) and a moving average.
The LSTM and RNN steps are also written out by hand, gate by gate (`wsc/models/sequence.py`), and a
unit test checks them against PyTorch's.

| Model (test, seed chosen on validation) | Composition error (points) | Purity error (points) | Alert F1 |
|---|---|---|---|
| stacked LSTM | 4.05 (± 0.06 over seeds) | 6.37 (± 0.12) | 0.53 |
| tanh RNN | **3.77** (± 0.06) | **5.74** (± 0.10) | 0.56 |
| persistence | 4.73 | 7.29 | 0.31 |
| moving average | 5.20 | 7.74 | 0.02 |

**Reading.** Both learned models beat both baselines on every measure, on validation and on test.
The smaller tanh RNN beats the LSTM by 0.6 points, more than five seed standard deviations, and the
difference was visible on validation already. Every run kept epoch 7 or 8 of 22 to 23: after that,
validation error rises while training loss falls. With 19 short training scenes the larger model
overfits sooner, and a 6-second window of a slowly changing mixture does not need the LSTM's long
memory. **The application keeps the LSTM** all the same (the student's decision of 2026-11-14): the
compendium asks for a deep RNN or an LSTM, and a one-layer RNN is not deep. The cost, 0.6 points, is
small next to the 8-point purity target.

**On the detector's output instead of the annotations** (Q-01, Q-02). Deployed, the monitor sees the
detector's boxes and the tracker's new objects, not the annotations. The LSTM trained on annotations
loses accuracy on them (purity error 9.06 points on test). Retrained on features built from the
detections (same architecture, same settings), it reaches **7.12 points against 8.27 for
persistence** on test (7.31 against 10.04 on validation), and the application uses it. Its alert F1
on test is lower than persistence's (0.28 against 0.38). A caveat: the detector is much better on its
own training frames (pooled F1 0.94 against 0.57 on validation and 0.54 on test), so this forecaster
learns from cleaner inputs than it meets.

The step, sigmoid and tanh behaviour the compendium asks to compare is in section 4.2; inside the
recurrent cells, sigmoid gates decide what to keep and tanh squashes the state.

![LSTM purity forecast on a test scene](../reports/lstm/lstm_purity_forecast.png)

### 6.2 A conditional VAE for the rare waste classes

**Model** (stage `vae`, `wsc/models/vae.py`, 2,208,963 parameters). 64x64 crops with the class given
to both encoder and decoder; four stride-2 convolutions down to a 64-dimensional Gaussian latent, and
a mirrored decoder. Loss: reconstruction (binary cross-entropy over the 12,288 values of a crop) plus
β times the KL divergence, with β warmed up from 0 to 1 over 20 epochs. Kept at epoch 76 of 96
(validation reconstruction loss 6,825.5, KL 100.9).

**A numerical failure on the first full run** (problem 20). It stopped at step 9 of epoch 1 with a
CUDA assertion. Replaying it with a check after every step showed the encoder's log-variance at 103.7:
`exp` overflowed, the KL term became infinite, and with β still 0 the loss was 0 · ∞ = NaN, which
corrupted the weights. Nothing holds the log-variance down while β is 0. Bounding it to [-10, 10]
was compared with a warm-up that never uses β = 0, over 35 epochs on the full data; the bound was
stable (active only in the first epochs) and reached a lower loss, so it was kept, with a unit test.

**The latent space.** The latent means of the validation crops, projected on their first two
principal components (with the project's own PCA), overlap across classes. For a *conditional* VAE
that is the expected outcome: the class is given to the decoder separately, so the latent code does
not need to carry it.

![VAE samples per class](../reports/vae/vae_samples.png)

![Latent means of the validation crops](../reports/vae/vae_latent.png)

**Do the samples look like their class?** The selected WasteCNN labelled 64 samples of each class:
on average 12.7% were given the class they were drawn for, which is chance (12.5%). Only `pead`
samples were recognised (95%). The samples are blurry, as VAE samples with a pixel-wise loss are;
they carry rough shape and colour, not the features that tell the classes apart.

### 6.3 Do the samples help the classifier? A study with a control

WasteCNN was trained with and without one synthetic crop per real crop of `metal`, `cardboard` and
`pet_oleo`, two seeds each; validation and test use real crops only (V-01).

| Training crops | Test macro-F1, seed 1 | seed 2 |
|---|---|---|
| real only | 0.478 | 0.466 |
| real + VAE samples | 0.543 | 0.534 |
| real only, rare-class loss weights as with the samples (control, V-02) | 0.542 | 0.560 |

Adding the samples raised test macro-F1 with both seeds (+0.065 and +0.068, both intervals above
zero). But adding them also halves the loss weight of every real crop of a rare class, since a class's
balanced weight is shared with its samples, and chapter 4 showed this network gains from less class
weighting. The control trains on the real crops only, with exactly that lower weight. **Against the
control, the samples add nothing measurable**: +0.001 (-0.026 to +0.027) and -0.026 (-0.056 to
+0.006). The whole gain is the reweighting.

Two corrections shaped this result, and both are recorded. The generated report first said "the
samples helped"; the wording was corrected when the design was examined (problem 22). The control
first approved, copies of the real rare crops, would have controlled nothing, because a copied crop
has half the weight but is seen twice, so each real image keeps its effective weight; the matching
control above was used instead, and the student was told (problem 23).

**Conclusion.** The VAE is the project's generative component, with a visualised latent space and
class-conditional samples. It is not claimed to help the classifier: on this data, its samples do
not.

![The rare-class study](../reports/vae/vae_rare_study.png)

---

## 7. The quality controller and the application

### 7.1 The processing chain

The application (`wsc/app/`, started by `run.bat`) processes one frame at a time:

```mermaid
flowchart LR
  F["frame (any size)"] --> L["shrink into a 640x384 canvas"]
  L --> D["WasteYOLO-R18, float16 on the GPU:<br/>boxes, classes, scores"]
  D --> S["which detections count:<br/>score at least 0.7;<br/>cross-class duplicates above IoU 0.7 dropped"]
  S --> T["tracker: one belt shift per frame,<br/>each object counted once"]
  T --> M["stream monitor: count purity of the<br/>last 25 frames, alert above 35% contaminants"]
  T --> P["LSTM: purity of the next 2 s<br/>from the last 30 frames"]
  M --> O["window, annotated MP4,<br/>per-frame and per-detection CSV, summary"]
  P --> O
```

Every setting is read from what a training stage chose and saved: the detector from
`models/detect/selected.json`; the score threshold, the duplicate rule, the tracker settings and the
forecaster from `models/qc/selected.json` (stage `qc`). The application never decides a threshold
itself, so what runs is exactly what was evaluated.

**What the operator chooses.** The target stream (`configs/streams.yaml`): `plastic` by default, or
`pet`, `cardboard`, `metal` or `cartons`. Count purity is the share of target-stream objects among
all objects in the window; any other detected class counts as a contaminant. The alert limit (35%
contaminants for the plastic stream) was set from the training split before any detector existed:
about 1.35 times the stream's average contaminant share of 26%.

### 7.2 How the settings were chosen: three rounds

**Round 1, the first end-to-end run (E-01).** The chain met its speed targets at once, but it counted
1,199 objects for 839 annotated (+43%), counted **no** metal object at all, and its LSTM, trained on
annotations, was worse than persistence on detector output (11.39 against 8.23 points). Speed was
not the problem; counting and the rare contaminants were.

**Round 2, settings chosen on validation (Q-01, stage `qc`).** Three changes, each with a decision
rule fixed before the run:

- *Per-class score thresholds* (the best validation F1 per class) lowered the purity error, but
  raised fewer of the due alerts, already on validation (1 of 3 against 3 of 3). The rule had looked
  at purity error only.
- *The tracker diagnosis* found the cause of the over-count: run on the **annotated** boxes, the IoU
  tracker counted 2,269 objects for 866. At 5 frames per second the belt carries an object about 60
  px, more than half its size, between frames, so consecutive boxes of one object hardly overlap
  (median IoU 0.25). The best of 48 tracker settings reached a near-right total mostly by errors that
  cancel: 362 extra counts against 391 missed objects.
- *The LSTM retrained on detector features* tied persistence.

**The student's two decisions on Q-01 (2026-11-16).** Return to the single score threshold, because
raising due alerts is the controller's purpose; and build a tracker that follows the belt.

**Round 3, the belt tracker (Q-02).** Before writing it, the training and validation annotations
were checked: in every scene the objects move a median 60 px per frame to the left (the per-frame
shift varies by about 2 px), and after removing each frame's shift an object's own displacement is
4% of its size at the median. One shift per frame describes the motion. The tracker
(`wsc/quality_control/tracker.py`, `motion="belt"`):

1. estimates the frame's shift from the boxes alone: every pair of a previous and a current box
   proposes its centre displacement; each proposal is scored by how well it carries the previous
   boxes onto the current ones (summed IoU of overlaps of at least 0.5); the best is refined to the
   median displacement of the boxes it matched. With fewer than two boxes matched, the last shift is
   kept;
2. expects each track at its last box moved by the belt's shift since then, and matches tracks to
   boxes greedily by IoU, as before.

The selection rule changed too, before the run: the best setting has the fewest **broken tracks +
tracks on nothing + missed objects**, errors that cannot cancel. All 72 settings (motion off, per
track or by the belt, with the 16 settings of Q-01 each) were scored on validation:

| | Annotated boxes as input (validation, 866 objects) | Detections, best setting per motion option: validation errors that cannot cancel | Test: counted (839 annotated) | Test: broken tracks / on nothing / missed |
|---|---|---|---|---|
| motion off | 2,269 counted (default settings) | 660 | 745 | 258 / 9 / 361 |
| motion per track (Q-01) | 2,035 counted (default settings with motion) | 464 | 690 | 122 / 32 / 303 |
| **belt shift (chosen)** | **867 counted** | **284** | **713** | **22** / 64 / 212 |

The shift estimated from the detections is within 10 px of the annotations' shift in every
validation frame (median error 1.3 px). On the annotated boxes the belt tracker counts 867 objects for
866, so tracking itself is solved. On the detections, 22 objects of 839 are counted twice; most of
the remaining error is the 212 objects the detector misses at the score threshold 0.7, and 64 tracks
follow detections of nothing. Per class on test the counts are close for `pet` (177 of 178), `ecal`
(201 of 204), `mixed_plastic_rigid` (80 of 81) and `pet_oleo` (9 of 9), and short where the detector
is weak: `pead` 146 of 217, `mixed_plastic_soft` 92 of 120, `cardboard` 7 of 14 and **`metal` 1 of
16**. Metal is now a detection problem: at 0.7 the detector finds 9% of the validation metal boxes.

The final settings: score threshold 0.7 for every class; cross-class duplicates dropped above IoU 0.7;
belt-shift tracker, a track ends after 5 missed frames, matched at IoU 0.1, counted after 2 hits; the
LSTM trained on detector features.

### 7.3 The application

| Mode | Command | What it does |
|---|---|---|
| menu | `run.bat` | asks for one of the modes below |
| demo | `run.bat demo [--show]` | a SortWaste test scene as a video, processed, optionally shown live |
| video | `run.bat video PATH [--show]` | a video file or a folder of frames (read in name order) |
| image | `run.bat image PATH` | one image: annotated copy and a JSON list of objects |
| camera | `run.bat camera` | the webcam, live, recorded like a video |

Add `--cpu` to run without the GPU. Every run writes `outputs/<mode>_<name>_<time>/`: the annotated
MP4 (or image), `frames.csv` (objects per class, window purity, alert and forecast for every frame),
`detections.csv` (box, class, score and track id of every detection) and `summary.json` (objects
counted per class, unique-object purity, frames in alert, speed). The summary carries the note that
count purity is an image-based proxy, not mass purity.

The live view is a Tkinter window, because the installed OpenCV build is the headless one. Each box
carries its class, track number and score on a filled label in the class colour; a bar shows the
window purity, the forecast and the objects counted; a red banner shows an active alert.

**A graphical front end** (`gui.bat`, `gui/`): a desktop window built with Tauri (a Rust program with
a web view) for choosing the mode, the file and the options instead of typing commands. It runs the
same Python application, streams its console output into a log, and shows what the run saved: the
image with every object marked, the objects per material in the colours of the boxes, the purity,
and for a video the summary and its busiest annotated frame. It does no detection itself, so its
results are the evaluated ones. It was built and started on the development laptop, and its Rust unit
tests (command line per mode, refused input, the output folder read from the console) pass; it was
added on the student's request on 2026-11-17 (`gui/README.md`).

**The live plant dashboard** (`dashboard.bat`, `wsc/dashboard/`; added on the student's request on
2026-11-17): a local web page that runs the same chain in a worker thread and shows, as they are
measured, the objects counted, the purity of the last 5 s with the alert line and the LSTM's forecast,
the sorting efficiency (target-stream objects among all objects counted, an image-count proxy), the
processing speed, the alert log, the run over time and every saved run for the same target stream,
and the Grad-CAM explanations of section 5.5, on test crops or on the objects of the frame on the
belt. Every run is saved like a `run.bat` run, and each run, also one made by `run.bat`, exports as
CSV files, the annotated video and a three-page PDF report built from the saved files. Nothing on the
page is simulated: the statistics are functions of the saved per-frame columns, and
`tests/test_dashboard_session.py` checks them on tables worked out by hand and on a scripted run read
back from its folder. The server listens on 127.0.0.1 only and refuses requests that name another
host, POSTs from other pages and paths outside its folders (`tests/test_dashboard_server.py`). The
GUI opens the page in a second window and stops the server when it closes.

**Processing speed at the belt's pace.** Played at the footage's own 5 frames per second, the chain
needed about 86 ms per frame on 2026-11-17, against 22 to 29 ms when the same scene was played 4
times faster: between frames the laptop's GPU drops to a low-power state. The dashboard shows the
speed as measured and states the reason; what matters for the belt is that it stays above 5 frames
per second.

**Tried with the trained models** (2026-11-16): the demo scene (195 frames) runs at 28.8 frames per
second and counts 160 of its 174 annotated objects (the stage `evaluate`, reading the same frames as
JPEGs instead of an MP4, counts 161); in the window it plays at 12.7 frames per second and closes by
itself; image and video modes write their outputs. The camera mode was not tried: it needs a webcam
over a belt, and on anything else (a desk under a webcam) the detections will mostly be wrong. The
application prints that warning when the camera mode starts (unit-tested), and its command-line help
says the same.

**Tests of the chain.** `tests/test_app.py` runs the chain on real frames of two sizes and checks the
video outputs and the label drawing; `tests/test_qc_stage.py` checks the detection filter, the belt
shift (a common shift against entering and leaving objects, the fallback) and the trackers on
hand-made scenes (one of which showed the per-track IoU tracker linking an object to a different one
two frames later); `tests/test_qc_artifacts.py` re-derives every choice of the stage `qc` from its
stored validation numbers.

### 7.4 The sustainability and operational impact estimate (added 2026-11-18)

The live dashboard's overview, its PDF report and its class CSV carry an estimate of what the counted
objects are worth: recovered material (the same mass as the disposal avoided, as each recovered object is
assumed to be recycled instead of landfilled), CO2-equivalent saved and energy saved. **It is an estimate,
never a measurement**: the camera counts objects and weighs nothing.

    estimate = target-stream objects counted per class x an assumed mass per item
               x the saving of recycling over landfilling per tonne of that material

Every figure is a **low-high range**: low = the lightest assumed item x the smallest saving of the
materials the class can be, high = the heaviest x the largest. The assumptions are in one file,
`configs/impact.yaml`:

- **Item masses** are this project's assumptions for typical empty packaging (for example PET drink bottles
  10 to 40 g, cans and tins 10 to 60 g, cardboard 20 to 300 g). They come from no published table and
  are labelled as assumptions on the page.
- **Savings per tonne** are the US EPA WARM v15 factors (Management Practices Chapters, November 2020),
  copied as printed: Exhibit 2-2 (recycling), 6-18 (landfilling, national average), 7-7 and 7-11
  (energy). For example aluminium cans 0.02 - (-9.13) = 9.15 t CO2e and 153.03 million Btu per short
  ton. WARM has no recycling factor for LDPE film or for liquid-food cartons, so those two classes use a
  range from **zero** (no saving claimed) to the nearest WARM material (mixed plastics, mixed paper).
  `tests/test_impact.py` pins every factor and checks the arithmetic by hand.

On the student's demo run of 2026-11-18 (`outputs/dashboard_demo_sortwaste_test_scene_20261118_113404`):
109 target-stream objects, recovered material 1.2 to 6.5 kg, CO2e saved 1.2 to 6.4 kg, energy saved 54 to
303 MJ; at that rate 114 to 602 kg of material per hour of belt. The spread (a factor of about 5) is the
honest size of the uncertainty. Three limits are stated on the page: WARM describes US conditions and
SortWaste was filmed in Portugal; the detector misses objects (713 of 839 test objects counted, metal 1 of
16), so the counts and the estimate are low; and the share of a recovered object that a recycler can
actually use is not known. Section 7 of `docs/DESIGN.md` stays true: no mass purity is reported.

### 7.5 Learning from the operator: the review queue and active learning (added 2026-11-18, A-01)

**The queue.** While a dashboard run is on, the detector decodes down to a score of 0.3. A detection
scored at least 0.3 but below its counting threshold (0.7) is **uncertain**: the application does not
count it, and its crop, cut like the training crops, is queued (one frame in five, at most 300 per
run; `wsc/quality_control/review.py`). The dashboard's **Review** page shows each crop with the
detector's class; the operator confirms it, corrects it to another class, "not waste" or "unknown",
or discards it. A labelled crop moves to `data/verified/<label>/` with a row in `labels.csv`. Decoding
lower changes none of the counted boxes (a box can only be suppressed by a higher-scoring one;
`tests/test_app.py` compares the two on real frames). Crops from a **test scene**, the demo video
among them, are marked and never trained on, or the test split would leak into training. On the demo
scene the queue collected 194 crops; the counts, purity and alerts were the same as without it.

**Is a corrected crop worth anything?** No operator has labelled crops yet, so the experiment
(stage `active`, `configs/active.yaml`, fixed before the run, approved by the student) **simulates the
operator with the annotations**: an uncertain detection takes the class of the annotated object it
overlaps (IoU at least 0.5). The pool is the validation scenes, which the detector never trained on,
without the 13 objects shared with test.

- On 780 validation frames the detector made 13,379 detections down to 0.3; 5,086 were uncertain.
  1,357 of those (27%) overlap no object, and of the rest the detector's class is **wrong for 50.0%**,
  against 20.6% for the detections it counts. The queue does collect the detector's mistakes.
- One crop per uncertain object (its least confident detection): **704 objects**, 4.6% more crops
  than the 15,225 of training. Control: as many objects drawn at random from everything the detector
  boxes, one detection each.
- Three conditions fine-tune the selected GoogLeNet for 5 epochs at learning rate 0.003, two seeds
  each, and keep the last epoch (the validation split is now partly training data, so it cannot choose
  one): A without added crops (the effect of the extra training itself), B with the corrected uncertain
  crops, C with the random ones.

| condition | test macro-F1, seed 1 / seed 2 |
|---|---|
| the selected model, before | 0.655 |
| A: training crops only | 0.655 / 0.658 |
| B: + 704 corrected uncertain crops | 0.652 / 0.661 |
| C: + 704 random crops | 0.643 / 0.657 |

Paired differences (95% intervals over test objects): **B - A -0.002 (-0.015 to +0.011) and +0.003
(-0.010 to +0.016)**; B - C +0.009 (-0.000 to +0.018) and +0.005 (-0.003 to +0.013). Per class, metal
recall rose from 0.648 (A) to 0.695 (B), mean of the two seeds: 3 of the 64 metal test crops.

**Reading.** On this classifier, 704 perfectly corrected uncertain crops do not measurably change test
macro-F1: every interval of B - A includes zero. Against random crops of the same budget the uncertain
ones are ahead in both seeds, but each interval touches zero. Three reasons are plain: the added crops
are under 5% of the training set; the classifier is not the model that made the uncertain decisions
(the detector is, and a class label on a crop cannot retrain a detector, which needs boxes on whole
frames); and the operator here never errs, so a real one would do no better. What the queue shows
beyond doubt is where the system is weak: half of what it is unsure of, it has wrong. The pipeline is
in place (queue, Review page, `data/verified/`, `train.bat active`, which adds the operator's own crops
as a fourth condition once there are 20 or more), and the honest result of this experiment is that
improving the deployed system needs corrected **boxes** for the detector, gathered the same way.

---

## 8. Evaluation of the whole system

### 8.1 The measures the compendium names

| Measure | Value (test split) | Where |
|---|---|---|
| **mAP** | detection mAP@0.5 **0.455**, mAP@0.5:0.95 0.332 (SortWaste); mask mAP@0.5 0.418 (ZeroWaste-f) | D-01, S-01 |
| **macro F1** | material classification **0.655** (8 classes, object crops) | C-01 |
| **IoU** | mIoU **0.367** over 4 classes (0.474 with background), ZeroWaste-f | S-01 |
| **purity rate** | count purity per 5 s window, error **4.99** points (bias -3.2); area purity per frame, error 12.1 points (ZeroWaste-f) | Q-02, S-01 |
| **frames per second** | whole application **44.2** (GPU, float32), 33.1 (GPU, float16), 8.1 (CPU); detector network alone 75 | E-01, D-01 |
| contamination alerts | 4 of 4 due alerts raised; 6 false in 28 windows (140 s of footage, about 2.6 per minute) | Q-02 |
| object counting | 713 of 839 (-15%); 22 counted twice | Q-02 |

### 8.2 Speed and memory of the whole chain

Measured by the stage `evaluate` (E-01, rerun with the final settings), one frame at a time, everything
a deployed system does: read the JPEG from disk, detect, track, update the monitor and the forecast,
draw.

| Device and precision | Median ms per frame | 95th / 99th percentile | Frames per second | Detector ms | Tracker and monitor ms | Peak GPU memory |
|---|---|---|---|---|---|---|
| GPU, float32 | 20.7 | 33.2 / 34.0 | **44.2** | 15.0 | 1.6 | 103 MiB |
| GPU, float16 | 27.9 | 43.8 / 47.9 | 33.1 | 21.2 | 1.8 | 110 MiB |
| CPU, float32 | 123.8 | 136.7 / 137.9 | 8.1 | 118.7 | 1.3 | |

The footage runs at 5 frames per second, so the GPU has nine times the speed it needs and even the
CPU keeps up. Two observations:
- Float16 is slower than float32 here, as in the detector benchmark (D-01). A likely cause, not
  measured: with one small frame at a time, the casting overhead outweighs the cheaper arithmetic.
- The detector's time varies between runs with the code unchanged (15.0 ms here, 14.4 ms in the
  earlier run of E-01), so differences of a few frames per second between runs are not evidence.

The weights file is 56.9 MiB; peak GPU memory (allocated by PyTorch, without the CUDA context) is 110
MiB, far inside the 4 GB card.

![Latency of the whole chain](../reports/benchmarks/benchmark_latency.png)

### 8.3 Counting and unique-object purity per scene

| Test scene | Frames | Annotated objects | Counted | Unique-object purity: annotated | counted |
|---|---|---|---|---|---|
| 0008-1805 | 195 | 174 | 161 | 68% | 68% |
| 0008-2405 | 195 | 231 | 188 | 75% | 70% |
| 0019-0226 | 195 | 193 | 174 | 77% | 78% |
| 0019-2226 | 191 | 241 | 190 | 68% | 66% |

Counted purity is within 5 points of the annotated purity in every scene (2.0 points on average,
against 4.3 with the round-2 settings).

![Objects counted per class](../reports/benchmarks/benchmark_counting.png)

### 8.4 Purity and alerts

The evaluation measures purity over consecutive, non-overlapping 5-second windows (28 on the test
scenes), against the same rule applied to the annotations:

| Score thresholds | Validation: due alerts found, false | Test: purity error (bias) | Test: due alerts found, false |
|---|---|---|---|
| **single, 0.7 (used)** | 3 of 3, 7 false | 4.99 points (-3.2) | **4 of 4**, 6 false |
| per class (Q-01) | 1 of 3, 2 false | 3.96 points (+2.3) | 1 of 4, 1 false |

The single threshold under-estimates purity by 3.2 points on average, and that bias is what makes it
raise the due alerts, and also the false ones. The live application judges a rolling window of the
last 25 frames at every frame, which makes the same bias visible: on the demo scene the alert banner
is on in 90 of 195 frames, against 25 frames by the annotations (20 of them shared).

### 8.5 The forecaster on detector output

| Input | Forecaster | Composition error (points) | Purity error (points) | Alert F1 |
|---|---|---|---|---|
| annotations | LSTM trained on annotations | 4.05 | 6.37 | 0.53 |
| detections | LSTM trained on annotations | 5.61 | 9.06 | 0.42 |
| detections | **LSTM trained on detections (used)** | 5.25 | **7.12** | 0.28 |
| detections | persistence | 6.33 | 8.27 | 0.38 |

The gap between the first two rows is what the detector's misses and confusions cost a forecaster
that never saw them. Retraining on detector features recovers part of it and beats persistence on
the purity error, but not on the alerts.

### 8.6 Confusion matrices and per-class figures

Every stage writes its figures next to its report: the classifier's confusion matrix and per-class
F1 (`reports/classify/`), the detectors' per-class AP and precision-recall curves
(`reports/detect/`), the semantic confusion matrix and per-class IoU (`reports/segment/`), the
detector's class confusion on test (`reports/robustness/`, chapter 9). The metric dashboard,
`reports/dashboard.html`, collects the headline numbers of every stage in one page: the acceptance
targets with their status, a chart and a table per stage, and links to every report and figure. The
stage `dashboard` builds it from the stored results only, and a test fails if it no longer matches
them.

---

## 9. Robustness and error analysis

Stage `robustness` (R-01, `configs/robustness.yaml`, 4 minutes; `reports/robustness/`). Test splits
only; nothing is chosen from them.

### 9.1 Image corruptions

Each corruption is applied to the full frame before the detector shrinks it, and to the classifier's
128x128 crops at their own size (so a blur of the same sigma is stronger, relative to the object, for
the classifier).

| Condition | Detector mAP@0.5 (clean 0.455) | Classifier macro-F1 (clean 0.655) |
|---|---|---|
| brightness x0.5 / x1.5 | 0.406 / 0.362 | 0.616 / 0.504 |
| blur sigma 1.5 / 3.0 | 0.369 / **0.179** | 0.464 / **0.184** |
| Gaussian noise sigma 8 / 16 | 0.452 / 0.401 | 0.471 / 0.206 |
| JPEG quality 30 / 10 | 0.436 / 0.291 | 0.570 / 0.354 |

- **Blur is the largest risk** for both networks: at sigma 3 the detector loses 61% of its mAP. On a
  belt, blur comes from a dirty or misted lens, a camera knocked out of focus, or motion blur at
  higher belt speed with a long exposure.
- **Strong JPEG compression** is the second risk; moderate compression (quality 30) costs the
  detector little (0.455 to 0.436).
- **Over-exposure hurts more than under-exposure**: brightness x1.5 costs the detector about twice
  and the classifier about four times what x0.5 does. A likely reason, not measured: bright white and
  transparent plastic saturates, and its texture is what separates the plastic classes.
- **Noise** hardly affects the detector but costs the classifier much. Likely reason: the detector's
  frames are shrunk after the noise is added, which averages part of it away, while the classifier's
  crops keep all of it.

The corruptions are synthetic and uniform over the frame; real faults (a smear on the lens, glare
on wet plastic, motion blur along the belt) are patchier.

![Detector and classifier under corruptions](../reports/robustness/robustness_conditions.png)

### 9.2 Another plant

The detector was trained on SortWaste only. Run on ZeroWaste-f, a different plant with a different
belt, camera, lighting and object mix, with both label sets folded into the coarse streams they share
(plastic, cardboard, metal; `ecal` left out because ZeroWaste-f has no counterpart):

| Test frames | Coarse mAP@0.5 | AP@0.5 plastic / cardboard / metal |
|---|---|---|
| SortWaste, the plant it was trained on | 0.323 | 0.733 / 0.038 / 0.198 |
| ZeroWaste-f, another plant | **0.057** | 0.074 / 0.069 / 0.029 |

The detector does not carry to another line. Moving it to a new plant means collecting and labelling
footage of that plant and training again; this one pair of plants cannot say how much footage that
takes.

### 9.3 Where the detector fails on its own plant

At the deployed score threshold (0.7), on clean test frames:

**Size.** Recall is 0.369 for medium objects (32 to 96 px across) and 0.524 for large ones; there are
almost no small objects in this footage.

**Classes.** Which class each annotated object is taken for (% of the row; rest of the row: other classes):

| Annotated class (boxes) | taken for its own class | missed | most common confusion |
|---|---|---|---|
| `pet` (2,722) | 64% | 31% | `mixed_plastic_soft` 3% |
| `ecal` (3,026) | 53% | 41% | `pead` 5% |
| `pet_oleo` (132) | 52% | 38% | `mixed_plastic_soft`, `ecal` 4% each |
| `mixed_plastic_rigid` (1,230) | 39% | 47% | `pet` 6% |
| `pead` (3,269) | 37% | 48% | `ecal` 7% |
| `mixed_plastic_soft` (1,817) | 20% | 57% | `ecal`, `mixed_plastic_rigid` 8% each |
| `cardboard` (207) | 7% | **70%** | `pead` 14% |
| `metal` (215) | **3%** | **62%** | **`ecal` 26%** |

- Most errors are **misses, not confusions**: at 0.7 the detector keeps only confident boxes. The
  lower threshold would find more objects but loses the due alerts (section 8.4); that is the trade
  the student decided.
- **Metal is mostly missed or taken for a liquid-food carton** (`ecal`, 26%); plausibly because
  crushed cans and cartons share size, shape and printed surfaces (not measured). Even at the threshold that is best for
  metal on test, an optimistic bound, its F1 is only 0.279 (`reports/detect/` section 3). This is why
  the chain counts 1 of 16 metal objects (chapter 7).
- 564 detections in 776 frames overlap no annotated object. Some are real objects the annotators
  left out or interpolated imprecisely (section 9.4); the data cannot tell how many.

**Clutter.** The test frames with the most misses are consecutive frames of one dense pile, where
objects lie on top of each other and are partly hidden: in frame `0008_2425` 22 of 27 objects are
missed. A single camera above the belt cannot see a buried object; this is a limit of the setup,
not only of the model.

![The test frame with the most missed objects](../reports/robustness/failure_0008_2425_5.jpg)

### 9.4 Errors in the labels

Some error is in the reference itself:
- 41% of SortWaste boxes were interpolated by the annotation tool between hand-drawn keyframes and
  are less exact; strict-IoU scores (mAP@0.75 and above) are capped by them.
- The same ZeroWaste-f picture annotated twice disagreed: 10 against 12 objects for one frame, 9
  against 4 for another (dataset card 4.4).
- The labels are annotators' visual judgements of material; whether a crumpled object is
  `mixed_plastic_soft` or `pead` is not always decidable from a picture.

### 9.5 How the errors reach the operator

| Error | Effect on the controller's output | Measured |
|---|---|---|
| objects missed at the 0.7 threshold | too few objects counted; purity read 3.2 points low | 212 of 839 test objects missed by the chain |
| metal and cardboard missed or confused | contaminants not counted: the alert relies on the frequent contaminant, `ecal` | metal 1 of 16, cardboard 7 of 14 counted |
| purity read low | false contamination alerts | 6 false against 4 due in 140 s of test footage |
| detections of nothing | tracks counted that are no object | 64 of 713 counted tracks |
| an object counted twice | over-count | 22 |

Chapter 10 turns these into limits of use; chapter 11 weighs them.

### 9.6 Objects the detector was never taught: the unknown-object check (added 2026-11-18, O-01)

The detector knows 8 classes and must put every box into one of them, so glass, a battery or a shoe on
the belt would be called PET or a carton. The student asked for a pathway that flags such objects
for inspection instead, evaluated on held-out categories with the unknown-detection AUROC and the false
rejection rate, and noted that low classification confidence alone is not a reliable unknown detector.

**The check** (`wsc/quality_control/openset.py`, stage `openset`, `reports/openset/OPENSET_REPORT.md`).
Each detected box is cut out as the training crops were and passed through the selected GoogLeNet. Four
scores of how unlike the training crops it is were compared: low confidence (max softmax, the baseline
the brief distrusts), energy (log-sum-exp of the logits), the Mahalanobis distance of the 1,024
penultimate features to the nearest class mean, and the distance to the 10th nearest training crop in
that feature space (kNN). The rules were fixed before the run (`configs/openset.yaml`): the score with the
best mean **validation** AUROC wins, and the threshold rejects 5% of the known validation crops. A track
is flagged when the mean score of its crops is above it. **Flag only** (the student's decision): a
flagged object is drawn as `UNKNOWN - inspect`, counted and logged; the purity and the alerts do not
change.

**Held-out SortWaste classes (in-domain).** GoogLeNet was trained 8 more times with the selected run's
settings, each time without one class (about 80 minutes of GPU). The left-out class's crops are the
unknowns: same belt, same camera, so nothing but the object is new. Mean over the 8 runs (validation
chose; test reported):

| score | mean validation AUROC | mean test AUROC | left-out test crops flagged | known test crops rejected |
|---|---|---|---|---|
| low confidence (max softmax) | 0.629 | 0.641 | 10.0% | 5.5% |
| energy | 0.631 | 0.645 | 10.9% | 5.3% |
| Mahalanobis distance | 0.637 | 0.629 | 7.9% | 5.2% |
| **kNN distance (chosen)** | **0.697** | **0.679** | 11.0% | 5.7% |

The distance in feature space separates new classes better than low confidence, as the brief expected,
but no score separates them well: test AUROC per left-out class runs from 0.534 (`pet`, which the
network confuses with `pet_oleo` and `pead` anyway) to 0.793 (`metal`), and at 5% false rejection only
about one left-out crop in nine is flagged. A material that looks like a known one is not "unknown" to
these features.

**The application's check.** The full classifier, kNN score, threshold 0.6494: on the test split 6.1%
of 3,314 known crops and **3.2% of 839 known objects** (mean over the object's crops, the rule the
application applies to a track) are wrongly flagged. Rare classes are flagged more: metal 2 of 16
objects (12.5%), `ecal` 5.4%, `pet` 1.1%.

**TACO, outdoor litter photos (test only).** 431 photos: 399 objects of 8 categories SortWaste does not
have (cigarettes 271, glass bottles and jars, styrofoam, foam containers, food waste, rope, shoes) and,
as a control, 481 objects of categories it has (drink bottles, cans, film, drink cartons, corrugated
carton). Chosen score, AUROC (95% interval over photos and objects):

| comparison | what differs | AUROC |
|---|---|---|
| (a) SortWaste test against TACO unknowns | object **and** background | 0.809 (0.770 to 0.846) |
| (b) TACO known classes against TACO unknowns | object only | 0.608 (0.553 to 0.662) |
| (c) SortWaste test against TACO known classes | background only | 0.765 (0.742 to 0.788) |

(a) is what a naive evaluation would report, but (c) shows that most of it is the change from belt to
ground: the same score separates the belt from TACO objects of the **known** classes almost as well.
With the background held fixed, (b) the new objects still score higher than the known ones, but weakly. At the threshold,
38.8% of the TACO unknowns are flagged and 17.3% of the TACO objects of known classes. (Mahalanobis would
have scored higher on TACO, 0.891 / 0.658 / 0.820, but lower on the in-domain test; it was not chosen,
because the rule chose on validation, before TACO was scored.)

**Would the detector even box them?** At the application's threshold the detector puts a box on
0 to 4% of the TACO objects of any category (up to 12% at a score of 0.3): it was trained on one belt
and does not recognise litter on the ground as objects. An object without a box cannot be flagged, so
on TACO-like scenes the pathway would see almost nothing. On the belt it catches only unknown objects
the detector mistakes for a known class.

**Cost.** The check adds 26.4 ms per frame (median, 95th percentile 71.8 ms; 11 objects per frame,
GPU. Split up in a separate profile on 40 test frames: about 16 ms for the GoogLeNet features of the
crops, 6 ms for the kNN search on the CPU, 5 ms for cutting the crops). The chain with it runs at about 21 frames per second, above the belt's 5. Moving the
kNN search to the GPU would save about 5 ms (measured, not built).

**Reading.** The check is better than low confidence alone and costs few false alarms (3% of known
objects), but it detects only a minority of unseen materials and responds to backgrounds as much as to
objects. It is a prompt for an operator, never a guarantee that an unflagged object is one of the 8
classes. A real evaluation needs unknown objects **on the belt**: glass, batteries and textiles filmed at
the plant.

---

## 10. Responsible use and limits

### 10.1 What the outputs mean, and what they must not be used for

| Output | It is | It is not |
|---|---|---|
| count purity | the share of target-stream objects among the objects seen, from images | **mass purity**, the figure bale grades and contracts use; a bale must never be graded or priced on it |
| class label | the apparent material, as annotators judged it from pictures | a statement that the object is recyclable, which depends on dirt, local rules and markets |
| contamination alert | a rule over the detected classes (contaminant share above 35% in a 5 s window) | an event judged by a person: no human-labelled contamination exists in either dataset to validate it against |
| objects counted | each tracked object once | an inventory: buried and missed objects are not in it |

### 10.2 Where it must not be trusted

- **On another belt, camera or plant** without new labelled footage and retraining: the detector's
  coarse mAP fell from 0.323 to 0.057 on a second plant (section 9.2).
- **With a blurred, misted or dirty lens**, or with heavy compression: mAP falls to 0.179 at blur
  sigma 3 (section 9.1).
- **For metal and cardboard**: at the deployed setting, 1 of 16 metal and 7 of 14 cardboard test
  objects are counted. A stream contaminated only by metal could pass without an alert.
- **In dense piles**: a camera above the belt does not see buried objects.
- **The webcam mode** demonstrates the software, not a measurement; the application says so when it
  starts.

### 10.3 Who could be affected, and how

| Who | Risk | Mitigation built in or required |
|---|---|---|
| Line operators | **Alarm fatigue**: about 2.6 false alerts per minute of footage teach people to ignore the banner, including when it is right | treat an alert as a prompt to look, not a command; tune the alert limit on the plant's own labelled footage; log alerts and their outcomes |
| Quality managers and buyers | **False reassurance**: a clean reading while metal passes unseen | no grading or pricing on count purity; keep the manual sampling the plant already does; use the system to decide *when* to sample |
| Plant workers | **Privacy**: a camera over a belt can capture hands, faces and documents in the waste | frame the camera on the belt only; keep footage only as long as the quality record needs; no person is detected or identified by the system |
| People whose waste is sorted | **Personal information** printed on packaging and letters | frames are not published; the repository holds no dataset frames beyond a few sample sheets |
| Sorting staff | the system **replacing judgement** it cannot make | it is a monitoring aid for quality control, not a sorter: it moves nothing and decides nothing on its own |

### 10.4 Data, licences and commercial use

The detector, the classifiers, the LSTM and the VAE were trained on SortWaste, whose data has no
stated licence; the segmentation model was trained on ZeroWaste-f, licensed for non-commercial use
only (CC BY-NC 4.0 in the dataset's README). The trained weights are
therefore fit for this coursework, not for commercial deployment: a plant using the system would
need its own footage, labelled and licensed for that use, or the dataset authors' permission. Neither
dataset is in the repository.

### 10.5 Safeguards in the system

- Every threshold and setting comes from a stage that chose it on validation data; the application
  never re-decides one, and every choice is re-derived by an artifact test (chapter 13).
- Every run records what it saw: per-frame and per-detection CSV files and a summary, so an alert or
  a reading can be traced back to the boxes behind it.
- The outputs name count purity as an image-based proxy; the camera mode states its limits at start.
- The impact estimate is shown only as ranges and called an estimate wherever it appears (7.4); an
  object flagged `UNKNOWN - inspect` changes no count, and an unflagged one is not shown to be known
  (9.6); crops from test scenes are refused for training, so operator labels cannot leak into the test
  split (7.5).
- The report states every number with its test split, its uncertainty where it could be measured,
  and the cases where a result did not hold (D-02, V-02) or a first claim had to be corrected
  (problems 13, 16, 22 and 23 of `PROJECT_PROGRESS.md`).

### 10.6 Conditions for responsible use

Before the controller informs any decision at a real plant:

1. Collect and label footage of that plant's belt, camera and lighting; retrain and re-validate the
   detector, the thresholds and the tracker on it.
2. Have people label real contamination events on that footage and measure the alerts against them,
   not only against the rule on the annotations.
3. Raise metal and cardboard recall (more examples of them, or a camera and lighting that show
   metal's sheen) before relying on the system for those contaminants.
4. Keep a person in the loop for every alert; record alerts and what was found.
5. Watch for drift: the share of frames in alert and the objects per minute, compared week by week.
6. Never report count purity as mass purity.

---

## 11. Deployment recommendation

The compendium's acceptance criterion for industry readiness: latency, memory, errors, risks and a
deployment plan, leading to an evidence-based go / no-go recommendation.

### 11.1 The evidence

| Area | Evidence | Verdict on its own |
|---|---|---|
| Latency | whole chain 44.2 frames per second on the laptop GPU (99th percentile 34.0 ms per frame), 8.1 on its CPU; the camera delivers 5 | **ready**: nine times the needed rate on the GPU; even the CPU keeps up, with a small margin |
| Memory | 110 MiB of GPU memory at inference; weights 56.9 MiB | **ready**: runs on any recent GPU, or on the CPU |
| Finding objects | detection mAP@0.5 0.455 on the plant it was trained on (target 0.45; published larger models 0.57 to 0.59) | **adequate** for the frequent classes (`pet` 0.764, `ecal` 0.660) |
| Purity reading | 4.99 points of error per 5 s window (target 8) | **adequate** as an indicator, read 3.2 points low on average |
| Contamination alerts | every due alert raised on validation (3 of 3) and test (4 of 4); about 2.6 false alerts per minute of footage | **not ready** to act on alone: more than half the alerts are false |
| Rare contaminants | metal: 1 of 16 test objects counted; cardboard: 7 of 14 | **not ready**: a stream contaminated by metal alone would pass unnoticed |
| Other plants | coarse mAP 0.057 on a second plant (0.323 on its own) | **not transferable** without new data |
| Image quality | mAP 0.179 at blur sigma 3 | **depends on** lens care and fixed exposure |
| Licences | trained on data without a stated licence (SortWaste) and on non-commercial data (ZeroWaste-f) | **coursework only**: commercial use needs the plant's own data or the authors' permission |
| Evidence base | two videos of one plant; 4 test scenes of 40 s | **narrow**: enough to show the method, not to promise performance |

### 11.2 Recommendation

**No-go** for autonomous use: grading or pricing bales, stopping a line, or reporting purity to a
buyer. The metal blind spot, the false-alert rate, the single-plant evidence and the licences each
rule it out on their own.

**Go** for a **supervised pilot** at one plant, as a quality-control aid that tells an operator
*when* to take a manual sample, under the conditions of section 10.6. The parts that a pilot needs
are ready: it runs in real time on modest hardware, its purity reading is within its target, it
raised every due alert in the test footage, and every output is logged for review. What it lacks,
the plant's own data and human-labelled contamination events, only a pilot can provide.

### 11.3 Deployment plan

| Phase | What happens | Gate to the next phase (to be agreed with the plant before the phase starts) |
|---|---|---|
| 0. Data and licences | mount a camera above the plant's belt with fixed exposure and a cleaning routine; record and label footage of that belt in the SortWaste format (boxes and track ids per scene; SortWaste's training split, 20 scenes of 40 s, is the scale this project worked at); agree the data licence | labelled training, validation and test scenes exist and may be used |
| 1. Retrain and validate | `train.bat` on the plant's data: detector, thresholds, tracker and forecaster chosen on its validation scenes, scored on its test scenes | detection and purity targets of chapter 1 met on the plant's own test footage; metal and cardboard recall measured and accepted |
| 2. Shadow mode | the system runs next to the existing manual sampling and alerts nobody; people label real contamination events on the same footage | alert recall and false alerts per hour, measured against human labels, accepted by the operators |
| 3. Supervised alerts | operators see the alerts as prompts to sample; every alert and its outcome is logged | alerts that turn out right, and the operators' trust, reviewed every week; drift checks (section 10.6) stay within agreed limits |

A laptop-class GPU is enough for every phase, training included; inference alone could run on a CPU
at this frame rate. No phase changes what is reported: count purity stays an indicator, never a mass
figure.

### 11.4 What would change the verdict

A pilot moves towards a go for wider use if metal and cardboard recall rise to the level of the
frequent classes, if the alerts hold up against human-labelled events, and if the detector keeps its
accuracy across more than one belt or season. None of these can be shown with the two datasets used
here.

---

## 12. Alternatives not built

The compendium's Unit V lists GANs, transformers and C, C++ or Java deep-learning packages. The
project built a VAE (not a GAN), recurrent networks (not a transformer) and everything in Python; this
chapter says why, and what the alternatives would have changed.

### 12.1 A GAN instead of the VAE

A GAN trains a generator against a discriminator, with no likelihood and no encoder. Its samples are
usually sharper than a VAE's, which matters here: the VAE's samples are blurry and were recognised as
their class only at chance level (section 6.2). The VAE was chosen anyway (`docs/DESIGN.md` 3.8):

- the rare classes have only 192 to 370 training crops each, and adversarial training is prone to
  instability and to collapsing onto a few modes with so few examples;
- the VAE's encoder gives a latent space of real crops to visualise, which the compendium asks for;
  a GAN would need an extra inversion step to place real crops in its latent space;
- its loss can be monitored epoch by epoch (reconstruction and KL), which made the numerical failure
  of the first run diagnosable (section 6.2).

The rare-class study (V-02) suggests where the value lies: at equal loss weighting the samples added
nothing, so a sharper generator would have to produce crops that a classifier recognises before it
could help. That is a testable next step, not a result.

### 12.2 A transformer instead of the recurrent networks

For the stream monitor, a small transformer encoder over the 30-frame window (self-attention across
frames) is the obvious alternative. It was not built: the evidence of T-01 points the other way. With
19 training scenes the one-layer RNN (6,345 parameters) already beat the two-layer LSTM (56,905),
which overfitted within 7 or 8 epochs; a transformer has more parameters and fewer built-in
assumptions about order, so on this little data it would be expected to overfit sooner still. A
transformer was listed as a stretch goal in the requirements matrix (U5.3) and remains one.

For vision, transformer detectors (DETR-style) and vision transformers are known to need much longer
training and more data than single-stage CNN detectors, and the 4 GB GPU already set the model size
(chapter 1.4). The compendium's own list of architectures (YOLO, ResNet, GoogLeNet, RetinaNet) is
covered by the networks of chapter 5.

### 12.3 C, C++ and Java packages against the Python stack used

| Role | Package the compendium names | What this project used | What would change in C++ |
|---|---|---|---|
| training and running the deep models | LibTorch (C++), TensorFlow C++, Deeplearning4j or DJL (Java) | PyTorch 2.11 (Python), the same library underneath LibTorch | the same operations through the C++ API; extra code for conveniences the Python API provides directly, such as mixed-precision gradient scaling and loading the published ImageNet weights (`docs/DESIGN.md` section 0) |
| native arrays for the from-scratch fundamentals | Eigen, xtensor, ND4J | NumPy, with PyTorch banned from those packages by a unit test | explicit loops or Eigen expressions instead of NumPy broadcasting; the gradient checks stay the same |
| image input and output | OpenCV C++ | OpenCV for Python (headless build) | the same functions |
| build | CMake, Maven or Gradle | none needed: `requirements.txt` with pinned versions and `setup.bat` | a CMake project and a C++ compiler (the first design estimated a 7 to 9 GB toolchain installation) |
| deployment | not named | the Python application (`run.bat`) | the trained network exported (TorchScript or ONNX) and run from C++; not done |

The switch to Python was made on the student's statement that it is permitted (section 1.6). It
changes the language of the code, not what is built: every network, loss, assignment rule and metric
is still the project's own code, trained and evaluated here.

---

## 13. Engineering and reproducibility

### 13.1 The repository as built

| Part | Contents | Size |
|---|---|---|
| `wsc/` | the library: `fundamentals`, `tensor_math`, `learning_rules` (NumPy only); `data`, `models`, `train`, `evaluation`, `quality_control`, `app`, `explain` (PyTorch); `dashboard` (the live dashboard: server, statistics, PDF report, and its page) | 60 modules, 7,332 lines of Python; the dashboard's page 1,691 lines of HTML, CSS and JavaScript |
| `tools/` | one `run_<stage>.py` and one `plot_<stage>.py` per pipeline stage, plus the audit, the preparation, the GPU probe, the metric dashboard and the submission zip | 31 scripts, 11,729 lines |
| `configs/` | one YAML file per stage, and the acceptance targets; every setting and every decision rule lives here | 14 files |
| `tests/` | `unittest` modules, run by `test.bat` | 40 files, 366 tests |
| `gui/` | the graphical front end: a Tauri app (`src-tauri/`, Rust) and its page (`ui/`), started by `gui.bat` | 465 lines of Rust with 4 unit tests, 391 lines of HTML, CSS and JavaScript |
| `docs/` | design, dataset card, experiment log, roadmap, this report | |
| `reports/`, `experiments/`, `models/` | what the stages wrote: reports with `results.json` and figures; one folder per training run with its configuration and per-epoch metrics; the selected weights | |

```mermaid
flowchart LR
  RAW[("raw datasets<br/>read-only, outside the repository")] --> AUD["audit"]
  RAW --> PREP["prepare"]
  PREP --> PROC[("data/processed, data/splits")]
  PROC --> NP["fundamentals, learning<br/>(NumPy only)"]
  PROC --> DL["classify, detect, segment,<br/>lstm, vae (PyTorch, GPU)"]
  DL --> MOD[("models/")]
  DL --> EXP[("experiments/: run.json and<br/>metrics per epoch")]
  MOD --> QC["qc: settings chosen<br/>on validation"]
  QC --> MOD
  MOD --> EV["evaluate, robustness"]
  MOD --> XAI["explain: Grad-CAM<br/>and its deletion test"]
  XAI --> MOD
  XAI --> REP
  NP --> REP[("reports/: report, results.json,<br/>figures")]
  DL --> REP
  QC --> REP
  EV --> REP
  REP --> TST["test.bat: artifact tests<br/>re-derive every choice"]
  REP --> DASH["dashboard: one page,<br/>reports/dashboard.html"]
  MOD --> APP["run.bat: wsc.app"]
  APP --> OUT[("outputs/")]
  MOD --> LIVE["dashboard.bat: wsc.dashboard,<br/>the live page"]
  LIVE --> OUT
```

### 13.2 Everything through batch files

| File | What it does |
|---|---|
| `setup.bat` | checks Python, packages, GPU, datasets and disk space; `setup.bat install` installs the pinned packages first |
| `train.bat` | runs the 16 pipeline stages in order (`audit`, `prepare`, `fundamentals`, `learning`, `classify`, `detect`, `segment`, `lstm`, `qc`, `vae`, `evaluate`, `robustness`, `explain`, `openset`, `active`, `dashboard`), skips finished ones, stops at the first failure; `train.bat STAGE` runs one; `train.bat smoke` runs every stage on a small subset in about 15 minutes |
| `test.bat` | runs the 366 tests (about a minute and a half) |
| `run.bat`, `gui.bat` | start the application from the command prompt or in a window (chapter 7) |
| `dashboard.bat` | starts the live plant dashboard (section 7.3) |
| `package.bat` | builds the submission zip: the repository with its history, every trained weight file, the demo video and the GUI program |

Every training stage resumes inside itself: an interrupted run continues from its last finished
epoch, from checkpoints written to a temporary file and then renamed, so a checkpoint is never half
written. This was tested by real interruptions (problem 19). Recorded GPU training time for the
whole project is about 10.5 hours: classification 125 minutes (21 runs), detection 345 (3 runs),
segmentation 120, the rare-class study 31 (6 runs), the VAE 7.

### 13.3 Reproducibility

- **Seeds.** One seed, `20261112`, for every sampling decision and every run (`configs/datasets.yaml`);
  repeats use the following seeds and say so.
- **Configuration.** Every GPU training run (classification, detection, segmentation) keeps in
  `experiments/<stage>/<run>/run.json` the full configuration it ran with, the parameter count, the
  best and last epoch, training time and peak GPU memory, next to its metrics per epoch. The LSTM,
  VAE and `qc` stages keep their configuration in their `results.json`, and their metrics per epoch
  in `experiments/`.
- **Environment.** Python 3.11 with pinned versions (`requirements.txt`: PyTorch 2.11.0 with CUDA
  12.8, NumPy 2.4.6, OpenCV 5.0.0.93, PyYAML 6.0.3, Matplotlib 3.11.2).
- **Limits.** GPU training is not bit-for-bit repeatable (cuDNN chooses algorithms at run time;
  float16 sums are ordered differently): the same weights evaluated twice can differ in the third
  decimal, and retraining with the same seed was not measured. For that reason each comparison is
  read against a measured seed spread (chapter 4) or a bootstrap interval, never against zero.
- **From scratch on another machine:** place the two datasets next to the repository as
  `docs/DATASET_CARD.md` section 1 describes, then `setup.bat install`, `train.bat` (about 11 hours on
  this laptop), `test.bat`, `run.bat demo`.

### 13.4 Testing

The 366 tests are of two kinds:
- **Unit tests on hand-computed cases**: gradient checks of the MLP and the expression graph; the
  optimizers' update rules and stability limits; IoU, complete IoU, NMS and COCO-style AP; label
  assignment and box coding; mIoU, Dice and area purity; the hand-written LSTM and RNN steps against
  PyTorch's; the VAE's KL term; purity windows, the tracker and the belt shift; the application chain
  on real frames, with the review queue leaving the counted boxes unchanged; the four unknown-object scores, AUROC and the track rule by hand; the impact estimate against the EPA WARM tables; the review queue and its refusal of test-scene crops; Grad-CAM against the class activation map and a two-map network worked by hand; the
  dashboard's statistics on hand-made tables, a scripted run saved and read back, the server's
  refusals, and its crops against the stored training crops; a rule that fails if a from-scratch
  package imports PyTorch; and one that fails on a control character in any text file.
- **Artifact tests** that check what each stage left on disk: every choice re-derived from the
  stored validation numbers by the rule in its configuration; the stored weights reloaded and their
  reported test scores reproduced; every "met" or "not met" sentence and every written reading
  checked against its number. A report that says something its data does not support fails the
  test suite.

### 13.5 What went wrong, and what it taught

`PROJECT_PROGRESS.md` lists 30 problems met and how each was handled. The ones with a lesson beyond
this project:

| Problem | Lesson |
|---|---|
| a smoke run passed, then the full segmentation run ran out of memory on its first step (S-00); a smoke run passed, then the full VAE run produced NaN in epoch 1 (problem 20) | small subsets check that code runs, not memory or numerics at full scale: the heaviest real batch and the first full-data epochs are now tried before a long run |
| a first check of the ImageNet weights trusted confident answers (problem 13); a report reading claimed more than its design showed (problem 22); an approved control would have controlled nothing (problem 23) | a check needs a control that could fail; claims are read against the design, not only against the numbers |
| the tracker rule rewarded errors that cancel (problem 25) | a selection criterion should count errors that cannot offset each other |
| Claude Code stopped long background training runs when the laptop ran low on memory (problem 19) | long runs go in their own window; checkpoints must survive any interruption |
| a batch file edited while it ran resumed at the wrong line (problem 4); a path with parentheses broke batch blocks | operational details of Windows batch files that now have rules in `docs/DESIGN.md` section 5 |

Decision rules were written into the configuration and the experiment log before each run from week
4 on, and test results were never used to re-choose: where a test score had been seen before a
decision, the log says so (section 4.4).
