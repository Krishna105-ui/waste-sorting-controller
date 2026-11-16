# Waste Sorting and Recycling Quality Controller: Technical Report

Project 07 of the Deep Learning project compendium (CSAI3027P), circular-economy domain.

Author: *[student name and roll number]* · Status: **draft, written chapter by chapter in week 8**
(started 2026-11-16) · Repository state described: commit `389f0bb` and later.

Every number in this report is copied from a file a pipeline stage wrote; the file or the
experiment-log entry (`docs/EXPERIMENT_LOG.md`, IDs such as D-01) is named next to it. Model
choices were made on validation data; the test split was scored once, afterwards.

## Contents

| Chapter | Rubric criterion (weight) | Requirements (`REQUIREMENTS_TRACEABILITY.md`) | State |
|---|---|---|---|
| 1. Problem, stakeholders and acceptance tests | problem framing and dataset governance (10%) | P1 | written |
| 2. Data and its governance | problem framing and dataset governance (10%) | P2, CT8a-e | written |
| 3. Neural-network fundamentals and tensor mathematics | fundamentals and tensor mathematics (20%) | CT1, CT2, U1, U2 | written |
| 4. Optimization, learning rules and controlled experiments | optimization, learning rules, regularization, rigor (15%) | CT3, CT4, U1.4, U3 | written |
| 5. Vision: classification, detection, segmentation | CNN classification, segmentation and detection (20%) | CT5, CT6a-e, U3.8, U4, P7b | to be written |
| 6. Sequence and generative models | RNN/LSTM plus VAE/GAN (15%) | CT7a-b, U5.1-U5.2, P9a-b | to be written |
| 7. The quality controller and the application | software engineering, testing, performance, usability (10%) | P7a, CT9e | to be written |
| 8. Evaluation of the whole system | software engineering, testing, performance, usability (10%) | P10a, CT9g | to be written |
| 9. Robustness and error analysis | report, reproducibility, responsible use (10%) | P10b, CT8f | to be written |
| 10. Responsible use and limits | report, reproducibility, responsible use (10%) | P10c | to be written |
| 11. Deployment recommendation (go / no-go) | industry readiness (acceptance criterion) | MA4 | to be written |
| 12. Alternatives not built: GANs, transformers, C/C++ libraries | breadth (Unit V) | U5.3, U5.4 | to be written |
| 13. Engineering and reproducibility | software engineering; reproducibility | CT9a-d, CT9f, S1-S4 | to be written |
| Summary | | | written last |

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
choice and every "met / not met" statement from the stored numbers (`test.bat`, 254 tests). A caveat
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
