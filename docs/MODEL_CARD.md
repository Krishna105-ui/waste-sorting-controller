# Model Card: Waste Sorting and Recycling Quality Controller

Project 07, CSAI3027P, individual project, November 2026. Written 2026-11-16 from the stored results
of the pipeline stages; every number names its source (`docs/EXPERIMENT_LOG.md` IDs, `reports/`).
The full account is the technical report, `docs/REPORT.md`.

This card covers the two networks the application runs, the **detector** and the **stream
forecaster**, with the quality-control settings that join them. The other trained models are listed
in section 10.

## 1. Model details

| | Detector | Stream forecaster |
|---|---|---|
| Name | WasteYOLO-R18, run `wasteyolo_r18` | stacked LSTM, `models/lstm_det`, seed 20261112 |
| Type | single-stage, anchor-free object detector of the YOLO family on a ResNet-18 backbone; SPPF and PAN neck; decoupled heads, boxes as distributions over 16 bins | 2-layer LSTM, 64 hidden units, dropout 0.2; a composition head and an alert head |
| Parameters | 14,870,680 | 56,905 |
| Input | one RGB frame, shrunk into a 640x384 canvas (trained on 960x540 frames) | 24 numbers per frame over the last 30 frames (6 s): objects per class, new objects per class, class shares |
| Output | boxes, each with one of 8 classes and a score; non-maximum suppression per class at IoU 0.6, at most 100 boxes per frame | the class composition of the next 10 frames (2 s) and an alert probability |
| Files | `models/detect/wasteyolo_r18/best.pt` (56.9 MiB; the exponential-moving-average weights of epoch 30), `models/detect/selected.json` | `models/lstm_det/`: `selected.json`, `lstm_seed20261112.pt`, `standardizer.npz` |
| Trained | 2026-11-14; SGD with Nesterov momentum 0.937, learning rate 0.01 with 3 warm-up epochs and a cosine schedule, batch 16, float16 autocast; stopped early after 55 of 100 epochs; 78 minutes on an RTX 3050 Laptop GPU (D-01) | 2026-11-16; the settings of the stage `lstm` (T-01), three seeds, the seed with the lowest validation error kept (Q-02) |
| Code | `wsc/models/detection.py`, `wsc/train/detector.py`, `wsc/train/detection_losses.py`; PyTorch 2.11, Python 3.11 | `wsc/models/sequence.py`, `wsc/train/sequence.py` |
| Selected by | the best validation mAP@0.5:0.95 among three runs (D-01, D-02) | the lowest validation composition error; used because it beats the annotation-trained LSTM on validation (Q-02) |
| Licence | no licence has been chosen for the code. The weights were trained on SortWaste, whose data has no stated licence, from a backbone initialised with the published torchvision ImageNet weights: **coursework use only**, not for redistribution or commercial use | as for the detector |

**Quality-control settings** that the application applies between the two (`models/qc/selected.json`,
chosen on validation in Q-01 and Q-02): a detection counts if its score is at least **0.7** (one
threshold for every class, the student's decision); a box that overlaps a higher-scoring box of another
class by IoU above 0.7 is dropped; the tracker estimates one belt shift per frame, ends a track after
5 missed frames, matches at IoU 0.1 and counts a track after 2 hits. Target stream `plastic` (`pet`,
`pead`, `mixed_plastic_soft`, `mixed_plastic_rigid`, `pet_oleo`); purity over the last 25 frames
(5 s); alert when contaminants exceed 35%.

**Unknown-object check** (added 2026-11-18, `models/openset/`, O-01): each box is cut out and passed
through the selected GoogLeNet crop classifier (`googlenet_imagenet_lr0.03`); its score is the distance
of the 1,024 penultimate features to the 10th nearest of the 15,225 training crops (`stats.npz` holds
them, 51 MiB). A track whose mean score exceeds **0.6494** is drawn `UNKNOWN - inspect` and counted
separately. Chosen on validation among four scores; **flag only**: counts, purity and alerts are those
of the detector's classes.

## 2. Intended use

**Intended:**
- A monitoring aid for quality control on a sorting belt like SortWaste's: a live view of the
  detected objects, a count-purity indicator for a chosen stream, and an alert that prompts an
  operator to take a manual sample.
- At a real plant, only in a supervised pilot after retraining on that plant's own footage
  (`docs/REPORT.md` chapter 11).
- Teaching and demonstration of the course's methods.

**Intended users:** line operators and quality staff (the outputs); engineers who retrain and
validate it (`train.bat`).

**Out of scope:**
- Grading or pricing bales, or any report of purity to a buyer: count purity is not mass purity.
- Stopping a line or rejecting material without a person deciding.
- Any belt, camera, lighting or plant other than the one it was trained on, without new labelled
  footage and retraining.
- Deciding whether an object is recyclable.
- Identifying people; the system detects waste objects only.
- The webcam mode as a measurement: it demonstrates the software.

## 3. Factors

| Factor | Why it matters | Where it is measured |
|---|---|---|
| plant, belt, camera and lighting | the detector does not transfer between plants | section 7.4 |
| image quality: blur, exposure, compression | blur is the largest single risk | section 7.4 |
| class, and how rare it is | the rare contaminants (`metal`, `cardboard`) are found least | sections 7.1 and 7.2 |
| object size | larger objects are found more often | section 7.2 |
| clutter | objects buried in a pile are invisible to one camera | `docs/REPORT.md` 9.3 |
| label quality | 41% of the training and test boxes were interpolated by the annotation tool | `docs/DATASET_CARD.md` 4.2 |

## 4. Metrics

| Metric | Why this one |
|---|---|
| detection mAP@0.5 (headline), mAP@0.75, mAP@0.5:0.95, AP per class | mAP@0.5 is the trustworthy headline because interpolated boxes cap strict-IoU scores |
| mean absolute error of count purity per 5 s window, and its bias | the operator's reading |
| alerts found of those due, and false alerts, against the same rule on the annotations | no human-labelled contamination events exist |
| objects counted against annotated objects; broken tracks, tracks on nothing, missed objects | errors that cannot cancel |
| forecast purity error against persistence | whether the forecast adds anything |
| frames per second of the whole chain; peak GPU memory | real-time use on modest hardware |

Every threshold was chosen on the validation scenes with a rule fixed before the run; the test scenes
were scored once, afterwards. **Uncertainty:** the test split is 4 scenes, too few to resample for an
interval on mAP; per-class numbers are given with their object counts, and the forecaster's errors
with their spread over three seeds.

## 5. Evaluation data

SortWaste official test split: 776 frames from 4 scenes of about 40 s, 839 physical objects (12,618
boxes): `pead` 217, `ecal` 204, `pet` 178, `mixed_plastic_soft` 120, `mixed_plastic_rigid` 81, `metal`
16, `cardboard` 14, `pet_oleo` 9. Thirteen of these objects also appear in the validation split, which
chose the settings (`docs/DATASET_CARD.md` 4.3). For the cross-plant test: ZeroWaste-f test split, 929
frames, its 4 classes folded into the coarse streams both datasets share.

## 6. Training data

SortWaste training split: 3,590 frames from 20 scenes (the 115 frames that showed an object also
visible in validation or test were removed), 3,824 physical objects, 59,911 boxes: `pead` 1,028,
`ecal` 854, `pet` 728, `mixed_plastic_soft` 570, `mixed_plastic_rigid` 443, `cardboard` 93, `metal` 60,
`pet_oleo` 48. Validation: 780 frames, 4 scenes. Frames from one mechanical-biological treatment plant
in Portugal, filmed from about 1 m above the belt at 5 frames per second. Augmentation during
training: zoom, shift, horizontal and vertical flips, brightness, contrast and saturation.

The forecaster was trained on features built from the detector's output on the same 20 training
scenes, with targets from the annotations. The detector is much better on its own training frames
(pooled F1 0.94) than on new ones (0.57 validation, 0.54 test), so the forecaster learned from
cleaner inputs than it meets.

## 7. Quantitative analyses

### 7.1 The detector on the test split (D-01)

mAP@0.5 **0.455** (target 0.45), mAP@0.75 0.383, mAP@0.5:0.95 0.332. RetinaNet-R18, the second
architecture, reaches 0.438; published baselines with larger detectors are 0.57 to 0.59 (recorded at
the design stage; to be checked against the SortWaste paper).

| Class | Test objects | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| `pet` | 178 | 0.764 | 0.561 |
| `pet_oleo` | 9 | 0.727 | 0.513 |
| `ecal` | 204 | 0.660 | 0.479 |
| `pead` | 217 | 0.541 | 0.409 |
| `mixed_plastic_rigid` | 81 | 0.438 | 0.328 |
| `mixed_plastic_soft` | 120 | 0.279 | 0.184 |
| `metal` | 16 | 0.198 | 0.156 |
| `cardboard` | 14 | 0.038 | 0.029 |

### 7.2 At the deployed threshold, 0.7 (R-01)

- Recall: 0.369 for medium objects (32 to 96 px), 0.524 for large ones.
- Annotated `metal` boxes: 3% detected as metal, 26% as `ecal`, 62% missed. `cardboard`: 7% found,
  70% missed.
- 564 detections in 776 frames overlap no annotated object.

### 7.3 The whole chain (Q-02, E-01)

| Measure | Value |
|---|---|
| count-purity error per 5 s window | 4.99 points (bias -3.2) |
| contamination alerts, 28 windows | 4 of 4 due raised; 6 false (about 2.6 per minute of footage) |
| objects counted | 713 of 839; 22 broken tracks, 64 tracks on nothing, 212 objects missed |
| per class counted | `pet` 177 / 178, `ecal` 201 / 204, `mixed_plastic_rigid` 80 / 81, `pet_oleo` 9 / 9, `pead` 146 / 217, `mixed_plastic_soft` 92 / 120, `cardboard` 7 / 14, `metal` 1 / 16 |
| forecast purity error, next 2 s | 7.12 points (persistence 8.27); alert F1 0.28 (persistence 0.38) |
| speed | 44.2 frames per second on the GPU (float32), 33.1 (float16), 8.1 on the CPU |
| memory | 110 MiB of GPU memory at inference |

### 7.4 Robustness (R-01)

| Condition | Detector mAP@0.5 |
|---|---|
| clean | 0.455 |
| brightness x0.5 / x1.5 | 0.406 / 0.362 |
| blur sigma 1.5 / 3.0 | 0.369 / **0.179** |
| noise sigma 8 / 16 | 0.452 / 0.401 |
| JPEG quality 30 / 10 | 0.436 / 0.291 |
| another plant (ZeroWaste-f), coarse classes | **0.057** (0.323 on its own plant, same folding) |

### 7.5 The unknown-object check (O-01)

| Measure | Value |
|---|---|
| Known test objects wrongly flagged (mean over the object's crops) | 3.2% of 839 (metal 2 of 16) |
| Known test crops wrongly flagged | 6.1% of 3,314 |
| Held-out SortWaste classes, mean test AUROC over 8 left-out classes | 0.679 (low confidence alone: 0.641) |
| TACO: SortWaste vs TACO unknowns / TACO known vs TACO unknowns / SortWaste vs TACO known | 0.809 / 0.608 / 0.765 |
| TACO objects the detector boxes at its threshold | 0 to 4% per category |
| Time added per frame (GPU, 11 objects) | 26.4 ms median |

The check catches a minority of unseen materials, and on outdoor photos it reacts to the background
about as much as to the object. An unflagged object is not shown to be one of the 8 classes.

## 8. Ethical considerations

- **Data terms.** SortWaste has no stated licence; ZeroWaste-f is non-commercial. Neither dataset is
  redistributed; the weights are for coursework only.
- **Personal information.** Waste can carry printed personal details; frames are not published beyond
  a few sample sheets in the reports.
- **Privacy at a plant.** A camera over a belt can capture workers' hands and faces; it must be framed
  on the belt, and footage kept only as long as the quality record needs. The system identifies no one.
- **Over-reliance.** False alerts (about 2.6 per minute) invite alarm fatigue; missed metal invites
  false reassurance. A person decides on every alert.
- **Labels are judgements.** Classes are annotators' visual judgements of material, not recyclability.

## 9. Caveats and recommendations

- Retrain and re-validate on the plant's own labelled footage before any use there.
- Validate the alerts against human-labelled contamination events, not only against the rule.
- Do not rely on the system for metal or cardboard until their recall is raised.
- Keep the lens clean and the exposure fixed; watch the share of frames in alert for drift.
- Never report count purity as mass purity, and never the impact estimate (REPORT 7.4) as a measured
  mass: it is objects counted x an assumed mass per item.
- Treat `UNKNOWN - inspect` as a prompt, not a detector of every foreign object (section 7.5).
- GPU training is not bit-for-bit repeatable; differences inside a seed spread are not evidence.

## 10. Other trained models

None of these labels objects in the application; each answers a requirement of the compendium. The
live dashboard shows Grad-CAM heatmaps of the two fine-tuned classifiers (X-01,
`reports/explain/`): with 20% of a test crop replaced, the region the heatmap ranks highest costs
GoogLeNet 0.291 of the predicted class's probability against 0.108 for a random region of the same
area (ResNet-18: 0.221 against 0.084). The heatmaps explain those classifiers, not the detector.

| Model | Files | Purpose | Key result (test) |
|---|---|---|---|
| GoogLeNet, fine-tuned from ImageNet (5,608,104 parameters) | `models/classify/googlenet_imagenet_lr0.03/` | material classification of object crops; architecture benchmark; on the live dashboard, a second opinion on the detector's objects, with Grad-CAM | macro-F1 0.655 (C-01) |
| ResNet-18 (fine-tuned and from scratch), WasteCNN with 11 one-factor variants | `models/classify/` | architecture benchmark, controlled experiments; the fine-tuned ResNet-18 is the dashboard's second explained classifier | macro-F1 0.614, 0.477, 0.569 (C-01, C-02) |
| multi-task WasteYOLO-R18 (15,565,105 parameters) | `models/segment/wasteyolo_r18_multitask/` | instance and semantic segmentation, ZeroWaste-f | mask mAP@0.5 0.418, mIoU 0.367 (S-01) |
| RetinaNet-R18, and WasteYOLO-R18 rerun with 60 epochs | `models/detect/` | detector benchmark | mAP@0.5 0.438 and 0.452 (D-01, D-02) |
| stacked LSTM and tanh RNN on annotation features | `models/lstm/` | stream-monitor study | purity error 6.37 and 5.74 points against persistence 7.29 (T-01) |
| conditional VAE (2,208,963 parameters) | `models/vae/cvae.pt` | generative component, rare-class samples | samples recognised at chance; they add nothing to a classifier at equal weighting (V-01, V-02) |
| baseline MLP and softmax regression (NumPy) | `models/fundamentals/` | from-scratch baseline | macro-F1 0.252 and 0.215 (F-03) |
