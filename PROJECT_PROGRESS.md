# Project Progress

Waste Sorting and Recycling Quality Controller (Project 07, CSAI3027P).
Last updated: 2026-11-19. On the student's request of 2026-11-18 (started on CONTINUE, plan approved the same day): a **sustainability impact estimate** on the live dashboard (REPORT 7.4), an **unknown-object check** with TACO as held-out categories (new stage `openset`, O-01, REPORT 9.6) and **active learning** with a review queue and a before/after experiment (new stage `active`, A-01, REPORT 7.5). Both stages ran in full; the dashboard was checked in screenshots with a demo run (three defects found and fixed, see Tests run); 366 tests pass with none skipped. **Committed** on the student's go-ahead of 2026-11-19 (the commit after `8341e24`); `package.bat` rebuilt the submission zip from it, and the older `8341e24` zip was deleted on the student's request. No decision is open.

**2026-11-22 (the student's request, not committed):** the metric dashboard has a section **"Model metrics,
recomputed from the stored predictions"** (`tools/build_dashboard.py` `model_metrics`): accuracy, macro and
weighted precision, recall and F1, the confusion matrix, per-class AP and best-F1 points, IoU and Dice, MAE,
MSE and RMSE of the forecasters, the alerts' 2x2 table, and why each metric fits its task; all equal the
stage results (`tests/test_dashboard.py`). The live dashboard has a **Code map** page (`configs/code_map.yaml`,
`wsc/dashboard/codemap.py`, routes `/api/code/*`): 36 topics, 126 places, each found by its text, shown
with the line highlighted and opened in VS Code (`tests/test_code_map.py`). `train.bat dashboard` rerun;
`test.bat`: 381 tests, OK. The slide deck `docs/PRESENTATION.pptx` (16 slides, speaker notes) was built
from the dashboard's numbers. To do before it counts: the student's review, commit, `package.bat`.

## Current phase

**All sixteen pipeline stages have run in full** (the last added, `openset` and `active`, through `train.bat` on 2026-11-19; `dashboard` rerun at 02:08).

- **Added on the student's request of 2026-11-18 (all three approved with their GPU runs):**
  - *Impact estimate*: recovered material (= avoided disposal), CO2e and energy saved, as low-high ranges
    from assumed item masses x the EPA WARM v15 factors as printed (`configs/impact.yaml`); never a measured
    mass. Demo scene: 1.2 to 6.5 kg recovered, 1.2 to 6.4 kg CO2e saved. On the Overview, in the PDF and
    in the class CSV.
  - *Unknown objects* (O-01): GoogLeNet trained 8 times, each without one class; four scores compared,
    kNN feature distance chosen on validation (mean test AUROC 0.679, low confidence 0.641); in the
    application a track is flagged `UNKNOWN - inspect` by its mean score (flag only, the student's
    decision): 3.2% of known test objects flagged. TACO: (a) 0.809, but (c) background only 0.765, (b)
    object only 0.608; the detector boxes almost no TACO object. Adds 26.4 ms per frame.
  - *Active learning* (A-01): uncertain detections (score 0.3 to 0.7) queued on a **Review** page,
    labels to `data/verified/`. With the annotations as a simulated operator, 704 corrected uncertain
    crops of the validation scenes: test macro-F1 change -0.002 / +0.003 (intervals include zero); half
    of the uncertain detections were misclassified.

- **Live plant dashboard and explanations (2026-11-17, the student's request):** a local page that runs
  the application chain on the demo scene, a video, a folder of frames, the webcam or one image, and
  shows the objects counted, purity, sorting efficiency, processing speed, alerts and forecast
  warnings as they are measured, the run over time and every saved run, Grad-CAM heatmaps, and
  exports (PDF report, CSV files, annotated video). Grad-CAM was tested before it was shown: with 20%
  of a test crop replaced, the heatmap's region costs GoogLeNet 0.291 of the predicted class's
  probability against 0.108 for a random region (ResNet-18 0.221 against 0.084); every interval of
  the difference excludes zero (X-01).

- **Classification (week 4):** 21 GPU runs; the selected GoogLeNet reaches test macro-F1 0.655
  against 0.252 for the week-2 baseline.
- **Detection (week 5):** the selected WasteYOLO-R18 reaches test mAP@0.5 0.455 and a count-purity
  error of 5.0 points per 5 s window; both provisional targets are met. The 60-epoch rerun (D-02)
  did not beat it.
- **Segmentation (week 5):** test mask mAP@0.5 0.418, mIoU 0.367 over 4 classes, area-purity error
  12.1 points (S-01).
- **Stream monitor (week 6):** LSTM purity error 6.37 points on annotation features (T-01).
- **Conditional VAE (week 6):** trained (problem 20 fixed); its samples are recognised as their class
  only at chance level (V-01). Adding them raised the rare-class study's test macro-F1 by 0.067, but
  a control with the same reweighting and no samples does as well: the gain is the reweighting,
  not the samples (V-02).
- **Quality-control settings (week 7, stage `qc`, Q-01 and Q-02):** the application uses the single
  score threshold 0.7 (the student's decision of 2026-11-16): all 4 due contamination alerts on test
  (6 false), against 1 of 4 with per-class thresholds, whose purity error is lower (3.96 against
  4.99 points). The belt carries every object about 60 px per frame, more than half its size, so
  the per-track IoU tracker broke tracks even on the annotated boxes (2,269 counted for 866). The
  new tracker estimates one belt shift per frame from the boxes and counts 867 of 866 annotated
  objects; on the detections it counts 713 of 839 test objects with 22 broken tracks, the rest of
  the gap being objects the detector misses at 0.7 (metal: 1 of 16). The LSTM retrained on the new
  detector features beats persistence (purity error 7.12 against 8.27 points).
- **End to end (week 7, E-01, rerun with the Q-02 settings):** 44.2 frames/s on the GPU, 110 MiB GPU
  memory; both targets met.
- **Robustness (week 8):** blur is the largest risk (detector mAP@0.5 0.455 to 0.179 at sigma 3);
  on another plant the detector's coarse mAP@0.5 falls from 0.323 to 0.057 (R-01).

**How the last runs went (2026-11-15 to 16).** The student started `train.bat` at 19:05 in a Command
Prompt window: `detect` (D-02) finished at 20:55, `segment` resumed at epoch 38 and finished at 21:59.
`vae` failed in its first epoch (problem 20); after the fix, `train.bat` was started again at 23:31 in
its own window (opened from the Claude Code session at the student's request, problem 21) and
finished `vae`, `evaluate` and `robustness` at 00:07.

GPU runs of weeks 4 to 6 were approved by the student on 2026-11-14, each after a passing smoke
test. Week 7-8 GPU runs, new downloads and architecture changes still need approval.

**Language: Python**, on the student's statement of 2026-11-13 that it is permitted; accepted
deviation from the compendium's "C, C++ or Java" (`REQUIREMENTS_TRACEABILITY.md`, row L1).

## Week 7-8 candidates of 2026-11-16 (approved by the student; all done)

| Candidate | Outcome |
|---|---|
| (a) Tracker that bridges missed frames | done (stage `qc`, Q-01): diagnosis plus 48 settings on validation; test count 699 for 839 (-17%, was +43%). The cause is per-frame motion, not missed frames |
| (b) Per-class score thresholds | done (Q-01): adopted by the rule; purity error 3.96 (was 4.99), alerts 1 of 4 (was 4 of 4); metal still 0 |
| (c) Forecaster trained on detector features | done (Q-01): adopted by the rule; 7.83 points, a tie with persistence (was 11.39 against 8.23) |
| (d) VAE control | done (V-02), as a reweighting control instead of copies (copies keep each real crop's effective weight, so they control nothing; problem 23): the samples add nothing at equal weighting |
| (e) Tracker that follows the belt (the student's decision of 2026-11-16) | done (Q-02): one shift per frame from the boxes, 72 settings on validation, chosen by the errors that cannot cancel; test count 713 for 839 (-15%) with 22 broken tracks (the per-track IoU tracker of Q-01: 699, partly by errors that cancel) |

## Decisions of 2026-11-16 (taken by the student; none open)

| Decision | Taken | Outcome |
|---|---|---|
| Thresholds of the application | the single threshold 0.7 (the recommendation): raising due alerts is the controller's purpose, as in C-04; per-class thresholds find 1 of 3 due alerts on validation, the single threshold 3 of 3 | Q-02: `configs/qc.yaml` `thresholds.use: single`; test alerts 4 of 4 (6 false), purity error 4.99 points |
| (e) A tracker that follows the belt's motion | yes (the recommendation) | Q-02: adopted by the rule on validation; see above |

## Completed and verified

| Item | Evidence | How to re-check |
|---|---|---|
| University requirements read (compendium + PBL guidelines) | `REQUIREMENTS_TRACEABILITY.md`, 68 rows | read the file |
| Hardware and software inspection | `docs/DESIGN.md` section 1 | `setup.bat` |
| Dataset audit, dataset card | `reports/dataset_audit/`, `docs/DATASET_CARD.md` | `train.bat audit` (17 s from cache) |
| GPU feasibility probe | `reports/hardware/` | `train.bat probe` (about 25 min) |
| Batch stage runner, environment check | `train.bat` (16 pipeline stages), `setup.bat` | `train.bat status`, `setup.bat` |
| Data preparation (week 1) | `tools/prepare_data.py`, `reports/prepare/PREPARE_REPORT.md` | `train.bat prepare` (100 s) |
| Neurons, MLP with hand-written backpropagation, gradient checks, tensor sandbox, SVD, baseline classifiers (week 2) | `wsc/fundamentals/`, `wsc/tensor_math/`, `reports/fundamentals/` | `train.bat fundamentals` (about 7 min) |
| Optimizer, activation and initialization studies; Hebb, Oja, competitive learning, delta rule, RBM, Hopfield (week 3) | `wsc/learning_rules/`, `reports/learning/` | `train.bat learning` (about 1 min) |
| **CNN classification (week 4)**: WasteCNN, ResNet-18 and GoogLeNet with ImageNet weights, ResNet-18 from scratch, 11 one-factor experiments, 2D feature maps, 3D convolution | `reports/classify/CLASSIFY_REPORT.md` (10 figures), `models/classify/` | `train.bat classify` (145 min; a rerun skips finished runs: 2.5 min) |
| **LSTM stream monitor (week 6)**: stacked LSTM against tanh RNN, persistence and moving average | `reports/lstm/LSTM_REPORT.md` (3 figures) | `train.bat lstm` (about 2 min, CPU) |
| Detector learning checks on 256 frames | `docs/EXPERIMENT_LOG.md` D-00 | |
| **Object detection (week 5)**: WasteYOLO-R18 and RetinaNet-R18 trained in full, the 60-epoch rerun (D-02), benchmark, per-class AP, speed, purity and alerts on the test scenes | `reports/detect/DETECT_REPORT.md` (4 figures, 4 sample frames), `models/detect/`, D-01, D-02 | `train.bat detect` (264 min plus 100 for D-02; a rerun skips finished runs); `tests/test_detect_artifacts.py` passes |
| **Segmentation (week 5)**: multi-task WasteYOLO-R18, semantic and instance masks, area purity | `reports/segment/SEGMENT_REPORT.md` (4 figures, 3 sample frames), `models/segment/`, S-01 | `train.bat segment` (about 2 h); `tests/test_segment_artifacts.py` passes |
| **Conditional VAE and rare-class study (week 6)**, with the reweighting control | `reports/vae/VAE_REPORT.md` (5 figures), `models/vae/`, V-01, V-02 | `train.bat vae` (32 min; a rerun skips finished runs); `tests/test_vae_artifacts.py` passes |
| **Quality-control settings (week 7)**: thresholds (single, the student's decision), tracker diagnosis, belt-motion tracker and settings, LSTM on detector features | `reports/qc/QC_REPORT.md`, `models/qc/selected.json`, `models/lstm_det/`, Q-01, Q-02 | `train.bat qc` (3 min); `tests/test_qc_artifacts.py` and `tests/test_qc_stage.py` pass |
| **End-to-end evaluation (week 7)**: speed of the whole chain, tracker counts, forecaster on detector features | `reports/benchmarks/BENCHMARK_REPORT.md` (2 figures), E-01, Q-02 | `train.bat evaluate` (about 1 min); `tests/test_evaluate_artifacts.py` passes |
| **Robustness and error analysis (week 8)**: corruptions, cross-dataset, recall by size, class confusion, failure frames | `reports/robustness/ROBUSTNESS_REPORT.md` (1 figure, 4 failure frames), R-01 | `train.bat robustness` (4 min); `RobustnessArtifactsTest` in `tests/test_robustness.py` passes |
| Quality control and application chain: written, unit-tested, run end to end with the trained detector | `wsc/quality_control/`, `wsc/app/`, `run.bat`, E-01 | `test.bat`; `run.bat` |
| **Grad-CAM for the crop classifiers, with a deletion test against a random region** (2026-11-17) | `wsc/explain/`, `reports/explain/EXPLAIN_REPORT.md` (3 figures), `models/explain/` (stage choice, case bank of 194 crops), X-01 | `train.bat explain` (9.3 min); `tests/test_gradcam.py`, `tests/test_explain_artifacts.py` pass |
| **Live plant dashboard** (2026-11-17): overview, live monitor, alerts, analytics with history, explainable AI, reports (PDF, CSV, video), model metrics | `wsc/dashboard/`, `dashboard.bat`, `run.bat dashboard`, the GUI's **Live dashboard** button | `dashboard.bat`; `tests/test_dashboard_session.py`, `test_dashboard_server.py`, `test_dashboard_explain.py` pass; all 7 pages checked in headless-Edge screenshots with a demo run |
| **Sustainability impact estimate** (2026-11-18) | `configs/impact.yaml`, `wsc/quality_control/impact.py`, the dashboard's Overview card, PDF and class CSV; REPORT 7.4 | `tests/test_impact.py` |
| **Unknown-object check** (2026-11-18 to 19): 8 leave-one-class-out GoogLeNet runs, TACO evaluation, the check in the application chain | `wsc/quality_control/openset.py`, `reports/openset/OPENSET_REPORT.md`, `models/openset/`, O-01 | `train.bat openset` (90 min; a rerun skips the trainings: 12 min); `tests/test_openset.py`, `tests/test_openset_artifacts.py` |
| **Active learning** (2026-11-18 to 19): review queue, Review page, the before/after experiment | `wsc/quality_control/review.py`, `reports/active/ACTIVE_REPORT.md`, `models/active/`, A-01 | `train.bat active` (15 min); `tests/test_review.py`, `tests/test_active_stage.py`, `tests/test_openset_artifacts.py` |
| Unit tests: 366, all passing, none skipped | `tests/` (40 files) | `test.bat` (about 85 s) |
| Local Git repository, first commit `282f6c3` (582 files, 21.7 MB; no datasets, weights or outputs) | `.git/`, `.gitignore` | `git log` |
| Experiment log | `docs/EXPERIMENT_LOG.md`: F-01 to F-03, L-01 to L-10, T-01, C-01 to C-04, D-00 to D-02, S-00, S-01, V-01, V-02, E-01, R-01, Q-01, Q-02, X-01, O-01, A-01 | |

## Measurements made so far

**Datasets** (audit): ZeroWaste-f 4,503 frames, 26,766 objects, 4 classes, polygons and masks.
SortWaste (not RealWaste) 5,261 frames, 87,525 boxes of 5,511 physical objects, 8 classes, track ids.

**Prepared data**: 9,644 frames at 960x540 (2.06 GB). SortWaste 3,590 / 780 / 776 frames after
removing 115 training frames; no object shared between training and val or test; 13 objects shared
between val and test. Object crops 15,225 / 3,384 / 3,314 from 3,824 / 854 / 839 objects.

**Fundamentals and learning rules** (weeks 2 and 3): backpropagation agrees with finite
differences to 2.1e-10; baseline MLP on 64 SVD features, test macro-F1 0.252 (0.231 to 0.273),
majority class 0.051. Details in the two reports and in the experiment log, F-01 to L-10.

**Classification** (week 4, `reports/classify/`, experiment log C-01 to C-04). Test macro-F1 per
crop, 95% interval from resampling whole objects:

| model | parameters | val | test per crop | test per object |
|---|---|---|---|---|
| GoogLeNet, ImageNet weights, fine-tuned (**selected**) | 5,608,104 | 0.648 | 0.655 (0.606 to 0.694) | 0.698 |
| ResNet-18, ImageNet weights, fine-tuned | 11,180,616 | 0.611 | 0.614 (0.570 to 0.651) | 0.650 |
| WasteCNN, from scratch | 1,175,272 | 0.576 | 0.569 (0.508 to 0.615) | 0.596 |
| ResNet-18, from scratch | 11,180,616 | 0.487 | 0.477 (0.436 to 0.511) | 0.491 |
| baseline MLP (week 2) | 17,096 | | 0.252 (0.231 to 0.273) | 0.242 |

- ImageNet pre-training is worth +0.137 macro-F1 on ResNet-18 (paired interval +0.103 to +0.169).
- GoogLeNet beats ResNet-18 by 0.041 (interval 0.010 to 0.072) with half the parameters.
- On WasteCNN (seed spread 0.018): batch norm off -0.180; no augmentation -0.033, with the train-
  validation gap growing from 0.04 to 0.57; dropout and Xavier against He initialisation make no
  measurable difference; **training without class weighting is +0.080 better** in macro-F1, but
  finds far fewer of the rare contaminants (metal recall 0.74 to 0.32; C-04). The fine-tuned
  networks keep the class weighting and are not retrained without it (the student's decision of
  2026-11-15, C-04): catching contaminants matters more here than macro-F1.
- Weakest class: `cardboard` (F1 0.345, a third of its crops called `pead`).
- 3D convolution over 8 frames equals its loop definition to 2.2e-16; on this belt edges single out
  objects better than motion (3.81 against 2.33).

**Stream monitor** (week 6, `reports/lstm/`, T-01). Test purity error of the next 2 s, in
percentage points: LSTM 6.37, tanh RNN 5.74, persistence 7.29, moving average 7.74. Both learned
models beat both baselines; the smaller RNN beats the LSTM. The application keeps the LSTM (the
student's decision). On detector features instead of annotations: LSTM 11.39, persistence 8.23 (E-01).

**Detection** (week 5, `reports/detect/`, D-01, D-02). SortWaste test frames, 8 classes:

| model | epochs run | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | ms per frame | test purity error |
|---|---|---|---|---|---|---|
| WasteYOLO-R18 (**selected**) | 55 of 100 (early stop, kept 30) | 0.454 | 0.455 | 0.332 | 13.4 (fp32) | 5.0 points |
| RetinaNet-R18 | 60 of 60 | 0.419 | 0.438 | 0.284 | 25.4 (fp16) | 5.7 points |
| WasteYOLO-R18, 60 epochs (D-02) | 60 of 60 (kept 25) | 0.452 | 0.452 | 0.331 | 14.1 (fp32) | 5.1 points |

- Both provisional targets met by WasteYOLO-R18 (mAP@0.5 0.45, purity error 8 points), the mAP
  target only just.
- Rare contaminants are the weak point: test AP@0.5 `cardboard` 0.038 (14 objects), `metal` 0.198
  (16 objects). Frequent classes: `pet` 0.764, `ecal` 0.660.
- Alerts (contaminant share above 35% in a 5 s window): WasteYOLO raised 10, 4 were due, all 4
  found. At its quality-control threshold it under-counts (bias -3.2 points).
- WasteYOLO stopped early with its learning rate still at 0.0045. A rerun whose cosine schedule
  ends inside 60 epochs (D-02) was not better: validation mAP@0.5:0.95 peaked at epoch 25 (0.331
  against 0.337) and then fell while the training loss kept falling. The first run stays selected.
- Speed per 640x384 frame including decoding and NMS, median (as re-measured on 2026-11-15): WasteYOLO
  13.4 ms in float32 (75 frames/s), slower in float16 (16.3 ms).

**Segmentation** (week 5, `reports/segment/`, S-01). Multi-task WasteYOLO-R18 on ZeroWaste-f, 4
classes; 65 of 100 epochs (early stop, kept 40), 15.4 ms per frame (fp32).

| split | mask mAP@0.5 | mask mAP@0.5:0.95 | mIoU (4 classes) | mean Dice | area-purity error |
|---|---|---|---|---|---|
| val | 0.349 | 0.203 | 0.305 | 0.417 | |
| test | 0.418 | 0.261 | 0.367 | 0.508 | 12.1 points (median 6.2) |

- Per-class test IoU: `cardboard` 0.547, `soft_plastic` 0.561, `metal` 0.208, `rigid_plastic` 0.152.

**Conditional VAE** (week 6, `reports/vae/`, V-01). Kept at epoch 76 of 96; validation reconstruction
6,825.5, KL 100.9. Samples labelled as their class by WasteCNN: 0.127 (chance 0.125). Rare-class
study, test macro-F1 real only against real + samples: 0.478 to 0.543 and 0.466 to 0.534 (two seeds,
both intervals of the difference above zero). Control with the same reweighting and no samples
(V-02): 0.542 and 0.560; samples minus control +0.001 and -0.026, both intervals include zero.

**End to end** (week 7, `reports/benchmarks/`, E-01, rerun with the Q-02 settings). Whole chain per
frame (JPEG read, detector, tracker, monitor, drawing): GPU float32 20.7 ms median (44.2 frames/s),
float16 33.1 frames/s, CPU 8.1 frames/s; peak GPU memory 110 MiB allocated (with the Q-01 settings
50.3, 40.9 and 7.7 frames/s; the detector's own time varies from run to run). Tracker: 713 objects
counted for 839 annotated (before `qc`: 1,199); per class pet 177 of 178, ecal 201 of 204,
mixed_plastic_rigid 80 of 81, pet_oleo 9 of 9, pead 146 of 217, mixed_plastic_soft 92 of 120,
cardboard 7 of 14, `metal` 1 of 16.

**Quality-control settings** (week 7, `reports/qc/`, Q-01 then Q-02; test scenes):

| | single threshold, default tracker | Q-01 (per-class thresholds, per-track IoU tracker) | Q-02, used (single threshold, belt tracker) |
|---|---|---|---|
| window purity error | 4.99 points | 3.96 points | 4.99 points |
| contamination alerts found / due | 4 / 4 (10 raised) | 1 / 4 (2 raised) | 4 / 4 (10 raised) |
| objects counted / annotated | 1,199 / 839 | 699 / 839 | 713 / 839 (22 broken tracks, 64 on nothing, 212 missed) |
| forecast purity error on detections | LSTM 11.39, persistence 8.23 | LSTM trained on detections 7.83, persistence 7.83 | LSTM trained on detections 7.12, persistence 8.27 |

Same object in consecutive frames: median IoU 0.25 (validation), so an IoU tracker cannot link it.
The belt moves all objects together by about 60 px per frame (spread 2 px); the belt tracker's
shift from the detections is within 10 px of the annotations' in every validation frame, and on
the annotated boxes it counts 867 objects for 866 (Q-02).

**Robustness** (week 8, `reports/robustness/`, R-01). Detector mAP@0.5 / classifier macro-F1, clean
0.455 / 0.655: blur sigma 3 0.179 / 0.184, JPEG quality 10 0.291 / 0.354, noise sigma 16 0.401 /
0.206. Another plant (ZeroWaste-f, coarse classes): 0.057 against 0.323. Annotated `metal` boxes:
3% detected as metal, 26% as `ecal`, 62% missed.

**Explanations** (2026-11-17, `reports/explain/`, X-01). Deletion test on 3,314 test crops, 20% of
each crop replaced: probability of the predicted class lost with the heatmap's region against a
random region of the same area, ResNet-18 last stage 0.221 / 0.084 (difference +0.137, interval
+0.126 to +0.149), stage before 0.250 / 0.151; GoogLeNet last stage 0.291 / 0.108 (+0.183, +0.170 to
+0.197), stage before 0.230 / 0.188. The last stage is shown first (validation: +0.139 against +0.057).

**Live dashboard, demo scene** (2026-11-17, played 4 times faster): 195 frames, 160 objects counted
(51 contaminants), mean purity 70.1%, sorting efficiency 68.1%, 2 contamination alerts (90 frames in
alert) and 2 forecast warnings, one followed by an alert; 34.0 frames/s at the end (29.4 ms per frame).
The same numbers as `run.bat demo`, as the dashboard runs the same chain.

**Hardware**: every planned network fits in the 4 GB GPU with mixed precision. Peak GPU memory:
classifiers 0.6 to 1.6 GB, detectors 1.2 to 2.1 GB allocated in the full runs, multi-task
segmentation 2,776 MiB peak in its full run (S-00, S-01).

## Tests run

| Test | Result |
|---|---|
| `test.bat`: 366 unit tests | all passed (2026-11-19, 02:10), none skipped: every artifact test checks the stored results of its stage |
| ... the three features of 2026-11-18 (41 tests) | the WARM factors pinned as printed and the estimate worked by hand; the four unknown scores (Mahalanobis and kNN on hand-made points), AUROC with ties, the threshold, the grouped bootstrap, the feature hook, the track rule; the queue (one frame in five, the cap), labelling, refused labels and ids, the refusal of test-scene crops; conditions B and C chosen by their rule; the review queue leaves the counted boxes unchanged on real frames; O-01 and A-01 re-derived from their saved scores |
| `train.bat smoke` with the stages `openset` and `active` (2026-11-19, 02:21 to 02:38, own window, `logs/smoke_20261119.log`) | passed: every stage on its subset, `openset` 3.2 min, `active` 2.8 min; then `test.bat`: 366 tests, OK, none skipped |
| Live dashboard with the three features (2026-11-19, 02:13 and 02:17) | a demo run at 4x, headless-Edge screenshots of Overview, Alerts and Review: same counts as before the features (160 objects, 51 contaminants, 2 alerts), 8 tracks flagged unknown, 194 crops queued, all marked as from a test scene; the label endpoint refuses a wrong label, a path in the id and another page's origin. Found and fixed: the side panel showed the threshold 0.3 (the queue's decoding score) instead of the counting threshold 0.7, also in the run summary and PDF (`Pipeline.count_threshold`, tested); a track whose mean score crossed the threshold twice was logged twice (now once per track); scores just under 0.7 read "0.70" on the Review page (now three decimals), and the correction menu was squeezed to two letters (own row). Chain at 4x: 61 ms per frame (29 ms before: the check, the lower decoding and the queue's writes) |
| ... live dashboard and explanations (53 tests, 2026-11-17) | Grad-CAM equals the class activation map on three architectures and adds up to the score minus the bias, a two-map network by hand; the dashboard's alert and forecast events, KPIs, buckets and columns on hand-made tables; a scripted run (no model) measured, saved, read back, exported as CSV and a 3-page PDF, stopped, failing; the server refuses other host names, POSTs from other pages or without JSON, paths outside its folders and run names that are not plain; the crop window equals that of `prepare`, and six stored test crops are cut again from their raw frames pixel for pixel; the case filters; explanations with the trained classifiers; the stored results of the stage `explain` re-derived (differences, stage choice on validation, case bank as a copy of tagged rows and of the prepared crops, numbers in the report); no control character in any text file |
| Live dashboard, every page (2026-11-17) | a demo run at 4x, then headless-Edge screenshots of the 7 pages: numbers as `run.bat demo`. Found and fixed: "-0" on the lowest axis tick (a negative zero from the tick arithmetic); a stat label and its value split over two lines; alert purities rounded to "65%" right at the 65% alert line (now one decimal); the Explainable AI page's link to a crop cleared its own argument before using it ("i must be a whole number"); class names cut short in the crop captions; the frame tab's "frame 194" counted from 0 while the live page counts from 1 |
| GUI with the **Live dashboard** button (2026-11-17) | rebuilt, no warnings; 4 Rust tests pass (the new one: the address read from the server's console, refused unless on 127.0.0.1); the server starts with the GUI's exact command line and prints the line the GUI reads. Window checked: on the student's request on 2026-11-17 at 21:40 the GUI was started from the Claude Code session and **Live dashboard** pressed (UI Automation): the second window opened with the server on 127.0.0.1:8765 and showed the page (captured with PrintWindow); the student then ran demos in it (real-time run: 84.5 ms per frame median, problem 28) |
| ... stage `qc` (14 + 5 tests) | the detection filter, motion tracking, the belt shift (common shift against entering and leaving objects, median refinement, fallback to the last shift) and the belt tracker (objects that move more than their size, missed frames), windows with annotation targets, greedy matching, F1 per threshold and the count-error breakdown on hand-made cases; every stored choice re-derived from the validation numbers by the rules of `configs/qc.yaml` |
| ... weeks 1 to 3 (111 tests) | gradient checks, optimizer rules, learning rules, prepared data, from-scratch rule, stored results |
| ... classifiers and convolution | ImageNet weights load into the own definitions (11,689,512 and 6,624,904 values); 3D convolution against a loop |
| ... detection (19 tests) | IoU, CIoU, NMS, COCO-style AP on hand-computed cases; task-aligned and RetinaNet assignment; box coding round trip; losses |
| ... segmentation, sequence, VAE, quality control, application | Dice, mIoU, area purity by hand; per-image mask loss equals the batched formula; hand-written LSTM and RNN steps equal PyTorch's; KL by hand; bounded log-variance keeps the VAE loss finite; tracker and purity windows by hand; the application chain on real frames of two sizes |
| ... stored results of weeks 4 to 8 | selection used validation only and the test split is read after it; kept epochs re-derived from the run files; the stored weights reproduce the reported scores; semantic scores from the stored confusion matrices; latency percentiles from the stored latencies; every "met / not met" sentence and every written reading against its number |
| `train.bat`, all eleven stages; `train.bat smoke` | passed (the full stages on 2026-11-14 to 16) |
| `train.bat smoke` and `test.bat`, the final check (2026-11-17, 20:57 to 21:09, at the student's request; brought forward from 20 Nov) | passed. Smoke: exit code 0 in 10.5 minutes, every step of every stage on its small subset, including `explain` (2.3 min); no traceback (the `nan` purity errors are the smoke detector, trained on 40 images, finding nothing, as before). Then `test.bat`: 325 tests, OK, none skipped. Run in its own window, logs in `logs/smoke_20261117.log` and `logs/test_20261117.log` (not in Git); no tracked file changed |
| `run.bat` with the trained models and the Q-02 settings (2026-11-16, 21:26 to 21:28) | passed. `demo`: scene 0008-1805, 195 frames, 28.8 frames/s, 160 objects counted for 174 annotated (`evaluate` on the JPEG frames: 161; the demo reads an MP4 of them); per class within 4 of `evaluate`. `demo --show`: the Tkinter window opens, plays at 12.7 frames/s and closes by itself; same count. `image` on one test frame and `video` on the test-frame folder (60 frames, 25.0 frames/s) write their outputs. Seen in the annotated video: track ids hold from frame to frame as the belt moves; alert banner and purity bar drawn. Found: the class-coloured labels had no background, so the blue `pet` labels were hard to read on the dark belt (fixed: each label sits on a filled box of its class colour, dark or white text by contrast, kept inside the frame; 3 unit tests; demo rerun 21:32, same count); in this scene the alert is on in 90 of 195 frames against 25 by the annotations (20 shared), the single threshold's false alerts |
| Figures inspected by eye | all 10 of the classification report; VAE samples and reconstructions; a robustness failure frame. Report sentences not supported by the data were rewritten (problems 13, 16 and 22) |

Not tested: `setup.bat install` (it would run pip against the network; everything is installed
here); `run.bat camera` (needs a webcam pointed at a belt; the models were not trained on anything
else). A folder of frames is read in name order, so names must sort in frame order (true for the
prepared SortWaste frames).

## Problems met and how they were handled

1. **Probe stalled without a GPU memory cap.** Fixed by capping the process; the trainers do the same.
2. **`if errorlevel 1` missed a killed process.** Fixed with an explicit non-zero test.
3. **Batch files with Unix line endings** did not run correctly. Converted; `.gitattributes` added.
4. **`train.bat` edited while running** restarted the probe. Since then `train.bat` is never edited
   during a run; changes are prepared in a copy and swapped in afterwards.
5. **Two ZeroWaste-f files with an unexpected name** stopped the first preparation run: second copies
   of training frames. Each frame is now used once (dataset card 4.4).
6. **Gradient check failed at first**: element-wise relative error punishes rounding noise; it now
   compares whole arrays by their norms, with a step of 1e-5.
7. **A sandbox assertion failed on real crops**: means are now accumulated in float64.
8. **The first baseline was not a fair reference**: its settings are now chosen on validation (F-01 to F-03).
9. **Nesterov diverged in the first optimizer comparison**: the learning rate was above its
   stability limit; the limits are now tested code (L-01).
10. **The curve-fitting demo underfitted at first**: 3,000 epochs instead of 600 (L-10).
11. **Training in the "channels last" memory layout was six times slower** (week 4): batch norm in
    float16 has no fast kernel for that layout on this GPU. Removed after measuring it; WasteCNN
    trains at about 2,300 crops/s.
12. **Two GPU processes at once slowed both about seven times** (week 4): on a 4 GB card the second
    process pushes memory into shared system RAM. Rule since then: one GPU job at a time.
13. **The first ImageNet weight check was wrong**: it trusted confident answers, and GoogLeNet with
    random weights is confident too. It now counts different answers and the agreement of the two
    networks, with seeded random networks as the control (C-03).
14. **The GoogLeNet weight test failed**: the released file holds 57 batch-norm step counters
    besides the weights. The loader now reports copied parameter values separately.
15. **A speed figure included cuDNN's algorithm search**: timing now follows an untimed pass (C-03).
16. **Sentences in generated reports that the data did not support** (for example the description
    of the 3D-convolution colours, and a claim about rerun differences) were rewritten after
    checking the figures and numbers. In three new unit tests the hand-computed expectation was wrong
    and the code right; the expectations were recomputed and corrected.
17. **RetinaNet learns slowly at first** (D-00). An overfitting test on 32 frames showed the
    pipeline is correct; the full run uses the designed settings and its curve is watched. It
    converged (validation mAP@0.5 flat at 0.42 from epoch 40; D-01).
18. **Segmentation ran out of GPU memory on its first full-data step** (S-00): the mask loss copied
    the 32 prototype maps once per positive point (760 positives, 1.6 GiB). The smoke run had too
    few objects per batch to show it. The loss is now computed per image and checkpointed (same
    value and gradients, unit-tested); one step on the 16 frames with the most objects peaks at
    2.3 GB of the 3.1 GB budget. Lesson: smoke runs check that code runs, not memory at full
    scale; the heaviest real batch is now tried before a long run.
19. **The segmentation run was stopped after epoch 3 because the laptop ran low on system memory**
    (22:55). It was not a failure of the training code: the run was started from the Claude Code
    session, which stops its background jobs when the computer is critically short of memory.
    Checkpoints are written to a temporary file and then renamed, so the checkpoint is whole and
    `train.bat` resumes from it. It happened again at 23:59 after epoch 37, although a log every
    2 minutes showed 3.8 to 4.1 GB of RAM free throughout and the training process steady at
    6.6 GB (no growth). Long runs must therefore be started in their own Command Prompt window,
    which the Claude Code session cannot stop.
20. **The first full VAE run failed at step 9 of epoch 1** (2026-11-15, 21:59) with a CUDA
    device-side assert in the binary cross-entropy. Replayed with a check after every step
    (scratchpad script): the encoder's log-variance had reached 103.7, `exp` overflowed float32,
    the KL term became inf, and with beta still 0 in the first warm-up epoch the loss was
    0 · inf = NaN; the NaN step corrupted the weights. Nothing holds the log-variance down while
    beta is 0, and Adam moves a 4,096-input linear layer by tens per step. Two fixes were tried
    for 35 epochs on the full training data: a warm-up that never uses beta 0 only just survived
    (log-variance 22, KL 381,944 in epoch 1), while bounding the log-variance to [-10, 10] was
    stable, with the bound active only in the first epochs (afterwards about [-7.5, -0.5]) and a
    lower training loss at epoch 35 (7,007 against 7,056). The bound is in
    `wsc/models/vae.py`; `tools/run_vae.py` now stops with a clear message on a non-finite loss;
    `tests/test_vae.py` has a test for it. The 1,200-crop smoke run had not shown the problem.
    Lesson: smoke subsets miss rare numerical failures; before a long run of a new model, its
    first epochs should be replayed on the full data with finiteness checks.
21. **A `train.bat` window opened from the Claude Code session said "'train.bat' is not
    recognized"** (2026-11-15, 23:27). Windows opened from that session inherit
    `NoDefaultCurrentDirectoryInExePath=1`, so cmd does not look in the current folder. Started
    again as `.\train.bat` at 23:31. The student's own Command Prompt does not have the setting.
22. **The VAE report's reading "the samples helped" claimed more than the design shows** (V-01):
    the samples are recognised as their class only at chance level, and adding them also changes
    the class weights. The wording in `tools/run_vae.py` was corrected and the report rebuilt from
    the saved results (no number changed); the artifact test checks the new reading.
23. **The approved VAE control "copies of real rare crops" would not have controlled anything**
    (found while writing it, 2026-11-16): a copied crop has half the loss weight but is seen twice,
    so each real image keeps its effective weight, unlike when VAE samples are added. The run used
    a control with the same reweighting and no samples instead (same cost); V-02.
24. **The rule for the per-class thresholds weighed purity error only** (Q-01): it adopted
    thresholds that raise fewer contamination alerts. Rules are fixed before a run, so the result
    stands; the trade-off goes to the student as a decision instead of being re-chosen on test.
    The student chose the single threshold on 2026-11-16 (Q-02).
25. **The tracker rule of Q-01 rewarded errors that cancel**: the lowest total count error picked
    `min_hits` 3, which dropped broken tracks and real objects alike (on validation 362 extra
    counts against 391 missed objects). Q-02 fixed a rule before its run that counts broken tracks,
    tracks on nothing and missed objects separately; the change rests on the validation diagnosis
    of Q-01, not on test results. Writing the belt tracker's tests also showed the per-track IoU
    tracker linking an object to a different object two frames later; the test was respaced to
    test what it meant to.
26. **The menu's image and video options failed on a pasted path** (found by the student, 2026-11-16):
    a path copied with "Copy as path" or dragged into the window arrives in quotes, and `run.bat` added
    its own, so the path split at the space in "PROJECTS (Deep Learning)" (`unrecognized arguments`).
    `run.bat` now drops quotes from the entered path and stops with a message on an empty one; both
    ways of entering the path were tried. Image mode's bar also said "objects counted: 0" (a track
    needs two frames); it now gives the purity of the image and the objects in it (tested).
    Next the student found that the menu's image option seemed to do nothing: it saved the result
    without showing it. The menu now shows the annotated image in a window until it is closed
    (`--show`), and the console lists the objects per class and the purity (tested with a
    stand-in window).
27. **The first submission zip, unpacked in a fresh folder, did not show its own state** (found by
    unpacking and running it, 2026-11-17): `train.bat status` listed every stage as not run, because
    the stage markers are not in Git, and two artifact tests failed instead of skipping without the
    prepared crops, which the zip leaves out. The markers are now packed, the two tests skip with a
    message, and the unpacked copy passes `test.bat` (270 tests, 21 skipped) and runs the
    application on a belt image with the same result as the original folder.
28. **The live dashboard's processing speed was about four times lower when the demo played in real
    time** (2026-11-17): 86 ms per frame at the footage's 5 frames per second against 22 to 29 ms when
    played 4 times faster, with the same chain on the same frames. Between frames the laptop's GPU
    drops to a low-power state and each frame then starts slowly. Not hidden: the dashboard shows the
    speed as measured, defines it, and states the reason and the comparison with the stream's own
    frame rate (USER_GUIDE 4.2, REPORT 7.3).
29. **Three paths in README.md and docs/USER_GUIDE.md held a backspace character** where `\b` was
    meant (found 2026-11-17 while editing): the documented weight file read
    `wasteyolo_r18` + backspace + `est.pt`, which does not exist. Fixed, and `tests/test_text_files.py`
    now fails on any control character in a text file of the repository.
30. **The submission zip left out one tracked file** (found 2026-11-17 by unpacking the zip of commit
    `9437abf`): the packager excluded all of `models/pretrained/` to keep out the third-party ImageNet
    weights, and with them the tracked class list `imagenet_classes.txt`, so `git status` in the
    unpacked copy showed it as deleted. Harmless (only a classifier retraining reads it, and it is
    downloaded again), but the copy was not exactly its commit. The exclusion now names the weight
    files only (`*.pth`), and `tests/test_package.py` checks that every tracked file goes in.
31. **The first version of the stage `openset` would have held every TACO photo in memory** (found by
    reading the code before its full run, 2026-11-18): the detector's coverage was computed after all
    crops were cut, from a dictionary of the decoded photos, about 24 MB each, some 17 GB for the 715
    photos on a 16 GB laptop. The smoke run (60 photos) had not shown it. The detector now runs on each
    photo while it is open, and only the crops are kept. Lesson, as in problem 18: a smoke run checks
    that code runs, not its memory at full scale.
32. **The test suite, started while `train.bat openset` trained in its own window, left 0.6 GB of RAM
    free** (2026-11-19, 00:21): the training process held 2.8 GB and the tests memory-map the prepared
    crops. The tests were stopped to protect the run (Claude Code also ends its own background jobs
    under memory pressure, problem 19) and run again after the GPU stages. Rule since then: no test
    suite during a long run.
33. **The first full run of `train.bat openset` failed in its last step** (2026-11-19, 01:35, after 90
    minutes): `AttributeError: 'UnknownCheck' object has no attribute 'flagged'`. Python loads a module
    once, when it is first imported. The stage had loaded `wsc/quality_control/openset.py` at its start
    (00:05), before `UnknownCheck.flagged` was added while it trained, and loaded `wsc/app/pipeline.py`,
    which calls it, only in its last step: an old module met a new one. The 8 trainings were complete
    and are skipped on a rerun, which recomputes the scores, TACO and the timing (about 15 minutes) with
    the same code throughout. Lesson, as problem 4 for `train.bat`: no file of `wsc/` or `tools/` is
    edited while a stage runs.

## Outstanding issues

| Issue | Needed from |
|---|---|
| SortWaste publishes no licence; check sheets and several report figures show SortWaste crops | decision whether the repository will be public; possibly an email to the authors |
| ZeroWaste licence statements conflict (CC BY-NC 4.0 vs CC BY 4.0) | none; treated as non-commercial |
| ZeroWaste "paper line" context is from memory of the paper | re-read the paper before the report cites it (`docs/REPORT.md` does not cite it; the generated `reports/robustness/` section 3 does) |
| The SortWaste published baselines (0.57 to 0.59 mAP@0.5), recorded at the design stage, are cited in `docs/REPORT.md` 1.3 | check the figure against the SortWaste paper before submission |
| RAM is nearly full during normal use | close browser and chat apps during long runs |
| 22 GB of redundant archives next to the project | decision whether to delete them |

Resolved: the ImageNet weights (95 MB) were downloaded and the week 4-6 GPU runs approved
(2026-11-14). Python: the student confirmed again on 2026-11-15 that it is permitted and will not
seek a written confirmation (traceability L1, accepted deviation). Git: local repository created
on 2026-11-15 with the student's approval; nothing is pushed anywhere. Class weighting: the
fine-tuned classifiers keep it and are not retrained without it (the student's decision of
2026-11-15, C-04); `reports/classify/` section 8 states it as a design decision. The application
keeps the stacked LSTM, although the tanh RNN scores better (purity error 5.74 against 6.37
points): the student's decision of 2026-11-14 (T-01). The headless OpenCV build needs no
replacement: the application shows video in a Tkinter window (`docs/DESIGN.md` 4.1). D-02, `vae`,
`evaluate` and `robustness` ran on 2026-11-15 and 16. Thresholds of the application: the single
threshold 0.7, not the per-class thresholds (the student's decision of 2026-11-16, Q-02). The
belt-motion tracker (e): approved and built on 2026-11-16 (Q-02). The project is individual and is
submitted on 2026-11-21 (the student, 2026-11-16); the dates in `docs/ROADMAP.md` were indicative.

## Deliverables (the 24 items of the brief)

| # | Deliverable | State |
|---|---|---|
| 1 | Working source code (Python instead of C++, see L1) | **completed and tested**: every pipeline stage has run in full (the last, `openset` and `active`, on 2026-11-19); 366 tests pass |
| 2 | Build files | **completed and tested** in the Python form: `requirements.txt`, `setup.bat` |
| 3 | Neural-network fundamentals module | **completed and tested** (`wsc/fundamentals/`, `wsc/learning_rules/`) |
| 4 | Tensor mathematics demonstrations | **completed and tested** (`wsc/tensor_math/`, `reports/fundamentals/tensor_sandbox.md`) |
| 5 | Gradient and unit tests | **completed and tested** (366 tests, none skipped) |
| 6 | Trained classification model | **completed and tested**: GoogLeNet, test macro-F1 0.655; three more architectures and 11 ablations (`models/classify/`) |
| 7 | Trained detection model | **completed and tested**: WasteYOLO-R18, test mAP@0.5 0.455 (target 0.45); RetinaNet-R18 0.438 and the D-02 rerun 0.452 for comparison (`models/detect/`) |
| 8 | Segmentation implementation | **completed and tested**: S-01, test mask mAP@0.5 0.418, mIoU 0.367 |
| 9 | LSTM temporal monitoring module | **completed and tested**: on annotation features (T-01) and retrained on detector features (Q-02: 7.12 points against 8.27 for persistence; Q-01 had tied) |
| 10 | VAE/GAN module | **completed and tested** (V-01, V-02); the samples are not recognisable as their class and do not help the classifier, which the report states |
| 11 | Purity and contamination controller | **completed and tested**, settings chosen on validation (Q-01, Q-02) and the student's threshold decision: all 4 due test alerts raised (6 false); belt-motion tracker, 713 of 839 objects counted. Measured weaknesses: objects the detector misses at 0.7 (metal 1 of 16, pead 146 of 217), false alerts |
| 12 | Command-line or desktop application | **completed and tested** (except the camera mode): `run.bat` demo, demo with window, video and image modes run with the trained models (2026-11-16); demo scene 160 of 174 objects counted at 28.8 frames/s; labels on filled boxes since 2026-11-16 21:32. A graphical front end (`gui.bat`, Tauri: Rust and a web view) added on the student's request on 2026-11-17: built, started, 4 Rust unit tests pass; the window checked on 2026-11-17 (see Tests run). The **live plant dashboard** (`dashboard.bat`, `run.bat dashboard`, the GUI's **Live dashboard** button; the student's request of 2026-11-17): **completed and tested** in the browser (every page with a demo run; 53 tests); also in the GUI's window (2026-11-17, 21:40). Since 2026-11-19 the chain flags unknown objects (flag only) and the dashboard has a Review page for uncertain detections and an impact card; checked with a demo run in screenshots |
| 13 | Saved model weights | **completed**: baselines, 21 classifier runs, LSTM, three detector runs, segmentation, VAE and rare-study classifiers (`models/`) |
| 14 | Training and evaluation logs | **completed**: one folder per run with metrics per epoch (`experiments/`), the experiment log |
| 15 | Confusion matrices and metric visualizations | **completed**: figures for every stage (classification 10, detection 4, segmentation 4, VAE 5, benchmarks 2, robustness 1 plus failure frames); the metric dashboard (2026-11-16): `reports/dashboard.html`, built by the stage `dashboard` from the stored results of every stage (`tools/build_dashboard.py`, `tests/test_dashboard.py`; with the Grad-CAM test since 2026-11-17); Grad-CAM figures (`reports/explain/`, 3); the live dashboard's charts of each run and of every saved run, and its PDF report per run; the metric dashboard's sections for the unknown-object check and active learning (2026-11-19) |
| 16 | Dataset documentation | **completed and tested** |
| 17 | Model documentation | **completed** (2026-11-16): `docs/MODEL_CARD.md` (the deployed detector and forecaster with their settings; the other trained models in its section 10); designs in `docs/DESIGN.md` section 3; each model in its report and in `docs/REPORT.md` |
| 18 | Technical report | **completed** as a complete draft (2026-11-16), awaiting the student's review: `docs/REPORT.md`, a summary and 13 chapters mapped to the compendium's rubric, every number traced to a stage report or experiment-log entry |
| 19 | Architecture diagram | **completed** (2026-11-16, updated 2026-11-17 with the stage `explain` and the live dashboard): `docs/DESIGN.md` section 4, as built: the stage pipeline, the application chain, the live dashboard and the package imports (Mermaid; render on GitHub or in a Markdown viewer with Mermaid) |
| 20 | Experiment log | **completed** (`docs/EXPERIMENT_LOG.md`: 32 entries, the last O-01 and A-01 of 2026-11-19) |
| 21 | Demonstration instructions | **completed** (2026-11-16): `docs/USER_GUIDE.md` (every mode, the window, the outputs) and `demo/DEMO_PLAN.md` (preparation, a 13-shot list of about 7 minutes with what to say, what not to do); the video itself is recorded by the student |
| 22 | Individual contribution record | partially implemented: `docs/CONTRIBUTION.md` drafted 2026-11-17 (how the work was done, with the AI assistant's role stated plainly; the student's recorded decisions with sources); sections 3 (the student's own account) and 4 (the declaration of AI assistance) await the student |
| 23 | Reproducibility instructions | **completed** (2026-11-16): `docs/USER_GUIDE.md` sections 2, 3 and 6, `docs/REPORT.md` 13.3; seeds, pinned `requirements.txt`, `setup.bat`, `train.bat`, `test.bat` |
| 24 | Final presentation content | **completed** as content (2026-11-16): `docs/PRESENTATION.md`, 17 slides with on-slide text, the figure for each from the repository, and speaker notes |

## Next steps

Plan to the submission on 2026-11-21 (agreed with the student on 2026-11-16):

| Day | Work |
|---|---|
| 16-17 Nov | report chapters 5 to 8 (done on the 16th) |
| 18 Nov | chapters 9 to 13 and the summary; model card; user guide (all done on the 16th) |
| 18-19 Nov (added) | the student's request of the 18th: impact estimate, unknown-object check with TACO, active learning (done; stages `openset` and `active` run; documents updated; committed on the 19th). `train.bat smoke` passed with the two new stages (02:21 to 02:38 on the 19th) and 366 tests after it; zip rebuilt with `package.bat`. Left: the student's review of REPORT 7.4, 7.5, 9.6 and the summary (the zip grew by about 350 MB: `models/openset` 224 MB, `models/active` 130 MB; `models/openset/stats.npz` is git-ignored and required by the packager) |
| 19 Nov | metric dashboard (a `train.bat` stage), as-built architecture diagram, demo plan, presentation content (all done on the 16th) |
| 17 Nov (added) | the student's request: live plant dashboard, Grad-CAM, the dark look (done, committed `9437abf`); packager fix (`5d190b2`); `train.bat smoke` and `test.bat` brought forward and passed; zip rebuilt. Left for the student: check **Live dashboard** in the GUI |
| 20 Nov | contribution record (drafted on the 17th; needs the student's own account), the student's name and roll number, review of every document, the video; after any change: `test.bat`, final commit, `package.bat` (it builds the zip from the last commit) |
| 21 Nov | submission |

The full clean rerun of every stage (about 11 GPU hours) is dropped: every stage has run in full and the
artifact tests check the stored results against the reports; a failure late in the week could not be
recovered. `train.bat smoke` and `test.bat` replace it; both passed on 2026-11-17 (see "Tests run").

Submission (the student, 2026-11-16): the report stays Markdown in the repository (`docs/REPORT.md`);
the project is handed in as a zip of the repository with **all trained weights** (about 0.7 GB of
`models/`, without the smoke runs and the detection caches) and the demo video
(`demo/sortwaste_test_scene.mp4`, 8.4 MB), so every reported score can be reproduced without
retraining. No dataset, prepared data or application output goes into it.
