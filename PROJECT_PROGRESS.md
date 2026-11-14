# Project Progress

Waste Sorting and Recycling Quality Controller (Project 07, CSAI3027P).
Last updated: 2026-11-15, 01:00. Weeks 4 and 5 (detection) finished; segmentation paused after epoch 37 of 100 (problem 19); the next `train.bat` call is prepared.

## Current phase

**Week 4 (CNN classification) is finished: 21 GPU runs, test macro-F1 0.655 for the selected
GoogLeNet against 0.252 for the week-2 baseline.** **Detection (week 5) is finished: the selected
WasteYOLO-R18 reaches test mAP@0.5 0.455 and a count-purity error of 5.0 points per 5 s window;
both provisional targets are met.** The LSTM stage has run in full (CPU). The code of segmentation,
the conditional VAE, quality control, the application and the end-to-end evaluation is written,
unit-tested and smoke-tested.

The overnight run (`train.bat`, started 18:17) finished `detect` at 22:40; `segment` then ran out of
GPU memory on its first step (problem 18). The mask loss was fixed and checked on the heaviest real
batches, and `train.bat` was restarted at 22:49. The run was stopped from outside twice because
the laptop was low on system memory (problem 19): after epoch 3 (22:55) and, after resuming, after
epoch 37 (23:59). Validation score so far (mean of mask mAP@0.5:0.95 and mIoU): 0.176 at epoch 5,
0.251 at epoch 30, 0.242 at epoch 35; mask mAP@0.5 0.33, mIoU 0.30 to 0.32. The checkpoint is
complete.

**Next `train.bat` call (to be started in its own Command Prompt window, about 4.5 hours):**
`detect` trains only the approved WasteYOLO-R18 rerun (D-02, about 1.7 h with re-evaluation;
the two finished runs are kept), then `segment` resumes at epoch 38 (up to about 1.8 h), then
`vae` (about 30 min), `evaluate` (about 15 min) and the approved `robustness` stage (about
10 min). The `train.bat` with the stage `robustness` is now in place (2026-11-15, 00:55).

GPU runs of weeks 4 to 6 were approved by the student on 2026-11-14, each after a passing smoke
test. Week 7-8 GPU runs, new downloads and architecture changes still need approval.

**Language: Python**, on the student's statement of 2026-11-13 that it is permitted. The written
compendium still says "C, C++ or Java", so the permission should be confirmed by the instructor in
writing (`REQUIREMENTS_TRACEABILITY.md`, row L1; `docs/DESIGN.md`, section 0).

## Completed and verified

| Item | Evidence | How to re-check |
|---|---|---|
| University requirements read (compendium + PBL guidelines) | `REQUIREMENTS_TRACEABILITY.md`, 68 rows | read the file |
| Hardware and software inspection | `docs/DESIGN.md` section 1 | `setup.bat` |
| Dataset audit, dataset card | `reports/dataset_audit/`, `docs/DATASET_CARD.md` | `train.bat audit` (17 s from cache) |
| GPU feasibility probe | `reports/hardware/` | `train.bat probe` (about 25 min) |
| Batch stage runner, environment check | `train.bat` (10 pipeline stages), `setup.bat` | `train.bat status`, `setup.bat` |
| Data preparation (week 1) | `tools/prepare_data.py`, `reports/prepare/PREPARE_REPORT.md` | `train.bat prepare` (100 s) |
| Neurons, MLP with hand-written backpropagation, gradient checks, tensor sandbox, SVD, baseline classifiers (week 2) | `wsc/fundamentals/`, `wsc/tensor_math/`, `reports/fundamentals/` | `train.bat fundamentals` (about 7 min) |
| Optimizer, activation and initialization studies; Hebb, Oja, competitive learning, delta rule, RBM, Hopfield (week 3) | `wsc/learning_rules/`, `reports/learning/` | `train.bat learning` (about 1 min) |
| **CNN classification (week 4)**: WasteCNN, ResNet-18 and GoogLeNet with ImageNet weights, ResNet-18 from scratch, 11 one-factor experiments, 2D feature maps, 3D convolution | `reports/classify/CLASSIFY_REPORT.md` (10 figures), `models/classify/` | `train.bat classify` (145 min; a rerun skips finished runs: 2.5 min) |
| **LSTM stream monitor (week 6)**: stacked LSTM against tanh RNN, persistence and moving average | `reports/lstm/LSTM_REPORT.md` (3 figures) | `train.bat lstm` (about 2 min, CPU) |
| Detectors, segmentation, VAE, quality control, application, end-to-end evaluation: written and smoke-tested | `wsc/models/`, `wsc/train/`, `wsc/quality_control/`, `wsc/app/`, `tools/run_*.py` | `train.bat smoke`, `test.bat` |
| Detector learning checks on 256 frames | `docs/EXPERIMENT_LOG.md` D-00 | |
| **Object detection (week 5)**: WasteYOLO-R18 and RetinaNet-R18 trained in full, benchmark, per-class AP, speed, purity and alerts on the test scenes | `reports/detect/DETECT_REPORT.md` (4 figures, 4 sample frames), `models/detect/`, D-01 | `train.bat detect` (264 min; a rerun skips finished runs); 7 result checks in `tests/test_detect_artifacts.py` pass |
| Unit tests: 230, all passing; 22 of them wait for the runs of weeks 5 to 8 | `tests/` (25 files) | `test.bat` (1 to 3 min) |
| Local Git repository, first commit `282f6c3` (582 files, 21.7 MB; no datasets, weights or outputs) | `.git/`, `.gitignore` | `git log` |
| Week 8 stage `robustness` (corruptions, cross-dataset, error analysis): written and smoke-tested, not run | `tools/run_robustness.py`, `wsc/evaluation/robustness.py` | added to `train.bat` after the overnight run |
| Experiment log | `docs/EXPERIMENT_LOG.md`: F-01 to F-03, L-01 to L-10, T-01, C-01 to C-04, D-00, D-01, S-00 | |

## Measurements made so far

**Datasets** (audit): ZeroWaste-f 4,503 frames, 26,766 objects, 4 classes, polygons and masks.
SortWaste (not RealWaste) 5,261 frames, 87,525 boxes of 5,511 physical objects, 8 classes, track ids.

**Prepared data**: 9,644 frames at 960x540 (2.06 GB). SortWaste 3,590 / 780 / 776 frames after
removing 115 training frames; no object shared between training and val or test; 13 objects shared
between val and test. Object crops 15,225 / 3,384 / 3,314 from 3,824 / 854 / 839 objects.

**Fundamentals and learning rules** (weeks 2 and 3): backpropagation agrees with finite
differences to 2.1e-10; baseline MLP on 64 SVD features, test macro-F1 0.252 (0.231 to 0.273),
majority class 0.051. Details in the two reports and in the experiment log, F-01 to L-10.

**Classification** (week 4, `reports/classify/`, experiment log C-01 to C-03). Test macro-F1 per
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
  networks were trained only with class weighting (open point below).
- Weakest class: `cardboard` (F1 0.345, a third of its crops called `pead`).
- 3D convolution over 8 frames equals its loop definition to 2.2e-16; on this belt edges single out
  objects better than motion (3.81 against 2.33).

**Stream monitor** (week 6, `reports/lstm/`, T-01). Test purity error of the next 2 s, in
percentage points: LSTM 6.37, tanh RNN 5.74, persistence 7.29, moving average 7.74. Both learned
models beat both baselines; the smaller RNN beats the LSTM. The application keeps the LSTM (the
student's decision).

**Detection** (week 5, `reports/detect/`, D-01). SortWaste test frames, 8 classes:

| model | epochs run | val mAP@0.5 | test mAP@0.5 | test mAP@0.5:0.95 | ms per frame | test purity error |
|---|---|---|---|---|---|---|
| WasteYOLO-R18 (**selected**) | 55 of 100 (early stop, kept 30) | 0.454 | 0.455 | 0.332 | 13.6 (fp32) | 5.0 points |
| RetinaNet-R18 | 60 of 60 | 0.419 | 0.438 | 0.284 | 21.1 (fp16) | 5.7 points |

- Both provisional targets met by WasteYOLO-R18 (mAP@0.5 0.45, purity error 8 points), the mAP
  target only just.
- Rare contaminants are the weak point: test AP@0.5 `cardboard` 0.038 (14 objects), `metal` 0.197
  (16 objects). Frequent classes: `pet` 0.764, `ecal` 0.659.
- Alerts (contaminant share above 35% in a 5 s window): WasteYOLO raised 10, 4 were due, all 4
  found. At its quality-control threshold it under-counts (bias -3.2 points).
- WasteYOLO stopped early with its learning rate still at 0.0045 (cosine schedule over 100 epochs):
  a rerun with a fitted schedule is a candidate (outstanding issues).
- Speed per 640x384 frame including decoding and NMS, median: WasteYOLO 13.6 ms in float32 (73
  frames/s), slower in float16 (18.3 ms).

**Hardware**: every planned network fits in the 4 GB GPU with mixed precision. Peak GPU memory:
classifiers 0.6 to 1.6 GB, detectors 1.2 to 2.1 GB allocated in the full runs, multi-task
segmentation 2.3 GB on its heaviest batch (S-00).

## Tests run

| Test | Result |
|---|---|
| `test.bat`: 229 unit tests | all passed (2026-11-14); 29 skipped until their stages have run (artifact tests of detect, segment, vae, evaluate, robustness) |
| Since then: 1 new test (per-image mask loss = batched formula, S-00); the 7 detection result tests run on the real results | passed (2026-11-14, 23:00) |
| ... weeks 1 to 3 (111 tests) | gradient checks, optimizer rules, learning rules, prepared data, from-scratch rule, stored results |
| ... classifiers and convolution | ImageNet weights load into the own definitions (11,689,512 and 6,624,904 values); 3D convolution against a loop |
| ... detection (19 tests) | IoU, CIoU, NMS, COCO-style AP on hand-computed cases; task-aligned and RetinaNet assignment; box coding round trip; losses |
| ... segmentation, sequence, VAE, quality control, application | Dice, mIoU, area purity by hand; hand-written LSTM and RNN steps equal PyTorch's; KL by hand; tracker and purity windows by hand; the application chain on real frames of two sizes |
| ... stored results of week 4 (9 tests) | selection used validation only and the test split is read after it; ablation flags follow the seed spread; the stored weights reproduce the reported test scores |
| ... stored results of weeks 5 to 7 (30 tests, 5 already active for the LSTM) | kept epochs and selections re-derived from the run files; the test split is read only after every decision; semantic scores from the stored confusion matrices; latency percentiles from the stored latencies; every "met / not met" sentence against its number. Dry-run on the smoke outputs with `WSC_ARTIFACT_SUFFIX=_smoke` |
| `train.bat classify`, `lstm`, `smoke`; `train.bat` up to `classify` | passed |
| All 10 figures of the classification report inspected by eye | readable; three report sentences were not supported by the data and were rewritten (problems 13 and 16) |

Not tested: `setup.bat install` (it would run pip against the network; everything is installed here).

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

## Outstanding issues

| Issue | Needed from |
|---|---|
| WasteYOLO-R18 rerun (D-02) and the stage `robustness`: approved 2026-11-15, configured, waiting for the next `train.bat` call | the student starts `train.bat` in a Command Prompt window |
| **Fine-tuned classifiers without class weighting?** WasteCNN gained 0.080 macro-F1 without it, but its recall of the rare contaminants fell (metal 0.74 to 0.32, cardboard 0.41 to 0.16; experiment log C-04). Recommended on 2026-11-15: keep the weighting (catching contaminants is the purpose of the system) and report the trade-off as a design decision | the student's decision (not taken yet) |
| SortWaste publishes no licence; check sheets and several report figures show SortWaste crops | decision whether the repository will be public; possibly an email to the authors |
| ZeroWaste licence statements conflict (CC BY-NC 4.0 vs CC BY 4.0) | none; treated as non-commercial |
| ZeroWaste "paper line" context is from memory of the paper | re-read the paper before the report cites it |
| RAM is nearly full during normal use | close browser and chat apps during long runs |
| 22 GB of redundant archives next to the project | decision whether to delete them |
| Individual or team project; submission date | the student |

Resolved: the ImageNet weights (95 MB) were downloaded and the week 4-6 GPU runs approved
(2026-11-14). Python: the student confirmed again on 2026-11-15 that it is permitted and will not
seek a written confirmation (traceability L1, accepted deviation). Git: local repository created
on 2026-11-15 with the student's approval; nothing is pushed anywhere. The application keeps the stacked LSTM, although the tanh RNN scores better (purity
error 5.74 against 6.37 points): the student's decision of 2026-11-14 (T-01). The headless OpenCV build needs no replacement: the application shows video in a
Tkinter window (`docs/DESIGN.md` 4.1).

## Deliverables (the 24 items of the brief)

| # | Deliverable | State |
|---|---|---|
| 1 | Working source code (Python instead of C++, see L1) | partially implemented: every stage is written and smoke-tested; segmentation, VAE and evaluation are running |
| 2 | Build files | **completed and tested** in the Python form: `requirements.txt`, `setup.bat` |
| 3 | Neural-network fundamentals module | **completed and tested** (`wsc/fundamentals/`, `wsc/learning_rules/`) |
| 4 | Tensor mathematics demonstrations | **completed and tested** (`wsc/tensor_math/`, `reports/fundamentals/tensor_sandbox.md`) |
| 5 | Gradient and unit tests | **completed and tested** for everything that exists (229 tests; the artifact tests of weeks 5 to 8 are written and wait for their runs) |
| 6 | Trained classification model | **completed and tested**: GoogLeNet, test macro-F1 0.655; three more architectures and 11 ablations (`models/classify/`) |
| 7 | Trained detection model | **completed and tested**: WasteYOLO-R18, test mAP@0.5 0.455 (target 0.45); RetinaNet-R18 0.438 for comparison (`models/detect/`, D-01) |
| 8 | Segmentation implementation | partially implemented: written, smoke-tested; full run at epoch 37 of 100, paused (problems 18 and 19) |
| 9 | LSTM temporal monitoring module | **completed and tested** on annotation features (T-01); the run on detector features is part of `evaluate` |
| 10 | VAE/GAN module | partially implemented: written, smoke-tested; full run queued |
| 11 | Purity and contamination controller | partially implemented: evaluated on detections (test purity error 5.0 points, 4 of 4 due alerts raised, 6 false); counting with the tracker follows in `evaluate` |
| 12 | Command-line or desktop application | partially implemented: `run.bat` with demo, video, image and camera modes, tested with the smoke-run detector |
| 13 | Saved model weights | partially implemented: baselines, 21 classifier runs, LSTM, both detectors; segmentation and VAE weights follow |
| 14 | Training and evaluation logs | partially implemented: one folder per run with metrics per epoch (`experiments/`) |
| 15 | Confusion matrices and metric visualizations | partially implemented: classification complete (10 figures); detection: curves, per-class AP, precision-recall, purity (4 figures); the detection confusion matrix is part of `robustness`; segmentation follows |
| 16 | Dataset documentation | **completed and tested** |
| 17 | Model documentation | partially implemented: designs in `docs/DESIGN.md` section 3; classifiers documented in their report; model card in week 8 |
| 18 | Technical report | pending (the generated reports and the experiment log are its raw material) |
| 19 | Architecture diagram | partially implemented: design diagram plus the as-built module table (`docs/DESIGN.md` 4.1); final diagram in week 8 |
| 20 | Experiment log | partially implemented (`docs/EXPERIMENT_LOG.md`: 21 entries) |
| 21 | Demonstration instructions | partially implemented: `README.md` section "The application"; demo plan in week 8 |
| 22 | Individual contribution record | pending |
| 23 | Reproducibility instructions | partially implemented (`README.md`, seeds, `setup.bat`, `train.bat`, `test.bat`) |
| 24 | Final presentation content | pending |

## Next steps

1. Paused on 2026-11-15 at the student's request: the run starts when the student says CONTINUE. The
   student then starts `train.bat` in a Command Prompt window (about 4.5 hours, see above).
2. While it runs: check each stage as it finishes (figures by eye, report sentences against the
   numbers, artifact tests) and write the log entries D-02, segmentation, VAE, evaluation and
   robustness. Meanwhile, no GPU work: drafts of the technical report, model card, user guide and
   demo plan.
3. After the run: `test.bat`, update this file and the traceability, commit.

Week 8: robustness tests, error analysis, technical report, metric dashboard, model card, user
guide, demo plan, contribution record, final clean rerun.
