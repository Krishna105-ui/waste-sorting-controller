# Eight-Week Roadmap

Follows the compendium's recommended plan. Each week ends with a check that can be run from a batch
file, and each week adds its stage(s) to `train.bat`, so the whole pipeline stays one command.

Revised 2026-11-13 for the switch from C++ to Python (`docs/DESIGN.md`, section 0). The weekly
content is unchanged; the toolchain work of week 1 is gone and "LibTorch C++" became "PyTorch".

Dates are indicative (work started 2026-11-12). The real submission date is **2026-11-21** (the student,
2026-11-16): the work of weeks 1 to 7 was done by 2026-11-16, and week 8 runs from 2026-11-16 to 20.
Requirement IDs refer to `REQUIREMENTS_TRACEABILITY.md`. Training-time figures are estimates derived
from the GPU probe (`reports/hardware/`); they will be replaced by measured times as stages run.

| Week | Dates | Theme | New `train.bat` stages | State |
|---|---|---|---|---|
| 1 | Nov 12-18 | Problem definition, dataset audit, environment, data preparation | `audit`, `probe`, `prepare` | **done** (2026-11-13), except the first Git commit |
| 2 | Nov 19-25 | Tensor mathematics, neurons, MLP, gradient checks, SVD | `fundamentals`, `smoke` | **done** (2026-11-13) |
| 3 | Nov 26-Dec 2 | Learning rules, optimizers, initialization, regularization | `learning` | **done** (2026-11-13) |
| 4 | Dec 3-9 | CNN classification, 2D/3D convolution | `classify` | **done** (2026-11-14) |
| 5 | Dec 10-16 | Detection and segmentation | `detect`, `segment` | written and tested; full runs in progress (started 2026-11-14) |
| 6 | Dec 17-23 | LSTM stream monitor, conditional VAE | `lstm`, `vae` | LSTM **done** (2026-11-14); VAE written and tested, run queued |
| 7 | Dec 24-30 | Integration: application, quality control, benchmarking | `evaluate`; `run.bat` | written and tested with the smoke-run detector; run queued |
| 8 | Dec 31-Jan 6 | Final experiments, report, dashboard, demo | (full clean rerun) | |

## Week 1: problem definition, audit, environment, data preparation

Done:
1. Dataset audit, dataset card, design, traceability matrix, batch stage runner (2026-11-12).
2. `setup.bat` (environment check), `test.bat` (unit tests), `requirements.txt`.
3. `tools/prepare_data.py` as stage `prepare`: resized frames, cleaned labels, clean split lists
   (dataset-card decisions 4.3 to 4.5), object crops, stream table, visual check sheets.
4. 25 unit tests, among them: no frame and no object is shared between splits.

Open: `git init` and the first commit (waits for the student's go-ahead and the decision whether
the repository will be public, because of the SortWaste licence).

Exit check, passed 2026-11-13: `setup.bat` reports everything present; `train.bat prepare` writes
`data/processed/` and `data/splits/`; `test.bat` passes. Covers: CT8b, CT8c, P2.

## Week 2: fundamentals from scratch (NumPy only, no PyTorch)

1. McCulloch-Pitts neuron, sigmoid neuron, dense layer, MLP with forward pass, loss
   (MSE, cross-entropy) and backpropagation written by hand.
2. Numerical gradient checker; unit tests require relative error below 1e-6 in double precision.
3. Tensor sandbox: creation, reshape, broadcasting, inner and outer products,
   a small expression graph with reverse-mode gradients, verified by finite differences.
4. SVD: singular-value spectrum of 32x32 object crops, rank-k reconstruction error,
   PCA features (k = 64) as the MLP's input.
5. Baseline: MLP on SVD features of SortWaste crops, 8 classes. This is the number every CNN must beat.
6. A unit test that fails if any fundamentals module imports PyTorch.

Exit check: `test.bat` passes the gradient checks; `train.bat fundamentals` writes loss curves and
the baseline macro-F1. CPU only, minutes. Covers: CT1, CT2, U1.1-U1.3, U1.5, U1.6, U2.1-U2.3.

**Done 2026-11-13.** All six items exist and are tested (79 unit tests in total). Result of item 5:
the MLP reaches a test macro-F1 of 0.252 (majority class 0.051, softmax regression 0.215), after
its learning rate, weight decay and class weighting were chosen on validation. Added beyond the
plan: classification metrics with bootstrap intervals over objects (`wsc/evaluation/`), a first
SGD-against-momentum comparison, a weight-decay study on the baseline, and `train.bat smoke`.
Report: `reports/fundamentals/FUNDAMENTALS_REPORT.md`; history: `docs/EXPERIMENT_LOG.md`.

## Week 3: learning rules, optimizers, regularization

1. Optimizers in the NumPy MLP: batch GD, SGD, Momentum, Nesterov; same task, same initial weights.
   (The four update rules already exist and are unit-tested; week 3 adds the comparison.)
2. Hebbian rule (unbounded growth), Oja's rule (converges to the first principal direction, checked
   against week 2's SVD), winner-take-all competitive learning on crop colour features, delta rule,
   and a restricted Boltzmann machine trained by contrastive divergence on binarised crops.
3. Activation study: step, sigmoid, tanh, ReLU (gradient flow and training curves).
4. Initialization study: zeros, small normal, Xavier, He.
5. A written comparison of how these rules differ from error-correction learning.

Exit check: `train.bat fundamentals` reproduces every figure from fixed seeds. CPU only.
Covers: CT4, U1.4, U3.1-U3.6, part of CT3.

**Done 2026-11-13**, as its own stage `train.bat learning` (60 seconds) rather than as an extension
of `fundamentals`, so that week 2's seven-minute run does not have to repeat. All five items exist
and are tested; the stage uses the training and validation splits only. Added beyond the plan: a
Hopfield associative memory and an MLP regression (the "association" and "approximation" demos of
the syllabus), the stability limits of the optimizers as tested code, and a test file that asserts
every written conclusion of the report against the run. Item 5 is section 10 of
`reports/learning/LEARNING_REPORT.md`; the findings are in `docs/EXPERIMENT_LOG.md`, L-01 to L-10.

## Week 4: classification with PyTorch

1. Crop dataset with training-only augmentation.
2. Trainer: mixed precision (autocast and gradient scaler), cosine schedule with warm-up,
   checkpoints, resume, early stopping, CSV logs, run metadata (parameters, seed, time, peak memory).
3. Models: WasteCNN (scratch), ResNet-18 and GoogLeNet (own definitions, ImageNet weights, fine-tuned).
4. Controlled ablations on WasteCNN, one factor at a time: batch norm, dropout, weight decay,
   augmentation, learning rate, initialization. About 20 short runs.
5. 2D convolution feature maps; 3D convolution over consecutive SortWaste frames.
6. Metrics: accuracy, per-class precision and recall, macro-F1, confusion matrix; per-object
   aggregation and bootstrap over objects, because crops of one object are not independent.

Needs first: approval for the 95 MB ImageNet weight download and for the GPU runs.
Estimated GPU time: about 10 to 15 minutes per fine-tuning run, 1.5 to 2 hours for the ablation grid.
Exit check: `train.bat classify` produces the classification benchmark table.
Covers: CT3, CT6a, CT6e (classification side), U3.7, U3.8, P7b.

**Done 2026-11-14.** All six items exist and are tested; 21 runs, 125 minutes of training, 145
minutes for the stage (estimate: 2 to 3 hours). Result: GoogLeNet fine-tuned from ImageNet, test
macro-F1 0.655 (0.606 to 0.694), against 0.614 for ResNet-18, 0.569 for WasteCNN and 0.252 for the
week-2 baseline. Added beyond the plan: ResNet-18 from random weights as the transfer-learning
control (0.477), three seeds of the reference to judge the ablations, class weighting as a twelfth
factor (the largest positive effect, +0.080), and a check that the ImageNet weights load correctly.
Report: `reports/classify/CLASSIFY_REPORT.md`; history: `docs/EXPERIMENT_LOG.md` C-01 to C-03.

## Week 5: detection and segmentation with PyTorch

1. Detection data pipeline: letterbox to 640x384, flips, colour jitter, scale jitter, mosaic if time allows.
2. WasteYOLO-R18: ResNet-18 backbone, PAN neck, anchor-free decoupled head; task-aligned assignment,
   CIoU + distribution focal + BCE losses; decoding and NMS. All written in this repository.
3. RetinaNet-R18: FPN, anchors, focal loss. Same data, same evaluator.
4. Instance masks (prototype branch) and semantic head on ZeroWaste-f.
5. COCO-style evaluator (box and mask AP), mIoU and Dice; unit-tested on hand-computed cases.
6. Quality-control prototype: purity proxies and contamination rule on ground truth.

Estimated GPU time: about 2 to 3 hours per detector at 100 epochs; three long runs, best run overnight.
A 5-minute smoke run on 64 images precedes every long run.
Exit check: `train.bat detect` and `train.bat segment` produce the detection and segmentation tables.
Covers: CT5, CT6b-CT6e, P7a.

## Week 6: sequence and generative models

1. Windows over the stream table (already written by `prepare`) inside the 28 scenes.
2. Vanilla tanh RNN vs stacked LSTM; target: next-window class composition and purity; baselines:
   persistence and moving average. Second evaluation on features produced by the detector.
3. Conditional VAE on 64x64 crops: reconstructions, class-conditional samples, latent-space plot.
4. Rare-class study: classifier trained with and without VAE samples for `metal`, `cardboard`,
   `pet_oleo`; evaluated on real validation and test data only.

Estimated GPU time: under 1 hour in total.
Exit check: `train.bat lstm` and `train.bat vae`. Covers: CT7a, CT7b, U5.1, U5.2, P9a, P9b.

**LSTM done 2026-11-14** (items 1 and 2; CPU, 2 minutes): on the test scenes both learned models
beat persistence and moving average; the tanh RNN beats the LSTM (purity error 5.74 against 6.37
points). Experiment log T-01. The second evaluation on detector features is part of stage
`evaluate`. Items 3 and 4 (VAE) are written and smoke-tested; their run is queued.

## Week 7: integration

1. Application (`wsc.app`) with image, video, camera, benchmark and report modes; `run.bat` menu.
2. IoU tracker for counting unique objects; counting error against SortWaste track ids.
3. Quality-control module on live detections: stream selector, purity, alerts, trend, LSTM forecast.
4. Inference benchmark: FPS, latency percentiles, GPU and CPU memory, model size, FP32 vs FP16, GPU vs CPU.
5. End-to-end tests; outputs to CSV, JSON, annotated image and video.

Exit check: `run.bat` processes a sample image, a video assembled from SortWaste test frames and
the webcam; `train.bat evaluate` writes `reports/benchmarks/`. Covers: CT9e-CT9g, P10a, S2.

## Week 8: evaluation and submission

1. Final runs with fixed seeds from a clean checkout: `setup.bat`, `train.bat`.
2. Robustness tests (brightness, blur, noise, compression, cross-dataset with the coarse taxonomy).
3. Error analysis: failure sheets, per-class and per-size breakdown, rare-class confidence intervals.
4. Metric dashboard, technical report, model card, user guide, as-built architecture diagram,
   deployment go/no-go recommendation with responsible-use limits.
5. Demonstration video plan and recording, contribution record, presentation outline.

Exit check: every row of the traceability matrix is DONE or carries a written reason.
Covers: CT8f, CT10a-CT10f, P10b, P10c, MA4.

## Things that could move the plan

| Risk | Early sign | Fallback |
|---|---|---|
| The course does not accept Python after all | the instructor's written answer | the model designs carry over to LibTorch unchanged, but the C++ toolchain (7 to 9 GB) and roughly two extra weeks would be needed: ask early |
| The task-aligned assigner is slow or unstable | detector smoke run does not reduce loss | simpler centre-sampling assignment (FCOS-style) for the YOLO head |
| Instance masks eat week 5 | box detector not finished by mid-week | ship detection + semantic segmentation first; instance masks move to week 6 |
| GPU memory spills into shared RAM and training crawls | steps suddenly 10x slower | the trainer caps its GPU memory so this becomes a clean error; lower batch size |
| Rare-class AP too noisy to compare models | confidence intervals overlap | report mAP over the five frequent classes as the comparison metric, rare classes separately |
