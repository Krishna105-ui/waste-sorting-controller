# Final Presentation: Slide Content

> **The slide deck is `docs/PRESENTATION.pptx`** (2026-11-22, 16 slides with speaker notes, organised by the
> viva rubric: problem, data and leakage, architecture and hyperparameters, forward and backward pass,
> pipeline and contributions, metrics, baselines, error analysis, reproducibility). Fill in the name and
> roll number on slide 1 and the own account on slide 11. The content below is the earlier 17-slide
> outline of 2026-11-16, kept for reference.

Content for the final presentation (deliverable 24): 17 slides of about one minute each. Per slide:
the title, the text on the slide (short; the speaker says the rest), the figure to put on it (all in the
repository), and speaker notes. Every number comes from `docs/REPORT.md` and `reports/dashboard.html`.

---

### 1. Waste Sorting and Recycling Quality Controller

**On the slide:** Project 07, Deep Learning PBL (CSAI3027P) · *[name, roll number]* · November 2026 ·
a camera over a sorting belt that names, counts and checks the waste.

**Figure:** `docs/figures/app_frame_120.jpg`

**Notes:** One sentence: a system that watches a waste-sorting belt and tells the operator how clean
the plastic stream is, and when it is not.

---

### 2. The problem

**On the slide:**
- Sorted streams are sold on their purity; contamination lowers the price or rejects the bale
- Purity is checked by hand, by sampling, after the material has passed
- The controller, per frame: each object and its material · each object counted once · count purity
  of the plastic stream over 5 s · alert above 35% contaminants · forecast of the next 2 s

**Figure:** `docs/figures/app_frame_120.jpg` (the bar and the alert banner)

**Notes:** Stress "count purity": a share of objects seen in images, never the mass purity of a bale.

---

### 3. Requirements turned into acceptance tests

**On the slide:** the targets, set before any model was trained, and the results on the test split

| Need | Target | Result |
|---|---|---|
| find the objects | mAP@0.5 ≥ 0.45 | 0.455 |
| name the material | macro-F1 ≥ 0.40 | 0.655 |
| purity an operator can use | error ≤ 8 points | 4.99 |
| keep up with the belt | ≥ 15 frames/s | 44.2 |
| fit a 4 GB GPU | ≤ 1.5 GB | 110 MiB |

**Figure:** the acceptance tiles of `reports/dashboard.html` (screenshot)

**Notes:** All met; detection only just. Every choice was made on validation data; the test split was
scored once.

---

### 4. Data and its governance

**On the slide:**
- SortWaste: 2 videos of one plant, 8 classes, objects tracked across frames (5 fps)
- ZeroWaste-f: a second plant, with polygon masks
- Audit before modelling: 140 objects shared between official splits → 115 training frames removed
- 87,525 boxes are only 5,511 objects; rare classes: 16 metal, 14 cardboard, 9 PET-oil objects in test
- Licences: SortWaste none stated, ZeroWaste-f non-commercial → coursework only, nothing redistributed

**Figure:** none, or the class table of `docs/DATASET_CARD.md` section 3

**Notes:** The leakage finding is the governance point: without it the test scores would be
optimistic.

---

### 5. Architecture

**On the slide:**
- 13 stages run by `train.bat`, from audit to dashboard; resumable; a halt at the first failure
- The application: detector → which detections count → tracker → purity and alerts → forecast
- Python: PyTorch for the deep models, NumPy for the from-scratch fundamentals (the student's
  statement that Python is permitted; the compendium names C, C++ or Java)

**Figure:** the pipeline and runtime diagrams of `docs/DESIGN.md` section 4

**Notes:** Every setting the application uses was chosen by a stage on validation data; the
application never chooses a threshold itself.

---

### 6. Fundamentals from scratch

**On the slide:**
- NumPy only; a test fails if these packages import PyTorch
- Neurons: no single threshold unit computes XOR (0 of 4,913); three neurons do
- Backpropagation agrees with finite differences to 2.1e-10 over all 17,096 parameters
- SVD: 64 of 3,072 components keep 83.8% of the variance → baseline MLP, macro-F1 0.252

**Figure:** `reports/fundamentals/gradient_check_epsilon.png`

**Notes:** The baseline set the classification target (0.252 + 0.15).

---

### 7. Learning rules and controlled experiments

**On the slide:**
- Optimizers on a ravine: Nesterov first, momentum swings; a diverging first try → stability limits as tested code
- Sigmoid and bad initialisation: the gradient vanishes, the network learns nothing
- WasteCNN, one factor at a time, read against the seed spread (0.018): batch norm off −0.180; no
  augmentation → train-validation gap 0.04 → 0.57
- Class weighting: higher macro-F1 without it, but metal recall 74% → 32% → kept (the student's decision)

**Figure:** `reports/classify/overfitting_curves.png` or `reports/learning/optimizer_paths.png`

**Notes:** Hebb, Oja, competitive learning, RBM and Hopfield are in the report, chapter 4.5, with how
they differ from error-correction learning.

---

### 8. Material classification

**On the slide:**
- Four CNNs on object crops: GoogLeNet 0.655, ResNet-18 0.614 (both from ImageNet), WasteCNN 0.569,
  ResNet-18 from scratch 0.477; baseline 0.252
- Transfer learning worth +0.137 (interval +0.103 to +0.169)
- GoogLeNet beats ResNet-18 with half the parameters
- Grad-CAM shows where a classifier finds evidence, and was tested: greying the 20% of a crop the
  heatmap ranks highest costs GoogLeNet 0.29 of its confidence, a random 20% only 0.11

**Figure:** `reports/classify/benchmark_test_f1.png`; for the last point `docs/figures/live_dashboard_xai.jpg`
(a confident error: a printed packet called cardboard, the evidence on the print)

**Notes:** Intervals come from resampling whole objects, because the crops of one object are not
independent. A heatmap shows where the evidence is, not that it is right: a confident error has a
confident heatmap.

---

### 9. Detection and segmentation

**On the slide:**
- WasteYOLO-R18 (YOLO-style, ResNet-18): mAP@0.5 0.455; RetinaNet-R18 0.438; tighter boxes, half the training time
- Weakest classes are contaminants: metal 0.198, cardboard 0.038 (16 and 14 test objects)
- Multi-task network on ZeroWaste-f: mask mAP@0.5 0.418, mIoU 0.367

**Figure:** `reports/detect/detect_per_class_ap.png`

**Notes:** All assignment, losses, NMS and the evaluator are the project's own code; no detection
library.

---

### 10. Sequence and generative models

**On the slide:**
- Next 2 s of purity: the RNN 5.74 and the LSTM 6.37 points both beat persistence (7.29)
- On the detector's output the retrained LSTM: 7.12 against persistence 8.27
- Conditional VAE: samples recognised at chance (12.7%); a control showed the classifier's gain came
  from reweighting, not from the samples

**Figure:** `reports/lstm/lstm_purity_forecast.png` and `reports/vae/vae_rare_study.png`

**Notes:** The LSTM is kept although the RNN is better, because the compendium asks for a deep
recurrent network; the difference is small against the 8-point target.

---

### 11. Integration: the tracker that follows the belt

**On the slide:**
- First run: 1,199 objects counted for 839, no metal at all
- Diagnosis: the belt moves an object ~60 px per frame, more than half its size; even on the
  annotations the old tracker counted 2,269 for 866
- New tracker: one belt shift per frame → 867 of 866 on the annotations, 713 of 839 on detections
- Single score threshold (the student's decision): all due alerts raised

**Figure:** `reports/benchmarks/benchmark_counting.png`

**Notes:** The selection rule was changed to count errors that cannot cancel each other, before the
run, on the validation diagnosis.

---

### 12. The whole system

**On the slide:**
- 44.2 frames per second on a laptop GPU (the camera gives 5); 110 MiB of GPU memory; 8.1 on the CPU
- Purity error 4.99 points per 5 s window
- Alerts: 4 of 4 due raised, but 6 false in 140 s of footage (≈2.6 per minute)
- Counting: 713 of 839; metal 1 of 16
- A live plant dashboard runs the same chain: purity, alerts, forecast warnings, history of runs,
  explanations, PDF and CSV exports

**Figure:** `docs/figures/live_dashboard_overview.jpg`, or the metric dashboard's quality-control section

**Notes:** Speed is not the problem; the rare contaminants and the false alerts are. Every number on
the live dashboard is measured on the run being shown; nothing is simulated.

---

### 13. Robustness and failure cases

**On the slide:**
- Blur is the largest risk: mAP 0.455 → 0.179 at sigma 3
- Another plant: 0.323 → 0.057 → retraining needed per plant
- Errors are mostly misses; metal taken for cartons (26%) or missed (62%); buried objects unseen

**Figure:** `reports/robustness/robustness_conditions.png` or `reports/robustness/failure_0008_2425_5.jpg`

**Notes:** One camera over a pile cannot see what is underneath: a limit of the setup, not only the
model.

---

### 14. Added on 18 November: impact, unknown objects, learning from the operator

**On the slide:**
- Impact estimate: 1.2 to 6.5 kg recovered, 1.2 to 6.4 kg CO2e saved on the demo scene; **ranges** from
  assumed masses and EPA WARM factors; the camera weighs nothing
- Unknown objects: distance in feature space beats low confidence (AUROC 0.679 vs 0.641 on held-out
  classes); 3.2% of known objects falsely flagged; on TACO the background explains most of it
- Active learning: half of the uncertain detections are wrong, but 704 corrected crops give no
  measurable gain (operator simulated); the detector needs corrected boxes

**Figure:** `docs/figures/live_dashboard_overview.jpg` (impact card at the bottom) or
`docs/figures/live_dashboard_review.jpg`

**Notes:** Three honest results: an estimate that never pretends to weigh, a check that helps but must
not be trusted as a guarantee, and a learning loop whose first experiment shows where the gain would
have to come from. Each rule was fixed before its run (O-01, A-01).

---

### 15. Responsible use and recommendation

**On the slide:**
- **No-go** for autonomous use: grading or pricing bales, stopping a line
- **Go** for a supervised pilot at one plant: retrain on its footage, check alerts against people,
  a person decides on every alert
- Never report count purity as mass purity; frame the camera on the belt only (privacy)

**Figure:** none

**Notes:** Name the risks: alarm fatigue from false alerts, false reassurance from missed metal.

---

### 16. Engineering and reproducibility

**On the slide:**
- Everything through batch files: `setup.bat`, `train.bat`, `run.bat`, `dashboard.bat`, `test.bat`
- 366 tests: hand-computed unit tests, and artifact tests that re-derive every stored choice and result
- Decision rules written down before each run; the test split never used to choose
- About 10.5 GPU hours of training on one laptop; seeds and versions pinned

**Figure:** `docs/DESIGN.md` section 4, package diagram, or the output of `test.bat`

**Notes:** Mention one lesson: smoke runs on small subsets did not catch a memory failure and a
numerical failure that appeared only at full scale.

---

### 17. Summary

**On the slide:** a working controller on a 4 GB laptop: every acceptance target met, every result
traceable to a stored file; ready for a supervised pilot, not for autonomous use. Questions?

**Figure:** `reports/dashboard.html` (screenshot of the top)

**Notes:** Point to where everything is: report, dashboard, user guide, model card.
