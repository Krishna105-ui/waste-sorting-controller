# Individual Contribution Record

Project 07, Waste Sorting and Recycling Quality Controller · Deep Learning PBL (CSAI3027P) ·
**individual project** · Student: *[name, roll number]* · Work from 2026-11-12 to 2026-11-21.

> **Status: draft.** Sections 1 and 2 were prepared by the AI assistant from the project's own records
> and state only what those records show, each with its source. **Sections 3 and 4 must be written
> or confirmed by the student in their own words** before submission; nothing in them may be filled
> in by the assistant. Delete this box when the record is final.

## 1. How the work was done

The project was developed with **Claude Code**, an AI coding assistant (Anthropic's Claude model),
working in the student's repository on the student's laptop, under the student's direction.

- **The assistant** wrote the source code (the Python package `wsc/`, the stage scripts in `tools/`,
  the tests in `tests/`, the batch files, the GUI in `gui/` and the live dashboard in `wsc/dashboard/`),
  ran the pipeline stages on the laptop, diagnosed and fixed the problems met (`PROJECT_PROGRESS.md`,
  problems 1 to 33), and drafted
  every document: the design, the dataset card, the experiment log, the technical report, the model
  card, the user guide, the dashboard, the presentation content and the demo plan. The reports in
  `reports/` are written by the code from the stored results.
- **The student** set the project's requirements and working rules, approved every phase, every
  long training run and every commit, made the design decisions of section 2, ran the long trainings
  in their own window, tried the application and reported the defects they found, and asked for the
  graphical interface, the live plant dashboard, the Grad-CAM explanations, and (2026-11-18) the
  sustainability impact estimate, the unknown-object check with TACO and active learning.

Every number in the documents comes from a file a pipeline stage wrote, and 366 automated tests
check the code and re-derive every stored choice and result (`test.bat`).

## 2. Decisions and actions of the student recorded in the project

| Date | Decision or action | Source |
|---|---|---|
| 2026-11-12 | Set the working rules: approval before expensive runs, before implementation and before architecture changes; one phase at a time; never invent metrics, labels or contamination events; raw datasets read-only; progress and traceability kept current; train on the student's own laptop | the student's project brief to the assistant (not stored as a file); its rules on data and hardware are `REQUIREMENTS_TRACEABILITY.md` S3, S4 |
| 2026-11-12 | Required that training and the application run entirely through batch files | `REQUIREMENTS_TRACEABILITY.md` S1, S2 |
| 2026-11-13 | Stated that Python may be used instead of C, C++ or Java (confirmed again on 2026-11-15); the deviation is declared | `docs/DESIGN.md` section 0; traceability L1 |
| 2026-11-14 | Approved downloading the ImageNet weights (95 MB) and the GPU training runs of weeks 4 to 6 | `PROJECT_PROGRESS.md` |
| 2026-11-14 | Kept the stacked LSTM in the application although the tanh RNN scored better, because the compendium asks for a deep recurrent network | experiment log T-01 |
| 2026-11-15 | Kept class weighting for the fine-tuned classifiers: recall of the rare contaminants counts for more than macro-F1 | experiment log C-04 |
| 2026-11-15 | Approved the robustness stage, the D-02 rerun of the detector and a local Git repository | `PROJECT_PROGRESS.md`; D-02 |
| 2026-11-15 | Started the long training run (detection rerun, segmentation) in their own Command Prompt window at 19:05 | `PROJECT_PROGRESS.md`, "How the last runs went" |
| 2026-11-16 | Approved the week 7-8 candidates (a) to (d): per-class thresholds, tracker settings, forecaster on detector features, the VAE control | experiment log Q-01, V-02 |
| 2026-11-16 | Chose the single score threshold (all due alerts raised) over per-class thresholds (better purity estimate), and approved the tracker that follows the belt | experiment log Q-02 |
| 2026-11-16 | Set the project as individual with submission on 2026-11-21; chose the report format (Markdown) and the submission form (a zip with all trained weights); agreed to drop the full rerun of every stage | `PROJECT_PROGRESS.md`, "Next steps" |
| 2026-11-16 | Ran the application and found that the menu's image option failed on a pasted path, then that it seemed to do nothing (it saved without showing); both fixed | `PROJECT_PROGRESS.md`, problem 26 |
| 2026-11-17 | Asked for a graphical interface built with Rust and Tauri | `gui/README.md`; `docs/REPORT.md` 7.3 |
| 2026-11-17 | Asked for a live plant dashboard with CSV and PDF exports, Grad-CAM explanations, and a professional dark look after a reference image the student supplied | `docs/USER_GUIDE.md` 4.2; `docs/REPORT.md` 5.5 and 7.3; experiment log X-01 |
| 2026-11-18 | Asked for three features: a sustainability and operational impact estimate with documented assumptions and ranges, open-set (unknown-object) detection evaluated with TACO as held-out categories, and active learning from operator corrections with a before/after retraining experiment; supplied the TACO dataset | `docs/REPORT.md` 7.4, 7.5 and 9.6; experiment log O-01, A-01 |
| 2026-11-18 | Approved the plan: the order impact, open-set, active learning; about 80 minutes of GPU for 8 classifiers each trained without one class; the active-learning experiment with the annotations standing in for the operator; a flagged unknown object is flag only (purity unchanged) | `PROJECT_PROGRESS.md`; `configs/openset.yaml`, `configs/active.yaml` |
| 2026-11-15 to 17 | Approved each of the commits in the Git history | `git log` |

## 3. My own contribution (to be written by the student)

*Replace the prompts below with your own account. Be specific and only claim what you did.*

- **What I did myself:** for example choosing the project, obtaining the datasets, setting the
  requirements, running and watching the training, testing the application, reviewing documents, any
  code or text I wrote or changed by hand.
- **What I understood and can explain without notes:** for example how backpropagation and the
  gradient check work, why the SortWaste splits leaked and how that was fixed, how the YOLO-style
  detector assigns objects, why the first tracker failed and how the belt tracker works, what the VAE
  control showed.
- **How I checked the assistant's work:** for example which reports and results I read, which
  numbers I compared, what I ran myself (`test.bat`, `run.bat`, the GUI), what I questioned or had
  changed.
- **Decisions in which my reasoning differed from the assistant's recommendation**, if any.

## 4. Declaration of AI assistance (to be confirmed by the student)

*Check your university's and course's rules on the use of AI tools. If they prescribe a form or
wording, use theirs instead of this paragraph.*

> I used Claude Code (an AI coding assistant by Anthropic) throughout this project. It wrote the
> source code, ran the experiments on my laptop and drafted the documents, under my direction and
> with my approval at every step listed in section 2. I set the requirements, took the decisions
> recorded in section 2, and checked the work as described in section 3. All reported results come
> from experiments run on my laptop and recorded in the repository.

Signed: *[name]* · Date: *[date]*
