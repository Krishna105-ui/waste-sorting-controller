# Demonstration Video: Plan and Shot List

For the demonstration video the compendium asks for (requirement CT10e). The student records it; this
file says what to show, in what order, what to say, and which honest caveats belong in it. Target
length: about 8.5 minutes. Every number to be said aloud is on `reports/dashboard.html`, so nothing has
to be remembered.

## 1. Before recording

| Step | Why |
|---|---|
| Plug the laptop in and close the browser, chat and other large programs | the GPU and RAM are needed; notifications must not appear in the video |
| Turn on Windows "Do not disturb" (focus) | no pop-ups on screen |
| Open a Command Prompt in the project folder; enlarge its font (right-click the title bar, Properties, Font) to about 20 | commands must be readable in the video |
| Run `setup.bat` once and check that every line starts with `[ ok ]` | a failed check found during recording costs a retake |
| Run `run.bat demo` once without recording | loads the models into the disk cache, so the recorded run starts at once |
| Open `reports\dashboard.html` in the browser and leave the tab ready at the top | the numbers of the talk |
| Close any live-dashboard page left open from earlier (its server may still be running: press Quit on it) | `dashboard.bat` then starts cleanly on port 8765 in shot 10 |
| Open `docs\REPORT.md` in VS Code (or another Markdown viewer) at the Summary | for the problem statement and the recommendation |
| Find the latest `outputs\demo_sortwaste_test_scene_...\annotated.mp4` | plays the demo at its real speed (the live window runs about 2.5 times faster than the 5 frames per second footage) |

**Recording tools already on Windows 11:** the Xbox Game Bar records the active window (Win + Alt + R
starts and stops); the Snipping Tool's Record option records a chosen screen area. Record the
voice with the laptop microphone in a quiet room, or record the screen first and speak over it.

## 2. Shot list

| # | Time | Show | Say (in your own words) |
|---|---|---|---|
| 1 | 0:00 | Title: the dashboard's heading, or a slide with the project name, your name and roll number, course CSAI3027P | what the project is: a quality controller for a waste-sorting belt, Project 07 |
| 2 | 0:15 | `docs\REPORT.md`, section 1.1, then `docs\figures\app_frame_120.jpg` | the problem: a sorted stream is sold on its purity; checks are manual and late. The controller watches the belt with one camera, names each object's material, counts it once, reads the purity of the plastic stream over 5 s and raises an alert above 35% contaminants |
| 3 | 0:50 | `docs\DATASET_CARD.md` section 4.3 | the data: SortWaste (two videos of a Portuguese plant, 8 classes, objects tracked) and ZeroWaste-f (a second plant, with masks). The audit found 140 objects in two official splits; the 115 training frames that showed them were removed before any training |
| 4 | 1:25 | Command Prompt: `train.bat status` (16 stages done), then `test.bat` (cut the waiting; show the final "Ran 366 tests ... OK") | everything runs from batch files; 16 stages from audit to dashboard; the tests check the code on hand-computed cases and check every stored result against its report |
| 5 | 2:05 | `reports\fundamentals\gradient_check_epsilon.png`, then `reports\learning\optimizer_paths.png` | the fundamentals are written from scratch in NumPy, and a test forbids PyTorch there; backpropagation agrees with finite differences to about 1e-10; the four optimizers on a ravine, and why Nesterov diverged in the first try |
| 6 | 2:40 | Dashboard: acceptance tiles, then the classification and detection sections | five targets set before training, all met; GoogLeNet names the material with macro-F1 0.655 against 0.252 for the from-scratch baseline; the detector WasteYOLO-R18 finds objects with mAP@0.5 0.455 against a target of 0.45, and it is weakest on metal and cardboard, which have very few test objects |
| 7 | 3:25 | Dashboard: stream monitor and VAE sections | the LSTM forecasts the next 2 s better than assuming nothing changes; the VAE's samples did not help the classifier, which a control experiment showed: the gain came from reweighting, not from the samples |
| 8 | 4:00 | Command Prompt: `run.bat`, choose 1 (demo). The window opens and plays the scene. If the run is too fast to talk over, play `annotated.mp4` afterwards | point at a box: material, track number, score. The track number stays while the belt carries the object, about 60 px per frame. The bar: purity of the last 5 s, the 2 s forecast, objects counted. The red banner: an alert |
| 9 | 5:05 | Dashboard: quality-control section (thresholds, tracker, objects counted per class) | the first tracker lost objects that move more than half their size per frame; the tracker that follows the belt counts 867 of 866 annotated objects and 713 of 839 on the detector's output. Honest part: all 4 due alerts were raised, but there were also 6 false ones in 140 s, and metal is counted once in 16 |
| 10 | 5:50 | `dashboard.bat`; on the page press **Start demo scene** (or on Live monitor choose playback "2 times faster"). On Overview while it runs: the four figures, the purity line crossing the alert line, the alerts appearing on the right, the white `UNKNOWN - inspect` boxes, and at the end the sustainability impact card. Then Review: the uncertain detections the run queued. Then Explainable AI: one confident error, its heatmap for the predicted and for the true class. Then Reports: open the PDF report | the same chain as a plant dashboard: every number is measured on this run, nothing is simulated. The heatmap shows where the classifier found evidence for a class; a test showed those regions matter more than random ones of the same size (GoogLeNet loses 0.29 of its confidence when they are greyed out, 0.11 for a random region), but a heatmap is not proof that the evidence is right. The impact card gives ranges from assumed masses: the camera weighs nothing. An unknown flag is a prompt to look, not a guarantee; the Review page is where an operator's corrections are collected (the demo scene is a test scene, so its crops are never trained on) |
| 11 | 7:00 | Reports, **Open the run's folder**: `summary.json`, `frames.csv`, `alerts.csv` (open in Excel or Notepad) | every run writes a record an alert can be traced back to: one row per frame, one per alert |
| 12 | 7:20 | Metric dashboard (`reports\dashboard.html`): robustness section | blur is the largest risk; on another plant the detector drops from 0.323 to 0.057, so it must be retrained for each plant |
| 13 | 7:50 | `docs\REPORT.md` chapter 11, the recommendation | no-go for autonomous use (grading bales, stopping a line); go for a supervised pilot at one plant after retraining on its own footage, with alerts checked against people |
| 14 | 8:15 | Dashboard heading | close: what was built, where the code, report and dashboards are |

## 3. What not to do

- Do not show the camera mode on desk objects as if it measured anything: the models only know two
  industrial belts. If it is shown at all, say so, as the application does when the mode starts.
- Do not call count purity "purity" without the word "count": it is not the mass purity bales are
  sold on.
- Do not hide the false alerts or the metal result: chapter 10 of the report and the dashboard show
  them, and the examiners will read both.
- Do not show folders with the raw datasets or personal files in the background.

## 4. After recording

- Watch it once at full screen: every number readable, no notification, no personal information on
  screen.
- Keep it as an MP4 next to the submission (the video is not part of the Git repository).
