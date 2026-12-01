# User Guide: Waste Sorting and Recycling Quality Controller

How to install the controller, run it, read what it shows and writes, and train it again. For what
the numbers mean and where the system must not be trusted, read `docs/MODEL_CARD.md` (two pages) or
chapter 10 of `docs/REPORT.md`.

## 1. What it does

Point it at a conveyor-belt video, a folder of frames, an image or a camera. For every frame it:

- draws a box around each waste object, with its apparent material, a track number and a score;
- counts each object once as the belt carries it past;
- shows the **count purity** of the chosen stream (default: plastic) over the last 5 seconds: target
  objects divided by all objects;
- shows a red **contamination alert** when contaminants are more than 35% of the objects in that window;
- forecasts the purity of the next 2 seconds.

It reads only images. Count purity is not the mass purity a bale is sold on, and the class is the
material an object appears to be, not whether it can be recycled.

## 2. What you need

| Item | Requirement |
|---|---|
| Computer | Windows 10 or 11. An NVIDIA GPU is optional for running (the CPU manages 8 frames per second; the footage has 5) and needed in practice for training (developed on an RTX 3050 Laptop GPU with 4 GB) |
| Python | 3.11, started as `py -3.11` (the Python launcher that comes with python.org installers) |
| Disk | about 2.5 GB: the prepared data (2.2 GB), the code and reports (about 100 MB) and the weights the application needs; all trained weights take about 0.7 GB, and the raw datasets about 18 GB more |
| Trained weights | the application needs `models\detect\wasteyolo_r18\best.pt` and the files of `models\lstm_det\` (about 59 MB), next to the `selected.json` files of `models\detect\` and `models\qc\`. Weight files are **not in the Git repository**; they come with the submitted folder, or `train.bat` makes them (section 6) |
| Datasets | only for training and for the demo scene: ZeroWaste-f and SortWaste, in the folders named in `configs/datasets.yaml` (next to the project folder; see `docs/DATASET_CARD.md` section 1) |

## 3. Installation

Open a Command Prompt in the project folder and run:

```bat
setup.bat install
```

It installs PyTorch (the CUDA 12.8 build, about 2.5 GB to download) and the packages in
`requirements.txt`, then checks the installation. To check again later without installing:

```bat
setup.bat
```

It reports Python, the packages, the GPU, the datasets and the free disk space: every line should
start with `[ ok ]`, and the last one reads "Everything required is present." Nothing has to be
compiled.

## 4. Running the application

### 4.0 With the graphical interface

```bat
gui.bat
```

opens a window (the first start builds it, about 5 to 10 minutes; see `gui/README.md`):

1. **Choose what to look at:** one image, the demo scene, a video file, a folder of frames, or the
   webcam. For an image or a video, press **Browse...** or paste the path.
2. **Options:** the target stream whose purity is measured, whether to show the live video window,
   and whether to run on the CPU.
3. **Run.** The image appears on the right with every detected object marked (material, track number,
   score), with the objects per material and the purity. For a video, the summary and the busiest
   annotated frame appear when the run ends; **Open video** plays the whole annotated video. **Stop**
   ends a run; the log of the run is at the bottom.

The buttons at the top open the live dashboard (section 4.2) in a window of its own, the metric
dashboard and the outputs folder. The GUI runs the same program as `run.bat` below, so everything in
sections 4.1 and 5 applies to it.

### 4.0.1 From the command prompt

```bat
run.bat
```

opens a menu: 1 demo, 2 a video or a folder of frames, 3 one image, 4 the webcam, 5 the live
dashboard (section 4.2), 6 quit. The modes can also be started directly:

| Command | What happens |
|---|---|
| `run.bat demo` | processes a SortWaste test scene (39 s of belt) and saves the result; with `--show` it also plays in a window |
| `run.bat video PATH` | processes a video file or a folder of frames; add `--show` to watch |
| `run.bat image PATH` | processes one image and saves the result; add `--show` to see it in a window (the menu always shows it; close the window or press `q` to finish). The bar gives the purity of the image and the objects in it |
| `run.bat camera` | the webcam, live in a window; press `q` or close the window to stop |

Options for every mode:

| Option | Effect |
|---|---|
| `--show` | show the result in a window: frames while they are processed, or the processed image until the window is closed (camera mode and the menu always show it) |
| `--cpu` | run on the CPU even if a GPU is present |
| `--precision fp32` | full precision on the GPU (default `fp16`; on this laptop `fp32` was faster) |
| `--target STREAM` | the stream whose purity is measured: `plastic` (default), `pet`, `cardboard`, `metal`, `cartons` |
| `--limit N` | stop after N frames |
| `--index N` | which camera (camera mode) |

**Paths with spaces:** on the command line put them in quotes (`run.bat image "C:\my images\belt.png"`). In the
menu, type or paste the path as it is; a path pasted with "Copy as path" or dragged into the window, in
quotes, works too.

**A folder of frames** is read in the order of the file names, so the names must sort in frame order
(`frame_0001.jpg`, `frame_0002.jpg`, ... works; `frame_1`, `frame_2`, ... `frame_10` does not).

**The camera mode** works with any webcam, but the models only know two industrial belts filmed from
above; on a desk most detections will be wrong. The application says so when the mode starts.

### 4.1 Reading the window

![A frame of the application's output](figures/app_frame_120.jpg)

*Frame 120 of `run.bat demo` (test scene 0008-1805), as written to `annotated.mp4` on 2026-11-16.*

- **Boxes**: one per object, in the colour of its class. The label reads `class #track score`: the
  track number stays the same while the object crosses the picture, and the score (0 to 1) is the
  detector's confidence. Only boxes with a score of at least 0.7 are shown and counted.
- **Top bar**: `plastic purity (last 25 frames)`, the share of plastic objects in the last 5 seconds;
  `forecast next 2 s`, the LSTM's forecast (from the 30th frame on, when it has 6 s of history); `objects counted`,
  every object tracked so far.
- **Red banner**: `CONTAMINATION ALERT`, contaminants above 35% of the objects in the last 5 seconds.
  On the test footage every due alert was raised, but more than half of the alerts were false
  (about 2.6 per minute): treat the banner as a prompt to look or sample, not as a verdict.
- **White box `UNKNOWN - inspect #track (class?)`**: the unknown-object check (stage `openset`) finds the
  object unlike the training crops: look at it. The class in brackets is the detector's guess. Flag only:
  the object stays in the counts and the purity, and the top bar adds `unknown, inspect: N`, the tracks
  flagged so far. How far the check can be trusted, and where it cannot, is in
  `reports/openset/OPENSET_REPORT.md`: read it before relying on the flag.

### 4.2 The live plant dashboard

```bat
dashboard.bat
```

(or `run.bat dashboard`, item 5 of the menu, or **Live dashboard** in the GUI) starts a small web
server on this computer only and opens its page in the browser, at `http://127.0.0.1:8765` (if that
port is taken, the next free one; the console prints the address). It runs the same chain as
`run.bat`, frame by frame, and shows what it measures while the run goes on. Start the demo scene with
the button at the top right, or choose a source on the **Live monitor** page.

![The live dashboard's Overview after the demo scene](figures/live_dashboard_overview.jpg)

*Overview after the demo scene, played 4 times faster (2026-11-19): 160 objects counted (8 flagged
unknown, inspect), purity of the last 5 s 69% (mean of the run 70.1%), two contamination alerts (shaded
in the purity chart) and two forecast warnings; at the bottom the sustainability impact estimate, as
ranges. The same counts as on 2026-11-17, before the unknown-object check: it changes no count.*

| Page | What it shows |
|---|---|
| Overview | four figures (objects counted, purity score, processing speed, sorting efficiency), each with its trend and, where there is one, the change against the previous run of the same target stream; the purity of the last 5 s with the alert line and the LSTM's forecast; the latest alerts; objects counted per 5 s; the live frame; the objects per material; the **sustainability impact estimate** (below) |
| Live monitor | the annotated frame as large as it fits; the run's settings: source (demo scene, video file, folder of frames, webcam, one image), target stream, playback speed, CPU; Start and Stop |
| Alerts | the alert log: every contamination alert (when, how long, purity at its start and its worst, the main contaminants in the window), every forecast warning (and whether an alert followed within 2 s), every object flagged **unknown, inspect**, the run's own notes; filters; CSV |
| Analytics | the run over time (purity and forecast, objects counted, objects per frame, processing speed) and every saved run for the same target stream: mean purity, sorting efficiency, time in alert, objects counted |
| Explainable AI | Grad-CAM heatmaps of the two fine-tuned crop classifiers: on any test crop (filters: errors, uncertain, where the classifiers disagree, correct; by true and predicted class) or on the objects of the frame on the belt; the heatmap of the predicted class, of the true class, or of any class clicked; the probabilities of both classifiers |
| Review | the **review queue** (active learning): detections the detector scored at least 0.3 but below its counting threshold of 0.7, saved while a run is on (one frame in five, at most 300 per run). For each crop: **Confirm** the detector's class, **Correct to...** another class, "not waste / no object" or "unknown", or **Discard**. Labelled crops go to `data\verified\<label>\` with a row in `data\verified\labels.csv`; `train.bat active` fine-tunes the crop classifier with them. Crops from a test scene (the demo video is one) are marked and never trained on |
| Reports | the exports of this run and of every saved run, also those made by `run.bat`: a PDF report (3 pages), per-frame data, material counts and the alert log as CSV, the annotated video |
| Model metrics | the metric dashboard of `train.bat dashboard`; its section "Model metrics, recomputed from the stored predictions" recalculates accuracy, precision, recall, F1, the confusion matrix, AP, IoU, Dice, MAE, MSE and RMSE from the saved test predictions, says why each metric fits its task, and names the file that computes it |
| Code map | where each topic lives in the code: type a topic (forward propagation, backpropagation, loss, optimizer, leakage, F1, RMSE, seed, checkpoint...) and every `file:line` that implements it is listed; a click shows the file with that line highlighted, **Open in Visual Studio Code** opens it there (Notepad if VS Code is not installed; a file is never run). A search with no matching topic looks for the words in the code itself. The topics are in `configs/code_map.yaml`; `tests/test_code_map.py` fails if a place no longer points at its line |

![The Code map page: the topic "backprop" and the hand-written backward pass](figures/live_dashboard_code_map.jpg)

![The Review page with the uncertain detections of the demo scene](figures/live_dashboard_review.jpg)

*The Review page after the demo scene (2026-11-19): 194 crops queued, each with the detector's class
and score; all are from a test scene, so they are marked and never trained on.*

**Sustainability impact (estimate).** The Overview's last card, the PDF report's first page and the
material-counts CSV estimate the recovered material (the same as the disposal avoided), the CO2e saved
and the energy saved, for the run and per hour of belt at the run's rate. Every figure is a **range**:
objects counted x an assumed mass per item x the EPA WARM v15 saving of recycling over landfill. The
camera weighs nothing: the masses are assumptions, listed per class with the factors behind the table
button and in `configs\impact.yaml` (sources and limits there and in REPORT 7.4). Use the figures as
an order of magnitude, never as a weight.

The numbers are defined on the page (the `i` button of each figure) and in the CSV files:

| Figure | Definition |
|---|---|
| Objects counted | tracks the tracker confirmed, each object once |
| Purity score | target-stream objects / all objects seen in the last 25 frames (5 s of the footage); the alert rule watches it |
| Sorting efficiency | target-stream objects / all objects counted since the start. On a belt meant to carry the target stream every other object is a sorting error. Like the purity a count of objects in images, never a mass |
| Processing FPS | 1000 / median milliseconds of the chain per frame (detector, tracker, monitor, drawing) over the last 25 frames |
| Contamination alert | contaminants above 35% of the objects in the last 25 frames; one alert per run of consecutive frames in alert |
| Forecast warning | the LSTM's forecast of the next 2 s is below the alert line while no alert is on; warnings closer together than 2 s count as one |

**Processing speed and playback.** "Real time" plays the stream at its own 5 frames per second, as a
belt camera would. Between frames the laptop's GPU then drops to a low-power state, so each frame
takes longer: on 2026-11-17 the demo scene needed about 86 ms per frame in real time and 22 to 29 ms
when played 4 times faster. What counts is that the processing speed stays above the stream's frame
rate; the Overview says by how much.

![The Explainable AI page on a confident error](figures/live_dashboard_xai.jpg)

*Explainable AI on ResNet-18's most confident test error: a printed soft-plastic packet called
cardboard (95%). The evidence for cardboard lies on the printed surface; there is none for the true
class. Greying the 20% of the crop the heatmap ranks highest lowers the confidence to 0.71; a random
20% leaves it at 0.97.*

**Explanations.** A heatmap is a 4 × 4 grid (last stage) or 8 × 8 (the stage before) enlarged to the
crop: it marks a part of the crop, not single pixels, and it shows where a classifier found evidence,
not that the evidence is right. How far the heatmaps can be trusted is measured in
`reports/explain/EXPLAIN_REPORT.md`. The heatmaps explain the crop classifiers; the application labels
objects with the detector, so on the belt they are a second opinion.

**Stopping.** **Quit** at the bottom left (a run in progress is stopped and saved), Ctrl+C in the
console, or closing the GUI's dashboard window. The server answers only on 127.0.0.1 and refuses
requests that come from other web pages.

## 5. What it writes

Every run creates `outputs\<mode>_<name>_<date>_<time>\`:

| File | Contents |
|---|---|
| `annotated.mp4` (video, demo, camera) or `annotated.png` (image) | the frames as drawn in the window |
| `frames.csv` | one row per frame: `frame`, `objects` (boxes in the frame), `count_<class>` for each of the 8 classes, `purity_window` (0 to 1, last 25 frames), `alert` (1 or 0), `forecast_purity` (`nan` for the first 29 frames) |
| `detections.csv` | one row per box: `frame`, `track_id`, `class`, `score`, `x1`, `y1`, `x2`, `y2` (pixels of the input frame) |
| `summary.json` | frames processed, frames per second, detector and threshold, target stream, objects counted per class and in total, purity of the counted objects, mean window purity, frames in alert, median time per frame, and a note that count purity is an image-based proxy |
| `result.json` (image mode) | the objects of the image (class, score, box) and their count purity |

The CSV files open in any spreadsheet program; a quality record can be built from `summary.json`
per run, and every alert can be traced back to the boxes behind it in `detections.csv`.

A run of the live dashboard is saved as `outputs\dashboard_<mode>_<name>_<date>_<time>\`, with
`annotated.mp4`, `preview.png`, `summary.json` (the keys above and the dashboard's own: sorting
efficiency, processing speed, alerts raised, forecast warnings), `frames.csv` (the columns above plus
the time, `window_full`, `forecast_alert_probability`, `chain_ms` and the objects counted so far per
class, `unique_<class>`), `classes.csv` (objects counted per material) and `alerts.csv` (the alert
log). The PDF report is written as `report.pdf` when it is exported.

## 6. Training it again

All training runs through `train.bat`. Stages run in order and skip what has finished, so the same
command continues an interrupted run:

```bat
train.bat              :: run every stage that has not finished (about 11 hours on the development laptop)
train.bat status       :: which stages have finished
train.bat help         :: every stage with its run time and outputs
train.bat detect       :: one stage
train.bat qc --force   :: run a finished stage again
train.bat smoke        :: every stage on a small subset, to check the installation (about 15 minutes)
test.bat               :: all 366 tests (about a minute and a half)
```

| Stage | Makes | Time on the development laptop |
|---|---|---|
| `audit`, `prepare` | dataset audit; resized frames, clean splits, crops | minutes |
| `fundamentals`, `learning` | the NumPy-only studies of weeks 2 and 3 | minutes |
| `classify` | four CNN classifiers and their experiments | about 2.5 hours |
| `detect` | the detector the application uses, and the comparison detector | about 6 hours |
| `segment` | the segmentation network (ZeroWaste-f) | about 2 hours |
| `lstm` | the stream-monitor study | 2 minutes |
| `qc` | the settings the application uses: threshold, tracker, forecaster | 3 minutes |
| `vae` | the conditional VAE and its study | about 30 minutes |
| `evaluate`, `robustness` | speed, counting, robustness | minutes |
| `explain` | Grad-CAM for the crop classifiers, the test of how far it can be trusted, and the crops the live dashboard's "Explainable AI" page offers where the prepared data are absent | about 9 minutes |
| `openset` | the unknown-object check: 8 classifiers each trained without one class, the choice of the score on validation, the TACO evaluation (needs `..\TACO\TACO\data`) | about 100 minutes |
| `active` | active learning: the review queue simulated on the validation scenes, fine-tuning with and without the corrected crops; with enough crops labelled on the Review page, also with those | about 20 minutes |
| `dashboard` | `reports\dashboard.html`: every headline number in one page | seconds |

**Long runs:** start `train.bat` in its own Command Prompt window, close the browser and other large
programs (the laptop has 16 GB of RAM), and run one GPU stage at a time. Every training stage saves a
checkpoint after each epoch, so after a crash or a restart the same command continues where it
stopped.

**Changing a setting:** every setting lives in `configs/<stage>.yaml`. The application reads only what
the stages chose and saved (`models/*/selected.json`); to change a threshold, change the
configuration and run the stage again, so that the new setting is chosen and evaluated on validation
data, not typed in by hand. Each stage writes its report to `reports/<stage>/`.

## 7. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `[run] No trained detector yet` | `models\detect\selected.json` or the weights are missing: copy the `models` folder that came with the project, or run `train.bat` (at least the stages up to `detect`) |
| `forecaster off (run train.bat lstm)` at start | the forecaster's files are missing: run `train.bat lstm` and `train.bat qc` |
| `'train.bat' is not recognized` | run it from the project folder; in PowerShell write `.\train.bat` |
| `[env] ERROR: no Python interpreter with numpy, opencv, ...` | run `setup.bat install` |
| `camera 0 cannot be opened` | another program uses the camera, or try `--index 1` |
| `CUDA out of memory` while training | close other programs that use the GPU; never run two GPU stages at once |
| a long training run stops without an error | it was ended from outside, for example when the computer ran short of memory; close other programs and run the same command again to continue |
| the demo is slow | without `--show` it runs at about 29 frames per second on the GPU; drawing the window slows it to about 13 |
| the dashboard page says "The dashboard has stopped" | its server was ended (Quit, Ctrl+C, the console closed): start `dashboard.bat` again |
| "Explanations are not available" on the Explainable AI page | the stage `explain` has not run, or the classifiers' weights are missing: run `train.bat explain` |
| no `UNKNOWN - inspect` boxes ever, and no `unknown, inspect` in the top bar | the unknown-object check is off because `models\openset\selected.json` is missing: run `train.bat openset` |
| the Review page stays empty | crops are queued only during dashboard runs, and only detections scored 0.3 to 0.7; a run with no such detection queues nothing |
## 8. Limits to keep in mind

- It was trained on one plant's belt. On another belt, camera or lighting it must be retrained on
  that plant's own labelled footage before its numbers mean anything.
- It finds metal and cardboard poorly: on the test footage it counted 1 of 16 metal and 7 of 14
  cardboard objects.
- A blurred or dirty lens costs most of its accuracy; keep the lens clean and the exposure fixed.
- Never use its purity to grade or price material; never let an alert stop a line without a person.
