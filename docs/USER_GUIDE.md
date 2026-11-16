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
| Trained weights | the application needs `models\detect\wasteyolo_r18est.pt` and the files of `models\lstm_det\` (about 59 MB), next to the `selected.json` files of `models\detect\` and `models\qc\`. Weight files are **not in the Git repository**; they come with the submitted folder, or `train.bat` makes them (section 6) |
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

The buttons at the top open the metric dashboard and the outputs folder. The GUI runs the same program
as `run.bat` below, so everything in sections 4.1 and 5 applies to it.

### 4.0.1 From the command prompt

```bat
run.bat
```

opens a menu: 1 demo, 2 a video or a folder of frames, 3 one image, 4 the webcam, 5 quit. The modes
can also be started directly:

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

**Paths with spaces:** on the command line put them in quotes (`run.bat image "C:\my imageselt.png"`). In the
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
test.bat               :: all 265 tests (about a minute)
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

## 8. Limits to keep in mind

- It was trained on one plant's belt. On another belt, camera or lighting it must be retrained on
  that plant's own labelled footage before its numbers mean anything.
- It finds metal and cardboard poorly: on the test footage it counted 1 of 16 metal and 7 of 14
  cardboard objects.
- A blurred or dirty lens costs most of its accuracy; keep the lens clean and the exposure fixed.
- Never use its purity to grade or price material; never let an alert stop a line without a person.
