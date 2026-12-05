# Dataset Card

Project 07, Waste Sorting and Recycling Quality Controller (CSAI3027P).

This card records what the two downloaded datasets are, what the audit measured in them, and every
decision about how they will be used. Measured numbers come from `tools/dataset_audit.py`
(full output: [`reports/dataset_audit/DATASET_AUDIT.md`](../reports/dataset_audit/DATASET_AUDIT.md),
`audit.json`). Statements taken from the dataset papers or websites are marked *(source)*.

## 1. What is on disk

| | Dataset A | Dataset B |
|---|---|---|
| Name | **ZeroWaste-f** | **SortWaste** (not RealWaste, see 1.1) |
| Local folder | `../zerowaste-f-final/splits_final_deblurred` | `../dataset/dataset/splited_all_dataset` |
| Images | 4,503 PNG, all 1920x1080, 6.97 GB | 5,261 PNG, all 1920x1080, 10.61 GB |
| Annotated objects | 26,766 | 87,525 |
| Annotation | COCO JSON: box + **instance polygon** per object; plus one **semantic mask** PNG per image | COCO JSON: **box only**, with a CVAT **track id** per object. A YOLO-format copy of the labels is included |
| Classes | 4: `rigid_plastic`, `cardboard`, `metal`, `soft_plastic` | 8: `pet`, `pead`, `mixed_plastic_soft`, `ecal`, `metal`, `cardboard`, `mixed_plastic_rigid`, `pet_oleo` |
| Official split (images) | train 3,002 / val 572 / test 929 | train 3,705 / val 780 / test 776 |
| Source | 12 conveyor videos, frames sampled every 10 or 100 video frames | 2 conveyor videos, consecutive frames at 5 fps *(source)* |
| Files missing, unreadable or mis-sized | 0 | 0 |

### 1.1 The second dataset is SortWaste, not RealWaste

The brief expected RealWaste (an image-classification dataset). The folder actually contains
SortWaste: detection annotations with the eight SortWaste class labels, and a `data.yaml` whose paths
point to the SortWaste authors' machine. Consequences:

- There is **no image-level classification dataset** on disk. Classification is therefore done on
  **object crops cut from the annotated boxes** (section 5.3). The labels are the real annotation
  labels; nothing is invented.
- SortWaste brings something RealWaste could not: **consecutive video frames with object track ids**,
  which is real temporal data for the LSTM stream monitor and for object counting.

### 1.2 Other files in the download folder

| File | Finding |
|---|---|
| `zerowaste-f-final.zip` (7.0 GB), `dataset.zip` (11.6 GB) | Already extracted; file counts and byte totals of the extracted folders match the archives. Redundant. |
| `zerowaste-aug.z01` (2.0 GB) | One part of a four-part, password-protected archive (`.z01`, `.z02`, `.z03`, `.zip`) *(source: Zenodo record)*. Unusable alone and not needed. |
| `splited_all_dataset_yolo/test/images` (1.6 GB) | 776 files, byte-identical to the COCO test images. Redundant. The YOLO train/val image folders are empty in the archive itself. |

Nothing has been deleted. Removing these four items would free about 22 GB.

## 2. Provenance and licence

| | ZeroWaste-f | SortWaste |
|---|---|---|
| Authors | Bashkirova et al., "ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes", CVPR 2022 | Inácio, Proença, Neves, "SortWaste: A Densely Annotated Dataset for Object Detection in Industrial Waste Sorting", arXiv:2601.02299 (WACV 2026 workshop) |
| Obtained from | Zenodo, DOI 10.5281/zenodo.6412647 (version 1.2.1) | sortwaste.di.ubi.pt |
| Setting *(source)* | Conveyor of a recycling facility. Believed to be the paper-sorting line, with the four classes being the items to remove from the paper stream. This is from memory of the paper and was **not re-read during the audit: confirm before the report quotes it.** | Mechanical-Biological Treatment facility in Portugal; smartphone on a tripod about 1 m above the belt; 1920x1080, recorded at 60 fps and downsampled to 5 fps |
| Licence | **Conflicting statements.** The project README says CC BY-NC 4.0; the Zenodo record this copy came from shows CC BY 4.0. Treated here as the stricter one: attribution, **non-commercial**. | **No dataset licence is stated** on the website, in the paper or in the GitHub repository (the paper itself is CC BY 4.0; the data is described only as "publicly available"). |
| Our use | Academic coursework, with citation. Fine under either licence. | Academic coursework, with citation. **Do not redistribute the images or publish derived image sets** until the authors confirm terms. |

Neither dataset is committed to the repository; only derived statistics, plots and a few sample
sheets in `reports/` are. If the project is ever made public, the SortWaste sample sheet should be
removed or the authors asked first. (Done for the public GitHub repository: every file that contains SortWaste images is
left out of it and of its history; `tests/_withheld.py` lists them.)

No people, faces, addresses or readable personal documents were seen in the sampled frames, but waste
can contain printed personal information; frames are not published beyond the sample sheets.

## 3. Classes

### ZeroWaste-f

| Class | Train objects | Share | Pixel share of the semantic masks (train) |
|---|---|---|---|
| `cardboard` | 11,941 | 66.3% | 10.36% |
| `soft_plastic` | 4,672 | 26.0% | 5.17% |
| `rigid_plastic` | 1,130 | 6.3% | 0.63% |
| `metal` | 259 | 1.4% | 0.09% |
| background (mask value 0) | | | 83.75% |

Largest class is 46x the smallest. `metal` has 259 training objects and 63 in test.

### SortWaste

Label names in the files are Portuguese abbreviations. The website lists eight classes by full name;
matching `pead` to HDPE (PEAD is the Portuguese abbreviation) and `pet_oleo` to "PET Oil" is by name
correspondence, not stated explicitly by the authors.

| Label | Meaning *(source: paper, section 3.2)* | Train boxes | Unique physical objects (train / val / test) |
|---|---|---|---|
| `pead` | HDPE: opaque coloured containers (yogurt cups, detergent bottles) | 16,803 | 1,067 / 325 / 217 |
| `ecal` | Liquid food cartons: multilayer packs, at least 75% cardboard | 13,649 | 884 / 173 / 204 |
| `pet` | PET bottles and jars, transparent or green | 11,976 | 757 / 132 / 178 |
| `mixed_plastic_soft` | Flexible plastic: bags, wrappers | 9,077 | 586 / 96 / 120 |
| `mixed_plastic_rigid` | Rigid plastic that is not HDPE | 7,066 | 454 / 71 / 81 |
| `cardboard` | Cardboard | 1,524 | 97 / 28 / 14 |
| `metal` | Steel or aluminium cans and tins | 945 | 63 / 19 / 16 |
| `pet_oleo` | PET containers for edible oil; a subdivision of PET "due to its typical contamination" | 802 | 50 / 10 / 9 |

Largest class is 21x the smallest by box count.

## 4. Findings that change how the data must be used

### 4.1 SortWaste: 87,525 boxes are only 5,511 different objects

Each object is annotated in every frame it stays in view: median 16 frames (3.2 s at 5 fps), maximum
162. The effective number of independent examples is the number of tracks, not the number of boxes.
For the rare classes the test split contains **16 metal, 14 cardboard and 9 `pet_oleo` objects**.
Per-class AP for those three classes will swing widely with a single missed object, so they will be
reported with that count next to them and with bootstrap confidence intervals over tracks.

### 4.2 SortWaste: 41% of boxes are interpolated

35,970 of 87,525 boxes (41%) carry `keyframe: false`: CVAT interpolated them between hand-drawn keyframes.
Their positions are less exact than hand-drawn boxes, which caps achievable mAP at strict IoU
thresholds (0.75 to 0.95). mAP@0.5 is the more trustworthy headline number on this dataset.

### 4.3 SortWaste: mild leakage across the official split

The split assigns 200-frame scenes to train/val/test and drops the first five frames of each scene
*(source)*; the audit confirms a 6-frame gap at every split change. Objects stay in view longer than
that gap, so **140 objects appear in two splits**: 6.9% of val objects and 8.1% of test objects were
also seen in training (2.7% and 3.2% of the boxes).

**Decision.** Keep the official val and test splits untouched, so results stay comparable with the
published baselines, and remove from training the **115 frames** (3.1% of 3,705) that show an object
also visible in val or test. **Applied** by the preparation stage: 3,590 training frames remain
(`data/splits/sortwaste_train.txt`; the removed ones, each with its reason, are in
`sortwaste_train_dropped.txt`), and a unit test confirms that no object is shared between the
remaining training frames and val or test.

**What remains.** Of the 140 shared objects, **13 are shared between val and test** (counted by the
preparation stage). Those two splits are published and stay as they are, so model selection on val
has seen 13 of the 839 test objects. This is stated wherever test results are reported.

### 4.4 ZeroWaste-f: three frames sit in two splits

Splits are long contiguous stretches of each video, so leakage is small, but three frames have the
same video and frame number in two splits: `01_frame_049000` and `03_frame_049000` (val and test)
and `09_frame_003000` (train and test). The image pairs are visually identical.

**Decision.** Drop `09_frame_003000` from training and the two shared frames from validation; the
test split stays as published.

A useful side effect: `01_frame_049000` was annotated twice and the two versions disagree (10 objects
in val, 12 in test). That is direct evidence of label noise and will be quoted in the error analysis.

**Two more repeated frames, inside the training split** (found by the preparation stage, which stops
on any file name it does not expect): `09_frame_002000-2.PNG` and `10_frame_030000-2.PNG` are second
copies of `09_frame_002000.PNG` and `10_frame_030000.PNG`. The pictures are the same (mean absolute
pixel difference 0.9 and 0.0 grey levels) but they were annotated again: 6 and 6 objects for the first
pair, **9 and 4** for the second. Both copies sit in training, so this is not leakage, but it is a
second piece of label-noise evidence.

**Decision.** Each of these frames is used once; the copy without the `-2` suffix stays. ZeroWaste-f
therefore loses 3 training frames (2,999 remain) and 2 validation frames (570 remain).

### 4.5 ZeroWaste-f: 194 stored boxes disagree with their polygons

For 0.7% of objects the stored box is much larger than the extent of the polygon (IoU below 0.9,
down to 0.23), nearly all at the image border. The semantic masks agree with the polygons (99.8%
pixel agreement), so the polygons are the reliable annotation.

**Decision.** Boxes are recomputed from polygon extents for both training and evaluation.
**Applied**: every one of the 26,741 kept objects has a usable polygon, and 193 stored boxes were
replaced for disagreeing with it (the 194th belongs to a dropped frame).

### 4.6 Class distribution differs between splits in SortWaste

`pead` is 27% of training boxes but 38% of validation boxes, because few scenes make up each split.
Validation scores are a noisier guide for model selection than usual; early stopping uses patience
rather than a single best epoch.

### 4.7 What the datasets do not contain

| Needed for | Missing | Consequence |
|---|---|---|
| Glass stream | No glass class in either dataset | The glass target stream cannot be offered. Not faked. |
| Instance and semantic segmentation on SortWaste | Boxes only | Segmentation is trained and evaluated on ZeroWaste-f only. |
| True recycling purity | No mass, weight or bale-composition data | Purity is a count-based and an area-based proxy, labelled as such. |
| Contamination events | No human-labelled contamination or anomaly events | Contamination is a rule over detected classes; its reference is the same rule applied to ground-truth annotations. |
| Image-level classification | No classification dataset | Classification uses object crops cut from annotated boxes. |
| Material ground truth | Labels are visual judgements by annotators | The system reports apparent material, never recyclability. |

## 5. How each task uses the data

### 5.1 Detection
- **SortWaste** (8 classes): the main detection benchmark. Clean training list from 4.3; official val/test.
- **ZeroWaste-f** (4 classes): detection together with segmentation.

### 5.2 Segmentation (ZeroWaste-f only)
- Instance masks from the polygons; semantic masks from the shipped PNGs (values 0 to 4, verified).

### 5.3 Classification (object crops)
- Crops are cut from annotated boxes of SortWaste, with a margin, and keep the split of their frame.
- At most a fixed number of crops per track (evenly spaced in time), so that an object seen in 16
  frames does not count 16 times. Objects that straddle splits (4.3) are excluded from training.
- As built (`configs/prepare.yaml`): a square window around the box with a 10% margin, stored at
  128x128 RGB; at most 4 crops per object, taken at the midpoints of four equal parts of its track
  (not at its ends, where the object is entering or leaving the picture). Where the window leaves
  the image, the border pixels are repeated.

Counts written by the preparation stage (`reports/prepare/PREPARE_REPORT.md`):

| Class | Objects train / val / test | Crops train / val / test |
|---|---|---|
| `pet` | 728 / 132 / 178 | 2,901 / 519 / 708 |
| `pead` | 1,028 / 325 / 217 | 4,095 / 1,290 / 855 |
| `mixed_plastic_soft` | 570 / 96 / 120 | 2,266 / 383 / 472 |
| `ecal` | 854 / 173 / 204 | 3,398 / 683 / 802 |
| `metal` | 60 / 19 / 16 | 239 / 76 / 64 |
| `cardboard` | 93 / 28 / 14 | 370 / 110 / 53 |
| `mixed_plastic_rigid` | 443 / 71 / 81 | 1,764 / 283 / 324 |
| `pet_oleo` | 48 / 10 / 9 | 192 / 40 / 36 |
| **Total** | **3,824 / 854 / 839** | **15,225 / 3,384 / 3,314** |

The training objects are fewer than in section 3 (3,824 against 3,958) because of the 115 removed
frames. Crops of one object are not independent examples: classification results are therefore
also aggregated per object, and confidence intervals are bootstrapped over objects, not crops.

### 5.4 Temporal stream monitoring (SortWaste)
- Each 200-frame scene (40 s at 5 fps) is one sequence. Per-frame features come from the annotations
  (counts per class, new objects entering, purity proxy); windows never cross a scene boundary, so
  the official split also separates the sequences.
- As built: `data/processed/sortwaste/stream_frames.csv` holds, for each of the 5,146 kept frames,
  the objects per class and the objects per class that appear for the first time in the scene.
  28 scenes: 20 train, 4 val, 4 test; 195 frames in a full scene, the shortest has 21.
- Limits, stated up front: two source videos, 28 scenes, one facility. The LSTM can be shown
  to forecast short-horizon composition on this belt; nothing broader is claimed.

### 5.5 Generative model
- Conditional VAE trained on 64x64 training crops only. Generated crops are added to **training
  only**, for the three rare classes; validation and test stay 100% real.

### 5.6 Class taxonomy across datasets
The two label sets are **not merged**. A coarse mapping is defined only for the stream selector in
the quality-control module and for one optional cross-dataset robustness test:

| Stream | ZeroWaste-f labels | SortWaste labels |
|---|---|---|
| plastic | `rigid_plastic`, `soft_plastic` | `pet`, `pead`, `mixed_plastic_soft`, `mixed_plastic_rigid`, `pet_oleo` |
| cardboard | `cardboard` | `cardboard` |
| metal | `metal` | `metal` |
| cartons | none | `ecal` (a composite material; never folded into cardboard) |
| paper | background of the paper line (unlabelled) | none |
| glass | none | none |

## 6. Reproducibility

- Seed for every sampling decision: `20261112` (`configs/datasets.yaml`).
- Raw folders are read-only inputs. Derived data goes to `data/processed/` and `data/splits/`.
- Regenerate every number in this card: `train.bat audit` and `train.bat prepare --force`.
- Check the prepared data against the raw data: `test.bat`.
