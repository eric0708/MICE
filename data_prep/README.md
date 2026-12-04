# Data preparation

These scripts turn the raw datasets into the JSON corpora MICE is pretrained
and evaluated on (format: [`docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md)).
Each converter reproduces the reference corpus exactly: run on the inputs listed
below, every output is byte-identical to it, and `reference_checksums.txt` lets
you confirm that.

MABe22 comes in three versions, compared in [MABe22](#mabe22-mouse-triplets).
`mabe22_goodkp_seg` (quality-filtered event clips, labelled, public input) is
the default: the MABe22 member of the six-corpus set and the MABe22 evaluation
corpus. `mabe22_clips` (unfiltered event clips, labelled, public input) is an
alternative to it. `mabe22_full` (full recordings,
unlabelled) is the MABe22 corpus the released checkpoint in `weights/` was
pretrained on; its JSON files are distributed with this repository in
`mabe22_full_data/`.

| corpus name | animals | keypoints | source | converter | split |
|---|---|---|---|---|---|
| `calms21` | 2 | 7 | CalMS21 task 1 (CaltechDATA) | `prep_calms21.py` | official train/test |
| `crim13` | 2 | 7 | CRIM13 track of the MABe 2025 Kaggle challenge | `prep_crim13.py` | 80/20 by video, stratified, seed 42 |
| `adaptablesnail` | 4 | 10 | AdaptableSnail track, MABe 2025 Kaggle | `prep_mabe2025.py` | 80/20 by video, stratified, seed 42 |
| `niftygoldfinch` | 2 | 5 | NiftyGoldfinch track, MABe 2025 Kaggle | `prep_mabe2025.py` | 80/20 by video, stratified, seed 42 |
| `mouse_lockbox` | 1 | 27 (12 used) | Mouse Lockbox (DepositOnce) + DeepLabCut SuperAnimal pose | `prep_mouse_lockbox.py` | 80/20 by sequence, stratified, seed 42 |
| `mabe22_clips` | 3 | 12 | MABe22 mouse triplets (CaltechDATA) | `prep_mabe22_clips.py` | 70/30 by source recording, seed 0 |
| `mabe22_goodkp_seg` | 3 | 12 | MABe22 mouse-triplet video release, official tracks (CaltechDATA) | `prep_mabe22_goodkp.py` | 70/30 by source recording, stratified on rarest label, seed 0 |
| `mabe22_full` | 3 | 12 | MABe22 video release, DeepLabCut tracking; shipped in `mabe22_full_data/` | `prep_mabe22_full.py` | video lists in `mabe22_full_split.json` |

Every converter takes `--raw-dir` and `--out-dir` and writes
`<out-dir>/<corpus name>_train.json` and `<out-dir>/<corpus name>_test.json`.
Use the corpus names above as `--multi-dataset-names`: for `calms21` and
`crim13` the loader takes the keypoint names (and, for `calms21`, the
1024 x 570 frame size) from the corpus name.

"Stratified" means the split keeps every label present in both train and test;
see `stratified_split` in `_common.py`.

## Requirements

For the converters, in the MICE environment:

```bash
pip install numpy pyarrow pandas tables opencv-python
```

`pyarrow` reads the Kaggle parquet files; `pandas` + `tables` read DeepLabCut's
HDF5 pose output and `opencv-python` reads the lockbox video frame size.
`prep_mabe22_full.py` also needs `torch` (already a MICE requirement) to read
its window cache; the bundled `mabe22_full` files need only `gunzip`.

The lockbox pose step additionally needs DeepLabCut 3.x, which requires
Python >= 3.10, so it is easiest in its own environment. The published corpus
was produced with:

```bash
pip install "deeplabcut[modelzoo]==3.0.0rc14"
```

## One command

Arrange the downloads as follows, then run `prepare_all.sh`:

```
<RAW_ROOT>/
  calms21/task1_classic_classification.zip
  mabe2025/                      # the extracted Kaggle competition data
    train.csv
    train_tracking/{CRIM13,AdaptableSnail,NiftyGoldfinch}/*.parquet
    train_annotation/{CRIM13,AdaptableSnail,NiftyGoldfinch}/*.parquet
  mouse_lockbox/mlb-labeled-mouse291.tar
  mouse_lockbox/mlb-labeled-mouse324.tar
  mabe22/mouse_triplet_test.npy
  mabe22/mouse_triplets_test_labels.npy
  mabe22_video/mouse_submission_keypoints.npy
  mabe22_video/mouse_submission_labels.npy
  mabe22_full/{train,test}/<video_id>.pt    # optional: MABe22 window cache (otherwise the bundled copy is used)
```

```bash
data_prep/prepare_all.sh <RAW_ROOT> <OUT_ROOT>

# a subset, or with lockbox pose already computed elsewhere:
CORPORA="calms21 crim13" data_prep/prepare_all.sh <RAW_ROOT> <OUT_ROOT>
LOCKBOX_POSE_DIR=<dir of .h5 pose files> data_prep/prepare_all.sh <RAW_ROOT> <OUT_ROOT>
```

It converts, validates each split with `tools/validate_mice_json.py`, and ends
with a checksum comparison (`MATCH` / `DIFFER` / `MISSING` per file). Set
`PYTHON` to choose the interpreter. The script must find `deeplabcut` in that
interpreter unless `LOCKBOX_POSE_DIR` is given. `CORPORA` defaults to all eight
corpora; `mabe22_full` is skipped, with a note, when `<RAW_ROOT>/mabe22_full`
does not exist.

## Per dataset

All commands are run from the repository root.

### CalMS21 (task 1)

* **Source:** CaltechDATA, "Caltech Mouse Social Interactions (CalMS21) Dataset",
  <https://data.caltech.edu/records/s0vdx-0k302> (DOI 10.22002/D1.1991). Download
  only `task1_classic_classification.zip` (457 MB, md5
  `8a02654fddae28614ee24a6a082261b8`). Licence: CC BY 4.0.
* **Raw layout:** `<raw>/task1_classic_classification.zip`, or the extracted
  `task1_classic_classification/` folder, or the two `calms21_task1_*.json` files.
* **Convert:** the JSONs are copied unchanged (pixel coordinates, `(T, 2, 2, 7)`).

```bash
python data_prep/prep_calms21.py --raw-dir <raw>/calms21 --out-dir <out>
python tools/validate_mice_json.py --json <out>/calms21_train.json --dataset-name calms21 --seq-len 64
```

### CRIM13

* **Source:** the CRIM13 track of the MABe 2025 Kaggle challenge,
  <https://www.kaggle.com/competitions/MABe-mouse-behavior-detection>. This is
  CRIM13 with MARS keypoint tracking (7 bodyparts per mouse) and interval
  annotations in parquet form; MICE uses this version, not the original
  CRIM13 release. Join the competition on Kaggle (accept its rules), then:

  ```bash
  kaggle competitions download -c MABe-mouse-behavior-detection
  unzip MABe-mouse-behavior-detection.zip -d <raw>/mabe2025
  ```
* **Raw layout:** `<raw>/mabe2025/train.csv`,
  `train_tracking/CRIM13/*.parquet`, `train_annotation/CRIM13/*.parquet`.
* **Convert:** 21 videos; coordinates divided by 640 x 480; 8 mutually exclusive
  labels with `other` for unannotated frames.

```bash
python data_prep/prep_crim13.py --raw-dir <raw>/mabe2025 --out-dir <out>
python tools/validate_mice_json.py --json <out>/crim13_train.json --dataset-name crim13 --seq-len 64
```

### AdaptableSnail and NiftyGoldfinch (MABe 2025)

* **Source:** the same Kaggle download as CRIM13. AdaptableSnail and
  NiftyGoldfinch are mouse datasets; the names are the challenge's lab codenames.
* **Raw layout:** `<raw>/mabe2025/train.csv`,
  `train_tracking/{AdaptableSnail,NiftyGoldfinch}/*.parquet`,
  `train_annotation/{AdaptableSnail,NiftyGoldfinch}/*.parquet`.
* **Convert:** per lab, the keypoint list is the first annotated video's
  `body_parts_tracked` (AdaptableSnail: 10, NiftyGoldfinch: 5); coordinates are
  divided by each video's frame size from `train.csv`; a lab whose annotation
  intervals overlap is written as multi-label (both of these are).

```bash
python data_prep/prep_mabe2025.py --raw-dir <raw>/mabe2025 --out-dir <out>
python tools/validate_mice_json.py --json <out>/adaptablesnail_train.json --dataset-name adaptablesnail --seq-len 64
python tools/validate_mice_json.py --json <out>/niftygoldfinch_train.json --dataset-name niftygoldfinch --seq-len 64
```

### Mouse Lockbox

* **Source:** DepositOnce (TU Berlin), "Mouse Lockbox Dataset: Behavior
  Recognition for Mice Solving Lockboxes", <https://doi.org/10.14279/depositonce-23850>
  (Reiske et al., 2025; arXiv:2505.15408). Download the two labeled archives,
  `mlb-labeled-mouse291.tar` (3.98 GB) and `mlb-labeled-mouse324.tar` (4.61 GB);
  they contain the videos and the label CSVs. The unlabeled archives are not
  used. Licence: CC BY 4.0.
* **Raw layout:** `<raw>/mouse_lockbox/mlb-labeled-mouse{291,324}.tar`.
* **Convert:** extracts the 90 top-down videos and label CSVs, runs DeepLabCut
  SuperAnimal `superanimal_topviewmouse` (hrnet_w32 + fasterrcnn_resnet50_fpn_v2,
  pcutoff 0) to get 27 keypoints per frame, and writes 12 multi-label
  action x mechanism classes, annotators merged with OR. The pose step needs a
  GPU in practice; it skips videos that already have pose output, so it can be
  resumed. With pose computed elsewhere, pass `--skip-pose --pose-dir <dir>`.

```bash
python data_prep/prep_mouse_lockbox.py --raw-dir <raw>/mouse_lockbox --out-dir <out>
python tools/validate_mice_json.py --json <out>/mouse_lockbox_train.json --dataset-name mouse_lockbox --seq-len 64
```

### MABe22 mouse triplets

Three versions, each with its own converter. All use the 12-keypoint MABe22
skeleton with 3 mice; the two clip versions share one label set (`chases`,
`huddles`, `oral_contact` = oral-ear or oral-oral contact,
`oral_genital_contact`, and a background class `other`).

| | `mabe22_clips` | `mabe22_goodkp_seg` | `mabe22_full` |
|---|---|---|---|
| what | event clips | quality-filtered event clips | full recordings |
| recordings drawn from | keypoint release, 3,736 recordings | video release, 1,830 recordings | 222 recordings of the video release |
| keypoints | official tracks | official tracks | multi-mouse DeepLabCut model |
| filtering | none: every labelled event, padded by 32 frames, clips >= 128 frames | only frames where all 3 mice are well tracked (all 12 keypoints present, plausible body length, no jumps); clips cut from those stretches; huddle-only clips reduced to 19% | covered stretches >= 64 subsampled frames |
| frame rate | 30 fps | 30 fps | 7.5 fps (every 4th frame) |
| labels | 4 behaviours + `other` | 4 behaviours + `other` | none (one all-zero `class_0` column) |
| train / test | 1,598 / 666 clips, 518,264 / 217,809 frames | 816 / 349 clips, 118,153 / 50,699 frames | 130 / 19 sequences, 20,384 / 2,592 frames |
| split | by source recording | by source recording, stratified on each recording's rarest label | shipped video lists |
| input | public (CaltechDATA) | public (CaltechDATA) | bundled in `mabe22_full_data/` (or rebuilt from the window cache) |
| used for | alternative MABe22 corpus | default: MABe22 member of the six-corpus set; MABe22 evaluation | pretraining data of the released checkpoint |

The keypoint release and the video release are separate sets of recordings
with none in common. About two thirds of the frames of `mabe22_clips` are
`huddles`. `mabe22_goodkp_seg` keeps about 95% of the video release's frames of
each rarer behaviour (`chases`, `oral_contact`, `oral_genital_contact`) but only
18% of its `huddles` frames, so `huddles` makes up 29% of the corpus.
`mabe22_full` has no labels, so it can be pretrained on but not probed.

#### Event clips: `mabe22_clips`

* **Source:** CaltechDATA, "Dataset for MABe22: A Multi-Species Multi-Task
  Benchmark for Learned Representations of Behavior",
  <https://data.caltech.edu/records/rdsa8-rde65> (Sun et al., ICML 2023;
  arXiv:2207.10553). Download two files:

  ```bash
  B=https://data.caltech.edu/api/records/rdsa8-rde65/files
  curl -L -o <raw>/mabe22/mouse_triplet_test.npy         $B/mouse_triplet_test.npy/content          # 1.9 GB, md5 f43f0f8824ffe6a4496eaf3ba7559d5c
  curl -L -o <raw>/mabe22/mouse_triplets_test_labels.npy $B/mouse_triplets_test_labels.npy/content  # 350 MB, md5 5a54f2d29a13a256aabbefc61a633176
  ```

  The keypoint file is the same data the challenge distributed as
  `submission_data.npy`; the converter accepts either name.
* **Raw layout:** `<raw>/mabe22/{mouse_triplet_test.npy,mouse_triplets_test_labels.npy}`.
* **Convert:** clips of at least 128 frames around the labelled events at native
  30 fps, four behaviours plus a background class `other`, coordinates divided
  by 850, split by source recording. Metadata names `other` in `macro_exclude`,
  so report macro scores over the four behaviours. `--probe` prints the clip and
  label statistics without writing.

```bash
python data_prep/prep_mabe22_clips.py --raw-dir <raw>/mabe22 --out-dir <out>
python tools/validate_mice_json.py --json <out>/mabe22_clips_train.json --dataset-name mabe22_clips --seq-len 64
```

#### Quality-filtered event clips: `mabe22_goodkp_seg`

* **Source:** the video release in the same CaltechDATA record. Download two
  files:

  ```bash
  B=https://data.caltech.edu/api/records/rdsa8-rde65/files
  curl -L -o <raw>/mabe22_video/mouse_submission_keypoints.npy $B/mouse_submission_keypoints.npy/content  # 949 MB, md5 68a9fe1fe71225787a4dae6369acc9dc
  curl -L -o <raw>/mabe22_video/mouse_submission_labels.npy    $B/mouse_submission_labels.npy/content     # 171 MB, md5 7f10c2b676e7dd8b4348423f0ee0aa8a
  ```
* **Raw layout:** `<raw>/mabe22_video/{mouse_submission_keypoints.npy,mouse_submission_labels.npy}`.
* **Convert:** about 25 s on a laptop. The selection, with the defaults:
  1. A mouse is well tracked on a frame when all 12 keypoints are present, its
     nose-to-tail-base length is between 0.5x and 1.8x its median length in
     that recording, and its centre moves less than 25 px to or from a
     neighbouring well-tracked frame. A frame is good when all three mice are.
  2. Runs of good frames are joined across gaps of up to 8 bad frames, unless a
     mouse would have to move 25 px per frame or more across the gap; keypoints
     in a joined gap are filled by linear interpolation. Stretches shorter than
     64 frames are dropped.
  3. Each stretch is split evenly into pieces of at most 160 frames; pieces
     with none of the four behaviours are dropped. No frame is padded or
     repeated.
  4. Clips whose rarest behaviour is `huddles` are reduced to the best 19% by
     tracking quality; every clip with a rarer behaviour is kept.
  5. Recordings are split 70/30 so that each behaviour appears in both splits.

  Coordinates are divided by 512. `--plan-only` prints the selection
  statistics without writing; `--features-cache <file.npz>` stores the
  per-frame measurements so that a run with other thresholds takes seconds.

```bash
python data_prep/prep_mabe22_goodkp.py --raw-dir <raw>/mabe22_video --out-dir <out>
python tools/validate_mice_json.py --json <out>/mabe22_goodkp_seg_train.json --dataset-name mabe22_goodkp_seg --seq-len 64
```

#### Full recordings: `mabe22_full`

* **Source:** recordings of the MABe22 mouse-triplet *video* release (the
  1,830 videos of the CaltechDATA record above), tracked with a multi-mouse
  DeepLabCut model on the videos resized to 448 x 448 and stored as per-video
  window caches. The official MABe22 keypoints are a different tracking, so
  this corpus cannot be rebuilt from the public MABe22 download; the two JSON
  files are therefore distributed with this repository.
* **Pose and licence:** the pose was re-estimated by Weihan Li. It is
  distributed separately from the MIT-licensed code, under CC BY-NC-SA, the
  license of MABe22 (see `mabe22_full_data/README.md`).
* **Bundled copy:** `mabe22_full_data/mabe22_full_{train,test}.json.gz`
  (gzip-compressed, byte-identical after decompression; checked by
  `check_checksums.py`). `prepare_all.sh` unpacks them when no window cache is
  given; by hand:

  ```bash
  for s in train test; do
    gunzip -c data_prep/mabe22_full_data/mabe22_full_$s.json.gz > <out>/mabe22_full_$s.json
  done
  ```
* **Rebuilding from the window cache** (only where the cache is available),
  one torch file per video:
  `<raw>/mabe22_full/{train,test}/<video_id>.pt`, each holding `keypoints`
  `(windows, 3, 32, 12, >=2)` in `[0, 1]` (pixels / 448), per-window `metadata`
  (`start_frame`, `mouse_order`) and `ds_stride` = 4. A directory holding
  `pretrain/{train,test}/` is also accepted.
* **Split:** the 194 train and 28 test video ids in `mabe22_full_split.json`,
  in the order they are written.
* **Convert:** windows are laid back onto one timeline per video at the
  subsampled rate, with every window's mouse axis put back into one fixed
  animal order; each continuous covered stretch of at least 64 frames becomes a
  sequence (`<video_id>` or `<video_id>__<start>`), shorter stretches are
  dropped. Metadata carries the 12 `bodypart_names`, so the loader maps the
  keypoints by name under any corpus name.

```bash
python data_prep/prep_mabe22_full.py --raw-dir <raw>/mabe22_full --out-dir <out>
python tools/validate_mice_json.py --json <out>/mabe22_full_train.json --dataset-name mabe22_full --seq-len 64
```

## Checking the result

```bash
python data_prep/check_checksums.py --out-dir <out>
```

compares every output against `reference_checksums.txt`. The converters are
deterministic, so with the inputs above every corpus reports `MATCH`. For
`mouse_lockbox` that holds when the pose files are the same; a fresh DeepLabCut
run under a different version, model download or GPU can differ slightly, which
changes the checksum but not the format.

## Validator messages that are expected

`tools/validate_mice_json.py` reports three findings on these corpora that are
properties of the published data, not conversion faults. `prepare_all.sh`
excuses exactly these and checks the loader instead:

* `calms21`, `crim13`: "no keypoint maps into the universal space". Their
  metadata has no keypoint names; the loader supplies them from the corpus name
  and maps all 7.
* `mouse_lockbox`: "universal slot(s) [3, 7, 8] are claimed by more than one
  local keypoint". `neck`/`head_midpoint`, `left_midside`/`left_hip` and
  `right_midside`/`right_hip` share slots; the later name in each pair fills it,
  so 12 universal slots are used.

Warnings about the share of keypoints at `(0, 0)` are expected for `crim13`,
`adaptablesnail` and `mabe22_clips`: frames, animals or keypoints the tracker
did not cover are written as `(0, 0)`, the loader's "absent" value.

## Registering the corpora for the in-training probe

`utils/periodic_probe.py` already registers every labelled corpus written here
(`calms21`, `crim13`, `adaptablesnail`, `niftygoldfinch`, `mouse_lockbox`,
`mabe22_goodkp_seg`, `mabe22_clips`) as `<name>_{train,test}.json` under
`$MICE_DATA_ROOT`, so it is enough to set

```bash
export MICE_DATA_ROOT=<out>
```

`mabe22_full` has no labels and is not registered.

with `MICE_DATA_ROOT=<out>`.
