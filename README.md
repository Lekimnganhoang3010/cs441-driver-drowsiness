# CS441 — Driver Drowsiness Detection

Detect driver drowsiness from a camera by classifying **eyes (open / closed)** and **mouth (yawn / no_yawn)**
per frame, then fusing over time into alerts.
Pipeline: MediaPipe Face Mesh → eye & mouth crops → MobileNetV3 per-frame classifiers → temporal fusion
(PERCLOS, yawn duration). EAR/MAR thresholds are the no-training baseline.

**Team docs** (Phase 1 roles: A = dataset, B = cropper & label cleaning, C = EAR/MAR baseline.
Phase 2 roles: A = eye classifier, B = mouth classifier, C = evaluation & comparison.)
- [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md) — phase 1 plan, dependencies, status, "done when" checklist
- [docs/PERSON_A.md](docs/PERSON_A.md) — dataset building (status + what's next)
- [docs/PERSON_B.md](docs/PERSON_B.md) — MediaPipe cropper & label cleaning
- [docs/PERSON_C.md](docs/PERSON_C.md) — EAR/MAR baseline: **read before computing metrics**
- [docs/EYE_RESULTS.md](docs/EYE_RESULTS.md) — Phase 2 eye classifier: final results and notes for Person C
- [stats/stats.md](stats/stats.md) — current counts, imbalance flags, face-detection rate

## Current status (DMD + D3S)

NTHU-DDD never answered, so the team switched to **DMD** (Vicomtech driver monitoring dataset), annotated
into frames by Person B. D3S is kept (no person overlaps between the two — checked visually).

| | |
|---|---|
| People | 16 = 13 DMD + 3 D3S. **Val:** `d3s_sub3`, `dmd_gF_23`, `dmd_gE_29`, `dmd_gB_9` · **train:** the other 12 |
| Frames used | 21,047 (DMD: every 5th frame and all yawn frames of B's 88,055, after label cleaning) |
| Crops | 51,791 (eye 35,934 · mouth 15,857), 224×224, B's cropper |
| Label cleaning | by Person B; EAR/MAR rules on **train** people only, see [stats/new_raw_spotcheck.md](stats/new_raw_spotcheck.md) |
| Face detection | every frame in the cleaned dataset has a face (frames without one were dropped) |
| Conditions | daytime RGB; glasses: `dmd_gA_1`, `dmd_gZ_36` (train), `dmd_gE_29` (val) |
| Imbalance | train: yawn ≈ 1 : 5 no_yawn, closed ≈ 1 : 3 open → class weights only if recall is low (not needed for the eye model) |

![DMD crop samples](stats/crop_samples_dmd.jpg)

## Repo layout

```
├── scripts/
│   ├── config.py               shared paths, crop size, label names
│   ├── index_d3s.py            D3S labeled frames  -> frames/manifest.csv
│   ├── index_dmd.py            DMD frames (B's zip) -> frames/manifest.csv
│   ├── make_splits.py          splits.csv, by PERSON; existing people never move
│   ├── build_dataset.py        manifest + splits + crop_face() -> data/{eye,mouth}/...
│   ├── cropper.py              Person B's crop_face() (MediaPipe FaceLandmarker, model/face_landmarker.task)
│   ├── cropper_placeholder.py  old stand-in, used only if cropper.py is missing
│   ├── label_spotcheck.py      Person B's label spot-check
│   ├── face_metrics.py         shared EAR / MAR formulas
│   ├── dataset_stats.py        counts per class/person/condition + flags -> stats/stats.md
│   ├── clear_stale_crops.py    moves crops no longer in data/index.csv out of data/
│   ├── eye_frozen.py           eye: frozen MobileNetV3 features + LR / RF -> preds/
│   ├── eye_finetune.py         eye: fine-tuned MobileNetV3 (--augment, --rescore) -> preds/
│   ├── eye_examples.py         sheet of right / wrong eye predictions
│   ├── mouth_frozen.py         mouth: frozen MobileNetV3 features + LR / RF -> preds/
│   └── manifest_utils.py
├── frames/manifest.csv         one row per labeled full frame (all sources)
├── splits.csv                  person_id, subset
├── data/index.csv              one row per crop (path, class, person, condition, frame EAR/MAR)
├── preds/                      per-frame predictions (score = P(positive class)) and training logs
├── stats/                      stats.md, crop_failures.csv, sample sheets
├── raw/        (not in git)    original downloads
└── data/eye|mouth/ (not in git) crop images
```

## Agreed interfaces (don't change without telling the team)

| Item | Format |
|---|---|
| Crop function | `crop_face(frame_bgr) -> (eye_crops, mouth_crop, landmarks)` or `None` |
| `eye_crops` | list `[left, right]` — one eye per image (`_L` = left side of the image) |
| Crop size | 224 × 224, BGR uint8 |
| Labels | `closed`, `open`, `yawn`, `no_yawn` |
| Split file | `splits.csv`: `person_id, subset` (`train` / `val`) — split by person, never by frame |
| Image folders | `data/{eye,mouth}/{train,val}/{class}/<person>[_<video>]_<frame>[_L/_R].png` (e.g. `dmd_gA_1_v2_000340_L.png`) |
| Person IDs | prefixed by source: `d3s_sub1`, `dmd_gA_1` (a DMD subject's v1 and v2 videos share one ID) |
| Joining files | `data/index.csv` has `frame_path`; use it to join crops, predictions and EAR/MAR per frame |
| Model | MobileNetV3 (ImageNet weights); folders load with `torchvision.datasets.ImageFolder` |
| Prediction score | **higher score = more likely positive** (eye `closed`, mouth `yawn`) for every method. Models: probability of the positive class. EAR baseline: `1 − EAR` (raw EAR is LOW when closed). MAR: used as is (already high when yawning) |

## Setup

```bash
conda create -n cs441 python=3.11 -y
conda activate cs441
pip install -r requirements.txt     # includes torch/torchvision for Phase 2
```

## Getting the data

Images are too big for git, so they're shared on Google Drive. Pick **one** option:

**Option 1 — download the ready-made crops (easiest, for training / Phase 2)**
1. Download `data_crops.zip` (≈2.5 GB, DMD + D3S crops, includes EAR/MAR in `data/index.csv`) from the team Drive: *(https://drive.google.com/file/d/1ui2ieJo0GFdA0aDaYb5pz0D-ujreusKB/view?usp=sharing)*
2. Move it into your cloned repo folder (the one with `README.md`). If you already have `data/eye` and `data/mouth`,
   delete or rename them first (old crops would stay mixed in). Then unzip it there:
   ```bash
   cd cs441-driver-drowsiness
   unzip data_crops.zip        # creates data/eye/... and data/mouth/...
   ```
3. Check: `ls data/eye/train` should show `closed  open`.

**Option 2 — full frames / rebuild from raw (only if you need the original full-face images)**

Most people only need Option 1. Full frames are needed for a live EAR/MAR demo or to re-crop.
1. **DMD:** get Person B's annotated `Frames.zip` (14 GB, ask Person B) and save it as
   `raw/_zips/dmd_Frames.zip`.
2. **D3S:** from the [D3S GitHub page](https://github.com/bindujiit/Driver-Drowsiness-Dataset-D3S-) download the
   video frames zip and the annotated subject data zip, unzip both into `raw/d3s/`
   (→ `raw/d3s/D3SSubjectData/Sub1/Eyeclose/174.jpg ...`).
3. Then run (Person A's job — this rewrites the shared files, see the note at the top):

```bash
python scripts/index_d3s.py
python scripts/index_dmd.py                    # extracts 1/5 frames (yawn 1/2) to raw/dmd/
python scripts/make_splits.py --val d3s_sub3 dmd_gF_23 dmd_gE_29 dmd_gB_9 --val-frac 0
python scripts/build_dataset.py --limit 200    # quick test, then without --limit
python scripts/dataset_stats.py
```

`build_dataset.py` options: `--limit 50` (quick test), `--grayscale` (gray → 3 channels, to match IR),
`--overwrite` (redo existing crops; needed when the cropper changes or when switching `--grayscale`).

Label cleaning (only when rebuilding from raw; needs the full DMD frames in `new_raw/`, rules and history in
[stats/new_raw_spotcheck.md](stats/new_raw_spotcheck.md)):

```bash
python scripts/new_raw_features.py             # EAR / MAR / hand flag per frame -> stats/new_raw_features.csv
python scripts/clean_new_raw.py --apply        # blank / drop bad labels in frames/manifest.csv
python scripts/build_dataset.py --overwrite && python scripts/dataset_stats.py
```

## Reproduce the results

Starting from the crops (Option 1 above). Every step writes `preds/<task>_<method>_<fold>.csv`
(see [docs/EYE_RESULTS.md](docs/EYE_RESULTS.md) and [docs/MOUTH_RESULTS.md](docs/MOUTH_RESULTS.md)).
Folds: `main`, `dmd2d3s`, `d3s2dmd`. Not in git: `checkpoints/` and `features/` (re-created by these steps)
and the test videos in `raw/test_set/`.

```bash
python scripts/check_env.py                    # once: torch, weights, data folders

# 1. learned models, for each fold (--fold main | dmd2d3s | d3s2dmd)
python scripts/eye_frozen.py --fold <fold>                # frozen + LR / RF
python scripts/mouth_frozen.py --fold <fold>
python scripts/eye_finetune.py --augment --fold <fold>    # eye: finetune_aug on all folds,
python scripts/eye_finetune.py                            #      plain finetune on main only
python scripts/mouth_finetune.py --fold <fold>            # mouth: finetune and finetune_aug on all folds
python scripts/mouth_finetune.py --augment --fold <fold>

# 2. EAR / MAR baseline (all folds; needs the step-1 preds files for the frame lists)
python step4_sweep.py

# 3. comparison: same cutoff rule for every method
python evaluate.py                             # -> results/comparison.csv, per_person.csv, per_condition.csv, errors.csv
python scripts/baseline_failures.py            # -> results/baseline_failures_{eye,mouth}.jpg

# 4. labelled test videos (raw/test_set/*.mp4, labels in stats/test_video_labels_.xlsx)
python scripts/score_test_videos.py            # -> preds/*_testvid*.csv, results/test_video_scores.csv
python evaluate.py                             # adds the *_testvid / *_testvidface rows
python scripts/temporal_test_videos.py         # -> results/temporal.csv, temporal_events.csv
python scripts/split_summary.py                # train / val / test table -> results/split_summary.csv

# 5. demo
python scripts/detect_video.py --video raw/test_set   # -> results/demo/<video>/
```

## Label mapping

Both datasets come as labeled frames in folders; the folder name maps to the two tasks:

| Folder | eye | mouth | note |
|---|---|---|---|
| Eyeclose | closed | — | |
| Neutral | open | no_yawn | |
| Happy (D3S only) | open | no_yawn | smile = hard negative for yawn |
| Yawn | — | yawn | eyes squint during yawns → not used for the eye model |

**DMD** (Vicomtech, 13 drivers in a real car, 1280×720 RGB): Person B's frame annotation in
`Frames/<subject>/{Eyeclose,Neutral,Yawn}/<subject>_<video>_f<frame>.jpg`. `index_dmd.py` keeps every 5th
frame (every 2nd yawn frame) since adjacent frames are near-identical. Glasses: gA_1, gE_29, gZ_36.

**D3S** (3 people):
D3S file names are frame numbers of `dataset.mp4` (`D3SSubjectData/Sub1/Yawn/482.jpg` is byte-identical to
`D3SVideoFrames/482.jpg`), so labels are **frame-level**. The two `.xlsx` files in the D3S download are
unrelated and ignored.

## IR vs RGB policy

All current data (DMD face camera RGB + D3S) is daytime **RGB** — there is no IR or night data yet, so
night/IR results can't be reported. If IR data is added later: crops keep their original color by default;
`--grayscale` writes gray copied to 3 channels so MobileNetV3 still gets 3-channel input. When IR and RGB are
mixed: train on grayscale crops (or random-grayscale augmentation) and report RGB and IR results separately.
Every crop's `is_ir` / `lighting` / `glasses` is in `data/index.csv`.
