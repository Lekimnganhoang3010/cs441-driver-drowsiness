# CS441 — Driver Drowsiness Detection

Detect driver drowsiness from a camera by classifying **eyes (open / closed)** and **mouth (yawn / no_yawn)**
per frame, then fusing over time into alerts.
Pipeline: MediaPipe Face Mesh → eye & mouth crops → MobileNetV3 per-frame classifiers → temporal fusion
(PERCLOS, yawn duration). EAR/MAR thresholds are the no-training baseline.

**Team docs**
- [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md) — phase 1 plan, dependencies, status, "done when" checklist
- [docs/PERSON_A.md](docs/PERSON_A.md) — frame extraction & dataset building (status + what's next)
- [docs/PERSON_B.md](docs/PERSON_B.md) — MediaPipe cropper & label cleaning: **read before writing `cropper.py`**
- [docs/PERSON_C.md](docs/PERSON_C.md) — EAR/MAR baseline: **read before computing metrics**
- [stats/stats.md](stats/stats.md) — current counts, imbalance flags, face-detection rate

## Current status (DMD + D3S)

NTHU-DDD never answered, so the team switched to **DMD** (Vicomtech driver monitoring dataset), annotated
into frames by Person B. D3S is kept (no person overlaps between the two — checked visually).

| | |
|---|---|
| People | 16 = 13 DMD + 3 D3S. **Val:** `d3s_sub3`, `dmd_gF_23`, `dmd_gE_29`, `dmd_gB_9` · **train:** the other 12 |
| Frames used | 19,823 (DMD: every 5th frame, every 2nd yawn frame, of B's 88,055) |
| Crops | 51,665 (eye 36,356 · mouth 15,309), 224×224, B's cropper |
| Face detection | 99.7–100% per person (9 failures, `stats/crop_failures.csv`) |
| Conditions | daytime RGB; glasses: `dmd_gA_1`, `dmd_gZ_36` (train), `dmd_gE_29` (val) |
| Imbalance | yawn ≈ 1 : 10 no_yawn in train → use class weights |

![DMD crop samples](stats/crop_samples_dmd.jpg)

![crop samples](stats/crop_samples.jpg)

## Repo layout

```
├── scripts/
│   ├── config.py               shared paths, crop size, label names
│   ├── index_d3s.py            D3S labeled frames  -> frames/manifest.csv
│   ├── index_dmd.py            DMD frames (B's zip) -> frames/manifest.csv
│   ├── extract_frames.py       any video, 1-in-N frames -> frames/ + manifest (NTHU, YawDD)
│   ├── make_splits.py          splits.csv, by PERSON; existing people never move
│   ├── build_dataset.py        manifest + splits + crop_face() -> data/{eye,mouth}/...
│   ├── cropper_placeholder.py  temporary crop_face() until Person B adds scripts/cropper.py
│   ├── face_metrics.py         shared EAR / MAR formulas
│   ├── dataset_stats.py        counts per class/person/condition + flags -> stats/stats.md
│   └── manifest_utils.py
├── frames/manifest.csv         one row per labeled full frame (all sources)
├── splits.csv                  person_id, subset
├── data/index.csv              one row per crop (path, class, person, condition, frame EAR/MAR)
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
| Split file | `splits.csv`: `person_id, subset` (`train` / `val`) |
| Image folders | `data/{eye,mouth}/{train,val}/{class}/<person>_<frame>[_L/_R].png` |
| Person IDs | prefixed by source: `d3s_sub1`, `nthu_005`, `yawdd_12` |
| Model | MobileNetV3 (ImageNet weights); folders load with `torchvision.datasets.ImageFolder` |

## Setup

```bash
conda create -n cs441 python=3.11 -y
conda activate cs441
pip install -r requirements.txt     # mediapipe pinned to 0.10.21 (legacy mp.solutions API)
```

## Getting the data

Images are too big for git, so they're shared on Google Drive. Pick **one** option:

**Option 1 — download the ready-made crops (easiest, for training / Phase 2)**
1. Download `data_crops.zip` (≈2.5 GB, DMD + D3S crops, includes EAR/MAR in `data/index.csv`) from the team Drive: *(https://drive.google.com/file/d/1ui2ieJo0GFdA0aDaYb5pz0D-ujreusKB/view?usp=sharing)*
2. Move it into your cloned repo folder (the one with `README.md`) and unzip it there:
   ```bash
   cd cs441-driver-drowsiness
   unzip data_crops.zip        # creates data/eye/... and data/mouth/...
   ```
3. Check: `ls data/eye/train` should show `closed  open`.

**Option 2 — rebuild everything from the raw D3S files (needed for EAR/MAR on full frames, or to re-crop)**
1. Open the [D3S GitHub page](https://github.com/bindujiit/Driver-Drowsiness-Dataset-D3S-) and download from its
   Google Drive links: the video (`dataset.mp4`), the video frames zip, and the annotated subject data zip.
2. Create `raw/d3s/` inside the repo, put `dataset.mp4` there and unzip both zips into it, so you end up with:
   ```
   raw/d3s/dataset.mp4
   raw/d3s/D3SVideoFrames/1.jpg ...
   raw/d3s/D3SSubjectData/Sub1/Eyeclose/174.jpg ...
   ```
3. Then run:

```bash
python scripts/index_d3s.py
python scripts/make_splits.py --val d3s_sub3     # splits.csv is already in git; this keeps it
python scripts/build_dataset.py
python scripts/dataset_stats.py
```

`build_dataset.py` options: `--limit 50` (quick test), `--grayscale` (gray → 3 channels, to match IR),
`--overwrite` (redo existing crops; needed when the cropper changes or when switching `--grayscale`).

## D3S label mapping

| D3S folder | eye | mouth | note |
|---|---|---|---|
| Eyeclose | closed | — | |
| Neutral | open | no_yawn | |
| Happy | open | no_yawn | smile = hard negative for yawn (Sub1 has none) |
| Yawn | — | yawn | eyes squint during yawns → not used for the eye model |

D3S file names are frame numbers of `dataset.mp4` (`D3SSubjectData/Sub1/Yawn/482.jpg` is byte-identical to
`D3SVideoFrames/482.jpg`), so labels are **frame-level**. The two `.xlsx` files in the D3S download are
unrelated and ignored.

## IR vs RGB policy

D3S is RGB. NTHU-DDD night clips are infrared. Crops keep their original color by default;
`--grayscale` writes gray copied to 3 channels so MobileNetV3 still gets 3-channel input. When IR and RGB are
mixed: train on grayscale crops (or random-grayscale augmentation) and report RGB and IR results separately.
Every crop's `is_ir` / `lighting` / `glasses` is in `data/index.csv`.
