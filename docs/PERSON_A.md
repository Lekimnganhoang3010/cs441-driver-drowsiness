# Person A — Frame extraction & dataset building

## Done (D3S)

- [x] D3S downloaded, unzipped to `raw/d3s/`, structure documented (frame-level labels, 3 subjects)
- [x] Labels mapped to common names `closed / open / yawn / no_yawn` (`scripts/index_d3s.py`, README table)
- [x] Frame extractor for video sources, 1 in 5 frames (`scripts/extract_frames.py`) — ready for NTHU / YawDD
- [x] Split by person, written to `splits.csv` (`d3s_sub1`, `d3s_sub2` → train · `d3s_sub3` → val)
- [x] Crops saved into `data/{eye,mouth}/{train,val}/{class}/` (3,001 crops, using the placeholder cropper)
- [x] Grayscale option for IR mixing (`build_dataset.py --grayscale`), policy documented in README
- [x] Counts per class / person / condition with imbalance flags (`stats/stats.md`)

## Output summary

| part | class | train | val |
|---|---|---:|---:|
| eye | closed | 946 | 290 |
| eye | open | 818 | 246 |
| mouth | yawn | 109 | 60 |
| mouth | no_yawn | 409 | 123 |

Eye counts are crops (2 per frame: L and R). Flags: mouth imbalanced (train ratio 0.27), val yawn < 100,
no glasses / IR / night variation.

## Next actions

- [x] **Share data**: `data_crops.zip` on the team Drive, link in README "Getting the data".
- [x] **B's `scripts/cropper.py` landed**: rebuilt with `--overwrite`, 100% detection, stats pushed.
- [x] **EAR / MAR columns** added to `data/index.csv` for Person C (`scripts/face_metrics.py`).

- [x] **DMD added** (Dec 9): `index_dmd.py`, 13 people, new `splits.csv` (val: d3s_sub3, dmd_gF_23,
      dmd_gE_29, dmd_gB_9), 51,665 crops, 99.7–100% detection. B's zip lives in `raw/_zips/dmd_Frames.zip`.

1. **When B has cleaned the labels**: pull, rerun
   `python scripts/build_dataset.py --overwrite && python scripts/dataset_stats.py`, push `data/index.csv` and `stats/`.
2. **When NTHU-DDD arrives**: frames with `extract_frames.py --is-ir 1 --lighting night` for night clips
   (or a small `index_nthu.py` for its per-frame label files), rerun `make_splits.py` (D3S people keep their
   split), rebuild with `--grayscale`, update stats.
