# Person C — EAR/MAR baseline

## What you need to know first

- **EAR / MAR are precomputed in `data/index.csv`** (columns `ear`, `mar`), one value per full-face frame,
  from the same MediaPipe landmarks used for cropping (B's `cropper.py`). Formulas: `scripts/face_metrics.py`
  (EAR = mean of both eyes, six landmarks each; MAR = inner-lip gap `13–14` / mouth-corner width `78–308`).
  The L, R and mouth crops of one frame all carry that frame's values, so deduplicate first:
  ```python
  idx = pd.read_csv("data/index.csv")
  eye   = idx[idx.part == "eye"].drop_duplicates("frame_path")     # use ear,  cls in {closed, open}
  mouth = idx[idx.part == "mouth"].drop_duplicates("frame_path")   # use mar,  cls in {yawn, no_yawn}
  ```
  Per-class summaries are in `stats/stats.md` → "EAR / MAR by class". For a live demo, import
  `ear()` / `mar()` from `scripts/face_metrics.py` so the numbers match.

- **`splits.csv` is ready.** Train: `d3s_sub1`, `d3s_sub2` · Val: `d3s_sub3`. Check no person appears in
  both before computing metrics (`dataset_stats.py` prints "Split check").
- **EAR/MAR runs on full frames**, not crops. Use `frames/manifest.csv` joined with `splits.csv`:
  ```python
  import pandas as pd
  m = pd.read_csv("frames/manifest.csv", keep_default_na=False).merge(pd.read_csv("splits.csv"), on="person_id")
  eye_val   = m[(m.subset == "val") & (m.eye_label != "")]     # labels: closed / open
  mouth_val = m[(m.subset == "val") & (m.mouth_label != "")]   # labels: yawn / no_yawn
  # image: cv2.imread(row.frame_path)   (paths are relative to the repo root)
  ```
  An empty label means "not used for that part" (e.g. Yawn frames have no eye label).
- **Val is only one person (Sub3).** If you tune thresholds on val and report on val, the numbers are
  optimistic. Better: **sweep thresholds on train (Sub1+Sub2), report on val (Sub3)**. Even better, also do
  leave-one-person-out over the 3 subjects and report the mean.
- **Class balance on val:** eye closed 145 / open 123 frames · mouth yawn 60 / no_yawn 123.
  Report precision / recall / F1 for the positive class (`closed`, `yawn`), plus the confusion matrix.
- **Conditions:** D3S is all daytime RGB without glasses → glasses / dark breakdowns are "not available yet";
  say so in the report and rerun when NTHU-DDD arrives (`is_ir`, `glasses`, `lighting` columns are in the manifest).
- **Demo video:** `raw/d3s/dataset.mp4` (1080p, 23.98 fps, ~3 min, all 3 subjects) — get it from the Drive / D3S links.
- **Landmarks:** B's `crop_face()` returns the landmark array as its 3rd value, so you can reuse one Face Mesh call.
  Common MediaPipe indices:
  - EAR, left eye `[33, 160, 158, 133, 153, 144]`, right eye `[362, 385, 387, 263, 373, 380]`
    → EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)
  - MAR (inner lips): corners `78, 308`, vertical pairs `(13,14), (81,178), (311,402)`

## Action plan

1. [ ] `scripts/ear_mar.py`: EAR (mean of both eyes) and MAR per frame from MediaPipe landmarks
2. [ ] Threshold sweep: EAR on eye frames, MAR on mouth frames; pick best F1 on train, report on val
3. [ ] Metrics: precision, recall, F1, confusion matrix — eyes and yawning separately → `results/baseline.md`
4. [ ] Demo loop (webcam or `dataset.mp4`): print EAR/MAR per frame, flag closed eyes / yawns on screen
5. [ ] Failure analysis — **things worth checking on D3S:**
   - Sub3 looks down → lower EAR when eyes are open → false "closed"
   - Happy (smiling) frames → mouth widens; check MAR false alarms
   - Start/end of yawns → partial mouth opening, MAR between thresholds
   - Per-person threshold differences (eye shape varies) → one global threshold may not fit all
   - Save a few example frames for each failure type — this is the evidence for using ML in Phase 2

## Deliverables

Working EAR/MAR baseline · tuned thresholds with metrics · demo output · short failure analysis
