# Phase 1 team plan — Preprocessing & rule-based baseline

**Goal:** a working EAR/MAR baseline and a clean, person-split crop dataset, so Phase 2 (MobileNetV3) can start.

## Who does what

| | Person A | Person B | Person C |
|---|---|---|---|
| Role | Frame extraction & dataset building | MediaPipe cropper & label cleaning | EAR/MAR baseline |
| Owns | `frames/manifest.csv`, `splits.csv`, `data/`, `stats/` | `scripts/cropper.py`, detection-rate report, label spot-check | `scripts/ear_mar.py` (+ demo), threshold sweep, failure analysis |
| Status | ✅ D3S done | ⏳ start now (placeholder cropper exists) | ⏳ unblocked: splits ready |
| Details | [PERSON_A.md](PERSON_A.md) | [PERSON_B.md](PERSON_B.md) | [PERSON_C.md](PERSON_C.md) |

## Dependencies

```
A: splits.csv  ──────────────►  C: validation metrics        (READY)
B: cropper.py  ──────────────►  A: rebuild crops with --overwrite
B: cleaned labels / spot-check ► A: drop or relabel bad frames, rebuild stats
NTHU-DDD access ─────────────►  A: index + split · B: IR detection rate · C: night metrics
```

## Order of work (suggested)

1. **Now** — B writes `scripts/cropper.py` (can start from `cropper_placeholder.py`); C implements EAR/MAR on
   D3S using `splits.csv`.
2. **When B's cropper is in** — A reruns `build_dataset.py --overwrite` + `dataset_stats.py`, pushes new stats.
3. **B's spot-check** — B reports bad labels (list of frame paths); A removes/relabels them and rebuilds.
4. **C's results** — tuned thresholds + metrics + failure cases go into `results/baseline.md`.
5. **When NTHU-DDD arrives** — A adds it (frame extraction 1-in-5 + split by person), B reports IR detection
   rate, C reruns metrics by condition.

## Phase 1 "done when"

- [ ] MediaPipe cropper works across IR, RGB, glasses and dark sources, detection rates reported — *D3S only so far (100%, placeholder)*
- [x] Labeled image folders exist, split by person, no person in both train and val
- [ ] Yawn labels cleaned and spot-checked — *D3S is frame-level; spot-check still to do (B)*
- [ ] EAR/MAR baseline tuned, with metrics and a visible demo output (C)
- [ ] Failure cases of the baseline written down (C)

## Known data limits (read this before interpreting any number)

- **Only 3 people.** Val = one person (`d3s_sub3`). Any val metric is one person's result, not a general one.
- **Yawn is scarce:** 169 yawn frames total (train 109 / val 60) vs 532 no_yawn → use class weights in Phase 2.
- **No glasses, no night, no IR** in D3S → glasses / dark / IR breakdowns can't be computed until new data arrives.
- **Near-duplicate frames:** D3S labeled frames are consecutive video frames. Harmless for the split (it's by
  person), but counts overstate how much distinct data we have.
- **Sub3 often looks down** → some of her "open" eyes look half-closed (visible in `stats/crop_samples.jpg`).

## Conventions

- Never split by frame. New people get split by `make_splits.py`; existing people never move.
- Don't commit images or videos (`raw/`, `data/*/` are git-ignored). Share them through the team Drive.
- Label names, crop size, folder layout: change only by team agreement (see README "Agreed interfaces").
