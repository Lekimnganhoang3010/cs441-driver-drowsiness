# EAR / MAR geometric baseline: results and failure analysis

Closed eyes and yawns detected from face-landmark geometry only, with no training. This is the baseline every
learned model is compared against. All numbers come from `evaluate.py` (`results/comparison.csv`, `per_person.csv`,
`per_condition.csv`). They use the cleaned labels with the validation fix (`data/index.csv`).

## Method

- **Landmarks:** MediaPipe FaceLandmarker (478 points), the same call that makes the CNN crops
  (`scripts/cropper.py`), so both methods see the same frames.
- **EAR** (eye aspect ratio), per eye: (|p2−p6| + |p3−p5|) / (2·|p1−p4|), averaged over both eyes. A low value
  means a closed eye.
- **MAR** (mouth aspect ratio): inner-lip gap (landmarks 13–14) divided by mouth width (corners 78–308). A high
  value means an open mouth. Formulas: `scripts/face_metrics.py`.
- **Decision rule:** closed if EAR ≤ cutoff; yawn if MAR ≥ cutoff.
- **Cutoff selection:** the best-F1 cutoff on the validation people, the same rule as for every learned model.
  - It is **not** picked on train. The train labels were cleaned with MAR rules (no_yawn with MAR ≥ 0.30 and
    yawn with MAR < 0.45 removed), so on train every MAR cutoff from 0.30 to 0.385 gives F1 = 1.0 and the
    choice is arbitrary.
  - The old train-picked cutoff (MAR 0.30) gave 107 false alarms on val, against 36 at the val-picked 0.42.
  - EAR is hardly affected: 0.189 on train vs 0.184 on val.

| Split | EAR cutoff (closed if ≤) | MAR cutoff (yawn if ≥) |
|---|---|---|
| Main (picked on the 4 val people) | 0.184 | 0.425 |
| DMD → D3S (picked on DMD val people) | 0.184 | 0.440 |
| D3S → DMD (picked on D3S val person) | 0.169 | 0.342 |

## Results: main split (4 val people)

| Task | Frames | AUC | Precision | Recall | F1 [95% CI] | False alarms | Missed |
|---|---|---|---|---|---|---|---|
| Eye, EAR | 4,570 (1,088 closed) | 0.998 | 0.969 | 0.965 | 0.967 [0.960, 0.972] | 34 | 38 |
| Mouth, MAR | 4,220 (1,090 yawn) | 0.9995 | 0.968 | 0.997 | 0.982 [0.974, 0.997] | 36 | 3 |

- The intervals come from a person-level bootstrap (`step4_sweep.py` code, 500 resamples). With only 4
  people they are rough.
- MAR catches all 28 separate val yawns (see `docs/MOUTH_RESULTS.md`, per-yawn table).
- The cutoff was picked on these same people, so these numbers are a little optimistic. This applies equally to
  every method in the comparison below.

**By person:**

| Person | EAR F1 | EAR false alarms / missed | MAR F1 | MAR false alarms / missed |
|---|---|---|---|---|
| d3s_sub3 | 0.960 | 12 / 0 | 0.983 | 0 / 2 |
| dmd_gB_9 | 0.968 | 6 / 10 | 0.990 | 3 / 0 |
| dmd_gE_29 (glasses) | 0.960 | 2 / 23 | 0.998 | 0 / 1 |
| dmd_gF_23 | 0.974 | 14 / 5 | 0.973 | 33 / 0 |

**Glasses (gE_29 only):**
- EAR F1 is 0.960 with glasses vs 0.970 without. Errors with glasses are almost all **missed** closed eyes
  (23 of 25).
- MAR is unaffected (0.998).

## Comparison with the learned models

Same frames, same cutoff rule (best F1 on val) for every method. F1, with false alarms in brackets.

**Main split (val people):**

| Method | Eye F1 | Mouth F1 |
|---|---|---|
| Frozen + logistic regression | 0.852 (255) | 0.930 (100) |
| Frozen + random forest | 0.953 (54) | 0.977 (43) |
| Fine-tuned | 0.954 (64) | **0.984** (25) |
| **EAR / MAR**| **0.967** (34) | 0.982 (36) |

**Cross-dataset (test people never seen in training, cutoff from the training dataset's val people):**

| Method | Eye DMD → D3S | Eye D3S → DMD | Eye D3S → DMD, uncleaned people | Mouth DMD → D3S | Mouth D3S → DMD | Mouth D3S → DMD, uncleaned people |
|---|---|---|---|---|---|---|
| Frozen + LR | 0.916 | 0.598 | 0.502 | 0.888 | 0.786 | 0.746 |
| Frozen + RF | 0.928 | 0.734 | 0.676 | 0.924 | 0.741 | 0.711 |
| Fine-tuned | not run | not run | not run | 0.930 | 0.967 | 0.955 |
| Fine-tuned + aug | **0.934** | 0.840 | 0.788 | 0.970 | 0.774 | 0.725 |
| **EAR / MAR** | 0.907 | **0.949** | **0.942** | **0.976** | **0.988** | **0.966** |

- **"Uncleaned people"** means the 3 DMD val people (gB_9, gE_29, gF_23), whose labels were not filtered with
  the EAR/MAR rules. Use this column for EAR/MAR versus the models.
  - The other D3S → DMD test frames come from DMD train people, whose labels *were* filtered with these rules.
  - That makes EAR/MAR look better there by construction.
- **Eye DMD → D3S is the only test where a model beats EAR (0.934 vs 0.907).** EAR's AUC there is 0.977: it
  separates the classes, but the cutoff picked on DMD gives 126 false alarms on D3S. That is mostly `d3s_sub3`
  looking down (see failure analysis).

**What this says:** on clear daytime RGB video, geometry is as good as or better than every learned model,
and transfers best to a new dataset. Fine-tuning is the strongest learned method and clearly beats frozen
features when tested on another dataset. The case for a learned model rests on what geometry cannot handle
(below), which this data mostly cannot test.

## Failure analysis

Example sheets (random frames per row, not hand-picked; each tile = left eye, right eye, mouth crop, with the
frame's EAR or MAR):
- `results/baseline_failures_eye.jpg`
- `results/baseline_failures_mouth.jpg`

Made by `scripts/baseline_failures.py`.

### Eye (EAR): 34 false alarms, 38 missed

1. **Looking down reads as closed (false alarm).**
   - `d3s_sub3`: 12 of 12 errors. Lowered gaze pulls the upper lid down, so EAR falls to 0.03–0.18 although the
     eye is labelled open.
   - Geometry can't tell "looking down" from "closing". The same effect gives the 126 false alarms on
     DMD → D3S.
2. **Squinting, smiling and strong side light (false alarm).**
   - `dmd_gB_9` and `dmd_gF_23`: narrowed eyes while smiling or squinting into the sun. In gB_9 one eye is
     washed out by sunlight.
   - EAR is 0.13–0.18, just under the cutoff.
3. **Hand rubbing the eyes (false alarm).** Two `dmd_gF_23` frames have a hand over the eyes. The landmarks are
   guessed under the hand, so EAR is meaningless. A model sees the hand; EAR cannot.
4. **Half-closed eyes labelled closed (missed).**
   - `dmd_gB_9` and `dmd_gF_23`: a thin slit is still visible, and EAR is 0.19–0.22, just above the 0.184
     cutoff.
   - These are borderline cases (eyes closing or opening). Any single cutoff will split them, and a model has
     the same problem.
5. **Glasses (missed).**
   - `dmd_gE_29`: 23 of the 38 misses. The frame and lens edges and the green patch in this video sit on top
     of the lids, so the lid landmarks are placed too far apart and EAR stays at 0.195–0.21 when the eye is
     closed.
   - The fine-tuned CNN misses fewer of these (11 vs 23) but has more false alarms with glasses (17 vs 2).
6. **One cutoff for everyone.** Normal open-eye EAR ranges from 0.23 to 0.34 between people
   (`stats/new_raw_spotcheck.md`), so the same cutoff sits closer to "open" for narrow-eyed people. A
   per-driver calibration (EAR relative to that driver's first seconds) would help; this is future work.

### Mouth (MAR): 36 false alarms, 3 missed

1. **Talking, laughing or a wide-open mouth labelled no_yawn (false alarm).**
   - 33 of 36 come from `dmd_gF_23`, who talks and smiles with an open mouth (MAR 0.43–0.53).
   - MAR only measures how wide the mouth is open, not *why*. A model can partly use the rest of the face (eyes,
     cheeks); the fine-tuned CNN has 25 false alarms here vs MAR's 36.
2. **Start or end of a yawn (missed).** 3 frames, MAR 0.34–0.39, with the mouth half open, a rounded "O"
   (`d3s_sub3`) or a partly open mouth (`dmd_gE_29`). All 28 yawns are still caught on other frames.
3. **Hand over the mouth (not in val, but the main known weakness).**
   - People often cover a yawn. The landmarks under the hand are guessed, and MAR reads about 0.01–0.02, a
     certain miss.
   - These frames were removed from val because their label can't be seen, so this can't be measured here.
   - The `.mp4` demo shows it (`results/demo/02_woman_yawning_night`): the face is lost while she covers the
     yawn.

### What geometry cannot do at all

- **No face, no answer.** If MediaPipe finds no face (hand over the face, head turned away, too dark, face too
  small), EAR/MAR has nothing to measure. In the `.mp4` test clips this happened in 3–43% of frames, and 96% in
  one small, backlit clip. The CNN uses the same crops, so it shares this limit; it only adds value when a face
  *is* found.
- **No context:** looking down, smiling and talking change the same distances as closing eyes and yawning.

## Test videos (out-of-domain check)

Seven short stock clips of drowsy drivers (`raw/test_set/*.mp4`, 128 s in total, 768×432). None of these people,
cameras or scenes are in the training data, and several conditions are new:
- glasses with dim light (03);
- night lighting (02);
- a cap (04);
- dark footage (06);
- turned heads, hands over the face, and a small, backlit face (07).

**Labels:**
- Time ranges labelled by hand in `stats/test_video_labels_.xlsx`, read off the plain picture sheets in
  `results/label_sheets/`.
- Same definitions as training: half-closed eyes, yawn start and end, and anything hidden by a hand are left
  empty and not scored.

**Scoring:** `scripts/score_test_videos.py` scores every method on the same frames (one every 0.1 s).
- Each method keeps the cutoff picked on the val people (`evaluate.py`), so **nothing is tuned on these
  videos**.
- `testvidface` = only frames where the eye or mouth was found.
- `testvid` = all labelled frames, where a part that is not found counts as "no alarm".

**Frames where the part was found:**

| Method | Eye F1 | Eye AUC | Eye false alarms / missed | Mouth F1 | Mouth AUC | Mouth false alarms / missed |
|---|---|---|---|---|---|---|
| EAR / MAR | 0.664 | 0.737 | 121 / 106 | **0.619** | **0.914** | 28 / 41 |
| Frozen + LR | 0.688 | 0.730 | 166 / 70 | 0.303 | 0.849 | 54 / 70 |
| Frozen + RF | **0.714** | **0.795** | 223 / 23 | 0.203 | 0.814 | 27 / 83 |
| Fine-tuned | 0.652 | 0.757 | 129 / 108 | 0.110 | 0.881 | 6 / 91 |
| Fine-tuned + aug | not available | | | 0.220 | 0.903 | 0 / 85 |

- Eye: 711 frames, 330 closed. Mouth: 758 frames, 97 yawn, from only 3 clips: 01 (19), 02 (8), 03 (70).
- With not-found frames counted as no alarm (`testvid`), every F1 drops by a further 0.01–0.03 (e.g. eye RF
  0.691, MAR 0.612). The face was found in 96% of frames for 03 but only 57% for 04 and 4% for 07.
- There is no augmented eye checkpoint on this machine, so that row is missing.

**Eye F1 by clip (frames where the part was found):**

| Clip | Closed / frames | EAR | Frozen LR | Frozen RF | Fine-tuned |
|---|---|---|---|---|---|
| 01 tired, rubbing face | 110 / 147 | 0.42 | 0.77 | 0.84 | 0.53 |
| 02 yawning, night | 6 / 52 | 0.17 | 0.00 | 0.60 | 0.50 |
| 03 glasses, dim | 142 / 192 | 0.88 | 0.86 | 0.86 | 0.86 |
| 04 cap, rubbing eyes | 0 / 120 | false alarms: 36 | 62 | 58 | 36 |
| 05 eyes closing | 41 / 121 | 0.66 | 0.48 | 0.52 | 0.55 |
| 06 rubbing eyes, dark | 31 / 69 | 0.64 | 0.64 | 0.70 | 0.38 |
| 07 glasses, small face | 0 / 10 | false alarms: 1 | 5 | 6 | 1 |

**What it shows:**
1. **Every method drops sharply off-domain.**
   - Validation F1 was 0.95–0.98. Here the eye is at 0.65–0.71 and the mouth at 0.11–0.62.
   - The eye AUC is only 0.73–0.80 for every method, so the drop is not just a matter of cutoffs.
2. **Looking down is the main eye failure, for geometry and CNNs alike.**
   - In 04 (eyes open, looking down under a cap) every method reports closed eyes (36–62 false alarms).
   - This is the same failure as `d3s_sub3` in validation.
3. **Mouth: MAR transfers best.**
   - The learned models still rank yawns above non-yawns (AUC 0.81–0.90).
   - But their val-picked cutoffs are far too strict on this footage: the fine-tuned model catches 6 of 97 yawn
     frames at 0.988.
   - This is the same lesson as the cross-dataset tests: **the ranking transfers, the cutoff does not.**
   - MAR's errors are the expected geometric ones: an open mouth that is not a yawn.
     - Of its 28 false alarms, 18 are in clip 01: about 0.8–1.5 s (mouth hanging open while dozing), 6.0–6.3 s
       (right after the yawn) and 11.5–12.0 s (head back, mouth open, not a yawn).
     - 8 are in clip 06.
4. **Fine-tuning did not help on this footage:** it has the lowest eye F1 (0.652) and near-zero mouth recall at
   its validation cutoff. Of the learned eye models, the random forest held up best. It has the highest recall
   (0.93), at the price of the most false alarms (223).
5. **Face detection is a separate loss.** Frames with no usable face (07; hands over the face in 01, 02, 04 and
   06) give no answer from any method.

**Caveats:**
- 7 short clips; only 3 contain yawns, and the mouth result rests on about 100 yawn frames, 70 of them from one
  long yawn.
- Labels use whole-second boundaries and were made by one person, who had already seen the demo output. A
  second, independent labeller was not used.
- Stock clips are acted.

Treat these numbers as a qualitative out-of-domain check, not exact accuracy.

## Limits

- 4 val people; `dmd_gF_23` contributes about half of the frames and most mouth false alarms.
- The main-split cutoff is picked and reported on the same people (optimistic for every method). The
  cross-dataset tests do not have this problem.
- All labelled data is daytime RGB; there are no night or IR results. Only one val person wears glasses.
- One run per learned model, so small F1 differences (about ±0.01) should not be over-interpreted.

## Reproduce

```
python step4_sweep.py                    # EAR/MAR scores on all folds (val-picked cutoffs), CIs, sweep plots -> preds/, results/
python evaluate.py                       # all methods, same cutoff rule -> results/comparison.csv etc.
python scripts/baseline_failures.py      # failure example sheets -> results/baseline_failures_*.jpg

# test videos
python scripts/make_label_sheets.py      # plain picture sheets for labelling -> results/label_sheets/
python scripts/score_test_videos.py --labels stats/test_video_labels_.xlsx   # -> preds/*_testvid*.csv
python evaluate.py                       # adds the *_testvid / *_testvidface rows
```
