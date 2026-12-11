# new_raw: cropper check and label spot-check (Person B steps 1-2)

Scope: new_raw/ holds the full annotated DMD frames (88,055) for the same 13 subjects already in the
dataset; 18,504 of those frames are already used. Everything below samples only the 69,551 unused frames,
at most 100 random frames per (subject, label), 3,640 frames in total (seed 0). Script:
`scripts/new_raw_check.py`; per-frame results in `stats/new_raw_detection.csv`.

## Step 1: cropper detection

100.0% detected on all 13 subjects and all three labels (3,640 / 3,640). Zero no-face and zero
partial-face rejections. Median face width 189-254 px on 1280x720 frames, so no small-face problem and no
cropper fix is needed. Speed: 3,640 frames in 15 s with 8 processes (about 250 frames/s), so cropping all
69k unused frames would take about 5 minutes.

## Step 2: label spot-check (visual, 100 random crops per class, plus targeted sheets)

| Class (crop type) | Visual error rate | What the errors are |
|---|---|---|
| Eyeclose (eye) | about 5-8% | eye clearly open or half-open; concentrated in gZ_37 (also gB_7, gZ_36) |
| Neutral (eye) | about 5% | half-closed or squinting eye, mostly gZ_37 |
| Neutral (mouth, no_yawn) | about 8% | 3 hand-over-mouth, about 5 open/talking mouths |
| Yawn (mouth) | about 3% | onset/offset or talking, mouth only partly open |

EAR/MAR as a filter aid (thresholds recorded so the baseline is not circular):

| Rule | Share of sampled frames flagged |
|---|---|
| Eyeclose with EAR/subject-median-Neutral-EAR > 0.6 (looks open) | 11.5% overall; gB_7 27%, gZ_37 26%, gZ_36 20%, gC_14 16%, gZ_33 16% |
| Eyeclose with EAR/subject ratio > 0.7 | 5.6% |
| Neutral with EAR < 0.15 | 0.1% |
| Neutral with MAR >= 0.30 | 1.6% (>= 0.45: 0.4%) |
| Yawn with MAR < 0.45 | 1.2% (< 0.30: 0%) |

A fixed EAR threshold is too crude here: subjects differ (Neutral median EAR 0.23 for gZ_37 vs 0.34 for gB_6),
so the per-subject ratio is used.

### Hand over mouth
Seen in the targeted sheets (50 Neutral + 50 Eyeclose moIs uth crops per subject):
gB_6 5/100, gB_7 6/100, gE_29 8/100, and also gB_9 in the random sheet. These frames have MAR of 0.01-0.02 and
normal-looking EAR, so EAR/MAR cannot find them (the landmarks under the hand are made up). They need either
a hand detector or manual marking. In Eyeclose frames they do not matter for the mouth model, because
Eyeclose frames have no mouth label.
Related: gB_7 has open/talking mouths inside Eyeclose and Neutral (not used for no_yawn if Eyeclose), and
gE_29 has a laughing frame labeled Eyeclose.

### Green patch
Confirmed on gE_29's glasses: a flat teal/green rectangle over the lens in many eye crops, both closed and
open. It is a constant artifact, not a label error.

### Not caught by this check
- D3S is untouched here (already covered by `scripts/label_spotcheck.py`).
- The sample is random frames; blink transitions need neighbouring frames to judge.

## Step 3: fixes applied (scripts/clean_new_raw.py, features from scripts/new_raw_features.py)

Full pass over all 88,055 new_raw frames: face found in 99.96% (34 failures). Hand detector (MediaPipe
HandLandmarker, hand box overlapping the mouth box) found all 22 hand frames I had marked by eye, and all 80
random flagged frames I checked were real hands. Hand over mouth: 5.6% of Neutral frames overall, up to 11-13% in
gE_29 and gF_23.

Rules (a flagged label is blanked for that task only; a row with both labels blank is removed):

| Rule | Action |
|---|---|
| no face | drop frame |
| Eyeclose and EAR / subject's median Neutral EAR > 0.70 | eye label blanked |
| Neutral and EAR ratio < 0.50 | eye label blanked |
| Neutral and MAR >= 0.30 | mouth label blanked |
| Yawn and MAR < 0.45 | mouth label blanked |
| Neutral or Yawn and hand_mouth >= 0.50 | mouth label blanked |

Result in frames/manifest.csv: 245 eye labels and 1,022 mouth labels blanked, 255 rows removed, 1,438 extra
Yawn frames added from new_raw (Eyeclose/Neutral keep the every-5th-frame sampling). Mouth imbalance (D3S
included) goes from about 9.6:1 train / 6.0:1 val to 4.9:1 train / 2.8:1 val. Every flagged frame is listed in
`stats/new_raw_label_fixes.csv`.

Known gaps: half-closed eyes in gZ_37 are not caught (its whole video has a low EAR, so the ratio looks normal).

## Step 4: EAR/MAR rules on train people only (Phase 2 fix)

Applied to the validation people too, the four EAR/MAR rules removed exactly the frames where the EAR/MAR
baseline makes mistakes (talking, wide-open no_yawn, half-closed eyes): on val there were zero DMD mouth frames
with MAR between 0.30 and 0.45, so MAR scored a perfect F1 there by construction. Before cleaning, MAR at a
threshold of 0.30-0.45 flags 0.7-3.6% of val no_yawn frames as yawn.

Change: the EAR/MAR rules now apply to train people only (splits.csv). No-face and hand-over-mouth still apply
to everyone. Train rows are unchanged. Val gets back 107 no_yawn, 19 yawn, 24 closed-eye and 3 open-eye labels.
These were checked visually; 5 were dropped (`stats/val_manual_drops.csv`: an object over the mouth in 3,
a hand rubbing the eyes in 2). All other restored frames are open/talking mouths, yawn onset/offset and
half-closed eyes, i.e. real hard cases, so they keep their labels.

Rebuilt (from the pre-cleaning manifest of commit 86b8e3f): 21,047 frames, 51,791 crops, 0 failures.
Val now: mouth yawn 1,090 / no_yawn 3,130, eye closed 2,176 / open 6,964 crops. MAR-only AUC on mouth val
0.9995 (best-threshold F1 0.982), EAR-only AUC on eye val 0.9976.
