# Phase 2 — mouth classifier results (Person B → Person C)

Yawn vs no_yawn. All numbers use the cleaned labels with the validation fix (`data/index.csv`, 51,791 crops;
mouth: 15,857 crops, one per frame). These are quick checks from the training scripts; the official comparison is
Person C's.

## Results

Per frame, positive class = `yawn`. The threshold is the best-F1 threshold on the val people of the training data.

**Main split** (12 train people, 4 val people, 4,220 val frames: 1,090 yawn / 3,130 no_yawn)

| Method | AUC | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| Frozen + logistic regression | 0.992 | 0.912 | 0.950 | 0.930 | 100 | 55 |
| Frozen + random forest | 0.998 | 0.962 | 0.993 | 0.977 | 43 | 8 |
| Fine-tuned | 0.999 | 0.977 | 0.991 | 0.984 | 25 | 10 |
| Fine-tuned + augmentation | 0.999 | 0.970 | 0.992 | 0.980 | 34 | 9 |
| MAR (no training) | 0.9995 | 0.968 | 0.997 | 0.982 | 36 | 3 |

**Per yawn** (main split). The 1,090 val yawn frames are only **28 separate yawns** (consecutive yawn frames
of one video; median 18 frames): `dmd_gF_23` 19, `dmd_gB_9` 5, `dmd_gE_29` 2, `d3s_sub3` 2. A yawn counts as
caught if at least one of its frames is above the threshold.

| Method | Yawns caught | False-alarm frames (by person) |
|---|---|---|
| Frozen + random forest | 28 / 28 | 43 (gF_23 37, gB_9 5, gE_29 1) |
| Fine-tuned | 27 / 28 | 25 (gF_23 25) |
| Fine-tuned + augmentation | 28 / 28 | 34 (gF_23 30, gB_9 4) |
| MAR | 28 / 28 | 36 (gF_23 33, gB_9 3) |

The one yawn the fine-tuned model misses is a 2-frame fragment (`dmd_gB_9`, frames 1949–1950, best score 0.92
vs threshold 0.99).

**Cross-dataset** (tested on the dataset the model never saw)

| Method | DMD → D3S: AUC | F1 | D3S → DMD: AUC | F1 | D3S → DMD, uncleaned people only: F1 |
|---|---|---|---|---|---|
| Frozen + logistic regression | 0.998 | 0.888 | 0.960 | 0.786 | 0.746 |
| Frozen + random forest | 0.997 | 0.924 | 0.986 | 0.741 | 0.711 |
| Fine-tuned | 1.000 | 0.930 | 0.997 | 0.967 | 0.955 |
| Fine-tuned + augmentation | 1.000 | 0.970 | 0.995 | 0.774 | 0.725 |
| MAR (no training) | 1.000 | 0.976 | 0.9999 | 0.988 | 0.966 |

Test frames: 701 (D3S, 3 people) and 15,156 (DMD, 13 people). "Uncleaned people only" = the 3 DMD val people
(`gB_9`, `gE_29`, `gF_23`, 4,037 frames), whose labels were not filtered with the MAR rules (see Limits).
DMD → D3S: every method has 0 false alarms; the differences are all missed yawns (fine-tuned 22, with
augmentation 10, MAR 8).

## What we can say

- **MAR is very hard to beat on mouth.** On the main split, fine-tuning and MAR are tied on F1 (0.984 vs 0.982)
  and both catch nearly every yawn (27 and 28 of 28); fine-tuning trades fewer false alarms (25 vs 36) for more missed frames (10 vs 3).
  One run, so do not claim a win either way. MAR also transfers best across datasets: it measures geometry, it
  does not learn from images.
- **Fine-tuning beats frozen features**, most clearly across datasets (DMD → D3S: 0.930–0.970 vs 0.888–0.924;
  D3S → DMD on uncleaned people: 0.955 vs 0.711–0.746).
- **Augmentation: no consistent gain.** It helps when training on DMD and testing on D3S (missed yawns 22 → 10,
  F1 0.930 → 0.970), changes nothing on the main split (0.984 → 0.980), and hurts when training on D3S (2 people,
  518 crops) and testing on DMD (0.967 → 0.774). Most of that last drop is the threshold: D3S val is one person
  that both models separate perfectly, so the threshold lands on the lowest yawn score there, which is 0.63 for
  the augmented model vs 0.96 without; on DMD that flags 1,664 no_yawn frames. With the best possible threshold
  the gap is smaller (0.975 vs 0.940). Same conclusion as for the eye model: do not claim a gain.
- **False alarms come almost all from `dmd_gF_23`** for every method. It is also half of the val no_yawn frames
  (1,653 of 3,130) and has the most open-mouth no_yawn frames among the restored val frames (90 of 107).
- **No rebalancing (step 7 skipped):** yawn recall is already 0.991–0.997 on the main split without class weights.
- Fine-tuning overfits the training set (train loss ~0.0001 by epoch 6 without augmentation, ~0.001 with), but val
  stays flat; the best epoch is the first fine-tuning epoch (3) on the main split.

## Suggested main model

`finetune` (fine-tuned, no augmentation): best main F1, fewest false alarms, stable across datasets.
`finetune_aug` is the step 6 comparison.

## Settings

Same as the eye model (`scripts/mouth_finetune.py` reuses `eye_finetune.py`'s model and training code).
MobileNetV3-Large, ImageNet weights, 1 output. Adam, batch 64, seed 441, no class weights.
Stage 1: head only, 2 epochs, lr 1e-3. Stage 2: last 3 backbone blocks unfrozen, 4 epochs, lr 1e-4.
Augmentation (train only): brightness/contrast, random grayscale, blur, noise, and a soft skin-coloured patch
covering part of the mouth from the bottom or a side (about 26% of the crop on average, at most 45%; see
`stats/mouth_aug_examples.jpg`). It replaces the eye's glare spots and stands in for a hand or object in front
of the mouth; it is a simple occlusion, not a realistic hand.
The epoch with the best val F1 is kept: main 3 (with and without augmentation), DMD → D3S 3 (4 with
augmentation), D3S → DMD 4 (3 with augmentation).
Frozen models (`scripts/mouth_frozen.py`): 960 frozen MobileNetV3-Large features; logistic regression
(standardized, max_iter 3000) and random forest (300 trees).

## Limits to mention in the report

- Epoch and threshold were chosen on the same 4 val people the main split reports, so those numbers are a little
  optimistic. Cross-dataset test numbers do not have this problem.
- **D3S → DMD favours MAR:** 11,119 of the 15,156 DMD test frames come from train people, whose labels were cleaned
  with MAR rules (no_yawn with MAR ≥ 0.30 and yawn with MAR < 0.45 removed). There MAR is perfect by construction.
  Use the "uncleaned people only" column for MAR vs the models.
- **Few distinct yawns:** 44 in train (DMD) and 28 in val, 19 of them from `dmd_gF_23`. Frame counts overstate how
  much distinct data there is; the per-yawn table is the more honest view.
- **Hand over mouth is not in val:** those frames were removed during label cleaning (the label can't be seen), so
  the occlusion augmentation's intended benefit can't be measured here. Report it as a robustness measure, not a
  measured gain. Under a hand MAR reads ~0.01–0.02 (landmarks are guessed), so MAR would miss a covered yawn.
- All data is daytime RGB; no IR or night.

## Files

- `preds/mouth_<method>_<fold>.csv`: one row per frame: `frame_path, person_id, subset, label, score`
  (score = P(yawn)). Methods: `frozen_lr`, `frozen_rf`, `finetune`, `finetune_aug`. Folds: `main`, `dmd2d3s`,
  `d3s2dmd`. MAR is not a file: it is the `mar` column of `data/index.csv` (score = MAR as is).
- Cross-dataset files contain both `val` (pick the threshold here) and `test` (report on this).
- `preds/logs/mouth_finetune*_<fold>.csv`: loss and val scores per epoch.
