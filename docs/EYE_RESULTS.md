# Phase 2 — eye classifier results (Person A → Person C)

Closed vs open eyes. All numbers use the cleaned labels with the validation fix (`data/index.csv`, 51,791 crops).
These are quick checks from the training scripts; the official comparison is Person C's.

## Results

Per frame (left and right eye scores averaged), positive class = `closed`. The threshold is the best-F1 threshold on
the val people of the training data.

**Main split** (12 train people, 4 val people, 4,570 val frames)

| Method | AUC | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|
| Frozen + logistic regression | 0.978 | 0.796 | 0.916 | 0.852 | 255 | 91 |
| Frozen + random forest | 0.994 | 0.951 | 0.956 | 0.953 | 54 | 48 |
| Fine-tuned | 0.997 | 0.943 | 0.965 | 0.954 | 64 | 38 |
| Fine-tuned + augmentation | 0.998 | 0.929 | 0.984 | 0.956 | 82 | 17 |
| EAR (no training) | 0.998 | 0.969 | 0.965 | 0.967 | 34 | 38 |

**Cross-dataset** (tested on the dataset the model never saw)

| Method | DMD → D3S: AUC | F1 | D3S → DMD: AUC | F1 |
|---|---|---|---|---|
| Frozen + logistic regression | 0.951 | 0.916 | 0.840 | 0.598 |
| Frozen + random forest | 0.956 | 0.928 | 0.945 | 0.734 |
| Fine-tuned + augmentation | 0.964 | 0.934 | 0.975 | 0.840 |
| EAR (no training) | 0.977 | 0.907 | 0.999 | 0.949 |

Test frames: 1,150 (D3S, 3 people) and 16,817 (DMD, 13 people). Fine-tuning without augmentation was not run
cross-dataset.

## What we can say

- On the main split the random forest and both fine-tuned models are tied (F1 0.953–0.956). EAR is slightly ahead.
- Fine-tuning generalizes better than the frozen models to an unseen dataset, most clearly with little training
  data (D3S → DMD trains on 2 people: 0.840 vs 0.734).
- EAR has the best AUC in both cross-dataset tests. Its lower F1 on DMD → D3S comes from the threshold not carrying over.
- Augmentation reduced overfitting but did not clearly raise F1 (0.954 → 0.956): fewer missed closed eyes, more false
  alarms. One run each, so do not claim a gain. There is also no clear gain on `dmd_gE_29` (glasses): recall 0.966 → 0.969.
- No rebalancing (step 7 skipped): recall for `closed` is already 0.965–0.984 without it.

## Settings

MobileNetV3-Large, ImageNet weights, 1 output. Adam, batch 64, seed 441, no class weights.
Stage 1: head only, 2 epochs, lr 1e-3. Stage 2: last 3 backbone blocks unfrozen, 4 epochs, lr 1e-4.
Augmentation (train only): brightness/contrast, random grayscale, blur, noise, synthetic glare.
The epoch with the best val F1 is kept: epoch 1 without augmentation, 5 with it, 6 for DMD → D3S.
So the selected model without augmentation had only its head trained; unfreezing made it overfit (`preds/logs/`).

## Limits to mention in the report

- Epoch and threshold were chosen on the same 4 val people the main split reports, so those numbers are a little
  optimistic. Cross-dataset test numbers do not have this problem.
- D3S → DMD favors EAR: most DMD test frames come from train people, whose labels were cleaned with EAR rules.
- All data is daytime RGB, and only one val person wears glasses.

## Files

- `preds/eye_<method>_<fold>.csv`: one row per frame: `frame_path, person_id, subset, label, score` (score = P(closed)).
  Methods: `frozen_lr`, `frozen_rf`, `finetune`, `finetune_aug`. Folds: `main`, `dmd2d3s`, `d3s2dmd`.
- Cross-dataset files contain both `val` (pick the threshold here) and `test` (report on this).
- `preds/logs/`: loss and val scores per epoch. The `finetune_aug_d3s2dmd` log is from the original run; D3S labels
  did not change, so that model was only re-scored on the new DMD test labels.
