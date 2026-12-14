#!/bin/bash
# Stage-2 learning-rate search on the inner validation people (fold "lrsel", see INNER_VAL in eye_frozen.py).
# The 4 main-split val people are not used. Per-epoch val F1 per run: preds/logs/<task>_finetune_lr<lr>_lrsel.csv
set -e
cd "$(dirname "$0")/.."
for lr in 1e-5 3e-5 1e-4; do
  python scripts/mouth_finetune.py --fold lrsel --lr-ft $lr --method finetune_lr$lr
  python scripts/eye_finetune.py   --fold lrsel --lr-ft $lr --method finetune_lr$lr
done
# keep the inner-val predictions out of preds/ so evaluate.py does not report them
mkdir -p preds/lr_search
mv preds/*_lrsel.csv preds/lr_search/
