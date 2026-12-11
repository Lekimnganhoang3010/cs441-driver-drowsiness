"""Phase 2, steps 3-4 (Person B): frozen MobileNetV3 features + Logistic Regression / Random Forest
for mouth yawn vs no_yawn. Mouth counterpart of Person A's eye_frozen.py (same model, folds, format).

    python scripts/mouth_frozen.py                    # fold "main" (splits.csv train -> val)
    python scripts/mouth_frozen.py --fold dmd2d3s     # train on DMD, test on D3S (cross-dataset)
    python scripts/mouth_frozen.py --fold d3s2dmd     # train on D3S, test on DMD

What it does
1. Feature extraction (step 3): every mouth crop in data/index.csv goes once through frozen
   ImageNet MobileNetV3-Large -> 960 numbers per crop. Cached in features/mouth_mnv3l.npy (not in git).
2. Classifiers (step 4): Logistic Regression and Random Forest on the train crops' features.
   No class weights / resampling (TA: first pass on raw data).
3. Predictions: probability of "yawn" per val/test crop. One mouth crop per frame, so the crop row is
   the frame row (no L/R averaging):
       preds/mouth_frozen_lr_<fold>.csv, preds/mouth_frozen_rf_<fold>.csv
       columns: frame_path, person_id, subset, label (1 = yawn), score (higher = more yawn)
4. Prints a quick sanity check (AUC, precision / recall / F1 for "yawn"); official numbers come from
   Person C's evaluation.
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import DATA_INDEX
from eye_frozen import FEAT_DIR, PRED_DIR, extract_features, fold_masks, make_models, quick_check, rel

POS = "yawn"


def load_or_extract(mouth, workers):
    """Cache features in features/mouth_mnv3l.npy (+ .csv with the matching crop paths)."""
    FEAT_DIR.mkdir(exist_ok=True)
    npy, keys = FEAT_DIR / "mouth_mnv3l.npy", FEAT_DIR / "mouth_mnv3l_paths.csv"
    if npy.exists() and keys.exists():
        if pd.read_csv(keys).path.tolist() == mouth.path.tolist():
            print(f"features: using cache {rel(npy)}")
            return np.load(npy)
        print("features: cache doesn't match data/index.csv (crops rebuilt?) -> re-extracting")
    X = extract_features(mouth.path.tolist(), workers=workers)
    np.save(npy, X)
    mouth[["path"]].to_csv(keys, index=False)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="main", choices=["main", "dmd2d3s", "d3s2dmd"])
    ap.add_argument("--models", nargs="+", default=["frozen_lr", "frozen_rf"])
    ap.add_argument("--workers", type=int, default=0, help="extra image-loading processes (0 = simplest)")
    args = ap.parse_args()

    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    mouth = idx[idx.part == "mouth"].reset_index(drop=True)
    mouth["label"] = (mouth.cls == POS).astype(int)
    print(f"mouth crops: {len(mouth)}  ({mouth.cls.value_counts().to_dict()})")

    X = load_or_extract(mouth, args.workers)
    tr, va, te = fold_masks(mouth, args.fold)
    print(f"fold {args.fold}: train {tr.sum()} crops, val {va.sum()}, test {te.sum()}")

    PRED_DIR.mkdir(exist_ok=True)
    models = make_models()
    for name in args.models:
        t0 = time.time()
        m = models[name].fit(X[tr.values], mouth.label[tr].values)
        out = mouth[va | te].copy()
        out["subset"] = np.where(te[va | te], "test", "val")
        out["score"] = m.predict_proba(X[(va | te).values])[:, 1]
        frames = out[["frame_path", "person_id", "subset", "label", "score"]]
        dest = PRED_DIR / f"mouth_{name}_{args.fold}.csv"
        frames.to_csv(dest, index=False, float_format="%.6f")
        print(f"\n{name}: trained in {time.time() - t0:.0f}s -> {rel(dest)} ({len(frames)} frames)")
        quick_check(frames, name)


if __name__ == "__main__":
    main()
