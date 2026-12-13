"""One table: AUC / precision / recall / F1 of every method on its train, val and test set, for every split.

    python scripts/split_summary.py          # after evaluate.py (and score_test_videos.py for the main test column)

Splits (fold):
- main:    train = 12 train people, val = 4 val people, test = the labelled test videos (frames where the part
           was found, preds/<task>_<method>_testvidface.csv).
- dmd2d3s: train / val = the DMD people of the main train / val split, test = every D3S person.
- d3s2dmd: train / val = the D3S people of the main train / val split, test = every DMD person.
Every set of a split uses the same cutoff per method: best F1 on that split's val rows (as evaluate.py).

Train scores are not saved by the training scripts, so they are computed here and cached in preds/train/:
EAR / MAR from data/index.csv; frozen LR / RF refit exactly as in *_frozen.py; fine-tuned from
checkpoints/<task>_<method>_<fold>.pt (a split without a checkpoint has no train row). Eye frame score = mean of the
L and R crop scores, as in the saved predictions. EAR / MAR use the raw score (1 - EAR, MAR) on every set; the
cross-dataset preds files store a rescaled version of it, which gives the same AUC and F1.
Writes results/split_summary.csv.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import DATA_INDEX, ROOT
from eye_finetune import CKPT_DIR
from eye_frozen import PRED_DIR, fold_masks, make_models
from eye_frozen import load_or_extract as eye_features
from mouth_frozen import load_or_extract as mouth_features
from score_test_videos import finetune_scores

sys.path.insert(0, str(ROOT))
from evaluate import best_f1_threshold  # noqa: E402

POS = {"eye": "closed", "mouth": "yawn"}
METHODS = ["ear_mar", "frozen_lr", "frozen_rf", "finetune", "finetune_aug"]
FOLDS = ["main", "dmd2d3s", "d3s2dmd"]
TRAIN_DIR = PRED_DIR / "train"
_index = {}


def index(part):
    if part not in _index:
        idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
        d = idx[idx.part == part].reset_index(drop=True)
        d["label"] = (d.cls == POS[part]).astype(int)
        g = pd.to_numeric(d["ear" if part == "eye" else "mar"], errors="coerce")
        d["geo"] = 1 - g if part == "eye" else g
        _index[part] = d
    return _index[part]


def frames(crops):
    return (crops.groupby("frame_path", sort=False)
            .agg(label=("label", "first"), score=("score", "mean")).reset_index())


def train_scores(part, fold, method):
    """Frame-level train scores of one method on one split (cached), or None when it cannot be computed."""
    f = TRAIN_DIR / f"{part}_{method}_{fold}_train.csv"
    if f.exists():
        return pd.read_csv(f)
    d = index(part)
    tr = fold_masks(d, fold)[0].values
    crops = d[tr][["path", "frame_path", "label"]].copy()
    if method == "ear_mar":
        crops["score"] = d.geo[tr].values
    elif method.startswith("frozen"):
        X = (eye_features if part == "eye" else mouth_features)(d, 0)
        crops["score"] = make_models()[method].fit(X[tr], d.label[tr].values).predict_proba(X[tr])[:, 1]
    elif (CKPT_DIR / f"{part}_{method}_{fold}.pt").exists():
        s = finetune_scores(part, method, crops.path.tolist(), ckpt=f"{part}_{method}_{fold}.pt")
        crops["score"] = crops.path.map(s).values
    else:
        return None
    TRAIN_DIR.mkdir(exist_ok=True)
    out = frames(crops)
    out.to_csv(f, index=False, float_format="%.6f")
    return out


def eval_sets(part, fold, method):
    """{'val': df, 'test': df} of frame_path, label, score, or None when the method was not run on this split."""
    if fold == "main":
        p = PRED_DIR / f"{part}_{method}_main.csv"
        if not p.exists():
            return None
        v = pd.read_csv(p)
        t = PRED_DIR / f"{part}_{method}_testvidface.csv"
        return {"val": v[v.subset == "val"],
                "test": pd.read_csv(t).query("subset == 'test'") if t.exists() else None}
    if method == "ear_mar":                       # raw 1 - EAR / MAR, one row per frame
        d = index(part)
        _, va, te = fold_masks(d, fold)
        f = lambda m: frames(d[m.values].assign(score=d.geo)[["frame_path", "label", "score"]])
        return {"val": f(va), "test": f(te)}
    p = PRED_DIR / f"{part}_{method}_{fold}.csv"
    if not p.exists():
        return None
    v = pd.read_csv(p)
    return {"val": v[v.subset == "val"], "test": v[v.subset == "test"]}


def row(d, th):
    d = d.dropna(subset=["score"])
    y, p = d.label.astype(int).values, (d.score >= th).values
    tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(n=len(d), auc=roc_auc_score(y, d.score) if len(set(y)) > 1 else np.nan,
                precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-12))


def main():
    rows = []
    for fold in FOLDS:
        for part in ("eye", "mouth"):
            for m in METHODS:
                ev = eval_sets(part, fold, m)
                if ev is None:
                    continue
                val = ev["val"].dropna(subset=["score"])
                th = best_f1_threshold(val.label.to_numpy(), val.score.to_numpy())
                sets = {"train": train_scores(part, fold, m), **ev}
                for name, d in sets.items():
                    if d is not None:
                        rows.append(dict(split=fold, task=part, method=m, set=name, cutoff=th, **row(d, th)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "split_summary.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
