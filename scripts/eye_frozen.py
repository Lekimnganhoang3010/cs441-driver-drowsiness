"""Phase 2, steps 3-4 (Person A): frozen MobileNetV3 features + Logistic Regression / Random Forest
for eye closed vs open.

    python scripts/eye_frozen.py                    # fold "main" (splits.csv train -> val)
    python scripts/eye_frozen.py --fold dmd2d3s     # train on DMD, test on D3S (cross-dataset)
    python scripts/eye_frozen.py --fold d3s2dmd     # train on D3S, test on DMD

What it does
1. Feature extraction (step 3): every eye crop in data/index.csv goes once through ImageNet-pretrained
   MobileNetV3-Large with all weights frozen; the 960-number output (after global average pooling)
   is that crop's feature vector. Cached in features/ (not in git), so later runs skip this.
2. Classifiers (step 4): Logistic Regression and Random Forest trained on the train crops' features.
   No class weights / resampling (TA: first pass on raw data).
3. Predictions: probability of "closed" for each val/test crop, then the L and R crops of a frame are
   averaged -> one row per frame, in the team format:
       preds/eye_frozen_lr_<fold>.csv, preds/eye_frozen_rf_<fold>.csv
       columns: frame_path, person_id, subset, label (1 = closed), score (higher = more closed)
   Crop-level scores (before averaging) go to preds/crop_level/ for the average-vs-max comparison.
4. Prints a quick sanity check on val (AUC, precision / recall / F1 for "closed").
   The official numbers come from Person C's evaluate.py.

Folds
  main     train = subset "train", val = subset "val" (splits.csv; DMD + D3S)
  dmd2d3s  train = DMD train people, val = DMD val people, test = all D3S people
  d3s2dmd  train = D3S train people, val = D3S val people, test = all DMD people
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT

FEAT_DIR = ROOT / "features"
PRED_DIR = ROOT / "preds"
SEED = 441
POS = "closed"


def rel(p):
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


# ---------------------------------------------------------------- step 3: frozen features
class CropDataset:
    """Loads crop images by path (module-level so DataLoader workers can pickle it on macOS)."""
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(ROOT / self.paths[i]).convert("RGB"))


def extract_features(paths, batch_size=64, workers=0):
    """Return an (N, 960) float32 array of frozen MobileNetV3-Large features, one row per path."""
    import torch
    from torchvision import models, transforms

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = models.mobilenet_v3_large(weights=w).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    tf = transforms.Compose([           # crops are already 224x224: no extra resize/crop, just
        transforms.Resize((224, 224)),  # ImageNet normalization
        transforms.ToTensor(),
        transforms.Normalize(w.transforms().mean, w.transforms().std),
    ])

    loader = torch.utils.data.DataLoader(CropDataset(paths, tf), batch_size=batch_size,
                                         num_workers=workers)
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, x in enumerate(loader):
            f = model.avgpool(model.features(x.to(device))).flatten(1)
            out.append(f.cpu().numpy().astype(np.float32))
            if (i + 1) % 50 == 0:
                done = min((i + 1) * batch_size, len(paths))
                print(f"  features: {done}/{len(paths)}  ({time.time() - t0:.0f}s)")
    print(f"  features done: {len(paths)} crops in {time.time() - t0:.0f}s on {device}")
    return np.concatenate(out)


def load_or_extract(eye, workers):
    """Cache features in features/eye_mnv3l.npy (+ .csv with the matching crop paths)."""
    FEAT_DIR.mkdir(exist_ok=True)
    npy, keys = FEAT_DIR / "eye_mnv3l.npy", FEAT_DIR / "eye_mnv3l_paths.csv"
    if npy.exists() and keys.exists():
        cached = pd.read_csv(keys).path.tolist()
        if cached == eye.path.tolist():
            print(f"features: using cache {rel(npy)}")
            return np.load(npy)
        print("features: cache doesn't match data/index.csv (crops rebuilt?) -> re-extracting")
    X = extract_features(eye.path.tolist(), workers=workers)
    np.save(npy, X)
    eye[["path"]].to_csv(keys, index=False)
    return X


# ---------------------------------------------------------------- folds
def fold_masks(eye, fold):
    if fold == "main":
        return eye.subset.eq("train"), eye.subset.eq("val"), pd.Series(False, index=eye.index)
    src_train, src_test = {"dmd2d3s": ("dmd", "d3s"), "d3s2dmd": ("d3s", "dmd")}[fold]
    a = eye.source.eq(src_train)
    return a & eye.subset.eq("train"), a & eye.subset.eq("val"), eye.source.eq(src_test)


# ---------------------------------------------------------------- step 4: classifiers
def make_models():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "frozen_lr": make_pipeline(StandardScaler(),
                                   LogisticRegression(max_iter=3000, random_state=SEED)),
        "frozen_rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    }


def to_frames(crops):
    """Average the L and R crop scores of each frame -> one row per frame (team format)."""
    f = (crops.groupby("frame_path", sort=False)
         .agg(person_id=("person_id", "first"), subset=("subset", "first"),
              label=("label", "first"), score=("score", "mean"))
         .reset_index())
    return f[["frame_path", "person_id", "subset", "label", "score"]]


def quick_check(frames, name):
    """Sanity numbers only: threshold picked on val (best F1), applied to test if present."""
    from sklearn.metrics import precision_recall_curve, roc_auc_score
    val = frames[frames.subset == "val"]
    p, r, t = precision_recall_curve(val.label, val.score)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    k = int(np.nanargmax(f1[:-1])) if len(t) else 0
    thr = t[k] if len(t) else 0.5
    lines = []
    for sub in ("val", "test"):
        d = frames[frames.subset == sub]
        if d.empty:
            continue
        pred = d.score >= thr
        tp = int((pred & (d.label == 1)).sum()); fp = int((pred & (d.label == 0)).sum())
        fn = int((~pred & (d.label == 1)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f = 2 * prec * rec / max(prec + rec, 1e-9)
        auc = roc_auc_score(d.label, d.score) if d.label.nunique() == 2 else float("nan")
        lines.append(f"  {name:10s} {sub:4s}  frames={len(d):5d}  AUC={auc:.3f}  "
                     f"precision={prec:.3f}  recall={rec:.3f}  F1={f:.3f}  (threshold {thr:.3f} from val)")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="main", choices=["main", "dmd2d3s", "d3s2dmd"])
    ap.add_argument("--models", nargs="+", default=["frozen_lr", "frozen_rf"])
    ap.add_argument("--workers", type=int, default=0, help="extra image-loading processes (0 = simplest)")
    args = ap.parse_args()

    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    eye = idx[idx.part == "eye"].reset_index(drop=True)
    eye["label"] = (eye.cls == POS).astype(int)
    print(f"eye crops: {len(eye)}  ({eye.cls.value_counts().to_dict()})")

    X = load_or_extract(eye, args.workers)
    tr, va, te = fold_masks(eye, args.fold)
    print(f"fold {args.fold}: train {tr.sum()} crops, val {va.sum()}, test {te.sum()}")

    PRED_DIR.mkdir(exist_ok=True)
    (PRED_DIR / "crop_level").mkdir(exist_ok=True)
    models = make_models()
    for name in args.models:
        t0 = time.time()
        m = models[name].fit(X[tr.values], eye.label[tr].values)
        out = eye[va | te].copy()
        out["subset"] = np.where(te[va | te], "test", "val")
        out["score"] = m.predict_proba(X[(va | te).values])[:, 1]
        out[["path", "frame_path", "person_id", "subset", "label", "score"]].to_csv(
            PRED_DIR / "crop_level" / f"eye_{name}_{args.fold}.csv", index=False)
        frames = to_frames(out)
        dest = PRED_DIR / f"eye_{name}_{args.fold}.csv"
        frames.to_csv(dest, index=False, float_format="%.6f")
        print(f"\n{name}: trained in {time.time() - t0:.0f}s -> {rel(dest)} ({len(frames)} frames)")
        quick_check(frames, name)


if __name__ == "__main__":
    main()
