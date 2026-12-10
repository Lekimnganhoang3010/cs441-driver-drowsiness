"""Phase 2, step 5 (Person A): fine-tune MobileNetV3-Large for eye closed vs open.

    python scripts/eye_finetune.py --smoke          # 1-minute test run on a few hundred crops
    python scripts/eye_finetune.py                  # full run, fold "main"  (~20-40 min on M1)
    python scripts/eye_finetune.py --fold dmd2d3s   # cross-dataset (train DMD, test D3S)
    python scripts/eye_finetune.py --augment        # step 6: same, with training augmentation
                                                    #   -> method name "finetune_aug"
    python scripts/eye_finetune.py --preview-aug    # save stats/eye_aug_examples.jpg and exit

Training (two stages, as in the team plan)
  Stage 1 - head only:   backbone frozen, train the classifier head (new 1-output last layer).
  Stage 2 - fine-tune:   also unfreeze the last --unfreeze blocks of the backbone, smaller learning rate.
  Raw data: no class weights, no resampling (TA: first pass on raw data; step 7 rebalancing only
  if recall is low). Without --augment: no augmentation (step 5).
  --augment (step 6, TRAINING images only; val/test are never augmented):
    brightness/contrast jitter, random grayscale (IR-like), Gaussian blur, Gaussian noise,
    and synthetic glare spots (bright blobs, like light reflecting off eyeglasses).
  Frozen layers keep their BatchNorm statistics fixed (eval mode), so they stay exactly ImageNet.

Model selection: after every epoch the val crops are scored, L/R averaged per frame, and the
epoch with the best val F1 (threshold picked on val) is kept -> checkpoints/ (not in git).

Output (team format, one row per frame, score = P(closed)):
  preds/eye_finetune_<fold>.csv, preds/crop_level/eye_finetune_<fold>.csv,
  preds/logs/eye_finetune_<fold>.csv  (per-epoch loss / val AUC / F1, for the report)
"""
import argparse
import random
import time

import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT
from eye_frozen import POS, fold_masks, quick_check, rel, to_frames

PRED_DIR = ROOT / "preds"
CKPT_DIR = ROOT / "checkpoints"
SEED = 441


class GlareSpots:
    """With probability p, add 1-3 soft bright elliptical blobs (simulated eyeglass reflections)."""
    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        from PIL import Image
        a = np.asarray(img).astype(np.float32)
        h, w = a.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(random.randint(1, 3)):
            cy, cx = random.uniform(0.15, 0.85) * h, random.uniform(0.1, 0.9) * w
            sy, sx = random.uniform(0.02, 0.08) * h, random.uniform(0.03, 0.15) * w
            blob = np.exp(-(((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2) / 2)
            a += random.uniform(0.5, 1.0) * 255 * blob[..., None]
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


class AddNoise:
    """With probability p, add Gaussian pixel noise to a [0,1] tensor."""
    def __init__(self, p=0.3, std=0.03):
        self.p, self.std = p, std

    def __call__(self, x):
        import torch
        if random.random() >= self.p:
            return x
        return (x + torch.randn_like(x) * self.std).clamp(0, 1)


def make_transforms(weights, augment):
    from torchvision import transforms as T
    norm = T.Normalize(weights.transforms().mean, weights.transforms().std)
    plain = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
    if not augment:
        return plain, plain
    train = T.Compose([
        T.Resize((224, 224)),
        T.ColorJitter(brightness=0.4, contrast=0.4),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.3),
        GlareSpots(p=0.3),
        T.ToTensor(),
        AddNoise(p=0.3, std=0.03),
        norm,
    ])
    return train, plain


def preview(eye, weights, out_path, n=8, k=4):
    """Grid: first column original, then k random augmentations, for n random training crops."""
    from PIL import Image
    from torchvision import transforms as T
    train_tf, _ = make_transforms(weights, augment=True)
    vis = T.Compose(train_tf.transforms[:-1])                  # everything except Normalize
    rows = []
    for path in eye[eye.subset == "train"].path.sample(n, random_state=SEED):
        img = Image.open(ROOT / path).convert("RGB").resize((224, 224))
        tiles = [np.asarray(img)] + [(vis(img).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                                     for _ in range(k)]
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).resize((112 * (k + 1), 112 * n)).save(out_path, quality=85)
    print(f"saved {rel(out_path)}  (column 1 = original, columns 2-{k + 1} = random augmentations)")


class EyeDataset:
    """(image tensor, label) per crop. Module-level so DataLoader workers can pickle it."""
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(ROOT / self.paths[i]).convert("RGB")), float(self.labels[i])


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build_model(device):
    import torch.nn as nn
    from torchvision import models
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
    m = models.mobilenet_v3_large(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)   # 1 logit: P(closed) = sigmoid
    return m.to(device), w


def set_trainable(model, n_unfreeze):
    """Head always trainable; last n_unfreeze backbone blocks trainable; the rest frozen."""
    blocks = list(model.features)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    for b in blocks[len(blocks) - n_unfreeze:] if n_unfreeze else []:
        for p in b.parameters():
            p.requires_grad = True
    return blocks[:len(blocks) - n_unfreeze]          # frozen blocks


def train_mode(model, frozen_blocks):
    model.train()
    for b in frozen_blocks:                           # keep frozen BatchNorm stats fixed
        b.eval()


def score_crops(model, loader, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def val_metrics(frames):
    from sklearn.metrics import precision_recall_curve, roc_auc_score
    p, r, t = precision_recall_curve(frames.label, frames.score)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    k = int(np.nanargmax(f1[:-1]))
    return roc_auc_score(frames.label, frames.score), float(f1[k]), float(t[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="main", choices=["main", "dmd2d3s", "d3s2dmd"])
    ap.add_argument("--method", default="finetune", help="name used in output files")
    ap.add_argument("--epochs-head", type=int, default=2)
    ap.add_argument("--epochs-ft", type=int, default=4)
    ap.add_argument("--unfreeze", type=int, default=3, help="backbone blocks to unfreeze in stage 2")
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--augment", action="store_true", help="step 6: augment training images")
    ap.add_argument("--preview-aug", action="store_true", help="save augmentation examples and exit")
    ap.add_argument("--smoke", action="store_true", help="tiny quick run to check everything works")
    args = ap.parse_args()
    if args.augment and args.method == "finetune":
        args.method = "finetune_aug"

    import torch
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    eye = idx[idx.part == "eye"].reset_index(drop=True)
    eye["label"] = (eye.cls == POS).astype(int)
    if args.preview_aug:
        from torchvision import models
        preview(eye, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2, ROOT / "stats" / "eye_aug_examples.jpg")
        return
    tr, va, te = fold_masks(eye, args.fold)
    train, evalset = eye[tr], eye[va | te].copy()
    evalset["subset"] = np.where(te[va | te], "test", "val")
    if args.smoke:
        train = train.sample(min(512, len(train)), random_state=SEED)
        keep = evalset[evalset.subset == "val"].frame_path.drop_duplicates().sample(128, random_state=SEED)
        evalset = evalset[evalset.frame_path.isin(keep)]
        args.epochs_head, args.epochs_ft = 1, 1
    print(f"fold {args.fold} on {device}: train {len(train)} crops "
          f"({int(train.label.sum())} closed), eval {len(evalset)} crops")

    model, w = build_model(device)
    train_tf, eval_tf = make_transforms(w, args.augment)
    dl = lambda df, tf, shuffle: torch.utils.data.DataLoader(
        EyeDataset(df.path, df.label, tf), batch_size=args.batch, shuffle=shuffle,
        num_workers=args.workers, generator=torch.Generator().manual_seed(SEED) if shuffle else None)
    train_loader, eval_loader = dl(train, train_tf, True), dl(evalset, eval_tf, False)
    print(f"augmentation: {'ON (training images only)' if args.augment else 'off'}")
    val_mask = (evalset.subset == "val").values
    loss_fn = torch.nn.BCEWithLogitsLoss()

    CKPT_DIR.mkdir(exist_ok=True)
    ckpt = CKPT_DIR / f"eye_{args.method}_{args.fold}.pt"
    log, best, epoch = [], (-1.0, None), 0
    stages = [("head", 0, args.lr_head, args.epochs_head),
              ("finetune", args.unfreeze, args.lr_ft, args.epochs_ft)]
    for stage, n_unfreeze, lr, n_epochs in stages:
        frozen = set_trainable(model, n_unfreeze)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        print(f"\nstage {stage}: {sum(p.numel() for p in params) / 1e6:.2f}M trainable params, lr {lr}")
        for _ in range(n_epochs):
            epoch += 1
            train_mode(model, frozen)
            t0, total, n = time.time(), 0.0, 0
            for i, (x, y) in enumerate(train_loader):
                x, y = x.to(device), y.float().to(device)
                opt.zero_grad()
                loss = loss_fn(model(x).squeeze(1), y)
                loss.backward()
                opt.step()
                total += loss.item() * len(y); n += len(y)
                if (i + 1) % 100 == 0:
                    print(f"  epoch {epoch} batch {i + 1}/{len(train_loader)}  loss {total / n:.4f}")
            scores = score_crops(model, eval_loader, device)
            ev = evalset.assign(score=scores)
            auc, f1, thr = val_metrics(to_frames(ev[val_mask]))
            log.append(dict(epoch=epoch, stage=stage, train_loss=total / n, val_auc=auc, val_f1=f1,
                            val_threshold=thr, minutes=(time.time() - t0) / 60))
            better = f1 > best[0]
            print(f"epoch {epoch} ({stage}): train loss {total / n:.4f}  val AUC {auc:.4f}  "
                  f"val F1 {f1:.4f}  [{(time.time() - t0) / 60:.1f} min]{'  <- best' if better else ''}")
            if better:
                best = (f1, ev)
                torch.save(model.state_dict(), ckpt)

    PRED_DIR.mkdir(exist_ok=True)
    for sub in ("crop_level", "logs"):
        (PRED_DIR / sub).mkdir(exist_ok=True)
    tag = f"{args.method}_{args.fold}" + ("_smoke" if args.smoke else "")
    ev = best[1]
    ev[["path", "frame_path", "person_id", "subset", "label", "score"]].to_csv(
        PRED_DIR / "crop_level" / f"eye_{tag}.csv", index=False)
    frames = to_frames(ev)
    dest = PRED_DIR / f"eye_{tag}.csv"
    frames.to_csv(dest, index=False, float_format="%.6f")
    pd.DataFrame(log).to_csv(PRED_DIR / "logs" / f"eye_{tag}.csv", index=False)
    best_epoch = max(log, key=lambda r: r["val_f1"])["epoch"]
    print(f"\nbest epoch {best_epoch} -> {rel(dest)} ({len(frames)} frames); model in {rel(ckpt)}")
    quick_check(frames, args.method)


if __name__ == "__main__":
    main()
