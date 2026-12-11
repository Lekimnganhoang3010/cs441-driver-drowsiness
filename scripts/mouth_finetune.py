"""Phase 2, steps 5-6 (Person B): fine-tune MobileNetV3-Large for mouth yawn vs no_yawn.
Mouth counterpart of Person A's eye_finetune.py: same model, two stages, settings, folds, model selection
and output format, so eye and mouth results compare directly.

    python scripts/mouth_finetune.py --smoke          # 1-minute test run on a few hundred crops
    python scripts/mouth_finetune.py                  # full run, fold "main"
    python scripts/mouth_finetune.py --fold dmd2d3s   # cross-dataset (train DMD, test D3S)
    python scripts/mouth_finetune.py --augment        # step 6: same, with training augmentation
                                                      #   -> method name "finetune_aug"
    python scripts/mouth_finetune.py --rescore        # val labels changed, train labels did not:
                                                      #   re-score the saved epochs, no retraining
    python scripts/mouth_finetune.py --preview-aug    # save stats/mouth_aug_examples.jpg and exit

Training: stage 1 head only, stage 2 also the last --unfreeze backbone blocks (see eye_finetune.py).
Raw data: no class weights, no resampling (step 7 rebalancing only if yawn recall is low).
--augment (step 6, TRAINING images only): brightness/contrast jitter, random grayscale, Gaussian blur,
Gaussian noise (as for the eye) and, instead of the eye's glare spots, a synthetic hand/object covering
part of the mouth (the most common problem found in the label check).

Model selection: after every epoch the val crops are scored and the epoch with the best val F1 (threshold
picked on val) is kept -> checkpoints/ (not in git); every epoch is saved in checkpoints/epochs/.
One mouth crop per frame, so crop rows are frame rows (no L/R averaging).

Output (team format, one row per frame, score = P(yawn)):
  preds/mouth_<method>_<fold>.csv, preds/logs/mouth_<method>_<fold>.csv (per-epoch loss / val AUC / F1)
"""
import argparse
import random
import shutil
import time

import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT
from eye_finetune import (CKPT_DIR, EPOCH_DIR, PRED_DIR, SEED, AddNoise, EyeDataset, build_model,
                          score_crops, set_seed, set_trainable, train_mode, val_metrics)
from eye_frozen import fold_masks, quick_check, rel

POS = "yawn"
COLS = ["frame_path", "person_id", "subset", "label", "score"]


class MouthOcclusion:
    """With probability p, cover part of the crop with a soft skin-coloured ellipse coming in from the
    bottom or a side, like a hand in front of the mouth. Colour = the crop's own border skin tone,
    slightly varied. Covers at most about 40% of the crop so the mouth stays partly visible."""
    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        from PIL import Image
        a = np.asarray(img).astype(np.float32)
        h, w = a.shape[:2]
        border = np.concatenate([a[:8].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
        color = np.median(border, axis=0) * random.uniform(0.85, 1.15)
        side = random.choice(["bottom", "left", "right"])
        cy = h * (1.0 if side == "bottom" else random.uniform(0.4, 0.9))
        cx = {"bottom": w * random.uniform(0.3, 0.7), "left": 0.0, "right": float(w)}[side]
        ry = h * random.uniform(0.35, 0.55)
        rx = w * random.uniform(0.35, 0.55) if side == "bottom" else w * random.uniform(0.3, 0.45)
        yy, xx = np.mgrid[0:h, 0:w]
        d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        mask = np.clip((1.15 - d) / 0.3, 0, 1)[..., None]          # soft edge
        a = a * (1 - mask) + color * mask
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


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
        MouthOcclusion(p=0.3),
        T.ToTensor(),
        AddNoise(p=0.3, std=0.03),
        norm,
    ])
    return train, plain


def preview(mouth, weights, out_path, n=8, k=4):
    """Grid: first column original, then k random augmentations, for n random training crops."""
    from PIL import Image
    from torchvision import transforms as T
    train_tf, _ = make_transforms(weights, augment=True)
    vis = T.Compose(train_tf.transforms[:-1])                  # everything except Normalize
    rows = []
    for path in mouth[mouth.subset == "train"].path.sample(n, random_state=SEED):
        img = Image.open(ROOT / path).convert("RGB").resize((224, 224))
        tiles = [np.asarray(img)] + [(vis(img).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                                     for _ in range(k)]
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).resize((112 * (k + 1), 112 * n)).save(out_path, quality=85)
    print(f"saved {rel(out_path)}  (column 1 = original, columns 2-{k + 1} = random augmentations)")


def save_outputs(ev, log, tag, method):
    """Write frame-level scores (team format) and the per-epoch log."""
    for d in (PRED_DIR, PRED_DIR / "logs"):
        d.mkdir(exist_ok=True)
    dest = PRED_DIR / f"mouth_{tag}.csv"
    ev[COLS].to_csv(dest, index=False, float_format="%.6f")
    if log is not None:
        pd.DataFrame(log).to_csv(PRED_DIR / "logs" / f"mouth_{tag}.csv", index=False)
    print(f"-> {rel(dest)} ({len(ev)} frames)")
    quick_check(ev[COLS], method)


def rescore(model, loader, evalset, device, tag, method):
    """Score the saved epochs on the current val labels and keep the best one. No training.
    Only valid if the TRAIN labels are the same as when the model was trained."""
    import torch
    ckpt = CKPT_DIR / f"mouth_{tag}.pt"
    files = sorted(EPOCH_DIR.glob(f"mouth_{tag}_e[0-9][0-9].pt"))
    if not files:
        raise SystemExit(f"nothing to re-score: no saved epochs for mouth_{tag}")
    val_mask = (evalset.subset == "val").values
    best, rows = (-1.0, None, None), {}
    for f in files:
        model.load_state_dict(torch.load(f, map_location=device, weights_only=True))
        ev = evalset.assign(score=score_crops(model, loader, device))
        auc, f1, thr = val_metrics(ev[val_mask])
        print(f"{f.stem}: val AUC {auc:.4f}  val F1 {f1:.4f}")
        rows[int(f.stem[-2:])] = dict(val_auc=auc, val_f1=f1, val_threshold=thr)
        if f1 > best[0]:
            best = (f1, ev, f)
    log = pd.read_csv(PRED_DIR / "logs" / f"mouth_{tag}.csv")      # keeps stage / train_loss / minutes
    for col in ("val_auc", "val_f1", "val_threshold"):
        log[col] = [rows[e][col] for e in log.epoch]
    shutil.copyfile(best[2], ckpt)
    print(f"\nbest: {best[2].stem}")
    save_outputs(best[1], log, tag, method)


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
    ap.add_argument("--rescore", action="store_true",
                    help="re-score saved models on the current val labels, no training")
    ap.add_argument("--smoke", action="store_true", help="tiny quick run to check everything works")
    args = ap.parse_args()
    if args.augment and args.method == "finetune":
        args.method = "finetune_aug"

    import torch
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    mouth = idx[idx.part == "mouth"].reset_index(drop=True)
    mouth["label"] = (mouth.cls == POS).astype(int)
    if args.preview_aug:
        from torchvision import models
        preview(mouth, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
                ROOT / "stats" / "mouth_aug_examples.jpg")
        return
    tr, va, te = fold_masks(mouth, args.fold)
    train, evalset = mouth[tr], mouth[va | te].copy()
    evalset["subset"] = np.where(te[va | te], "test", "val")
    if args.smoke:
        train = train.sample(min(512, len(train)), random_state=SEED)
        evalset = evalset[evalset.subset == "val"].sample(256, random_state=SEED)
        args.epochs_head, args.epochs_ft = 1, 1
    tag = f"{args.method}_{args.fold}" + ("_smoke" if args.smoke else "")
    print(f"fold {args.fold} on {device}: train {len(train)} crops "
          f"({int(train.label.sum())} yawn), eval {len(evalset)} crops")

    model, w = build_model(device)
    train_tf, eval_tf = make_transforms(w, args.augment)
    dl = lambda df, tf, shuffle: torch.utils.data.DataLoader(
        EyeDataset(df.path, df.label, tf), batch_size=args.batch, shuffle=shuffle,
        num_workers=args.workers, generator=torch.Generator().manual_seed(SEED) if shuffle else None)
    train_loader, eval_loader = dl(train, train_tf, True), dl(evalset, eval_tf, False)
    if args.rescore:
        rescore(model, eval_loader, evalset, device, tag, args.method)
        return
    print(f"augmentation: {'ON (training images only)' if args.augment else 'off'}")
    val_mask = (evalset.subset == "val").values
    loss_fn = torch.nn.BCEWithLogitsLoss()

    EPOCH_DIR.mkdir(parents=True, exist_ok=True)
    for old in EPOCH_DIR.glob(f"mouth_{tag}_e[0-9][0-9].pt"):        # epochs of an earlier run
        old.unlink()
    ckpt = CKPT_DIR / f"mouth_{tag}.pt"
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
            ev = evalset.assign(score=score_crops(model, eval_loader, device))
            auc, f1, thr = val_metrics(ev[val_mask])
            log.append(dict(epoch=epoch, stage=stage, train_loss=total / n, val_auc=auc, val_f1=f1,
                            val_threshold=thr, minutes=(time.time() - t0) / 60))
            torch.save(model.state_dict(), EPOCH_DIR / f"mouth_{tag}_e{epoch:02d}.pt")
            better = f1 > best[0]
            print(f"epoch {epoch} ({stage}): train loss {total / n:.4f}  val AUC {auc:.4f}  "
                  f"val F1 {f1:.4f}  [{(time.time() - t0) / 60:.1f} min]{'  <- best' if better else ''}")
            if better:
                best = (f1, ev)
                torch.save(model.state_dict(), ckpt)

    best_epoch = max(log, key=lambda r: r["val_f1"])["epoch"]
    print(f"\nbest epoch {best_epoch}; model in {rel(ckpt)}")
    save_outputs(best[1], log, tag, args.method)


if __name__ == "__main__":
    main()
