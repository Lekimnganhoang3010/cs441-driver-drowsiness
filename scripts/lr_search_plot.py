"""Plot the stage-2 learning-rate search (scripts/lr_search.sh): loss and error rate per epoch, per learning rate.

    python scripts/lr_search_plot.py            # re-scores the saved epochs once, then plots
    python scripts/lr_search_plot.py --replot   # plot from the cached table only

Train loss comes from the training logs (preds/logs/<task>_finetune_lr<lr>_lrsel.csv; mean over the epoch).
Validation loss and error rate are not in the logs, so every saved epoch (checkpoints/epochs/) is scored again on
the inner validation people (fold "lrsel"):
  val loss    binary cross-entropy per crop
  error rate  share of wrong frames at a 0.5 cutoff (eye frame score = mean of the L and R crops)
Writes results/lr_search_epochs.csv and results/lr_search.png.
"""
import argparse

import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT
from eye_finetune import EPOCH_DIR, PRED_DIR, EyeDataset, build_model, make_transforms, score_crops
from eye_frozen import fold_masks, to_frames

LRS = ["1e-5", "3e-5", "1e-4"]
COLORS = {"1e-5": "#86b6ef", "3e-5": "#2a78d6", "1e-4": "#104281"}   # one blue, light -> dark = small -> large
POS = {"eye": "closed", "mouth": "yawn"}
TABLE = ROOT / "results" / "lr_search_epochs.csv"
FIGURE = ROOT / "results" / "lr_search.png"


def rescore():
    import torch
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    rows = []
    for task in ("eye", "mouth"):
        d = idx[idx.part == task].reset_index(drop=True)
        d["label"] = (d.cls == POS[task]).astype(int)
        _, va, _ = fold_masks(d, "lrsel")
        val = d[va].copy()
        model, w = build_model(device)
        _, tf = make_transforms(w, augment=False)
        loader = torch.utils.data.DataLoader(EyeDataset(val.path, val.label, tf), batch_size=64)
        for lr in LRS:
            log = pd.read_csv(PRED_DIR / "logs" / f"{task}_finetune_lr{lr}_lrsel.csv")
            for r in log.itertuples():
                ckpt = EPOCH_DIR / f"{task}_finetune_lr{lr}_lrsel_e{r.epoch:02d}.pt"
                model.load_state_dict(torch.load(ckpt, map_location=device))
                p = np.clip(score_crops(model, loader, device), 1e-7, 1 - 1e-7)
                y = val.label.to_numpy()
                frames = to_frames(val.assign(score=p))
                rows.append(dict(task=task, lr=lr, epoch=r.epoch, stage=r.stage, train_loss=r.train_loss,
                                 val_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                                 val_error=float(((frames.score >= 0.5).astype(int) != frames.label).mean()),
                                 val_f1=r.val_f1))
                print(f"{task} lr {lr} epoch {r.epoch}: val loss {rows[-1]['val_loss']:.4f}  "
                      f"error {rows[-1]['val_error']:.4f}")
    out = pd.DataFrame(rows)
    out.to_csv(TABLE, index=False, float_format="%.6f")
    return out


def plot(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.titlecolor": ink})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
    for row, task in enumerate(("eye", "mouth")):
        for col, (title, ylabel) in enumerate((("loss (train dashed, val solid)", "binary cross-entropy (log)"),
                                               ("val error rate", "wrong frames at cutoff 0.5"))):
            ax = axes[row, col]
            for lr in LRS:
                d = t[(t.task == task) & (t.lr == lr)].sort_values("epoch")
                kw = dict(color=COLORS[lr], linewidth=2, marker="o", markersize=4.5,
                          markeredgecolor="white", markeredgewidth=1)
                if col == 0:
                    ax.plot(d.epoch, d.train_loss, linestyle="--", **kw)
                    ax.plot(d.epoch, d.val_loss, label=f"lr {lr}", **kw)
                    ax.set_yscale("log")
                else:
                    ax.plot(d.epoch, 100 * d.val_error, label=f"lr {lr}", **kw)
                    nudge = {("mouth", "3e-5"): 5, ("mouth", "1e-4"): -5}.get((task, lr), 0)   # avoid overlap
                    ax.annotate(f"{lr}", (d.epoch.iloc[-1], 100 * d.val_error.iloc[-1]), xytext=(6, nudge),
                                textcoords="offset points", va="center", color=muted, fontsize=8)
            ax.axvspan(0.6, 2.5, color="#f0efec", zorder=0)
            ax.axvline(2.5, color=muted, linewidth=0.8, linestyle=":")
            ax.set_title(f"{task}: {title}", loc="left", fontsize=10)
            ax.set_ylabel(ylabel if col == 0 else "error rate (%)")
            ax.grid(axis="y", color=grid, linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(0.6, 6.6)
            if row == 1:
                ax.set_xlabel("epoch")
                ax.set_xticks(range(1, 7))
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, [f"stage-2 learning rate {lr}" for lr in LRS], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "Shaded: stage 1, head only (lr 1e-3, identical in all runs). After the dotted line: stage 2, "
             "last 3 backbone blocks unfrozen.\nInner validation people (d3s_sub2, dmd_gZ_36, dmd_gB_7), held out "
             "from training; the 4 reported val people are not used. One run per learning rate.",
             ha="center", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(FIGURE, dpi=200, facecolor="#fcfcfb")
    print(f"saved {FIGURE.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args()
    plot(pd.read_csv(TABLE, dtype={"lr": str}) if a.replot else rescore())


if __name__ == "__main__":
    main()
