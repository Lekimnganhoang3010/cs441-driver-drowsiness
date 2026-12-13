#!/usr/bin/env python3
"""EAR/MAR threshold baseline, evaluated on the SAME frames as the ML methods.

Reads data/index.csv (ear / mar columns) and the reference rows from A's and B's
prediction files (preds/{eye,mouth}_<method>_<fold>.csv). For each fold:

  * threshold is picked on the tune rows, scores are reported on the report rows
      folds with 'test' rows (dmd2d3s, d3s2dmd): tune = val,   report = test
      other folds (main):                        tune = val,   report = val (a little optimistic)
  * metrics: AUC, F1-optimal P/R/F1, confusion matrix, false alarms at fixed recall
    (threshold from tune AND oracle on report), per-event detection, per-condition
    table, person-level cluster bootstrap CIs
  * writes preds/{task}_ear_mar_{fold}.csv (frame_path, person_id, subset, label, score)

Usage:  python step4_sweep.py [--task eye|mouth|both] [--boot 500]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# score s = sign * value, positive prediction when s >= threshold
TASKS = {
    "eye":   dict(part="eye",   pos="closed", neg="open",    col="ear", sign=-1),
    "mouth": dict(part="mouth", pos="yawn",   neg="no_yawn", col="mar", sign=+1),
}
RECALL_TARGETS = (0.90, 0.95, 0.99)
KNOWN_FOLDS = ("main", "dmd2d3s", "d3s2dmd")


def sweep(y, s):
    """P/R/F1 for every distinct threshold (predict s >= th)."""
    o = np.argsort(-s, kind="stable")
    ss, yy = s[o], y[o]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[ss[1:] != ss[:-1], True]
    tp, fp, th = tp[last], fp[last], ss[last]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return th, prec, rec, f1


def prf(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def safe_auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def run_ids(d, mask):
    """Id of each consecutive run where mask is True (-1 elsewhere).
    A run breaks at a new (source, person, video) or when the frame_idx gap is
    more than 3x the group's median step (so D3S step 1 and DMD step 5 both work)."""
    g = d.groupby(["source", "person_id", "video"], sort=False)["frame_idx"]
    step = g.diff()
    med = g.transform(lambda x: x.diff().median()).fillna(1).clip(lower=1)
    m = mask.astype(int)
    brk = step.isna() | (step > 3 * med) | m.ne(m.shift())
    return brk.cumsum().where(mask, -1)


def event_stats(d, pred):
    d = d.copy()
    d["pred"] = pred
    d = d.sort_values(["source", "person_id", "video", "frame_idx"])
    ev = run_ids(d, d.y == 1)
    al = run_ids(d, d.pred == 1)
    hit = d[ev >= 0].groupby(ev[ev >= 0])["pred"].max()
    alarm_has_pos = d[al >= 0].groupby(al[al >= 0])["y"].max()
    missed = []
    for e in hit[hit == 0].index:
        g = d[ev == e]
        missed.append((g.source.iloc[0], g.person_id.iloc[0], int(g.frame_idx.min()), int(g.frame_idx.max())))
    return dict(events=len(hit), detected=int(hit.sum()),
                alarm_runs_outside=int((alarm_has_pos == 0).sum()),
                neg_frames=int((d.y == 0).sum()), missed=missed)


def cluster_bootstrap(d, t, n, seed=441):
    people = d.person_id.unique()
    per = {p: (d.y.values[d.person_id.values == p], d.s.values[d.person_id.values == p]) for p in people}
    rng = np.random.default_rng(seed)
    aucs, f1s = [], []
    for _ in range(n):
        pick = rng.choice(people, len(people))
        y = np.concatenate([per[p][0] for p in pick])
        s = np.concatenate([per[p][1] for p in pick])
        a = safe_auc(y, s)
        if not np.isnan(a):
            aucs.append(a)
        f1s.append(prf(y, (s >= t).astype(int))[2])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)
    return ci(aucs), ci(f1s)


def reference_files(preds_dir, task):
    """one reference prediction file per fold (any method except ear_mar)"""
    refs = {}
    for f in sorted(glob.glob(os.path.join(preds_dir, f"{task}_*.csv"))):
        name = os.path.basename(f)[:-4]
        if "ear_mar" in name:
            continue
        fold = name.split("_")[-1]
        if fold in KNOWN_FOLDS:
            refs.setdefault(fold, f)
    return refs


def build_rows(task, cfg, fold, ref_path, idx):
    feat = idx[idx.part == cfg["part"]].drop_duplicates("frame_path")
    feat = feat[["frame_path", cfg["col"], "source", "video", "frame_idx", "glasses", "lighting"]]
    if ref_path is None:                                   # fallback: index.csv's own split
        ref = idx[idx.part == cfg["part"]].drop_duplicates("frame_path")
        ref = ref.rename(columns={"cls": "label"})[["frame_path", "person_id", "subset", "label"]]
    else:
        ref = pd.read_csv(ref_path)[["frame_path", "person_id", "subset", "label"]]
    d = ref.merge(feat, on="frame_path", how="left")
    d["video"] = d["video"].fillna("").astype(str)
    lab = d.label.astype(str)
    d["y"] = lab.isin([cfg["pos"], "1", "1.0", "True"]).astype(int)
    d = d[lab.isin([cfg["pos"], cfg["neg"], "0", "0.0", "1", "1.0", "True", "False"])].copy()
    d["s"] = cfg["sign"] * d[cfg["col"]]
    return d


def run_fold(task, cfg, fold, ref_path, idx, args, summary):
    d = build_rows(task, cfg, fold, ref_path, idx)
    if d.empty:
        print(f"[{task}/{fold}] no rows")
        return
    miss = d["s"].isna()
    if miss.any():   # undetected face -> counts as 'no alarm' instead of silently dropped
        d.loc[miss, "s"] = d.loc[~miss, "s"].min() - 1.0
    subs = set(d.subset)
    tune_n, rep_n = "val", ("test" if "test" in subs else "val")
    tune, rep = d[d.subset == tune_n], d[d.subset == rep_n].copy()
    if tune.empty or rep.empty:
        print(f"[{task}/{fold}] need '{tune_n}' and '{rep_n}' rows, have {sorted(subs)}")
        return
    print(f"\n{'=' * 70}\n{task.upper()} / {fold}: tune on '{tune_n}' (n={len(tune)}, people={tune.person_id.nunique()}), "
          f"report on '{rep_n}' (n={len(rep)}, pos={int(rep.y.sum())}, people={rep.person_id.nunique()})")
    print(f"frames without a detected face (treated as no alarm): {int(miss.sum())} of {len(d)}")

    th, prec, rec, f1 = sweep(tune.y.values, tune.s.values)
    t = th[int(np.argmax(f1))]
    pred = (rep.s >= t).astype(int)
    p, r, f = prf(rep.y.values, pred.values)
    cm = confusion_matrix(rep.y, pred, labels=[0, 1])
    auc = safe_auc(rep.y.values, rep.s.values)
    (alo, ahi), (flo, fhi) = cluster_bootstrap(rep, t, args.boot)
    print(f"F1-optimal {cfg['col'].upper()} threshold = {cfg['sign'] * t:.4f}")
    print(f"AUC {auc:.4f} [{alo:.4f}, {ahi:.4f}]   P {p:.3f}  R {r:.3f}  F1 {f:.3f} [{flo:.3f}, {fhi:.3f}]"
          f"   (95% CI, person-level bootstrap)")
    print(f"confusion [[TN FP][FN TP]] = {cm.tolist()}   false alarms {cm[0, 1]}, missed {cm[1, 0]}")

    print("fixed-recall operating points (threshold from tune | oracle on report set):")
    fpr_c, tpr_c, _ = roc_curve(rep.y, rep.s)
    row = dict(task=task, fold=fold, tune=tune_n, report=rep_n, n=len(rep), pos=int(rep.y.sum()),
               people=rep.person_id.nunique(), auc=auc, auc_lo=alo, auc_hi=ahi, threshold=cfg["sign"] * t,
               precision=p, recall=r, f1=f, f1_lo=flo, f1_hi=fhi, fa=int(cm[0, 1]), missed=int(cm[1, 0]))
    for tr in RECALL_TARGETS:
        c = np.quantile(tune.s[tune.y == 1], 1 - tr)
        pr_ = rep.s >= c
        rr = pr_[rep.y == 1].mean()
        fpr = pr_[rep.y == 0].mean()
        oracle = fpr_c[np.argmax(tpr_c >= tr)] if (tpr_c >= tr).any() else np.nan
        print(f"  recall>={tr:.2f}: val recall {rr:.3f}  FPR {fpr:.4f} ({int(pr_[rep.y == 0].sum())} FA)"
              f"   | oracle FPR {oracle:.4f}")
        row[f"fpr_at_r{int(tr * 100)}"] = fpr
        row[f"oracle_fpr_r{int(tr * 100)}"] = oracle

    es = event_stats(rep, pred.values)
    print(f"per-event: detected {es['detected']}/{es['events']} {cfg['pos']} events; "
          f"{es['alarm_runs_outside']} alarm runs outside events "
          f"({1000 * es['alarm_runs_outside'] / max(es['neg_frames'], 1):.2f} per 1000 negative frames; "
          f"frame-level, no smoothing)")
    for m in es["missed"][:10]:
        print("   missed:", m)
    row.update(events=es["events"], events_detected=es["detected"], alarm_runs_outside=es["alarm_runs_outside"])

    print("per condition (fixed threshold):")
    for key, g in rep.groupby(["source", "glasses", "lighting"]):
        gp, gr, gf = prf(g.y.values, (g.s >= t).astype(int).values)
        print(f"  {key}: n={len(g)} pos={int(g.y.sum())} AUC={safe_auc(g.y.values, g.s.values):.3f} "
              f"P={gp:.3f} R={gr:.3f} F1={gf:.3f}")

    # outputs
    os.makedirs(args.out, exist_ok=True)
    sc = max(tune.s.std(), 1e-6) * 0.25
    d["score"] = expit((d.s - t) / sc)          # monotone in s, 0.5 at the chosen threshold
    d[["frame_path", "person_id", "subset", "label", "score"]].to_csv(
        os.path.join(args.preds, f"{task}_ear_mar_{fold}.csv"), index=False)
    rep[(pred.values != rep.y.values)].to_csv(os.path.join(args.out, f"misclassified_{task}_{fold}.csv"), index=False)
    plt.figure(figsize=(6, 4))
    x = cfg["sign"] * th
    plt.plot(x, prec, label="precision"); plt.plot(x, rec, label="recall"); plt.plot(x, f1, label="F1")
    plt.axvline(cfg["sign"] * t, color="gray", linestyle="--")
    plt.xlabel(f"{cfg['col'].upper()} threshold ({tune_n} rows)"); plt.legend()
    plt.title(f"{task} / {fold}"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, f"sweep_{task}_{fold}.png"), dpi=150); plt.close()
    summary.append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="both", choices=["eye", "mouth", "both"])
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--out", default="results")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()

    idx = pd.read_csv(args.index)
    os.makedirs(args.preds, exist_ok=True)
    summary = []
    for task in (["eye", "mouth"] if args.task == "both" else [args.task]):
        refs = reference_files(args.preds, task)
        if not refs:
            print(f"[{task}] no {task}_*.csv in {args.preds}/, falling back to index.csv's own split (fold 'main')")
            refs = {"main": None}
        for fold, ref in refs.items():
            run_fold(task, TASKS[task], fold, ref, idx, args, summary)
    if summary:
        os.makedirs(args.out, exist_ok=True)
        pd.DataFrame(summary).to_csv(os.path.join(args.out, "ear_mar_summary.csv"), index=False)
        print(f"\nsaved {args.out}/ear_mar_summary.csv")


if __name__ == "__main__":
    main()