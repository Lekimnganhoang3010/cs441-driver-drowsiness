"""Tune EAR/MAR thresholds on training people and write validation predictions.

Outputs use the shared prediction schema: frame_path, person_id, subset, label, score.
For EAR, score is 1 - EAR; for MAR, score is MAR. Higher means more likely positive.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "index.csv"
PREDS = ROOT / "preds"


def main():
    idx = pd.read_csv(INDEX, dtype=str, keep_default_na=False)
    threshold_rows = []
    for part, pos, neg, metric, grid in (
        ("eye", "closed", "open", "ear", np.arange(0.05, 0.401, 0.005)),
        ("mouth", "yawn", "no_yawn", "mar", np.arange(0.05, 1.201, 0.01)),
    ):
        d = idx[idx.part == part].drop_duplicates("frame_path").copy()
        d = d[d.cls.isin([pos, neg])].copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d["label"] = (d.cls == pos).astype(int)
        train, val = d[d.subset == "train"].dropna(subset=[metric]), d[d.subset == "val"].dropna(subset=[metric])
        if train.empty or val.empty:
            raise SystemExit(f"{part}: missing train or validation rows")
        scores = []
        for threshold in grid:
            pred = train[metric] < threshold if part == "eye" else train[metric] > threshold
            tp = int((pred & train.label.eq(1)).sum())
            fp = int((pred & train.label.eq(0)).sum())
            fn = int((~pred & train.label.eq(1)).sum())
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            scores.append((f1, threshold))
        best_f1, best_t = max(scores, key=lambda x: x[0])
        val["score"] = 1 - val.ear.astype(float) if part == "eye" else val.mar.astype(float)
        val[["frame_path", "person_id", "subset", "label", "score"]].to_csv(
            PREDS / f"{part}_ear_mar_main.csv" if part == "eye" else PREDS / "mouth_ear_mar_main.csv",
            index=False, float_format="%.6f")
        pred = val.ear.astype(float) < best_t if part == "eye" else val.mar.astype(float) > best_t
        val["prediction"] = pred.astype(int)
        val["threshold"] = best_t
        val["metric"] = metric
        val["error"] = val.prediction.ne(val.label)
        val["condition"] = val.glasses.map({"0": "no_glasses", "1": "glasses"}) + "_" + val.lighting
        val[val.error].to_csv(ROOT / f"misclassified_{part}_ear_mar.csv", index=False)
        threshold_rows.append({"task": part, "model": f"{part}_ear_mar_main",
                               "metric_threshold": best_t,
                               "score_threshold": 1 - best_t if part == "eye" else best_t,
                               "train_f1": best_f1})
        print(f"{part}: threshold={best_t:.3f}, train F1={best_f1:.3f}, val frames={len(val)}, "
              f"errors={int(val.error.sum())}")

    # Expanded DMD set: one feature row per full frame. Use the project person split and
    # exclude task-specific label fixes (including no-face rows) before tuning/evaluation.
    raw = pd.read_csv(ROOT / "stats" / "new_raw_features.csv")
    fixes = pd.read_csv(ROOT / "stats" / "new_raw_label_fixes.csv", keep_default_na=False)
    split = pd.read_csv(ROOT / "splits.csv", dtype=str).set_index("person_id").subset.to_dict()
    raw["person_id"] = "dmd_" + raw.subject
    raw["subset"] = raw.person_id.map(split)
    raw["frame_path"] = "raw/dmd/Frames/" + raw.subject + "/" + raw.label + "/" + raw.file
    raw["glasses"] = raw.subject.isin({"gA_1", "gE_29", "gZ_36"}).astype(int)
    raw["lighting"], raw["is_ir"] = "day", 0
    dropped = {"eye": set(), "mouth": set(), "frame": set()}
    for row in fixes.itertuples(index=False):
        for task in str(row.task).split("+"):
            dropped.setdefault(task, set()).add((row.subject, row.file))
    raw["ok"] = pd.to_numeric(raw.ok, errors="coerce").fillna(0).astype(int)
    for part, pos, metric, grid in (
        ("eye", "closed", "ear", np.arange(0.05, 0.401, 0.005)),
        ("mouth", "yawn", "mar", np.arange(0.05, 1.201, 0.01)),
    ):
        labels = raw.label.map({"Eyeclose": (1 if part == "eye" else np.nan),
                                "Neutral": 0, "Yawn": (1 if part == "mouth" else np.nan)})
        use = labels.notna() & raw.ok.eq(1)
        task_drops = dropped.get(part, set()) | dropped.get("frame", set())
        use &= ~pd.Series(list(zip(raw.subject, raw.file)), index=raw.index).isin(task_drops)
        d = raw.loc[use].copy()
        d["label"] = labels.loc[use].astype(int)
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        train, val = d[d.subset == "train"].dropna(subset=[metric]), d[d.subset == "val"].dropna(subset=[metric])
        scores = []
        for threshold in grid:
            pred = train[metric] < threshold if part == "eye" else train[metric] > threshold
            tp = int((pred & train.label.eq(1)).sum()); fp = int((pred & train.label.eq(0)).sum())
            fn = int((~pred & train.label.eq(1)).sum())
            precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            scores.append((2 * precision * recall / max(precision + recall, 1e-12), threshold))
        best_f1, best_t = max(scores, key=lambda x: x[0])
        val["score"] = 1 - val.ear.astype(float) if part == "eye" else val.mar.astype(float)
        val[["frame_path", "person_id", "subset", "label", "score"]].to_csv(
            PREDS / f"{part}_ear_mar_new.csv", index=False, float_format="%.6f")
        pred = val.ear.astype(float) < best_t if part == "eye" else val.mar.astype(float) > best_t
        val["prediction"] = pred.astype(int); val["threshold"] = best_t; val["error"] = val.prediction.ne(val.label)
        val["condition"] = val.glasses.map({0: "no_glasses", 1: "glasses"}) + "_day"
        val[val.error].to_csv(ROOT / f"misclassified_{part}_ear_mar_new.csv", index=False)
        threshold_rows.append({"task": part, "model": f"{part}_ear_mar_new",
                               "metric_threshold": best_t,
                               "score_threshold": 1 - best_t if part == "eye" else best_t,
                               "train_f1": best_f1})
        print(f"new_raw {part}: threshold={best_t:.3f}, train F1={best_f1:.3f}, "
              f"val frames={len(val)}, errors={int(val.error.sum())}")
    pd.DataFrame(threshold_rows).to_csv(PREDS / "thresholds.csv", index=False)


if __name__ == "__main__":
    main()
