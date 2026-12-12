"""Unified evaluation of saved frame-level predictions.

Writes results/comparison.csv, results/per_condition.csv, results/per_person.csv, and
results/errors.csv. Prediction CSVs follow the repository's agreed five-column format.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRED_DIR = ROOT / "preds"
OUT = ROOT / "results"
POSITIVE = {"eye": "closed", "mouth": "yawn"}


def metrics(d):
    y, p = d.label.astype(int), d.prediction.astype(int)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"n": len(d), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "accuracy": (tp + tn) / max(len(d), 1), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def main():
    meta = pd.read_csv(ROOT / "data" / "index.csv", dtype=str, keep_default_na=False)
    meta = meta[["frame_path", "part", "cls", "source", "glasses", "lighting", "is_ir"]]
    # Add full-frame metadata for new_raw predictions that have no crop row in data/index.csv.
    raw_path = ROOT / "stats" / "new_raw_features.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        raw["frame_path"] = "raw/dmd/Frames/" + raw.subject + "/" + raw.label + "/" + raw.file
        raw["source"], raw["glasses"], raw["lighting"], raw["is_ir"] = "dmd", 0, "day", 0
        raw.loc[raw.subject.isin(["gA_1", "gE_29", "gZ_36"]), "glasses"] = 1
        eye = raw[raw.label.isin(["Eyeclose", "Neutral"])].copy()
        eye["part"] = "eye"
        eye["cls"] = eye.label.map({"Eyeclose": "closed", "Neutral": "open"})
        mouth = raw[raw.label.isin(["Yawn", "Neutral"])].copy()
        mouth["part"] = "mouth"
        mouth["cls"] = mouth.label.map({"Yawn": "yawn", "Neutral": "no_yawn"})
        eye = eye.drop(columns=["label"])
        mouth = mouth.drop(columns=["label"])
        meta = pd.concat([meta, eye, mouth], ignore_index=True)
    meta = meta.drop_duplicates(["frame_path", "part"], keep="last")
    rows, conditions, people, errors = [], [], [], []
    thresholds_path = PRED_DIR / "thresholds.csv"
    tuned = pd.read_csv(thresholds_path).set_index("model").score_threshold.to_dict() if thresholds_path.exists() else {}
    files = sorted(p for p in PRED_DIR.glob("*.csv") if p.name != "" and p.name != "crop_level")
    for path in files:
        task = "eye" if path.name.startswith("eye_") else "mouth" if path.name.startswith("mouth_") else None
        if task is None:
            continue
        d = pd.read_csv(path)
        required = {"frame_path", "person_id", "subset", "label", "score"}
        if not required.issubset(d.columns):
            continue
        d = d.merge(meta[meta.part == task], on="frame_path", how="left", validate="many_to_one")
        d = d[d.label.isin([0, 1])].copy()
        if d.empty:
            continue
        # The selected EAR/MAR threshold was tuned on train and is represented by score directly
        # only for binary baseline CSVs; model scores use the conventional 0.5 decision cutoff.
        cutoff = float(tuned.get(path.stem, 0.5))
        d["prediction"] = (d.score >= cutoff).astype(int)
        d["task"], d["model"] = task, path.stem
        base = {"task": task, "model": path.stem, "split": ",".join(sorted(d.subset.dropna().unique())),
                "threshold": cutoff, **metrics(d)}
        rows.append(base)
        d["condition"] = d.glasses.astype(str).map({"0": "no_glasses", "1": "glasses"}).fillna("unknown_glasses") + "_" + d.lighting.fillna("unknown_lighting").astype(str)
        for key, group in d.groupby("condition", dropna=False):
            conditions.append({"task": task, "model": path.stem, "condition": key, **metrics(group)})
        for key, group in d.groupby("person_id", dropna=False):
            people.append({"task": task, "model": path.stem, "person_id": key, **metrics(group)})
        bad = d[d.prediction != d.label].copy()
        if not bad.empty:
            errors.append(bad[["task", "model", "frame_path", "person_id", "subset", "label", "score",
                               "prediction", "source", "glasses", "lighting"]])
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(conditions).to_csv(OUT / "per_condition.csv", index=False)
    pd.DataFrame(people).to_csv(OUT / "per_person.csv", index=False)
    (pd.concat(errors, ignore_index=True) if errors else pd.DataFrame()).to_csv(OUT / "errors.csv", index=False)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"Wrote unified, condition, person, and error tables under {OUT.relative_to(ROOT)}/")
    else:
        print("No compatible prediction CSVs found.")


if __name__ == "__main__":
    main()
