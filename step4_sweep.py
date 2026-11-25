import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

df = pd.read_csv("features.csv")
print("Face detection rate by label:")
print(df.groupby("label")["detected"].mean().round(3), "\n")

TASKS = {
    "eye":   dict(pos="closed", neg="open",    col="ear", less=True,
                  ts=np.arange(0.05, 0.40, 0.005)),
    "mouth": dict(pos="yawn",   neg="no_yawn", col="mar", less=False,
                  ts=np.arange(0.10, 1.20, 0.01)),
}

def predict(d, t, cfg):
    return (d[cfg["col"]] < t) if cfg["less"] else (d[cfg["col"]] > t)

def prf(y, p):
    a, b, c, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return a, b, c

for name, cfg in TASKS.items():
    d = df[df.label.isin([cfg["pos"], cfg["neg"]])].copy()
    if d.empty:
        print(f"[{name}] no data\n")
        continue
    print(f"===== {name.upper()} (positive = {cfg['pos']}) =====")

    if "condition" in d:
        print("Detection rate by condition:")
        print(d.groupby("condition")["detected"].mean().round(3))

    det = d[d.detected].copy()
    det["y"] = (det.label == cfg["pos"]).astype(int)

    
    if {"train", "val"} <= set(det.subset):
        tune, test = det[det.subset == "train"], det[det.subset == "val"]
    else:
        tune = test = det
        print("WARNING: no train/val split found, tuning and reporting on the same data")

    rows = []
    for t in cfg["ts"]:
        p, r, f = prf(tune.y, predict(tune, t, cfg))
        rows.append((t, p, r, f))
    sw = pd.DataFrame(rows, columns=["thresh", "precision", "recall", "f1"])
    best = sw.loc[sw.f1.idxmax()]
    t = best.thresh
    print(f"\nBest threshold (tuned on {len(tune)} samples): {t:.3f}")

    test = test.copy()
    test["pred"] = predict(test, t, cfg).astype(int)
    p, r, f = prf(test.y, test.pred)
    print(f"Reported on {len(test)} samples: precision={p:.3f} recall={r:.3f} F1={f:.3f}")
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(test.y, test.pred, labels=[0, 1]))

    if "condition" in test:
        print("\nPer-condition:")
        for cond, g in test.groupby("condition"):
            p, r, f = prf(g.y, g.pred)
            print(f"  {cond:15s} n={len(g):5d} P={p:.3f} R={r:.3f} F1={f:.3f}")

    test[test.pred != test.y].to_csv(f"misclassified_{name}.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.plot(sw.thresh, sw.precision, label="precision")
    plt.plot(sw.thresh, sw.recall, label="recall")
    plt.plot(sw.thresh, sw.f1, label="F1")
    plt.axvline(t, color="gray", linestyle="--")
    plt.xlabel(f"{cfg['col'].upper()} threshold")
    plt.legend()
    plt.title(f"{name} threshold sweep")
    plt.tight_layout()
    plt.savefig(f"sweep_{name}.png", dpi=150)
    print(f"saved sweep_{name}.png and misclassified_{name}.csv\n")