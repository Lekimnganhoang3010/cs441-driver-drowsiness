import cv2
import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT

PER_ROW, TILE = 6, 112
OUT = ROOT / "results"


def tile(crops, text):
    imgs = [cv2.resize(cv2.imread(str(ROOT / p)), (TILE, TILE)) for p in crops]
    t = np.hstack(imgs + [np.zeros((TILE, TILE, 3), np.uint8)] * (3 - len(imgs)))
    cv2.putText(t, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main():
    err = pd.read_csv(OUT / "errors.csv")
    idx = pd.read_csv(DATA_INDEX)
    crops = idx.sort_values("path").groupby("frame_path").path.apply(list)   # [eye L, eye R, mouth] (when present)
    vals = idx.drop_duplicates("frame_path").set_index("frame_path")[["ear", "mar"]]
    for task, col in (("eye", "ear"), ("mouth", "mar")):
        e = err[err.model == f"{task}_ear_mar_main"]
        rows, names = [], []
        for (kind, person), g in e.groupby([e.label.map({0: "false alarm", 1: "missed"}), "person_id"]):
            g = g.sample(min(PER_ROW, len(g)), random_state=441)
            tiles = [tile(sorted(crops[f], key=lambda p: ("/mouth/" in p, p)), f"{col.upper()} {vals.at[f, col]:.3f}")
                     for f in g.frame_path]
            tiles += [np.full_like(tiles[0], 255)] * (PER_ROW - len(tiles))
            label = np.full((tiles[0].shape[0], 190, 3), 255, np.uint8)
            cv2.putText(label, kind, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            cv2.putText(label, f"{person} ({len(e[(e.person_id == person) & (e.label == (kind == 'missed'))])})",
                        (6, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            rows.append(np.hstack([label] + tiles))
        out = OUT / f"baseline_failures_{task}.jpg"
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{out.relative_to(ROOT)}: {len(e)} errors, {len(rows)} rows")


if __name__ == "__main__":
    main()
