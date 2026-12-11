"""Person B steps 1-2 on new_raw: cropper detection rate per subject + crop sample for label spot-check.

new_raw/ = full DMD annotated frames (88,055; same 13 subjects as the current dataset, 18,504 already used).
Samples frames NOT already in frames/manifest.csv, stratified per (subject, label), runs crop_face()
in parallel, and writes:
  stats/new_raw_detection.csv     one row per sampled frame (ok, reason, ear, mar, face size)
  stats/new_raw_detection.md      detection rate per subject + failure reasons
  <out>/crops/<label>/...png      eye (left) + mouth crops for the spot-check sheets

Usage: python scripts/new_raw_check.py --per-label 100 --out /tmp/x
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import MANIFEST, ROOT, STATS
from face_metrics import ear, mar

NEW = ROOT / "new_raw"


def work(job):
    subject, label, file, out = job
    import cropper
    path = NEW / subject / label / file
    img = cv2.imread(str(path))
    row = dict(subject=subject, label=label, file=file, ok=0, reason="", ear=np.nan, mar=np.nan,
               face_w=np.nan, h=np.nan, w=np.nan)
    if img is None:
        row["reason"] = "unreadable"
        return row
    row["h"], row["w"] = img.shape[:2]
    res = cropper.crop_face(img)
    if res is None:
        lm = cropper._find_landmarks(np.ascontiguousarray(img))
        if lm is None:
            row["reason"] = "no_face"
        else:
            row["reason"] = "region_rejected"      # face found, eye/mouth partial or too small
            row["face_w"] = float(np.ptp(lm[:, 0]))
        return row
    eyes, mouth, lm = res
    row.update(ok=1, ear=ear(lm), mar=mar(lm), face_w=float(np.ptp(lm[:, 0])))
    d = Path(out) / "crops" / label
    d.mkdir(parents=True, exist_ok=True)
    stem = file[:-4]
    cv2.imwrite(str(d / f"{stem}_eyeL.png"), eyes[0])
    cv2.imwrite(str(d / f"{stem}_mouth.png"), mouth)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=100, help="frames per (subject, label)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    n = pd.read_csv(NEW / "manifest.csv")
    used = pd.read_csv(MANIFEST)
    used = set(used[used.source == "dmd"].frame_path.str.split("/").str[-1])
    n = n[~n.file.isin(used)]
    s = n.sample(frac=1, random_state=a.seed).groupby(["subject", "label"]).head(a.per_label)
    jobs = [(r.subject, r.label, r.file, a.out) for r in s.itertuples()]
    print(f"{len(jobs)} frames from {len(n)} unused")
    with Pool(a.procs) as p:
        rows = p.map(work, jobs, chunksize=16)
    df = pd.DataFrame(rows)
    df.to_csv(STATS / "new_raw_detection.csv", index=False)

    g = df.groupby("subject").agg(frames=("ok", "size"), ok=("ok", "sum"),
                                  no_face=("reason", lambda x: (x == "no_face").sum()),
                                  rejected=("reason", lambda x: (x == "region_rejected").sum()),
                                  face_w_med=("face_w", "median"))
    g["rate_%"] = (100 * g.ok / g.frames).round(1)
    byl = df.groupby(["label"]).ok.mean().mul(100).round(1)
    with open(STATS / "new_raw_detection.md", "w") as f:
        f.write("# new_raw detection (sampled, unused frames)\n\n" + g.to_markdown() +
                "\n\nBy label (% detected):\n\n" + byl.to_markdown() + "\n")
    print(g.to_string()); print(byl)


if __name__ == "__main__":
    main()
