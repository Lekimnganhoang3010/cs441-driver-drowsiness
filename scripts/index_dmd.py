"""Add Person B's annotated DMD frames to frames/manifest.csv.

Input: raw/_zips/dmd_Frames.zip (from Person B), laid out as
    Frames/<subject>/{Eyeclose,Neutral,Yawn}/<subject>_<video>_f<frame>.jpg
    Frames/manifest.csv     subject, video, frame, ear, mar, label, file
(the zip also has macOS __MACOSX/ and .DS_Store junk -- ignored)

What this does:
  1. picks a subsample: every --step-th frame per (subject, label), Yawn every --yawn-step-th
     (adjacent frames are near-identical; yawn is the scarce class, so it keeps more)
  2. extracts only those frames to raw/dmd/Frames/... (skips files already there, so re-runs are fast)
  3. writes rows for source "dmd" into frames/manifest.csv (other sources untouched)

Person ID = dmd_<subject>; v1 and v2 of a subject share it (never split one person across train/val).
B's ear/mar values are NOT copied -- build_dataset.py recomputes them with scripts/face_metrics.py.

Usage:
    python scripts/index_dmd.py                      # step 5, yawn step 2  (~19k frames)
    python scripts/index_dmd.py --step 10            # smaller/faster
    python scripts/index_dmd.py --step 1 --yawn-step 1   # every frame (~88k, slow to crop)
"""
import argparse
import io
import time
import zipfile

import pandas as pd

from config import DMD_DIR, DMD_ZIP, ROOT
from manifest_utils import write_source_rows

LABEL_MAP = {   # same convention as D3S (index_d3s.py); DMD has no Happy class
    "Eyeclose": ("closed", ""),
    "Neutral":  ("open", "no_yawn"),
    "Yawn":     ("", "yawn"),
}
GLASSES = {"gA_1", "gE_29", "gZ_36"}   # checked visually (stats/dmd_contact_sheet.jpg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(DMD_ZIP))
    ap.add_argument("--step", type=int, default=5, help="keep every Nth frame (Eyeclose, Neutral)")
    ap.add_argument("--yawn-step", type=int, default=2, help="keep every Nth Yawn frame")
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="stop extracting after this long (re-run to continue); 0 = no limit")
    args = ap.parse_args()

    z = zipfile.ZipFile(args.zip)
    m = pd.read_csv(io.BytesIO(z.read("Frames/manifest.csv")))
    unknown = set(m.label) - set(LABEL_MAP)
    if unknown:
        raise SystemExit(f"unknown labels in DMD manifest: {unknown}")

    # subsample per (subject, label), in time order
    m = m.sort_values(["subject", "label", "video", "frame"])
    m["rank"] = m.groupby(["subject", "label"]).cumcount()
    step = m.label.map(lambda l: args.yawn_step if l == "Yawn" else args.step)
    sel = m[m["rank"] % step == 0].copy()
    sel["member"] = "Frames/" + sel.subject + "/" + sel.label + "/" + sel.file
    print(f"DMD: {len(m)} labeled frames -> keeping {len(sel)} "
          f"(step {args.step}, yawn step {args.yawn_step})")

    # extract only the selected frames
    t0, done, new = time.time(), 0, 0
    for member in sel.member:
        out = DMD_DIR / member
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(member))
            new += 1
        done += 1
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            raise SystemExit(f"extracted {done}/{len(sel)} ({new} new) -- time limit hit, run again to continue")
        if done % 2000 == 0:
            print(f"  {done}/{len(sel)} extracted")
    print(f"extraction complete: {len(sel)} frames ({new} new) in {DMD_DIR.relative_to(ROOT)}/")

    rows = []
    for r in sel.itertuples(index=False):
        eye, mouth = LABEL_MAP[r.label]
        rows.append(dict(
            person_id=f"dmd_{r.subject}", source="dmd",
            frame_path=str((DMD_DIR / r.member).relative_to(ROOT)),
            frame_idx=int(r.frame), video=r.video,
            raw_label=r.label, label_level="frame",
            eye_label=eye, mouth_label=mouth,
            is_ir=0, glasses=int(r.subject in GLASSES), lighting="day",
        ))
    df = write_source_rows(rows, source="dmd")
    print(f"manifest: {len(rows)} DMD rows written; {len(df)} rows total "
          f"({df.source.value_counts().to_dict()})")
    print(pd.crosstab(sel.subject, sel.label, margins=True).to_string())


if __name__ == "__main__":
    main()
