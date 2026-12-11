"""Person B step 3: label cleaning for DMD (new_raw) + add the extra Yawn frames to frames/manifest.csv.

Input : stats/new_raw_features.csv (scripts/new_raw_features.py: face found, EAR, MAR, hand_mouth per frame)
        new_raw/manifest.csv       (88,055 annotated DMD frames, same 13 subjects as the current dataset)
Output: stats/new_raw_label_fixes.csv   every frame with an action (frame, subject, label, task, reason, values)
        frames/manifest.csv             (only with --apply) DMD rows cleaned + unused Yawn frames added

THRESHOLDS (recorded so the EAR/MAR baseline is not circular; EAR is relative to each subject's own median
Neutral EAR, because subjects differ: 0.23 for gZ_37 vs 0.34 for gB_6):
  no face found                                  -> drop frame (both tasks)
  Eyeclose  & EAR/subject_neutral_EAR > 0.70     -> eye label dropped   (eye visibly open / transition)
  Neutral   & EAR/subject_neutral_EAR < 0.50     -> eye label dropped   (blink inside Neutral)
  Neutral   & MAR >= 0.30                        -> mouth label dropped (talking / mouth open, not a clean no_yawn)
  Yawn      & MAR <  0.45                        -> mouth label dropped (yawn onset/offset, barely open)
  Neutral or Yawn & hand_mouth >= 0.50           -> mouth label dropped (hand covers the mouth)
The four EAR/MAR rules apply to TRAIN people only (splits.csv); val people keep those frames so the val set
still contains the hard cases (talking, half-open eyes) that every method is judged on. The no-face and hand
rules apply to everyone (they don't use EAR/MAR). Labels listed in stats/val_manual_drops.csv (visual check of
those restored val frames: hand/object covering the eye or mouth) are blanked too.
"Dropped label" = the label for that task is blanked; the other task's label stays (e.g. a Neutral frame with a hand
over the mouth is still a good open-eye example). A row with both labels blank is removed.

Extra frames: every Yawn frame of new_raw not yet in the manifest is added (only if it passes the rules above).
Eyeclose / Neutral stay at the existing every-5th-frame sampling. Added paths are raw/dmd/Frames/<subject>/Yawn/<file> (raw/dmd/Frames is a symlink to new_raw/).

Usage: python scripts/clean_new_raw.py            # dry run: writes fixes csv, prints counts
       python scripts/clean_new_raw.py --apply    # also rewrites frames/manifest.csv
Run it on the PRE-cleaning manifest (labels blanked by an earlier run can't come back), e.g.
       git show 86b8e3f:frames/manifest.csv > frames/manifest.csv && python scripts/clean_new_raw.py --apply
"""
import argparse

import pandas as pd

from config import MANIFEST_COLS, ROOT, SPLITS_CSV, STATS
from manifest_utils import load_manifest

GLASSES = {"gA_1", "gE_29", "gZ_36"}
CLOSED_MAX_RATIO, OPEN_MIN_RATIO = 0.70, 0.50
NEUTRAL_MAR_MAX, YAWN_MAR_MIN, HAND_MAX = 0.30, 0.45, 0.50
MANUAL_DROPS = STATS / "val_manual_drops.csv"   # file, task (eye/mouth), reason


def flag(feat):
    """Return feat with columns drop_eye, drop_mouth, drop_frame, reason."""
    f = feat.copy()
    med = f[(f.label == "Neutral") & (f.ok == 1)].groupby("subject").ear.median()
    f["ratio"] = f.ear / f.subject.map(med)
    reasons = [[] for _ in range(len(f))]
    f = f.reset_index(drop=True)
    f["drop_frame"] = f.ok == 0
    f["drop_eye"] = False
    f["drop_mouth"] = False

    def mark(mask, col, why):
        f.loc[mask, col] = True
        for i in f.index[mask]:
            reasons[i].append(why)

    ok = f.ok == 1
    # EAR/MAR rules only for train people: on val they would remove exactly the frames where the
    # EAR/MAR baseline (and the models) make mistakes, so val would overstate every method.
    subset = ("dmd_" + f.subject).map(dict(pd.read_csv(SPLITS_CSV, dtype=str).values))
    if subset.isna().any():
        raise SystemExit(f"subjects missing from splits.csv: {sorted(f.subject[subset.isna()].unique())}")
    rule = ok & subset.eq("train")
    mark(~ok, "drop_frame", "no_face")
    mark(rule & (f.label == "Eyeclose") & (f.ratio > CLOSED_MAX_RATIO), "drop_eye", "closed_but_eye_open")
    mark(rule & (f.label == "Neutral") & (f.ratio < OPEN_MIN_RATIO), "drop_eye", "open_but_eye_closed")
    mark(rule & (f.label == "Neutral") & (f.mar >= NEUTRAL_MAR_MAX), "drop_mouth", "no_yawn_but_mouth_open")
    mark(rule & (f.label == "Yawn") & (f.mar < YAWN_MAR_MIN), "drop_mouth", "yawn_barely_open")
    mark(ok & f.label.isin(["Neutral", "Yawn"]) & (f.hand_mouth >= HAND_MAX), "drop_mouth", "hand_over_mouth")
    man = pd.read_csv(MANUAL_DROPS)   # visual check of the val frames the EAR/MAR rules no longer touch
    for task in ("eye", "mouth"):
        for why, files in man[man.task == task].groupby("reason").file:
            mark(f.file.isin(files), f"drop_{task}", why)
    f["reason"] = [";".join(r) for r in reasons]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    feat = pd.read_csv(STATS / "new_raw_features.csv")
    f = flag(feat)
    fixes = f[f.drop_frame | f.drop_eye | f.drop_mouth].copy()
    fixes["task"] = fixes.apply(lambda r: "frame" if r.drop_frame else
                                ("+".join(t for t, d in (("eye", r.drop_eye), ("mouth", r.drop_mouth)) if d)), axis=1)
    fixes[["subject", "label", "file", "task", "reason", "ear", "ratio", "mar", "hand_mouth"]].round(3).to_csv(
        STATS / "new_raw_label_fixes.csv", index=False)
    print("flagged frames (all new_raw):")
    print(fixes.groupby(["label", "reason"]).size().to_string())

    man = load_manifest()
    dmd = man.source == "dmd"
    man["file"] = man.frame_path.str.split("/").str[-1]
    fl = f.set_index("file")
    inman = man.loc[dmd, "file"]
    drop_eye = inman.map(fl.drop_eye | fl.drop_frame).fillna(False).astype(bool)
    drop_mouth = inman.map(fl.drop_mouth | fl.drop_frame).fillna(False).astype(bool)
    missing = inman[~inman.isin(fl.index)]
    print(f"\nexisting DMD rows: {dmd.sum()}  not found in new_raw features: {len(missing)}")
    new = man.copy()
    new.loc[dmd & drop_eye.reindex(new.index, fill_value=False), "eye_label"] = ""
    new.loc[dmd & drop_mouth.reindex(new.index, fill_value=False), "mouth_label"] = ""
    gone = dmd & (new.eye_label == "") & (new.mouth_label == "")
    print(f"existing rows: eye label blanked {int((new.eye_label != man.eye_label).sum())}, "
          f"mouth label blanked {int((new.mouth_label != man.mouth_label).sum())}, rows removed {int(gone.sum())}")
    new = new[~gone]

    # extra Yawn frames
    nm = pd.read_csv(ROOT / "new_raw" / "manifest.csv")
    vid = nm.set_index("file").video
    used = set(man.loc[dmd, "file"])
    y = f[(f.label == "Yawn") & ~f.file.isin(used) & ~f.drop_frame & ~f.drop_mouth]
    add = pd.DataFrame(dict(
        person_id="dmd_" + y.subject, source="dmd",
        frame_path="raw/dmd/Frames/" + y.subject + "/Yawn/" + y.file,
        frame_idx=y.file.str.extract(r"_f(\d+)\.jpg")[0].astype(int).values,
        video=y.file.map(vid).values, raw_label="Yawn", label_level="frame",
        eye_label="", mouth_label="yawn", is_ir=0,
        glasses=y.subject.isin(GLASSES).astype(int).values, lighting="day")).astype(str)
    print(f"extra Yawn frames added: {len(add)} (unused yawn frames {int(((f.label=='Yawn') & ~f.file.isin(used)).sum())})")
    out = pd.concat([new[MANIFEST_COLS], add[MANIFEST_COLS]], ignore_index=True)

    sub = out[out.source == "dmd"]
    print("\nDMD mouth labels after:", sub.mouth_label.value_counts().to_dict(),
          " eye labels:", sub.eye_label.value_counts().to_dict())
    if a.apply:
        out.to_csv(ROOT / "frames" / "manifest.csv", index=False)
        print("frames/manifest.csv written:", len(out), "rows")
    else:
        print("dry run: frames/manifest.csv untouched (use --apply)")


if __name__ == "__main__":
    main()
