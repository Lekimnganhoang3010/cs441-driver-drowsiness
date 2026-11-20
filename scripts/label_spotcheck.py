"""Label spot-check for frame-level sources (Person B).

Computes EAR / MAR per manifest frame with the real cropper's landmarks, then writes
stats/bad_frames.csv (frame_path, part, person_id, problem, suggested_label, ear, mar).

Rules (thresholds were chosen after eyeballing 100 random crops per class + all flagged crops):
  eye open   & EAR < 0.12                      -> closed   (blink / closed)
  eye open   & d3s_sub3 frames 3543-3577       -> drop     (looking down, lids half-closed)
  eye closed & EAR >= 0.09                     -> drop     (opening/closing transition)
  mouth yawn & MAR < 0.45                      -> drop     (yawn onset/offset, barely open)
  mouth no_yawn & MAR >= 0.30                  -> yawn

Usage:  python scripts/label_spotcheck.py
"""
import cv2
import numpy as np
import pandas as pd

from config import ROOT, STATS
from cropper import crop_face

SUB3_LOOKDOWN = (3543, 3577)


def _ear(p, idx):
    a, b, c, d, e, f = (p[i] for i in idx)
    n = np.linalg.norm
    return (n(b - f) + n(c - e)) / (2 * n(a - d))


def features(man):
    rows = []
    for r in man.itertuples():
        out = crop_face(cv2.imread(str(ROOT / r.frame_path)))
        if out is None:
            continue
        lm = out[2]
        ear = (_ear(lm, [33, 160, 158, 133, 153, 144]) + _ear(lm, [362, 385, 387, 263, 373, 380])) / 2
        mar = np.linalg.norm(lm[13] - lm[14]) / np.linalg.norm(lm[78] - lm[308])
        rows.append(dict(frame_path=r.frame_path, person_id=r.person_id, i=int(r.frame_idx),
                         eye=r.eye_label, mouth=r.mouth_label, ear=ear, mar=mar))
    return pd.DataFrame(rows)


def main():
    man = pd.read_csv(ROOT / "frames" / "manifest.csv", dtype=str, keep_default_na=False)
    man = man[(man.label_level == "frame")]
    d = features(man)
    e, m = d[d.eye != ""], d[d.mouth != ""]
    look = (e.person_id == "d3s_sub3") & e.i.between(*SUB3_LOOKDOWN)
    out = []

    def add(df, part, problem, sug):
        out.extend(dict(frame_path=r.frame_path, part=part, person_id=r.person_id, problem=problem,
                        suggested_label=sug, ear=round(r.ear, 3), mar=round(r.mar, 3)) for r in df.itertuples())

    add(e[(e.eye == "open") & (e.ear < 0.12)], "eye", "labeled open but eye closed (blink / EAR<0.12)", "closed")
    add(e[(e.eye == "open") & (e.ear >= 0.12) & look], "eye", "labeled open but half-closed (sub3 looking down)", "drop")
    add(e[(e.eye == "closed") & (e.ear >= 0.09)], "eye", "labeled closed but lid partly open (transition)", "drop")
    add(m[(m.mouth == "yawn") & (m.mar < 0.45)], "mouth", "labeled yawn but mouth barely open (MAR<0.45)", "drop")
    add(m[(m.mouth == "no_yawn") & (m.mar >= 0.30)], "mouth", "labeled no_yawn but mouth wide open", "yawn")
    bad = pd.DataFrame(out)
    bad.to_csv(STATS / "bad_frames.csv", index=False)
    print(bad.groupby(["part", "suggested_label"]).size())


if __name__ == "__main__":
    main()
