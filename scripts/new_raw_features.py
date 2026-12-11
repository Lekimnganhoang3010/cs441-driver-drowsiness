"""Per-frame features for every new_raw frame (no crops written): face detection, EAR, MAR, and a
hand-over-mouth flag. Used by the label-cleaning step (clean_new_raw.py).

Hand flag: MediaPipe HandLandmarker (model/hand_landmarker.task) on the full frame; hand_mouth = fraction of the
mouth landmark box covered by the hand's landmark box (0 = no hand / no overlap, 1 = fully covered).
The hand detector needs the face landmarks first, so frames without a face get hand_mouth = NaN.

Usage: python scripts/new_raw_features.py [--limit-file FILES.csv] [--procs 8]
Output: stats/new_raw_features.csv  (subject,label,file,ok,ear,mar,face_w,hand_mouth)
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from config import ROOT, STATS
from face_metrics import ear, mar

NEW = ROOT / "new_raw"
HAND_MODEL = ROOT / "model" / "hand_landmarker.task"
MOUTH_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
_hand = None


def hand_detector():
    global _hand
    if _hand is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        _hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
    return _hand


def hand_mouth_overlap(img, lm):
    import mediapipe as mp
    h, w = img.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = hand_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.hand_landmarks:
        return 0.0
    m = lm[MOUTH_IDX]
    mx0, my0 = m.min(0); mx1, my1 = m.max(0)
    best = 0.0
    for hand in res.hand_landmarks:
        p = np.array([(q.x * w, q.y * h) for q in hand])
        hx0, hy0 = p.min(0); hx1, hy1 = p.max(0)
        iw = max(0.0, min(mx1, hx1) - max(mx0, hx0)); ih = max(0.0, min(my1, hy1) - max(my0, hy0))
        best = max(best, iw * ih / max((mx1 - mx0) * (my1 - my0), 1e-6))
    return float(best)


def work(job):
    subject, label, file = job
    import cropper
    row = dict(subject=subject, label=label, file=file, ok=0, ear=np.nan, mar=np.nan, face_w=np.nan,
               hand_mouth=np.nan)
    img = cv2.imread(str(NEW / subject / label / file))
    if img is None:
        return row
    lm = cropper._find_landmarks(np.ascontiguousarray(img))
    if lm is None:
        return row
    row.update(ok=1, ear=ear(lm), mar=mar(lm), face_w=float(np.ptp(lm[:, 0])),
               hand_mouth=hand_mouth_overlap(img, lm))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", help="csv with subject,label,file to process instead of all of new_raw")
    ap.add_argument("--out", default=str(STATS / "new_raw_features.csv"))
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    n = pd.read_csv(a.files if a.files else NEW / "manifest.csv")
    jobs = list(zip(n.subject, n.label, n.file))
    print(len(jobs), "frames", flush=True)
    with Pool(a.procs) as p:
        rows = []
        for i, r in enumerate(p.imap(work, jobs, chunksize=32)):
            rows.append(r)
            if i % 5000 == 0:
                print(i, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
