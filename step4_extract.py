import sys, os, glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

def dist(a, b):
    return np.linalg.norm(a - b)

def eye_ear(p):
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))

def load_manifest(src):
    if src.endswith(".csv"):
        return pd.read_csv(src)
    
    rows = []
    for label in ["closed", "open", "yawn", "no_yawn"]:
        for p in glob.glob(os.path.join(src, label, "*")):
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append(dict(path=p, label=label, person_id="unknown", subset="val"))
    return pd.DataFrame(rows)

df = load_manifest(sys.argv[1] if len(sys.argv) > 1 else "eval_manifest.csv")
print(f"{len(df)} images")
out = []

with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                     refine_landmarks=True,
                                     min_detection_confidence=0.5) as fm:
    for n, (_, row) in enumerate(df.iterrows(), 1):
        ear = mar = np.nan
        img = cv2.imread(row["path"])
        if img is not None:
            h, w = img.shape[:2]
            res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                px = lambda k: np.array([lm[k].x * w, lm[k].y * h])
                ear = (eye_ear([px(k) for k in RIGHT_EYE]) +
                       eye_ear([px(k) for k in LEFT_EYE])) / 2.0
                mar = dist(px(13), px(14)) / dist(px(78), px(308))
        r = row.to_dict()
        r.update(ear=ear, mar=mar, detected=not np.isnan(ear))
        out.append(r)
        if n % 200 == 0:
            print(n, "/", len(df))

pd.DataFrame(out).to_csv("features.csv", index=False)
print("saved features.csv")