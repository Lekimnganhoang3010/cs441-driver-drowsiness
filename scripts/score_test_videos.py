"""Score every method on the labelled test videos (raw/test_set/*.mp4) for the out-of-domain comparison.

    python scripts/score_test_videos.py --labels stats/test_video_labels_.xlsx
    python evaluate.py                                   # then: *_testvid / *_testvidface rows

1. Frames every 0.1 s (same times as the label sheets), cropped with detect_video.crop_parts (cropper.py's crops;
   a turned head keeps its visible eye). Crops are saved as PNG in frames/test_crops/<video>/ (like training,
   where crops were read back from PNG) and reused on the next run (--recrop to redo).
2. Labels: each frame gets the eye / mouth label of the time range it falls in (start_sec <= t < end_sec).
   Frames in an empty range or outside every range are not scored.
3. Methods: EAR / MAR (score 1-EAR and MAR, as in preds/*_ear_mar_main.csv), frozen + LR / RF (refit on the main
   split's train crops: same data and seed as preds/*_frozen_*_main.csv), fine-tuned (checkpoints/*_main.pt;
   finetune_aug when the checkpoint exists). Eye score = mean over the visible eye crops.
4. Output, team format, one file per task x method x variant:
     preds/<task>_<method>_testvid.csv      all labelled frames; a frame where the part was not found counts as
                                            "no alarm" (score -1): what a deployed system would do
     preds/<task>_<method>_testvidface.csv  only frames where the eye / mouth crop exists (same frames for every
                                            method): how well each method reads a face it can see
   Each file starts with that method's main-split val rows (subset=val), so evaluate.py picks the cutoff on the
   val people, as for every other result, and reports on the video rows (subset=test). Nothing is tuned on the
   videos.
5. Also results/test_video_scores.csv: every method's score for EVERY frame (label empty where unlabelled), the
   continuous stream that scripts/temporal_test_videos.py combines over time.
"""
import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import DATA_INDEX, FRAMES, ROOT
from cropper import _get_landmarker
from detect_video import crop_parts
from eye_finetune import CKPT_DIR, build_model, make_transforms
from eye_frozen import PRED_DIR, extract_features, make_models
from eye_frozen import load_or_extract as eye_features
from face_metrics import ear, mar
from mouth_frozen import load_or_extract as mouth_features

STEP_S = 0.1
CROP_DIR = FRAMES / "test_crops"
ALL_SCORES = ROOT / "results" / "test_video_scores.csv"
POS = {"eye": ("closed", "open"), "mouth": ("yawn", "no_yawn")}


def read_labels(path, durations):
    warnings.filterwarnings("ignore", message="Data Validation extension")
    lab = pd.read_excel(path, sheet_name="labels") if str(path).endswith(".xlsx") else pd.read_csv(path)
    lab = lab.dropna(subset=["video", "start_sec", "end_sec"])[["video", "start_sec", "end_sec", "eye_label",
                                                                "mouth_label"]]
    for v, g in lab.groupby("video"):
        g = g.sort_values("start_sec")
        dur = durations.get(v)
        if dur is None:
            print(f"  WARNING labels: {v} is not in the video folder")
            continue
        if g.start_sec.iloc[0] > 0:
            print(f"  WARNING labels: {v} starts at {g.start_sec.iloc[0]} s (0-{g.start_sec.iloc[0]} s unlabelled)")
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if b.start_sec != a.end_sec:
                print(f"  WARNING labels: {v} {'gap' if b.start_sec > a.end_sec else 'overlap'} "
                      f"{a.end_sec}-{b.start_sec} s")
        if g.end_sec.max() > dur + 0.05:
            print(f"  WARNING labels: {v} ends at {g.end_sec.max()} s but the video is {dur:.2f} s")
        elif g.end_sec.max() < dur - 0.1:
            print(f"  WARNING labels: {v} labelled only up to {g.end_sec.max()} s of {dur:.2f} s")
    for v in sorted(set(durations) - set(lab.video)):
        print(f"  WARNING labels: {v} has no labels")
    return lab


def label_at(lab, video, t, col):
    g = lab[(lab.video == video) & (lab.start_sec <= t + 1e-9) & (t < lab.end_sec - 1e-9)]
    v = g[col].dropna()
    return v.iloc[0] if len(v) else ""


def crop_videos(videos, recrop):
    table = CROP_DIR / "index.csv"
    if table.exists() and not recrop:
        print(f"crops: reusing {table.relative_to(ROOT)} (--recrop to redo)")
        return pd.read_csv(table, keep_default_na=False)
    _get_landmarker()            # fail loudly if MediaPipe is broken (the cropper hides errors as "no face")
    rows = []
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = CROP_DIR / video.stem
        out.mkdir(parents=True, exist_ok=True)
        k = 0
        while k * STEP_S < n / fps:
            t = round(k * STEP_S, 1)
            idx = min(round(t * fps), n - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            got = crop_parts(frame)
            r = dict(video=video.name, time_s=t, frame_idx=idx, face=int(got is not None), eye_paths="",
                     mouth_path="", ear=np.nan, mar=np.nan)
            if got:
                eyes, mouth, lm = got
                r.update(ear=ear(lm), mar=mar(lm))
                paths = []
                for i, e in enumerate(eyes):
                    p = out / f"{t:05.1f}_eye{i}.png"
                    cv2.imwrite(str(p), e)
                    paths.append(str(p.relative_to(ROOT)))
                r["eye_paths"] = ";".join(paths)
                if mouth is not None:
                    p = out / f"{t:05.1f}_mouth.png"
                    cv2.imwrite(str(p), mouth)
                    r["mouth_path"] = str(p.relative_to(ROOT))
            rows.append(r)
            k += 1
        cap.release()
        print(f"  {video.name}: {k} frames, face found {np.mean([r['face'] for r in rows[-k:]]):.0%}")
    df = pd.DataFrame(rows)
    df.to_csv(table, index=False)
    return pd.read_csv(table, keep_default_na=False)


def finetune_scores(part, method, paths, ckpt=None):
    """P(positive) per crop path, loaded exactly like training (PIL RGB -> eval transform)."""
    import torch
    from PIL import Image
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available()
                          else "cpu")
    model, w = build_model(device)
    model.load_state_dict(torch.load(CKPT_DIR / (ckpt or f"{part}_{method}_main.pt"), map_location=device, weights_only=True))
    model.eval()
    tf = make_transforms(w, augment=False)[1]
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 64]])
            out.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy())
    return dict(zip(paths, np.concatenate(out)))


def frozen_scores(part, paths):
    """Refit LR / RF on the main split's train crops (as in *_frozen.py) and score the test crops."""
    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    d = idx[idx.part == part].reset_index(drop=True)
    d["label"] = (d.cls == POS[part][0]).astype(int)
    X = (eye_features if part == "eye" else mouth_features)(d, 0)
    tr = d.subset.eq("train").values
    Xt = extract_features(paths)
    res = {}
    for name, m in make_models().items():
        m.fit(X[tr], d.label[tr].values)
        res[name] = dict(zip(paths, m.predict_proba(Xt)[:, 1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "stats" / "test_video_labels_.xlsx"))
    ap.add_argument("--videos", default=str(ROOT / "raw" / "test_set"))
    ap.add_argument("--recrop", action="store_true")
    a = ap.parse_args()

    videos = sorted((Path(a.videos) if Path(a.videos).is_absolute() else ROOT / a.videos).glob("*.mp4"))
    durations = {}
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        durations[v.name] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    lab_path = Path(a.labels) if Path(a.labels).is_absolute() else ROOT / a.labels
    print(f"labels: {lab_path}")
    lab = read_labels(lab_path, durations)
    fr = crop_videos(videos, a.recrop)
    fr["eye_label"] = [label_at(lab, v, t, "eye_label") for v, t in zip(fr.video, fr.time_s)]
    fr["mouth_label"] = [label_at(lab, v, t, "mouth_label") for v, t in zip(fr.video, fr.time_s)]
    fr["frame_path"] = "raw/test_set/" + fr.video + "@" + fr.time_s.map("{:.1f}s".format)
    fr["person_id"] = fr.video.str.replace(".mp4", "", regex=False)

    all_scores = []
    for part in ("eye", "mouth"):
        pos, neg = POS[part]
        a = fr.copy()                                     # every frame, labelled or not (for temporal_test_videos)
        a["label"] = a[f"{part}_label"].map({pos: 1, neg: 0})
        a["crops"] = a.eye_paths.str.split(";") if part == "eye" else a.mouth_path.map(lambda p: [p])
        a["crops"] = a.crops.map(lambda c: [p for p in c if p])
        seen_all = a.crops.map(len) > 0
        paths = sorted({p for c in a.crops for p in c})
        lab = a.label.notna().values
        d, seen = a[lab].copy(), seen_all[lab]
        d["label"] = d.label.astype(int)
        print(f"\n{part}: {len(d)} labelled frames ({int(d.label.sum())} {pos}), crop found in {int(seen.sum())}")

        crop_score = frozen_scores(part, paths)
        for m in ("finetune", "finetune_aug"):
            if (CKPT_DIR / f"{part}_{m}_main.pt").exists():
                crop_score[m] = finetune_scores(part, m, paths)
            else:
                print(f"  {part}_{m}: no checkpoint, skipped")
        scores = {m: a.crops.map(lambda c, s=s: float(np.mean([s[p] for p in c])) if c else -1.0)
                  for m, s in crop_score.items()}
        g = pd.to_numeric(a.ear if part == "eye" else a.mar, errors="coerce")
        scores["ear_mar"] = 1 - g if part == "eye" else g
        scores["ear_mar"] = scores["ear_mar"].where(seen_all, -1.0)  # same frames as the CNN: part must be visible
        all_scores.append(a[["video", "time_s"]].assign(part=part, label=a.label, **scores))

        for m, s in scores.items():
            val = pd.read_csv(PRED_DIR / f"{part}_{m}_main.csv")
            val = val[val.subset == "val"]
            test = d.assign(subset="test", score=s[lab])[["frame_path", "person_id", "subset", "label", "score"]]
            for name, rows in (("testvid", test), ("testvidface", test[seen.values])):
                pd.concat([val, rows], ignore_index=True).to_csv(PRED_DIR / f"{part}_{m}_{name}.csv", index=False,
                                                                 float_format="%.6f")
        print(f"  -> preds/{part}_<method>_testvid.csv / _testvidface.csv for {sorted(scores)}")
    pd.concat(all_scores).to_csv(ALL_SCORES, index=False, float_format="%.6f")
    print(f"\nall frames (labelled or not) -> {ALL_SCORES.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
