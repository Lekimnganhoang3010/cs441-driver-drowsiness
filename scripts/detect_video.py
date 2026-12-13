import argparse
import re
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import DATA_INDEX, ROOT
from cropper import (EYE_SCALE, LEFT_EYE, MOUTH, MOUTH_SCALE, RIGHT_EYE, _find_landmarks, _get_landmarker,
                     _region_ok, _square_crop)
from eye_finetune import CKPT_DIR, PRED_DIR, build_model, make_transforms, val_metrics
from face_metrics import ear as compute_ear, mar as compute_mar

OUT_DIR = ROOT / "results" / "demo"
GAP_S = 0.25          # a run of closed / yawn frames survives a gap this long
PERCLOS_MIN_S = 10    # seconds of seen eyes before PERCLOS can fire


def cutoffs(eye_model, mouth_model):
    """Per-frame cutoffs, all picked on the val people (best F1)."""
    t = {}
    for part, m in (("eye", eye_model), ("mouth", mouth_model)):
        p = pd.read_csv(PRED_DIR / f"{part}_{m}_main.csv")
        t[part] = val_metrics(p[p.subset == "val"])[2]
    idx = pd.read_csv(DATA_INDEX, usecols=["frame_path", "part", "subset", "cls", "ear", "mar"])
    v = idx[idx.subset == "val"].drop_duplicates(["frame_path", "part"])
    e, m = v[v.part == "eye"], v[v.part == "mouth"]
    t["ear"] = -val_metrics(pd.DataFrame(dict(label=(e.cls == "closed").astype(int), score=-e.ear)))[2]
    t["mar"] = val_metrics(pd.DataFrame(dict(label=(m.cls == "yawn").astype(int), score=m.mar)))[2]
    return t   # closed if p_closed >= eye or EAR <= ear; yawn if p_yawn >= mouth or MAR >= mar


def crop_parts(frame):
    """Same crops as cropper.crop_face, but a turned head is kept: crop_face drops the whole face when the far
    eye is too small (< MIN_REGION_PX), here only that eye is skipped. -> (eyes list, mouth or None, landmarks)"""
    lm = _find_landmarks(frame)
    if lm is None:
        return None
    h, w = frame.shape[:2]
    eyes = [_square_crop(frame, lm[ids], EYE_SCALE) for ids in (LEFT_EYE, RIGHT_EYE) if _region_ok(lm[ids], w, h)]
    eyes = [e for e in eyes if e is not None]
    mouth = _square_crop(frame, lm[MOUTH], MOUTH_SCALE) if _region_ok(lm[MOUTH], w, h) else None
    return (eyes, mouth, lm) if eyes or mouth is not None else None


class Rules:
    """Causal drowsiness rules on a stream of (time, face found, closed, yawn)."""
    def __init__(self, a):
        self.a, self.runs, self.hist = a, {"closed": [None, None], "yawn": [None, None]}, deque()

    def _run(self, key, on, t):
        start, last = self.runs[key]
        if on:
            if start is None or t - last > GAP_S:
                start = t
            last = t
        self.runs[key] = [start, last]
        return last - start if start is not None and t - last <= GAP_S else 0.0

    def update(self, t, eye_seen, closed, yawn):
        """closed / yawn are already False when that part was not seen."""
        closed_s, yawn_s = self._run("closed", closed, t), self._run("yawn", yawn, t)
        if eye_seen:
            self.hist.append((t, closed))
        while self.hist and t - self.hist[0][0] > self.a.perclos_window:
            self.hist.popleft()
        perclos = float(np.mean([c for _, c in self.hist])) if self.hist else 0.0
        why = []
        if closed_s >= self.a.closed_s:
            why.append(f"eyes closed {closed_s:.1f} s")
        # PERCLOS only with the eyes visible now and >= PERCLOS_MIN_S seconds of seen eyes in the window
        if eye_seen and len(self.hist) >= PERCLOS_MIN_S * self.a.fps and perclos >= self.a.perclos:
            why.append(f"PERCLOS {perclos:.0%}")
        if yawn_s >= self.a.yawn_s:
            why.append(f"yawn {yawn_s:.1f} s")
        return dict(closed_s=round(closed_s, 2), yawn_s=round(yawn_s, 2), perclos=round(perclos, 3),
                    drowsy=int(bool(why)), reason="; ".join(why))


class Scorer:
    def __init__(self, a):
        import torch
        self.torch = torch
        self.device = torch.device("mps" if torch.backends.mps.is_available()
                                   else "cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        for part, m in (("eye", a.eye_model), ("mouth", a.mouth_model)):
            model, w = build_model(self.device)
            model.load_state_dict(torch.load(CKPT_DIR / f"{part}_{m}_main.pt", map_location=self.device,
                                             weights_only=True))
            self.models[part] = model.eval()
        self.tf = make_transforms(w, augment=False)[1]

    def __call__(self, part, crops_bgr):
        """Mean P(positive) over the crops. Crops are BGR (OpenCV); training read the PNGs as RGB."""
        from PIL import Image
        x = self.torch.stack([self.tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr])
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.models[part](x.to(self.device))).mean())


def draw(img, lm, r, a):
    h, w = img.shape[:2]
    s = max(1.0, w / 1280)
    if lm is not None:
        for ids, col in ((None, (255, 255, 255)), (LEFT_EYE, (0, 200, 255)), (RIGHT_EYE, (0, 200, 255)),
                         (MOUTH, (255, 200, 0))):
            p = lm if ids is None else lm[ids]
            (x0, y0), (x1, y1) = p.min(0).astype(int), p.max(0).astype(int)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, max(1, int(2 * s)))
        lines = [f"eyes closed {r['p_closed']:.2f}   yawn {r['p_yawn']:.2f}",
                 f"closed {r['closed_s']:.1f} s   PERCLOS {r['perclos']:.0%}   yawn {r['yawn_s']:.1f} s"]
    else:
        lines = ["no face"]
    for i, text in enumerate(lines):
        cv2.putText(img, text, (int(10 * s), int((30 + 30 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                    (0, 255, 0), max(1, int(2 * s)))
    if r["drowsy"]:
        cv2.rectangle(img, (0, h - int(60 * s)), (w, h), (0, 0, 255), -1)
        cv2.putText(img, "DROWSY: " + r["reason"], (int(10 * s), h - int(20 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 * s, (255, 255, 255), max(1, int(2 * s)))


def events(df, prefix, method, step_s):
    """Contiguous drowsy frames -> one row per period."""
    d = df[f"{prefix}drowsy"].to_numpy()
    rows, i = [], 0
    while i < len(d):
        if d[i]:
            j = i
            while j + 1 < len(d) and d[j + 1]:
                j += 1
            seg = df.iloc[i:j + 1]
            why = sorted({re.sub(r" [\d.]+( s|%)$", "", w) for r in seg[f"{prefix}reason"] for w in r.split("; ")})
            rows.append(dict(method=method, start_s=seg.time_s.iloc[0], end_s=round(seg.time_s.iloc[-1] + step_s, 2),
                             length_s=round(seg.time_s.iloc[-1] + step_s - seg.time_s.iloc[0], 2),
                             reason=", ".join(why)))
            i = j + 1
        else:
            i += 1
    return rows


def timeline(df, cut, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = df.time_s.to_numpy()
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for a_, col, c, name in ((ax[0], "p_closed", cut["eye"], "P(eyes closed)"),
                             (ax[1], "p_yawn", cut["mouth"], "P(yawn)"), (ax[2], "perclos", None, "PERCLOS")):
        a_.plot(t, df[col], lw=1)
        if c is not None:
            a_.axhline(c, ls="--", c="k", lw=0.8, label=f"cutoff {c:.2f}")
            a_.legend(loc="upper right", fontsize=8)
        a_.fill_between(t, 0, 1, where=df.drowsy.eq(1), color="red", alpha=0.2, step="post", lw=0)
        a_.fill_between(t, 0, 1, where=df.face.eq(0), color="grey", alpha=0.3, step="post", lw=0)
        a_.set_ylim(0, 1)
        a_.set_ylabel(name)
    ax[2].set_xlabel("time (s)   red = DROWSY (CNN), grey = no face")
    fig.suptitle(out.parent.name)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def open_writer(path, fps, size):
    for codec in ("avc1", "mp4v"):     # avc1 (H.264) plays everywhere; mp4v as fallback
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise SystemExit(f"cannot write {path}")


def run(video, a, scorer, cut):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps or fps <= 0:
        raise SystemExit(f"cannot read {video} (or no fps in the file)")
    every = max(1, round(fps / a.fps))
    out = OUT_DIR / video.stem
    out.mkdir(parents=True, exist_ok=True)
    writer = None
    cnn, base = Rules(a), Rules(a)
    rows, lm, r, idx = [], None, None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == 0:
            t = idx / fps
            got = crop_parts(frame)
            r = dict(video=video.name, frame_idx=idx, fps=round(fps, 4), time_s=round(t, 3), face=int(got is not None),
                     n_eyes=0, p_closed=np.nan, p_yawn=np.nan, ear=np.nan, mar=np.nan)
            lm = None
            if got:
                eyes, mouth, lm = got
                r.update(n_eyes=len(eyes), ear=compute_ear(lm), mar=compute_mar(lm))
                if eyes:
                    r["p_closed"] = scorer("eye", eyes)
                if mouth is not None:
                    r["p_yawn"] = scorer("mouth", [mouth])
            eye_seen = r["n_eyes"] > 0     # NaN comparisons below are False: an unseen part is never closed / yawn
            r.update(closed=int(r["p_closed"] >= cut["eye"]), yawn=int(r["p_yawn"] >= cut["mouth"]))
            r.update(cnn.update(t, eye_seen, r["closed"], r["yawn"]))
            b = dict(closed=int(r["ear"] <= cut["ear"]), yawn=int(r["mar"] >= cut["mar"]))
            b.update(base.update(t, bool(got), b["closed"], b["yawn"]))
            r.update({f"ear_mar_{k}": v for k, v in b.items()})
            rows.append(r)
        if a.save_video:
            if writer is None:
                writer = open_writer(out / "annotated.mp4", fps, (frame.shape[1], frame.shape[0]))
            draw(frame, lm, r, a)
            writer.write(frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    if not rows:
        raise SystemExit(f"{video}: no frames read")

    df = pd.DataFrame(rows)
    df.round(4).to_csv(out / "frames.csv", index=False)
    ev = events(df, "", "cnn", every / fps) + events(df, "ear_mar_", "ear_mar", every / fps)
    pd.DataFrame(ev, columns=["method", "start_s", "end_s", "length_s", "reason"]).to_csv(out / "events.csv", index=False)
    timeline(df, cut, out / "timeline.png")
    n_cnn = sum(e["method"] == "cnn" for e in ev)
    print(f"{video.name}: {idx / fps:.1f} s, {len(df)} frames scored, face found {df.face.mean():.0%}, "
          f"{n_cnn} drowsy period(s) (EAR/MAR: {len(ev) - n_cnn}) -> {out.relative_to(ROOT)}/")
    for e in ev:
        if e["method"] == "cnn":
            print(f"    {e['start_s']:6.1f}-{e['end_s']:6.1f} s  {e['reason']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help=".mp4 file or a folder of them")
    ap.add_argument("--fps", type=float, default=10, help="frames scored per second of video")
    ap.add_argument("--eye-model", default="finetune", help="checkpoints/eye_<this>_main.pt")
    ap.add_argument("--mouth-model", default="finetune", help="checkpoints/mouth_<this>_main.pt")
    ap.add_argument("--closed-s", type=float, default=1.0)
    ap.add_argument("--yawn-s", type=float, default=1.0)
    ap.add_argument("--perclos", type=float, default=0.15)
    ap.add_argument("--perclos-window", type=float, default=60)
    ap.add_argument("--save-video", action="store_true", help="also write annotated.mp4")
    a = ap.parse_args()

    v = Path(a.video) if Path(a.video).is_absolute() else ROOT / a.video
    if not v.exists():
        raise SystemExit(f"not found: {v}  (a path with spaces needs quotes)")
    videos = sorted(v.glob("*.mp4")) if v.is_dir() else [v]
    if not videos:
        raise SystemExit(f"no .mp4 in {v}")
    cut = cutoffs(a.eye_model, a.mouth_model)
    print("cutoffs (val people): " + ", ".join(f"{k} {x:.3f}" for k, x in cut.items()))
    scorer = Scorer(a)
    _get_landmarker()   # cropper hides errors as "no face": load MediaPipe here so a broken install fails loudly
    for video in videos:
        run(video, a, scorer, cut)


if __name__ == "__main__":
    main()
