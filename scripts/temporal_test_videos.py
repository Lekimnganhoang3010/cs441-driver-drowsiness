"""Combine frame predictions over time on the labelled test videos: does it help, and does the alarm catch events?

    python scripts/score_test_videos.py --labels stats/test_video_labels_.xlsx   # frame scores (all frames)
    python evaluate.py                                                           # val cutoffs (comparison.csv)
    python scripts/temporal_test_videos.py

Input: results/test_video_scores.csv (every method's score for every 0.1 s frame; -1 = part not found) and each
method's val cutoff from results/comparison.csv. Nothing is tuned on the videos. Two ways of combining over time:

1. Smoothing (frame level). Score = mean of the scores seen in the last --smooth seconds (causal, as a live system
   would do; frames where the part was not found are skipped), then the same val cutoff. Compared with the raw
   frame F1 on the same frames (labelled frames where the part was found = the *_testvidface rows).
2. Duration rule (event level), the demo's rule (detect_video.Rules): alarm while closed / yawn has lasted
   >= --min-s seconds, a gap up to GAP_S = 0.25 s does not break the run; the part not found = not closed / no yawn.
   - Real event: a run of labelled closed / yawn frames (gaps up to GAP_S) covering >= --min-s.
   - Caught: an alarm frame between the event start and --late seconds after its end; delay = first alarm - start.
   - False alarm: an alarm episode (consecutive alarm frames) with no labelled closed / yawn frame within --late
     seconds and at least one labelled open / no_yawn frame. Episodes only over unlabelled frames are not counted.
   Shorter positive runs (e.g. blinks) are not events, and an alarm on them is not a false alarm.
PERCLOS is not scored: its window (60 s) is longer than every clip (9-29 s).

Writes results/temporal.csv (one row per task x method) and results/temporal_events.csv (one row per event).
"""
import argparse

import numpy as np
import pandas as pd

from config import ROOT
from detect_video import GAP_S

POS = {"eye": "closed", "mouth": "yawn"}
EPS = 1e-6
STEP_S = 0.1          # frame spacing in test_video_scores.csv


def prf(y, s, th):
    """Precision, recall, F1 of score >= th (as in evaluate.py)."""
    p = s >= th
    tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)


def smooth(t, s, win):
    """Causal mean of the valid scores (>= 0) in (t - win, t]; -1 when there is none."""
    out = np.full(len(s), -1.0)
    for i in range(len(s)):
        w = s[(t > t[i] - win + EPS) & (t <= t[i] + EPS) & (s >= 0)]
        if len(w):
            out[i] = w.mean()
    return out


def alarm(t, on, min_s):
    """detect_video.Rules._run on a stream: alarm while the current run of `on` frames has lasted >= min_s."""
    start = last = None
    out = np.zeros(len(t), bool)
    for i, (ti, o) in enumerate(zip(t, on)):
        if o:
            if start is None or ti - last > GAP_S:
                start = ti
            last = ti
        out[i] = start is not None and ti - last <= GAP_S and last - start >= min_s - EPS
    return out


def runs(t, mask, gap):
    """(start, end) of runs of True frames, a gap up to `gap` s allowed inside a run."""
    tt = t[mask]
    if not len(tt):
        return []
    cut = np.where(np.diff(tt) > gap + EPS)[0]
    return list(zip(tt[np.r_[0, cut + 1]], tt[np.r_[cut, len(tt) - 1]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth", type=float, default=0.5, help="smoothing window, seconds")
    ap.add_argument("--min-s", type=float, default=1.0, help="duration rule: closed / yawn for at least this long")
    ap.add_argument("--late", type=float, default=0.5, help="matching tolerance around events, seconds")
    a = ap.parse_args()

    sc = pd.read_csv(ROOT / "results" / "test_video_scores.csv")
    cut = pd.read_csv(ROOT / "results" / "comparison.csv").set_index("model").threshold
    summary, events = [], []
    for part in ("eye", "mouth"):
        d = sc[sc.part == part].sort_values(["video", "time_s"])
        methods = [m for m in ("ear_mar", "frozen_lr", "frozen_rf", "finetune", "finetune_aug") if d[m].notna().any()]
        for m in methods:
            th = cut[f"{part}_{m}_testvid"]
            raw_l, sm_l, n_ev, fa, neg_s, rows = [], [], 0, 0, 0.0, []
            for video, g in d.groupby("video"):
                t, s, y = g.time_s.to_numpy(), g[m].to_numpy(), g.label.to_numpy()
                sm = smooth(t, s, a.smooth)
                keep = ~np.isnan(y) & (s >= 0)                  # labelled + part found (= testvidface frames)
                raw_l.append(pd.DataFrame(dict(label=y[keep], score=s[keep])))
                sm_l.append(pd.DataFrame(dict(label=y[keep], score=sm[keep])))

                al = alarm(t, s >= th, a.min_s)
                pos, neg = y == 1, y == 0
                neg_s += neg.sum() * STEP_S
                for s0, s1 in runs(t, pos, GAP_S):
                    if s1 - s0 + STEP_S < a.min_s - EPS:         # time covered by the run
                        continue
                    hit = al & (t >= s0 - EPS) & (t <= s1 + a.late + EPS)
                    rows.append(dict(task=part, method=m, video=video, start_s=s0, end_s=s1,
                                     caught=int(hit.any()), delay_s=round(t[hit][0] - s0, 1) if hit.any() else np.nan))
                for e0, e1 in runs(t, al, STEP_S):
                    near = (t >= e0 - a.late - EPS) & (t <= e1 + a.late + EPS)
                    ep = (t >= e0 - EPS) & (t <= e1 + EPS)
                    fa += int(not pos[near].any() and neg[ep].any())
            ev = pd.DataFrame(rows)
            events.append(ev)
            r, q = pd.concat(raw_l), pd.concat(sm_l)
            raw, sm = prf(r.label.to_numpy(), r.score.to_numpy(), th), prf(q.label.to_numpy(), q.score.to_numpy(), th)
            summary.append(dict(
                task=part, method=m, cutoff=th,
                frame_f1=raw[2], smoothed_f1=sm[2], smoothed_precision=sm[0], smoothed_recall=sm[1],
                events=len(ev), caught=int(ev.caught.sum()) if len(ev) else 0,
                median_delay_s=ev.delay_s.median() if len(ev) else np.nan,
                false_alarms=fa, fa_per_min=fa / (neg_s / 60) if neg_s else np.nan))
    out = pd.DataFrame(summary)
    out.to_csv(ROOT / "results" / "temporal.csv", index=False, float_format="%.4f")
    pd.concat(events).to_csv(ROOT / "results" / "temporal_events.csv", index=False)
    print(f"smoothing {a.smooth} s (causal), duration rule >= {a.min_s} s, gap {GAP_S} s, tolerance {a.late} s")
    print(out.round(3).to_string(index=False))
    print("-> results/temporal.csv, results/temporal_events.csv")


if __name__ == "__main__":
    main()
