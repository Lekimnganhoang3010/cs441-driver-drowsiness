import argparse
from pathlib import Path

import cv2
import pandas as pd

from config import FRAMES, RAW, ROOT

OUT_DIR = FRAMES / "test"
TEST_MANIFEST = FRAMES / "test_manifest.csv"
COLS = ["video", "frame_idx", "fps", "time_s", "frame_path"]


def extract(video, step):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise SystemExit(f"{video}: no fps in the file, cannot map frames to time")
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_dir = OUT_DIR / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            out = out_dir / f"{idx:06d}.jpg"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(dict(video=video.name, frame_idx=idx, fps=round(fps, 4), time_s=round(idx / fps, 4),
                             frame_path=str(out.relative_to(ROOT))))
        idx += 1
    cap.release()
    note = "" if abs(idx - expected) <= 1 else f"  (file header says {expected} frames: check the video)"
    print(f"{video.name}: {idx} frames read, {fps:.2f} fps, {idx / fps:.1f} s, {len(rows)} saved{note}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=[str(RAW / "test_videos")],
                    help=".mp4 files or folders of them (default raw/test_videos/)")
    ap.add_argument("--step", type=int, default=1, help="keep 1 in every N frames (1 or 2 recommended)")
    a = ap.parse_args()

    videos = []
    for v in map(Path, a.videos):
        v = v if v.is_absolute() else ROOT / v
        videos += sorted(v.glob("*.mp4")) if v.is_dir() else [v]
    if not videos:
        raise SystemExit(f"no .mp4 found in {a.videos}")

    rows = [r for v in videos for r in extract(v, a.step)]
    old = pd.read_csv(TEST_MANIFEST) if TEST_MANIFEST.exists() else pd.DataFrame(columns=COLS)
    old = old[~old.video.isin({v.name for v in videos})]
    pd.concat([old, pd.DataFrame(rows, columns=COLS)], ignore_index=True).to_csv(TEST_MANIFEST, index=False)
    print(f"-> {TEST_MANIFEST.relative_to(ROOT)}: {len(rows)} rows from {len(videos)} video(s)")


if __name__ == "__main__":
    main()
