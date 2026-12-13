"""Plain picture sheets for labelling the test videos (stats/test_video_labels_.xlsx).

    python scripts/make_label_sheets.py                       # every .mp4 in raw/test_set/
    python scripts/make_label_sheets.py --videos raw/test_set/05_man_eyes_closing_day.mp4

One image per video: a frame every 0.1 s (the rate the models are scored at), 10 per row (= 1 s per row), each
zoomed on the face and stamped with its time. NO model output (no scores, boxes or alerts), so the labeller is not
pushed towards any method. The zoom only uses MediaPipe's face position; if no face is found the previous zoom
is kept (full frame before the first face). Writes results/label_sheets/<video stem>.jpg.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from config import ROOT
from cropper import _find_landmarks

OUT = ROOT / "results" / "label_sheets"
STEP_S, PER_ROW, TILE = 0.1, 10, 150


def face_tile(frame, box):
    if box is None:
        return cv2.resize(frame, (TILE, int(TILE * frame.shape[0] / frame.shape[1])))
    cx, cy, half = box
    pad = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(pad[cy:cy + 2 * half, cx:cx + 2 * half], (TILE, TILE))


def sheet(video):
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not fps:
        raise SystemExit(f"cannot read {video}")
    dur = n / fps
    tiles, box, k = [], None, 0
    while k * STEP_S < dur:
        t = k * STEP_S
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(round(t * fps), n - 1))
        ok, frame = cap.read()
        if not ok:
            break
        lm = _find_landmarks(frame)
        if lm is not None:
            (x0, y0), (x1, y1) = lm.min(0), lm.max(0)
            box = (int((x0 + x1) / 2), int((y0 + y1) / 2), int(max(x1 - x0, y1 - y0) * 0.75))
        tile = face_tile(frame, box)
        if tile.shape[0] != TILE:                       # full-frame tile before the first face: pad to square
            tile = cv2.copyMakeBorder(tile, 0, TILE - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0)
        cv2.rectangle(tile, (0, 0), (52, 18), (0, 0, 0), -1)
        cv2.putText(tile, f"{t:.1f}s", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if lm is None:
            cv2.putText(tile, "no face", (3, TILE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        tiles.append(cv2.copyMakeBorder(tile, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        k += 1
    cap.release()
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % PER_ROW)
    grid = np.vstack([np.hstack(tiles[i:i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)])
    head = np.full((40, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{video.name}   duration {dur:.2f} s   one frame every {STEP_S} s, 1 s per row",
                (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{video.stem}.jpg"
    cv2.imwrite(str(out), np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{out.relative_to(ROOT)}: {k} frames, {dur:.2f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=[str(ROOT / "raw" / "test_set")])
    a = ap.parse_args()
    for v in map(Path, a.videos):
        v = v if v.is_absolute() else ROOT / v
        for video in (sorted(v.glob("*.mp4")) if v.is_dir() else [v]):
            sheet(video)


if __name__ == "__main__":
    main()
