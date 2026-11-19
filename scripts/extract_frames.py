"""Extract 1-in-N frames from a video and add them to frames/manifest.csv.

For sources that give VIDEO-level labels (NTHU-DDD, YawDD). D3S does not need this (see index_d3s.py).

Example (a YawDD yawning clip):
    python scripts/extract_frames.py --video raw/yawdd/12-MaleGlasses-Yawning.avi \
        --source yawdd --person-id yawdd_12 --raw-label Yawning \
        --mouth-label yawn --glasses 1 --step 5

Example (an NTHU night clip):
    python scripts/extract_frames.py --video raw/nthu/005/night/sleepyCombination.avi \
        --source nthu --person-id nthu_005 --raw-label sleepyCombination \
        --is-ir 1 --lighting night --step 5
    (NTHU also ships per-frame label .txt files -- write a small index_nthu.py for those when it arrives.)
"""
import argparse
from pathlib import Path

import cv2

from config import FRAMES, ROOT
from manifest_utils import replace_prefix_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--person-id", required=True, help="prefix with source, e.g. yawdd_12")
    ap.add_argument("--raw-label", required=True)
    ap.add_argument("--eye-label", default="", choices=["", "closed", "open"])
    ap.add_argument("--mouth-label", default="", choices=["", "yawn", "no_yawn"])
    ap.add_argument("--is-ir", type=int, default=0)
    ap.add_argument("--glasses", default="")
    ap.add_argument("--lighting", default="day")
    ap.add_argument("--step", type=int, default=5, help="keep 1 in every N frames")
    args = ap.parse_args()

    video = ROOT / args.video if not args.video.startswith("/") else args.video
    out_dir = FRAMES / args.source / args.person_id / Path(args.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.step == 0:
            out = out_dir / f"{idx:06d}.jpg"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(dict(
                person_id=args.person_id, source=args.source,
                frame_path=str(out.relative_to(ROOT)), frame_idx=idx,
                raw_label=args.raw_label, label_level="video",
                eye_label=args.eye_label, mouth_label=args.mouth_label,
                is_ir=args.is_ir, glasses=args.glasses, lighting=args.lighting,
            ))
        idx += 1
    cap.release()

    # re-running on the same video replaces its rows; everything else is kept
    replace_prefix_rows(rows, str(out_dir.relative_to(ROOT)) + "/")
    print(f"{video}: {idx} frames read, {len(rows)} saved to {out_dir}")


if __name__ == "__main__":
    main()
