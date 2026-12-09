"""Crop every manifest frame and save into the agreed folder layout:

    data/eye/{train,val}/{closed,open}/<person>[_<video>]_<frame>_{L,R}.png
    data/mouth/{train,val}/{yawn,no_yawn}/<person>[_<video>]_<frame>.png

Also writes data/index.csv (one row per crop) and stats/crop_failures.csv (frames with no face).
index.csv includes `ear` and `mar`: EAR / MAR of the FULL frame the crop came from, computed from the
same MediaPipe landmarks used for cropping (see scripts/face_metrics.py). Every crop of a frame
(eye L, eye R, mouth) carries the same frame-level values.

Usage:
    python scripts/build_dataset.py                  # RGB crops (default)
    python scripts/build_dataset.py --grayscale      # gray -> 3 channels (matches IR footage)
    python scripts/build_dataset.py --limit 50       # quick test
    python scripts/build_dataset.py --overwrite      # rewrite crop images (needed when the cropper changes
                                                     # or when switching --grayscale on/off)
Landmarks (and EAR/MAR) are recomputed for every frame on every run; without --overwrite only the
missing crop images are written.
"""
import argparse

import cv2
import pandas as pd

from config import DATA, DATA_INDEX, ROOT, SPLITS_CSV, STATS
from face_metrics import ear as compute_ear, mar as compute_mar
from manifest_utils import load_manifest

try:
    from cropper import crop_face          # Person B's real cropper
    CROPPER = "cropper.py (Person B)"
except ImportError:
    from cropper_placeholder import crop_face
    CROPPER = "cropper_placeholder.py (temporary)"


def to_gray3(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grayscale", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    print(f"using cropper: {CROPPER}")

    man = load_manifest()
    splits = dict(pd.read_csv(SPLITS_CSV, dtype=str).values)
    missing = set(man.person_id) - set(splits)
    if missing:
        raise SystemExit(f"people missing from splits.csv (run make_splits.py): {sorted(missing)}")
    man = man[(man.eye_label != "") | (man.mouth_label != "")]
    if args.limit:
        man = man.sample(n=min(args.limit, len(man)), random_state=0)

    index, failures = [], []
    for i, r in enumerate(man.itertuples(index=False), 1):
        subset = splits[r.person_id]
        vid = f"_{r.video}" if getattr(r, "video", "") else ""
        name = f"{r.person_id}{vid}_{int(r.frame_idx):06d}"
        targets = []  # (part, cls, filename-suffix-list)
        if r.eye_label:
            targets.append(("eye", r.eye_label, [f"{name}_L.png", f"{name}_R.png"]))
        if r.mouth_label:
            targets.append(("mouth", r.mouth_label, [f"{name}.png"]))
        paths = [DATA / part / subset / cls / fn for part, cls, fns in targets for fn in fns]

        frame = cv2.imread(str(ROOT / r.frame_path))
        if frame is None:
            failures.append(dict(frame_path=r.frame_path, person_id=r.person_id, reason="unreadable"))
            continue
        out = crop_face(frame)
        if out is None:
            failures.append(dict(frame_path=r.frame_path, person_id=r.person_id, reason="no_face"))
            continue
        eyes, mouth, lm = out
        ear_v, mar_v = round(compute_ear(lm), 4), round(compute_mar(lm), 4)
        write = args.overwrite or not all(p.exists() for p in paths)

        for part, cls, fns in targets:
            crops = eyes if part == "eye" else [mouth]
            for k, fn in enumerate(fns):
                p = DATA / part / subset / cls / fn
                if write:
                    img = to_gray3(crops[k]) if args.grayscale else crops[k]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p), img)
                index.append(dict(
                    path=str(p.relative_to(ROOT)), frame_path=r.frame_path, part=part, subset=subset, cls=cls,
                    person_id=r.person_id, source=r.source, video=r.video, frame_idx=r.frame_idx,
                    raw_label=r.raw_label, label_level=r.label_level,
                    is_ir=r.is_ir, glasses=r.glasses, lighting=r.lighting,
                    grayscale=int(args.grayscale), ear=ear_v, mar=mar_v))
        if i % 100 == 0:
            print(f"  {i}/{len(man)} frames  ({len(failures)} failures)")

    DATA.mkdir(parents=True, exist_ok=True)
    STATS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(index).to_csv(DATA_INDEX, index=False)
    pd.DataFrame(failures, columns=["frame_path", "person_id", "reason"]).to_csv(
        STATS / "crop_failures.csv", index=False)
    n = len(man)
    print(f"\ndone: {n} frames -> {len(index)} crops; {len(failures)} failures "
          f"({100 * (n - len(failures)) / max(n, 1):.1f}% detection)")


if __name__ == "__main__":
    main()
