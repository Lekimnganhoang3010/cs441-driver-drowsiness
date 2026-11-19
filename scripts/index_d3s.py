"""Add D3S to frames/manifest.csv.

D3S ships its annotated frames as raw/d3s/D3SSubjectData/Sub{1,2,3}/{Eyeclose,Neutral,Yawn,Happy}/<frame#>.jpg.
The frame numbers are global indices into dataset.mp4 (identical to D3SVideoFrames/<frame#>.jpg),
so these are FRAME-level labels and need no extraction step.

Usage:
    python scripts/index_d3s.py            # keep every labeled frame
    python scripts/index_d3s.py --step 5   # keep 1 in 5 within each label folder (fewer near-duplicates)
"""
import argparse

from config import RAW, ROOT
from manifest_utils import write_source_rows

D3S_DIR = RAW / "d3s" / "D3SSubjectData"

# raw label -> (eye_label, mouth_label); "" means "don't use for that model"
LABEL_MAP = {
    "Eyeclose": ("closed", ""),       # mouth is neutral, but skip to keep negatives clean
    "Neutral":  ("open", "no_yawn"),
    "Happy":    ("open", "no_yawn"),  # smiling mouth = useful hard negative for yawn
    "Yawn":     ("", "yawn"),         # eyes often squint during a yawn -> not used for eyes
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1, help="keep every Nth frame per label folder")
    args = ap.parse_args()

    rows = []
    for sub_dir in sorted(D3S_DIR.glob("Sub*")):
        person = f"d3s_{sub_dir.name.lower()}"
        for label_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            raw = label_dir.name
            if raw not in LABEL_MAP:
                print(f"skip unknown label folder: {label_dir}")
                continue
            eye, mouth = LABEL_MAP[raw]
            frames = sorted(label_dir.glob("*.jpg"), key=lambda p: int(p.stem))
            for f in frames[:: args.step]:
                rows.append(dict(
                    person_id=person, source="d3s",
                    frame_path=str(f.relative_to(ROOT)), frame_idx=int(f.stem),
                    raw_label=raw, label_level="frame",
                    eye_label=eye, mouth_label=mouth,
                    is_ir=0, glasses=0, lighting="day",   # checked visually: daytime RGB, no glasses
                ))
    df = write_source_rows(rows, source="d3s")
    print(f"D3S: {len(rows)} frames indexed (step={args.step}); manifest now has {len(df)} rows")


if __name__ == "__main__":
    main()
