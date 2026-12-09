"""Shared settings for the CS441 drowsiness project. Agreed on day one -- change only as a team."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
FRAMES = ROOT / "frames"
DATA = ROOT / "data"
STATS = ROOT / "stats"
DMD_ZIP = RAW / "_zips" / "dmd_Frames.zip"   # Person B's annotated DMD frames (not in git)
DMD_DIR = RAW / "dmd"                         # extracted (subsampled) DMD frames

MANIFEST = FRAMES / "manifest.csv"      # one row per (full) frame, all sources
SPLITS_CSV = ROOT / "splits.csv"        # person_id, subset
DATA_INDEX = DATA / "index.csv"         # one row per saved crop

CROP_SIZE = 224                         # MobileNetV3 input size
EYE_CLASSES = ("closed", "open")
MOUTH_CLASSES = ("yawn", "no_yawn")

MANIFEST_COLS = [
    "person_id",    # globally unique, prefixed by source: d3s_sub1, nthu_005 ...
    "source",       # d3s, nthu, yawdd, mrl ...
    "frame_path",   # relative to ROOT
    "frame_idx",
    "video",        # video id within a person (dmd: v1/v2); "" if the source has one video per person
    "raw_label",    # label exactly as the source gives it
    "label_level",  # "frame" or "video" (video-level labels need B's cleaning)
    "eye_label",    # closed / open / "" (= don't use for eye model)
    "mouth_label",  # yawn / no_yawn / ""
    "is_ir",        # 1 = infrared (NTHU night), 0 = RGB
    "glasses",      # 1 / 0 / "" unknown
    "lighting",     # day / night / dark
]
