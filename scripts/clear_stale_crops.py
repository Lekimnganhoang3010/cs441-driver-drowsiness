"""Move crops that are no longer in data/index.csv out of data/eye and data/mouth.

build_dataset.py never deletes images, so when a label is dropped or changed the old crop stays in its
class folder, and ImageFolder would still train on it. Run this after build_dataset.py and BEFORE zipping
data/ for the team Drive. Nothing is deleted: files go to old_crops/ with the same folder layout.

    python scripts/clear_stale_crops.py            # dry run: only counts
    python scripts/clear_stale_crops.py --apply    # move them
"""
import argparse
from collections import Counter

import pandas as pd

from config import DATA, DATA_INDEX, ROOT

DEST = ROOT / "old_crops"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="move the files (default: only count them)")
    args = ap.parse_args()

    wanted = set(pd.read_csv(DATA_INDEX, usecols=["path"]).path)
    on_disk = {p.relative_to(ROOT).as_posix() for part in ("eye", "mouth") for p in (DATA / part).rglob("*.png")}
    stale, missing = sorted(on_disk - wanted), wanted - on_disk
    print(f"index: {len(wanted)} crops   on disk: {len(on_disk)}   stale: {len(stale)}   missing: {len(missing)}")
    for folder, n in sorted(Counter(p.rsplit("/", 1)[0] for p in stale).items()):
        print(f"  stale in {folder}: {n}")
    if missing:
        print("  missing crops: run build_dataset.py first")
    if len(stale) > len(on_disk) / 2:
        raise SystemExit("more than half of the crops look stale: is data/index.csv complete "
                         "(not a --limit test build)? Nothing moved.")
    if not args.apply:
        print("dry run: nothing moved (use --apply)")
        return
    for p in stale:
        dest = DEST / (ROOT / p).relative_to(DATA)
        dest.parent.mkdir(parents=True, exist_ok=True)
        (ROOT / p).replace(dest)
    print(f"moved {len(stale)} files to {DEST.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
