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
