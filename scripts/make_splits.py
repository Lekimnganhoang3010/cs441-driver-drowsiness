"""Write splits.csv (person_id, subset) -- split by PERSON, never by frame.

Existing assignments are kept, so adding a new dataset later never moves people
who were already split (everyone's results stay comparable).

Usage:
    python scripts/make_splits.py --val d3s_sub3          # choose val people explicitly
    python scripts/make_splits.py --val-frac 0.25         # random by person for any NEW people
"""
import argparse
import random

import pandas as pd

from config import SPLITS_CSV
from manifest_utils import load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="*", default=[], help="person_ids forced into val")
    ap.add_argument("--val-frac", type=float, default=0.25, help="val share for new, unlisted people")
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--reset", action="store_true", help="ignore the existing splits.csv")
    args = ap.parse_args()

    people = sorted(load_manifest()["person_id"].unique())
    existing = {}
    if SPLITS_CSV.exists() and not args.reset:
        existing = dict(pd.read_csv(SPLITS_CSV, dtype=str).values)

    unknown = set(args.val) - set(people)
    if unknown:
        raise SystemExit(f"--val names not in manifest: {sorted(unknown)}")

    split = {p: s for p, s in existing.items() if p in people}
    for p in args.val:
        split[p] = "val"
    new = [p for p in people if p not in split]
    rng = random.Random(args.seed)
    rng.shuffle(new)
    n_val = round(len(new) * args.val_frac)
    for i, p in enumerate(new):
        split[p] = "val" if i < n_val else "train"

    df = pd.DataFrame(sorted(split.items()), columns=["person_id", "subset"])
    df.to_csv(SPLITS_CSV, index=False)
    print(df.to_string(index=False))
    print(f"\ntrain people: {(df.subset == 'train').sum()}   val people: {(df.subset == 'val').sum()}")


if __name__ == "__main__":
    main()
