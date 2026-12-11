"""Contact sheet of eye crops a model got right and wrong, for the report and the video.

    python scripts/eye_examples.py                                # finetune_aug, main, all val people
    python scripts/eye_examples.py --person dmd_gE_29             # one person (gE_29 wears glasses)
    python scripts/eye_examples.py --method finetune --person dmd_gE_29

Four rows: closed eyes caught, open eyes correct, closed eyes MISSED, FALSE ALARMS. Each tile is one frame
(left + right eye crop) with its score P(closed). Frames are picked at random within each row, so the sheet
is not cherry-picked. The threshold is the best-F1 threshold on ALL val frames, as in the results table.
Only frames still in data/index.csv are used. Saves stats/eye_examples_<method>_<fold>[_<person>].jpg.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import DATA_INDEX, ROOT, STATS
from eye_finetune import val_metrics
from eye_frozen import POS, SEED, rel

EYE, GAP, HEAD = 112, 6, 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="finetune_aug")
    ap.add_argument("--fold", default="main")
    ap.add_argument("--person", default="", help="e.g. dmd_gE_29 (default: everyone in val)")
    ap.add_argument("--n", type=int, default=6, help="frames per row")
    args = ap.parse_args()

    idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
    eye = idx[idx.part == "eye"]
    pred = pd.read_csv(ROOT / "preds" / f"eye_{args.method}_{args.fold}.csv")
    label = (eye.drop_duplicates("frame_path").set_index("frame_path").cls == POS).astype(int)
    d = pred[(pred.subset == "val") & pred.frame_path.isin(label.index)].copy()
    d["label"] = d.frame_path.map(label)                       # always the current label
    _, _, thr = val_metrics(d)
    if args.person:
        d = d[d.person_id == args.person]
        if d.empty:
            raise SystemExit(f"no val frames for {args.person}")
    hit = d.score >= thr
    rows = [("closed, caught", d[hit & (d.label == 1)]), ("open, correct", d[~hit & (d.label == 0)]),
            ("closed, MISSED", d[~hit & (d.label == 1)]), ("open, FALSE ALARM", d[hit & (d.label == 0)])]

    crops = eye.sort_values("path").groupby("frame_path").path.apply(list)
    tw, rh = 2 * EYE + GAP, HEAD + EYE + 16 + GAP
    sheet = Image.new("RGB", (args.n * (tw + GAP) + GAP, len(rows) * rh + HEAD), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((GAP, 5), f"{args.method} / {args.fold} / {args.person or 'all val people'}   "
                        f"threshold {thr:.3f}   {len(d)} frames", fill="black")
    for i, (name, g) in enumerate(rows):
        y = HEAD + i * rh
        draw.text((GAP, y + 5), f"{name}: {len(g)} frames", fill="black")
        print(f"  {name}: {len(g)}")
        for k, r in enumerate(g.sample(min(args.n, len(g)), random_state=SEED).itertuples()):
            x = GAP + k * (tw + GAP)
            for j, p in enumerate(crops[r.frame_path][:2]):
                sheet.paste(Image.open(ROOT / p).convert("RGB").resize((EYE, EYE)), (x + j * EYE, y + HEAD))
            draw.text((x, y + HEAD + EYE + 2), f"{r.person_id}  P(closed)={r.score:.2f}", fill="black")
    out = STATS / f"eye_examples_{args.method}_{args.fold}{'_' + args.person if args.person else ''}.jpg"
    sheet.save(out, quality=88)
    print(f"saved {rel(out)}")


if __name__ == "__main__":
    main()
