"""Count images per class / person / condition and flag problems. Writes stats/stats.md.

Works before cropping (from frames/manifest.csv) and after (from data/index.csv).
    python scripts/dataset_stats.py
"""
import pandas as pd

from config import DATA_INDEX, SPLITS_CSV, STATS
from manifest_utils import load_manifest

IMBALANCE_RATIO = 0.5   # flag if minority class < 50% of majority
MIN_VAL = 100           # flag if a val class has fewer images than this


def long_form(man):
    """Manifest (one row per frame) -> one row per (frame, part)."""
    eye = man[man.eye_label != ""].assign(part="eye", cls=lambda d: d.eye_label)
    mouth = man[man.mouth_label != ""].assign(part="mouth", cls=lambda d: d.mouth_label)
    return pd.concat([eye, mouth], ignore_index=True)


def section(df, title, unit):
    out = [f"## {title}\n", f"Unit: {unit}\n"]
    out.append("### Per class and subset\n")
    out.append(pd.crosstab([df.part, df.cls], df.subset, margins=True, margins_name="total").to_markdown())
    out.append("\n### Per person\n")
    out.append(pd.crosstab([df.subset, df.person_id], [df.part, df.cls], margins=True,
                           margins_name="total").to_markdown())
    out.append("\n### Per condition\n")
    cond = df.assign(condition="ir=" + df.is_ir.astype(str) + ", glasses=" + df.glasses.astype(str)
                     + ", " + df.lighting.astype(str))
    out.append(pd.crosstab([df.part, df.cls], cond.condition).to_markdown())

    flags = []
    for (part, subset), g in df.groupby(["part", "subset"]):
        c = g.cls.value_counts()
        if len(c) < 2:
            flags.append(f"- **{part}/{subset}** has only class `{c.index[0]}`")
        elif c.min() / c.max() < IMBALANCE_RATIO:
            flags.append(f"- **{part}/{subset}** imbalanced: " + ", ".join(f"{k}={v}" for k, v in c.items())
                         + f" (ratio {c.min() / c.max():.2f})")
        if subset == "val":
            for k, v in c.items():
                if v < MIN_VAL:
                    flags.append(f"- **{part}/val/{k}** only {v} images (< {MIN_VAL})")
    if df.glasses.nunique() <= 1:
        flags.append("- No glasses variation -> glasses robustness can't be measured on this data")
    if df.is_ir.nunique() <= 1:
        flags.append("- Single modality (all RGB or all IR)")
    out.append("\n### Flags\n")
    out.append("\n".join(flags) if flags else "- none")
    return "\n".join(out) + "\n"


def main():
    splits = pd.read_csv(SPLITS_CSV, dtype=str)
    leak = splits.person_id[splits.person_id.duplicated()]
    report = ["# Dataset stats\n"]
    report.append(f"Split check: {len(splits)} people, "
                  + ("**LEAK: " + ", ".join(leak) + "**" if len(leak) else "no person in both train and val")
                  + "\n")

    man = load_manifest().merge(splits, on="person_id", how="left").fillna({"subset": "UNSPLIT"})
    report.append(section(long_form(man), "Frames (manifest, before cropping)",
                          "frames; each eye frame later gives 2 crops (L, R)"))

    if DATA_INDEX.exists():
        idx = pd.read_csv(DATA_INDEX, dtype=str, keep_default_na=False)
        report.append(section(idx, "Crops (data/, after cropping)", "saved crop images"))
        if {"ear", "mar"} <= set(idx.columns):
            # one row per (frame, part): L/R eye crops share the frame's value
            f = idx.drop_duplicates(["frame_path", "part"]).copy()
            f["value"] = pd.to_numeric(f.ear.where(f.part == "eye", f.mar), errors="coerce")
            g = f.groupby(["part", "subset", "cls"]).value
            tab = pd.DataFrame({"metric": g.size().index.get_level_values(0).map({"eye": "EAR", "mouth": "MAR"}),
                                "frames": g.size(), "mean": g.mean(), "p10": g.quantile(.1),
                                "median": g.median(), "p90": g.quantile(.9)}).round(3)
            report.append("## EAR / MAR by class (per frame)\n\n"
                          "EAR for eye frames, MAR for mouth frames. A good threshold sits between the "
                          "classes' ranges.\n\n" + tab.to_markdown() + "\n")
        fail = STATS / "crop_failures.csv"
        if fail.exists():
            f = pd.read_csv(fail)
            per = man.groupby("person_id").size().rename("frames").to_frame()
            per["failures"] = f.groupby("person_id").size()
            per = per.fillna(0)
            per["detection_rate_%"] = (100 * (1 - per.failures / per.frames)).round(1)
            report.append("## Face detection rate\n\n" + per.to_markdown() + "\n")

    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / "stats.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
