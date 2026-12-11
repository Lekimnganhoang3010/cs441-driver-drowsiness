import sys
import pandas as pd

d = pd.read_csv("data/index.csv")
print("columns:", d.columns.tolist())

# deduplicate frame_path, keep the first one (the one with the label)
eye = d[d.part == "eye"].drop_duplicates("frame_path").copy()
eye["detected"] = eye["ear"].notna()
mouth = d[d.part == "mouth"].drop_duplicates("frame_path").copy()
mouth["detected"] = mouth["mar"].notna()

f = pd.concat([eye, mouth], ignore_index=True)
f["label"] = f["cls"]
f["condition"] = (f["source"] + "_"
                  + f["glasses"].map({0: "noglasses", 1: "glasses"}).astype(str)
                  + "_" + f["lighting"].astype(str))

# if len(sys.argv) == 3:
#     tr, te = sys.argv[1], sys.argv[2]
#     f = f[f.source.isin([tr, te])].copy()
#     f["subset"] = f["source"].map({tr: "train", te: "val"})
#     print(f"cross-dataset: train={tr}, test={te}")


f.to_csv("features.csv", index=False)
print(f.groupby(["part", "source", "subset", "label"]).size())
print("\nproportion of detected frames:")
print(f.groupby(["part", "source"])["detected"].mean().round(3))