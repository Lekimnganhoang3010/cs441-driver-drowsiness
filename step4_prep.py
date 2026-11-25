import pandas as pd

m = pd.read_csv("frames/manifest.csv")
if "path" not in m.columns:  
    m = pd.read_csv("frames/manifest.csv", header=None)
    names = ["person_id", "source", "path", "frame_idx", "raw_label",
             "label_level", "cls", "extra", "is_ir", "glasses", "lighting"]
    m.columns = names[:m.shape[1]]
if "cls" not in m.columns and "label" in m.columns:
    m["cls"] = m["label"]
print("columns:", m.columns.tolist())


idx = pd.read_csv("data/index.csv")
per_person = idx.groupby("person_id")["subset"].nunique()
assert (per_person == 1).all(),  "person_id has multiple subsets:\n{per_person[per_person > 1]}"
m["subset"] = m["person_id"].map(idx.drop_duplicates("person_id")
                                   .set_index("person_id")["subset"])
print("没有 subset 的帧:", m["subset"].isna().sum())
m = m.dropna(subset=["subset"])

m["label"] = m["cls"]
m["condition"] = (m["glasses"].map({0: "noglasses", 1: "glasses"}).astype(str)
                  + "_" + m["lighting"].astype(str))
m.to_csv("eval_manifest.csv", index=False)

print("\nlabel x subset:")
print(pd.crosstab(m["label"], m["subset"]))
print("\nperson x subset:")
print(m.groupby(["subset", "person_id"]).size())