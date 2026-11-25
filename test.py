import pandas as pd

d = pd.read_csv("data/index.csv")
print("columns:", d.columns.tolist())

d["label"] = d["cls"]
# ear for eye, mar for mouth
val = d["ear"].where(d["part"] == "eye", d["mar"])
d["detected"] = val.notna()
d["condition"] = (d["glasses"].map({0: "noglasses", 1: "glasses"}).astype(str)
                  + "_" + d["lighting"].astype(str))

d.to_csv("features.csv", index=False)
print(d.groupby(["part", "label", "subset"]).size())
print("\nportion of not missing values:")
print(d.groupby("part")["detected"].mean().round(3))