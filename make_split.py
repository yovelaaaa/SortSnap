# make_split.py -- run ONCE (B). Then commit split.csv. Nobody re-runs it.
import os, hashlib
import pandas as pd
from sklearn.model_selection import train_test_split
import config as cfg

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

rows = []
for cls in sorted(os.listdir(cfg.DATA_ROOT)):
    folder = os.path.join(cfg.DATA_ROOT, cls)
    if not os.path.isdir(folder):
        continue
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            p = os.path.join(folder, f)
            rows.append({
                "path": os.path.join(cls, f),
                "class": cls,
                "binary_label": "recyclable" if cls in cfg.RECYCLABLE else "general",
                "hash": md5(p),
            })

df = pd.DataFrame(rows)
print(f"Found {len(df)} images")

dups = df.duplicated("hash", keep="first").sum()
print(f"Exact duplicate files removed: {dups}")
df = df.drop_duplicates("hash", keep="first").reset_index(drop=True)

tune_idx, _ = train_test_split(
    df.index, train_size=cfg.TUNING_FRAC, stratify=df["class"], random_state=cfg.SEED
)
df["split"] = "test"
df.loc[tune_idx, "split"] = "tuning"

df.drop(columns="hash").to_csv("split.csv", index=False)

print("\nImages per class and split:")
print(df.groupby(["class", "split"]).size().unstack())
print("\nBinary labels per split:")
print(df.groupby(["split", "binary_label"]).size().unstack())
print("\nSaved split.csv")