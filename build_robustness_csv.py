import os
import pandas as pd
import config as cfg

rows = []
for cond in sorted(os.listdir("robustness")):
    folder = os.path.join("robustness", cond)
    if not os.path.isdir(folder):
        continue
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            cls = f.split("_")[0]
            rows.append({
                "path": os.path.join(cond, f),
                "class": cls,
                "binary_label": "recyclable" if cls in cfg.RECYCLABLE else "general",
                "condition": cond,
            })

out = pd.DataFrame(rows)
out.to_csv("robustness.csv", index=False)
print(out.groupby(["condition", "binary_label"]).size())