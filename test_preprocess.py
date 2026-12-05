import os, cv2, pandas as pd
import config as cfg
from preprocess import preprocess

df = pd.read_csv("split.csv")
sample = df[df["split"] == "tuning"].groupby("class").head(2)
os.makedirs("preview", exist_ok=True)

for i, (_, row) in enumerate(sample.iterrows()):
    img = cv2.imread(os.path.join(cfg.DATA_ROOT, row["path"]))
    if img is None:
        print("could not read", row["path"]); continue
    resized, gray = preprocess(img)
    assert max(resized.shape[:2]) == cfg.MAX_SIDE and gray.shape == resized.shape[:2]
    side = cv2.hconcat([resized, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)])
    cv2.imwrite(f"preview/{i:02d}_{row['class']}.png", side)

print(f"Saved {i+1} previews in preview/ (left = resized color, right = gray after blur+CLAHE)")