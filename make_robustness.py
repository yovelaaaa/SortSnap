import os
import cv2
import numpy as np
import pandas as pd
import config as cfg

# test-split images only (never the tuning images)
df = pd.read_csv("split.csv")
df = df[df["split"] == "test"].sample(20, random_state=cfg.SEED)

def dim(img):
    return cv2.convertScaleAbs(img, alpha=0.4, beta=0)

def bright(img):
    return cv2.convertScaleAbs(img, alpha=1.2, beta=70)

def blur(img):
    return cv2.GaussianBlur(img, (15, 15), 0)

def shadow(img):
    # right side gradually darker
    h, w = img.shape[:2]
    m = np.tile(np.linspace(1.0, 0.3, w, dtype=np.float32), (h, 1))
    return (img * m[..., None]).astype(np.uint8)

def noise(img):
    n = np.random.default_rng(cfg.SEED).normal(0, 25, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)

def occlude(img):
    # gray box over part of the image (partially hidden item)
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (int(w * 0.55), int(h * 0.5)),
                  (int(w * 0.85), int(h * 0.85)), (128, 128, 128), -1)
    return out

def rotate(img):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

def original(img):
    # unchanged reference
    return img

conditions = {"original": original, "dim_light": dim, "bright_light": bright,
              "shadow": shadow, "blur": blur, "noise": noise,
              "occlusion": occlude, "rotation": rotate}

for cond, fn in conditions.items():
    os.makedirs(os.path.join("robustness", cond), exist_ok=True)
    for i, (_, r) in enumerate(df.iterrows(), 1):
        img = cv2.imread(os.path.join(cfg.DATA_ROOT, r["path"]))
        out_path = os.path.join("robustness", cond, f"{r['class']}_{i:02d}.jpg")
        cv2.imwrite(out_path, fn(img))

print("Done:", len(df), "images x", len(conditions), "conditions")
print(df["binary_label"].value_counts().to_string())