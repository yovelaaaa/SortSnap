import os
import sys
import cv2
import numpy as np
import pandas as pd
import config as cfg
from preprocess import preprocess
from edges_contour import detect_edges, select_item_contour, draw_outline
from features_classify import shape_features, classify_with_profile

SOURCES = {
    "robustness": ("results/tables/robustness_predictions.csv", "robustness"),
    "test": ("results/tables/predictions_test.csv", cfg.DATA_ROOT),
}
src = sys.argv[1] if len(sys.argv) > 1 else "robustness"
csv_path, root = SOURCES[src]


def rules_missed(f):
    out = []
    ar, sol, ext, circ = f["aspect_ratio"], f["solidity"], f["extent"], f["circularity"]
    if not (cfg.BOTTLE_AR_MIN <= ar <= cfg.BOTTLE_AR_MAX): out.append("bottle:aspect_ratio")
    if sol < cfg.BOTTLE_SOLIDITY_MIN: out.append("bottle:solidity")
    if ext < cfg.BOTTLE_EXTENT_MIN: out.append("bottle:extent")
    if circ < cfg.BOTTLE_CIRCULARITY_MIN: out.append("bottle:circularity")
    if not (cfg.CAN_AR_MIN <= ar <= cfg.CAN_AR_MAX): out.append("can:aspect_ratio")
    if sol < cfg.CAN_SOLIDITY_MIN: out.append("can:solidity")
    if ext < cfg.CAN_EXTENT_MIN: out.append("can:extent")
    if circ < cfg.CAN_CIRCULARITY_MIN: out.append("can:circularity")
    return ", ".join(out)


df = pd.read_csv(csv_path)
if "method" in df.columns:
    df = df[df["method"] == "pipeline"]
df = df[~df["correct"]].reset_index(drop=True)

out_dir = os.path.join("error_analysis", src)
os.makedirs(out_dir, exist_ok=True)

rows = []
for _, r in df.iterrows():
    img = cv2.imread(os.path.join(root, r["path"]))
    if img is None:
        print("could not read:", r["path"])
        continue

    resized, gray = preprocess(img)
    edges = detect_edges(gray)
    contour = select_item_contour(edges)
    feats = shape_features(contour)
    _, profile = classify_with_profile(feats)

    panel = np.hstack([resized, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), draw_outline(resized, contour)])
    name = r["path"].replace("\\", "_").replace("/", "_")
    cv2.imwrite(os.path.join(out_dir, name), panel)

    # automatic cause
    if feats is None:
        cause, missed = "no_contour", ""
    elif r["binary_label"] == "recyclable":
        cause, missed = "contour_found_rules_rejected", rules_missed(feats)
    else:
        cause, missed = f"general_accepted_as_{profile}", ""

    rows.append({
        "path": r["path"],
        "condition": r.get("condition", ""),
        "class": r["class"],
        "true": r["binary_label"],
        "pred": r["pred_label"],
        "error_type": "recyclable->general (wasted)" if r["binary_label"] == "recyclable"
                      else "general->recyclable (contaminates)",
        "contour_found": feats is not None,
        "profile": profile,
        "aspect_ratio": round(feats["aspect_ratio"], 2) if feats else "",
        "solidity": round(feats["solidity"], 2) if feats else "",
        "extent": round(feats["extent"], 2) if feats else "",
        "circularity": round(feats["circularity"], 2) if feats else "",
        "auto_cause": cause,
        "rules_missed": missed,
        "preview": name,
        "notes": "",
    })

out = pd.DataFrame(rows)
out.to_csv(f"error_analysis_{src}.csv", index=False)

print(f"{len(out)} failures -> error_analysis_{src}.csv, previews in {out_dir}/\n")
print("Error type:\n", out["error_type"].value_counts().to_string(), "\n")
print("Auto cause:\n", out["auto_cause"].value_counts().to_string(), "\n")
print("Failures per condition:\n", out["condition"].value_counts().to_string(), "\n")
print("Failures per class:\n", out["class"].value_counts().to_string(), "\n")

rej = out[out["auto_cause"] == "contour_found_rules_rejected"]
if len(rej):
    print("Rules missed by rejected recyclable items:\n", rej["rules_missed"].value_counts().head(10).to_string())