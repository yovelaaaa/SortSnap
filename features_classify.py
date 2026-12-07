import math
import cv2
import config as cfg


def shape_features(contour):
    # Compute geometric shape features for a single OpenCV contour.
    # Returns a dict with aspect_ratio, solidity, extent, and circularity,
    # or None if the contour is missing or degenerate.
    if contour is None or len(contour) < 3:
        return None

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area <= 0 or perimeter <= 0:
        return None

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return None

    _, _, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return None

    # Rotation-invariant aspect ratio (>= 1.0) using minimum-area bounding box
    # so bottles and cans photographed diagonally keep their true elongation.
    _, (rw, rh), _ = cv2.minAreaRect(contour)
    if rw <= 0 or rh <= 0:
        aspect_ratio = max(w, h) / min(w, h)
    else:
        aspect_ratio = max(rw, rh) / min(rw, rh)

    solidity = area / hull_area
    extent = area / (w * h)
    circularity = (4.0 * math.pi * area) / (perimeter ** 2)

    return {
        "aspect_ratio": float(aspect_ratio),
        "solidity": float(solidity),
        "extent": float(extent),
        "circularity": float(circularity),
    }


def classify_with_profile(features):
    # Classify shape features into (binary_label, shape_profile).
    # Uses two recyclable geometric profiles tuned on the tuning split:
    # - 'bottle': elongated rigid containers (bottles, tall cans)
    # - 'can': compact/round rigid containers (cans, jars, lids)
    # Falls back to cfg.DEFAULT_LABEL ('general') when no contour is found.
    if features is None:
        return cfg.DEFAULT_LABEL, "no_contour"

    ar = features["aspect_ratio"]
    sol = features["solidity"]
    ext = features["extent"]
    circ = features["circularity"]

    is_bottle = (
        cfg.BOTTLE_AR_MIN <= ar <= cfg.BOTTLE_AR_MAX
        and sol >= cfg.BOTTLE_SOLIDITY_MIN
        and ext >= cfg.BOTTLE_EXTENT_MIN
        and circ >= cfg.BOTTLE_CIRCULARITY_MIN
    )
    is_can = (
        cfg.CAN_AR_MIN <= ar <= cfg.CAN_AR_MAX
        and sol >= cfg.CAN_SOLIDITY_MIN
        and ext >= cfg.CAN_EXTENT_MIN
        and circ >= cfg.CAN_CIRCULARITY_MIN
    )

    if is_can:
        return "recyclable", "can"
    if is_bottle:
        return "recyclable", "bottle"
    return cfg.DEFAULT_LABEL, "general"


def classify(features):
    # Classify shape features as 'recyclable' or 'general'.
    label, _ = classify_with_profile(features)
    return label


if __name__ == "__main__":
    import os
    import pandas as pd
    from preprocess import preprocess
    from edges_contour import detect_edges, select_item_contour

    df = pd.read_csv("split.csv")
    tuning_df = df[df["split"] == "tuning"]
    samples = tuning_df.groupby("class", sort=True).first().reset_index()

    print("Quick check on 6 tuning images (full preprocess -> edges -> features -> classify):\n")
    for _, row in samples.iterrows():
        img_path = os.path.join(cfg.DATA_ROOT, row["path"])
        img = cv2.imread(img_path)
        if img is None:
            print(f"[MISSING] {img_path}")
            continue

        _, gray = preprocess(img)
        edges = detect_edges(gray)
        contour = select_item_contour(edges)
        feats = shape_features(contour)
        pred, profile = classify_with_profile(feats)

        print(f"{row['path']} (true={row['binary_label']} [{row['class']}]) -> pred={pred} ({profile})")
        if feats is not None:
            print(
                f"  AR={feats['aspect_ratio']:.3f}, "
                f"sol={feats['solidity']:.3f}, "
                f"ext={feats['extent']:.3f}, "
                f"circ={feats['circularity']:.3f}"
            )
