"""Glue code: runs every teammate's step in order and returns one result dict.

Uses the real functions from the repo:
  preprocess.py          -> preprocess(img_bgr)  (Karen)
  edges_contour.py       -> detect_edges, select_item_contour, draw_outline  (Yove)
  features_classify.py   -> shape_features, classify_with_profile  (Jovanna)
"""
from preprocess import preprocess
from edges_contour import detect_edges, select_item_contour, draw_outline
from features_classify import shape_features, classify_with_profile


def run_pipeline(image_bgr):
    """Takes a BGR image, returns a dict the Streamlit app can display."""
    resized_bgr, gray = preprocess(image_bgr)
    edges = detect_edges(gray)
    contour = select_item_contour(edges)

    # "resized", "edges" and "contour" are intermediate outputs exposed for the
    # web app's detection view. They do not change the classification.
    if contour is None:
        return {
            "outline": resized_bgr, "category": None, "profile": "no_contour", "features": {},
            "resized": resized_bgr, "edges": edges, "contour": None,
        }

    feats = shape_features(contour)
    label, profile = classify_with_profile(feats)  # profile: "bottle", "can" or "general"
    return {
        "outline": draw_outline(resized_bgr, contour),
        "category": label,
        "profile": profile,
        "features": feats or {},
        "resized": resized_bgr,
        "edges": edges,
        "contour": contour,
    }
