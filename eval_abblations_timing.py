import argparse
import os
import time
from contextlib import contextmanager

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report)

import config as cfg
from preprocess import preprocess, resize_keep_aspect
from edges_contour import detect_edges, select_item_contour
from features_classify import shape_features, classify

LABELS = ["general", "recyclable"]       
TABLES, FIGURES = "results/tables", "results/figures"

def load_split(split):
    df = pd.read_csv("split.csv")
    return df[df["split"] == split].reset_index(drop=True)

def read_image(path):
    img = cv2.imread(os.path.join(cfg.DATA_ROOT, path))
    if img is None:
        raise FileNotFoundError(path)
    return img

def run_method(predict_fn, split):
    df = load_split(split)
    preds, times = [], []
    for path in df["path"]:
        img = read_image(path)
        start = time.perf_counter()
        preds.append(predict_fn(img))
        times.append((time.perf_counter() - start) * 1000)
    df["pred_label"] = preds
    df["time_ms"] = times
    return df

def compute_metrics(df):
    y_true, y_pred = df["binary_label"], df["pred_label"]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    return {
        "n": len(df),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "recyclable_precision": round(precision_score(y_true, y_pred, pos_label="recyclable", zero_division=0), 4),
        "recyclable_recall": round(recall_score(y_true, y_pred, pos_label="recyclable", zero_division=0), 4),
        "TN": tn,
        "FP_general_as_recyclable": fp,   
        "FN_recyclable_as_general": fn,   
        "TP": tp,
        "avg_ms_per_image": round(df["time_ms"].mean(), 2),
    }

#baseline
def baseline_aspect_ratio(img):
    gray = cv2.cvtColor(resize_keep_aspect(img), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:
        mask = 255 - mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None
    _, _, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return max(w, h) / min(w, h)

def fit_baseline_threshold():
    df = load_split("tuning")
    ratios = [baseline_aspect_ratio(read_image(p)) for p in df["path"]]
    best_thr, best_f1 = None, -1
    for thr in np.arange(1.0, 3.01, 0.05):
        pred = ["recyclable" if (r is not None and r >= thr) else "general" for r in ratios]
        f1 = f1_score(df["binary_label"], pred, average="macro")
        if f1 > best_f1:
            best_thr, best_f1 = round(float(thr), 2), f1
    return best_thr, best_f1

def make_baseline_predictor(threshold):
    def predict(img):
        ratio = baseline_aspect_ratio(img)
        return "recyclable" if (ratio is not None and ratio >= threshold) else "general"
    return predict

#proposed pipeline
def predict_full(img, blur=True, clahe=True):
    if blur and clahe:
        _, gray = preprocess(img)         
    else:
        gray = cv2.cvtColor(resize_keep_aspect(img), cv2.COLOR_BGR2GRAY)
        if blur:
            gray = cv2.GaussianBlur(gray, cfg.BLUR_KSIZE, cfg.BLUR_SIGMA)
        if clahe:
            gray = cv2.createCLAHE(clipLimit=cfg.CLAHE_CLIP, tileGridSize=cfg.CLAHE_TILE).apply(gray)
    contour = select_item_contour(detect_edges(gray))
    return classify(shape_features(contour))

#eval 
def part_baseline(base_df, thr, tuning_f1, split):
    print(f"\n=======\nBASELINE on '{split}' split\n=======")
    print(f"Threshold fitted on tuning: aspect ratio >= {thr} (tuning macro F1 = {tuning_f1:.4f})")
    for k, v in compute_metrics(base_df).items():
        print(f"  {k}: {v}")

def part_evaluate(full_df, split):
    print(f"\n=======\nFULL PIPELINE on '{split}' split\n=======")
    for k, v in compute_metrics(full_df).items():
        print(f"  {k}: {v}")
    print("\nConfusion matrix (rows = true, cols = predicted; order: general, recyclable)")
    print(confusion_matrix(full_df["binary_label"], full_df["pred_label"], labels=LABELS))
    print()
    print(classification_report(full_df["binary_label"], full_df["pred_label"], labels=LABELS, digits=4))

    print("Per-material accuracy:")
    for cls, grp in full_df.groupby("class"):
        ok = (grp["pred_label"] == grp["binary_label"]).sum()
        print(f"  {cls:10s}: {ok / len(grp):.4f} ({ok}/{len(grp)})")

    out = full_df.copy()
    out["correct"] = out["pred_label"] == out["binary_label"]
    path = f"{TABLES}/predictions_{split}.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved {path}  (filter correct == False to see misclassified images)")

#comparison table 
def part_comparison(base_df, full_df, thr, split):
    print(f"\n=======\n Comparison Table on '{split}' split\n=======")
    results = {
        f"Baseline (Otsu + bbox aspect ratio >= {thr})": base_df,
        "Proposed pipeline (Canny + contour + 4 features)": full_df,
    }
    table = pd.DataFrame([{"method": name, **compute_metrics(df)} for name, df in results.items()])
    path = f"{TABLES}/comparison_{split}.csv"
    table.to_csv(path, index=False)
    print(table.T.to_string(header=False))

    gain = table.loc[1, "macro_f1"] - table.loc[0, "macro_f1"]
    print(f"\nMacro F1 gain over baseline: {gain:+.4f}")
    print(f"Target F1 >= 0.70: {'MET' if table.loc[1, 'macro_f1'] >= 0.70 else 'NOT MET'}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, df) in zip(axes, results.items()):
        cm = confusion_matrix(df["binary_label"], df["pred_label"], labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(LABELS)
        ax.set_yticks([0, 1]); ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(name.split(" (")[0], fontsize=11, fontweight="bold")
    fig.suptitle(f"Confusion matrices ({split} split)")
    fig.tight_layout()
    fig_path = f"{FIGURES}/confusion_comparison_{split}.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}\nSaved {fig_path}")

#ablations 
@contextmanager
def cfg_override(**settings):
    old = {k: getattr(cfg, k) for k in settings}
    for k, v in settings.items():
        setattr(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)

EXPERIMENTS = [
    ("Full pipeline (default)", {}, {}),
    ("No Gaussian blur", {"blur": False}, {}),
    ("No CLAHE", {"clahe": False}, {}),
    ("No filtering (no blur, no CLAHE)", {"blur": False, "clahe": False}, {}),
    ("Canny sigma 0.2", {}, {"CANNY_SIGMA": 0.2}),
    ("Canny sigma 0.33", {}, {"CANNY_SIGMA": 0.33}),
    ("Canny sigma 0.8", {}, {"CANNY_SIGMA": 0.8}),
    ("Closing iterations 1", {}, {"CLOSE_ITER": 1}),
    ("Closing iterations 5", {}, {"CLOSE_ITER": 5}),
]

def part_ablations(split):
    print(f"\n=======\nABLATIONS on '{split}' split\n=======")
    rows = []
    for name, kwargs, overrides in EXPERIMENTS:
        print(f"Running: {name} ...")
        with cfg_override(**overrides):
            df = run_method(lambda img: predict_full(img, **kwargs), split)
        rows.append({"experiment": name, **compute_metrics(df)})

    table = pd.DataFrame(rows)
    table["f1_change_vs_full"] = (table["macro_f1"] - table.loc[0, "macro_f1"]).round(4)
    path = f"{TABLES}/ablations_{split}.csv"
    table.to_csv(path, index=False)

    print()
    print(table[["experiment", "accuracy", "macro_f1", "f1_change_vs_full", "avg_ms_per_image"]].to_string(index=False))
    print(f"\nSaved {path}")

#timing 
def part_timing(split, n=200):
    print(f"\n=======\nTIMING ({n} images from '{split}' split)\n=======")
    images = [read_image(p) for p in load_split(split)["path"].head(n)]
    for img in images[:5]:            # warm-up
        preprocess(img)

    steps = {"1_preprocess": [], "2_edges": [], "3_contour": [], "4_features+classify": [],
             "full_pipeline_total": [], "baseline_total": []}
    for img in images:
        t0 = time.perf_counter()
        _, gray = preprocess(img)
        t1 = time.perf_counter()
        edges = detect_edges(gray)
        t2 = time.perf_counter()
        contour = select_item_contour(edges)
        t3 = time.perf_counter()
        classify(shape_features(contour))
        t4 = time.perf_counter()
        baseline_aspect_ratio(img)
        t5 = time.perf_counter()
        for key, secs in zip(steps, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, t5 - t4]):
            steps[key].append(secs * 1000)

    table = pd.DataFrame([{"step": k, "mean_ms": round(np.mean(v), 2),
                           "median_ms": round(np.median(v), 2),
                           "p95_ms": round(np.percentile(v, 95), 2)} for k, v in steps.items()])
    table.to_csv(f"{TABLES}/timing.csv", index=False)
    print(table.to_string(index=False))
    mean_total = np.mean(steps["full_pipeline_total"])
    print(f"\nTarget < 1000 ms per image: {'MET' if mean_total < 1000 else 'NOT MET'} (mean = {mean_total:.1f} ms)")
    print(f"Saved {TABLES}/timing.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="tuning", choices=["tuning", "test"])
    parser.add_argument("--only", default="all",
                        choices=["all", "baseline", "evaluate", "comparison", "ablations", "timing"])
    args = parser.parse_args()
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    if args.only in ("all", "baseline", "comparison"):
        thr, tuning_f1 = fit_baseline_threshold()
        base_df = run_method(make_baseline_predictor(thr), args.split)
    if args.only in ("all", "evaluate", "comparison"):
        full_df = run_method(predict_full, args.split)

    if args.only in ("all", "baseline"):
        part_baseline(base_df, thr, tuning_f1, args.split)
    if args.only in ("all", "evaluate"):
        part_evaluate(full_df, args.split)
    if args.only in ("all", "comparison"):
        part_comparison(base_df, full_df, thr, args.split)
    if args.only in ("all", "ablations"):
        part_ablations(args.split)
    if args.only in ("all", "timing"):
        part_timing(args.split)


