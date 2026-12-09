import os
import time
import cv2
import pandas as pd
from eval_abblations_timing import (predict_full, make_baseline_predictor, fit_baseline_threshold, compute_metrics)

df = pd.read_csv("robustness.csv")
thr, _ = fit_baseline_threshold()          # fitted on the tuning split
methods = {"baseline": make_baseline_predictor(thr), "pipeline": predict_full}

os.makedirs("results/tables", exist_ok=True)
summary, all_preds = [], []
for name, fn in methods.items():
    preds, times = [], []
    for p in df["path"]:
        img = cv2.imread(os.path.join("robustness", p))
        t = time.perf_counter()
        preds.append(fn(img))
        times.append((time.perf_counter() - t) * 1000)
    d = df.copy()
    d["method"], d["pred_label"], d["time_ms"] = name, preds, times
    d["correct"] = d["pred_label"] == d["binary_label"]
    all_preds.append(d)
    for cond, grp in d.groupby("condition"):
        m = compute_metrics(grp)
        summary.append({"method": name, "condition": cond, "n": m["n"],
                        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})

pd.concat(all_preds).to_csv("results/tables/robustness_predictions.csv", index=False)
table = pd.DataFrame(summary)
table.to_csv("results/tables/robustness_results.csv", index=False)
print(table.pivot(index="condition", columns="method", values="macro_f1"))