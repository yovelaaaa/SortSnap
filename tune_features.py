# Extract shape features, plot distributions, and evaluate rules on the tuning split only.
# Hard rule: reads ONLY rows where split == 'tuning' from split.csv.
# Never inspects or evaluates on split == 'test'.

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import config as cfg
from preprocess import preprocess
from edges_contour import detect_edges, select_item_contour
from features_classify import shape_features, classify_with_profile


TABLES_DIR = os.path.join("results", "tables")
FIGURES_DIR = os.path.join("results", "figures")
FEATURE_COLS = ["aspect_ratio", "solidity", "extent", "circularity"]
FEATURE_LABELS = {
    "aspect_ratio": "Aspect Ratio (minAreaRect)",
    "solidity": "Solidity (Area / Hull Area)",
    "extent": "Extent (Area / BBox Area)",
    "circularity": "Circularity (4π·Area / Perimeter²)",
}


def extract_tuning_features():
    df = pd.read_csv("split.csv")
    tuning_df = df[df["split"] == "tuning"].copy()
    assert (tuning_df["split"] == "tuning").all(), "Must only use tuning split!"

    rows = []
    for _, row in tuning_df.iterrows():
        img_path = os.path.join(cfg.DATA_ROOT, row["path"])
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        _, gray = preprocess(img)
        edges = detect_edges(gray)
        contour = select_item_contour(edges)
        feats = shape_features(contour)
        pred_label, pred_profile = classify_with_profile(feats)

        record = {
            "path": row["path"],
            "class": row["class"],
            "binary_label": row["binary_label"],
            "contour_found": feats is not None,
            "aspect_ratio": feats["aspect_ratio"] if feats else np.nan,
            "solidity": feats["solidity"] if feats else np.nan,
            "extent": feats["extent"] if feats else np.nan,
            "circularity": feats["circularity"] if feats else np.nan,
            "pred_label": pred_label,
            "pred_profile": pred_profile,
        }
        rows.append(record)

    return pd.DataFrame(rows)


def plot_binary_distributions(df, out_path):
    valid = df[df["contour_found"]].copy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    colors = {"recyclable": "#2E86AB", "general": "#E07A5F"}

    for ax, col in zip(axes.flat, FEATURE_COLS):
        rec = valid.loc[valid["binary_label"] == "recyclable", col].dropna()
        gen = valid.loc[valid["binary_label"] == "general", col].dropna()

        # Clip extreme aspect-ratio outliers (> 6) purely for readable histogram axes
        if col == "aspect_ratio":
            xmax = 6.0
            bins = np.linspace(1.0, xmax, 30)
            rec_plot = rec.clip(upper=xmax)
            gen_plot = gen.clip(upper=xmax)
            ax.set_xlabel(f"{FEATURE_LABELS[col]} (clipped at {xmax} for display)")
        else:
            bins = np.linspace(0.0, 1.0, 26)
            rec_plot, gen_plot = rec, gen
            ax.set_xlabel(FEATURE_LABELS[col])

        ax.hist(gen_plot, bins=bins, alpha=0.55, density=True, label="general", color=colors["general"])
        ax.hist(rec_plot, bins=bins, alpha=0.55, density=True, label="recyclable", color=colors["recyclable"])
        ax.axvline(gen.median(), color=colors["general"], linestyle="--", linewidth=1.8, label=f"general med={gen.median():.2f}")
        ax.axvline(rec.median(), color=colors["recyclable"], linestyle="-", linewidth=1.8, label=f"recyclable med={rec.median():.2f}")

        ax.set_ylabel("Density")
        ax.set_title(FEATURE_LABELS[col], fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Tuning Split: Shape Feature Distributions (Recyclable vs. General)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_class_boxplots(df, out_path):
    valid = df[df["contour_found"]].copy()
    class_order = ["glass", "metal", "plastic", "cardboard", "paper", "trash"]
    palette = {
        "glass": "#2E86AB",
        "metal": "#2E86AB",
        "plastic": "#2E86AB",
        "cardboard": "#E07A5F",
        "paper": "#E07A5F",
        "trash": "#E07A5F",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, FEATURE_COLS):
        data = [valid.loc[valid["class"] == c, col].dropna().values for c in class_order]
        # matplotlib >= 3.9 renamed 'labels' to 'tick_labels'; support both versions
        try:
            bp = ax.boxplot(data, tick_labels=class_order, patch_artist=True, showfliers=False)
        except TypeError:
            bp = ax.boxplot(data, labels=class_order, patch_artist=True, showfliers=False)
        for patch, cls in zip(bp["boxes"], class_order):
            patch.set_facecolor(palette[cls])
            patch.set_alpha(0.65)
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.5)

        ax.axvline(3.5, color="gray", linestyle=":", linewidth=1.2)
        ax.set_title(FEATURE_LABELS[col], fontsize=11, fontweight="bold")
        ax.set_ylabel(col)
        ax.grid(axis="y", alpha=0.25)
        if col == "aspect_ratio":
            ax.set_ylim(0.8, 5.5)

    fig.suptitle(
        "Tuning Split: Shape Features by Material Class (Blue = Recyclable, Orange = General)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_decision_regions(df, out_path):
    valid = df[df["contour_found"]].copy()
    fig, ax = plt.subplots(figsize=(9, 6))

    gen = valid[valid["binary_label"] == "general"]
    rec = valid[valid["binary_label"] == "recyclable"]

    # Shade the two recyclable profile regions in (aspect_ratio, circularity) space
    bottle_rect = Rectangle(
        (cfg.BOTTLE_AR_MIN, cfg.BOTTLE_CIRCULARITY_MIN),
        cfg.BOTTLE_AR_MAX - cfg.BOTTLE_AR_MIN,
        1.0 - cfg.BOTTLE_CIRCULARITY_MIN,
        facecolor="#2E86AB",
        alpha=0.10,
        edgecolor="#2E86AB",
        linestyle="--",
        linewidth=1.5,
        label=f"Bottle profile (also requires sol≥{cfg.BOTTLE_SOLIDITY_MIN:.2f}, ext≥{cfg.BOTTLE_EXTENT_MIN:.2f})",
    )
    can_rect = Rectangle(
        (cfg.CAN_AR_MIN, cfg.CAN_CIRCULARITY_MIN),
        cfg.CAN_AR_MAX - cfg.CAN_AR_MIN,
        1.0 - cfg.CAN_CIRCULARITY_MIN,
        facecolor="#1B998B",
        alpha=0.14,
        edgecolor="#1B998B",
        linestyle="-",
        linewidth=1.5,
        label=f"Can profile (also requires sol≥{cfg.CAN_SOLIDITY_MIN:.2f}, ext≥{cfg.CAN_EXTENT_MIN:.2f})",
    )
    ax.add_patch(bottle_rect)
    ax.add_patch(can_rect)

    ax.scatter(
        gen["aspect_ratio"].clip(upper=6.2),
        gen["circularity"],
        s=22,
        alpha=0.6,
        color="#E07A5F",
        label="general (paper, cardboard, trash)",
    )
    ax.scatter(
        rec["aspect_ratio"].clip(upper=6.2),
        rec["circularity"],
        s=22,
        alpha=0.6,
        color="#2E86AB",
        label="recyclable (plastic, metal, glass)",
    )

    ax.set_xlim(0.9, 6.3)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Aspect Ratio (clipped at 6.2 for display)")
    ax.set_ylabel("Circularity")
    ax.set_title("Tuning Split: Two-Profile Recyclable Decision Regions (Bottle vs. Can)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = extract_tuning_features()
    csv_path = os.path.join(TABLES_DIR, "tuning_features.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path} ({len(df)} tuning images)")

    # Save summary statistics table for the report
    valid = df[df["contour_found"]]
    summary_rows = []
    for group_col in ["binary_label", "class"]:
        for group_val, grp in valid.groupby(group_col):
            row = {"group_type": group_col, "group": group_val, "n_valid": len(grp)}
            for col in FEATURE_COLS:
                row[f"{col}_median"] = round(grp[col].median(), 4)
                row[f"{col}_mean"] = round(grp[col].mean(), 4)
                row[f"{col}_iqr"] = round(grp[col].quantile(0.75) - grp[col].quantile(0.25), 4)
            summary_rows.append(row)
    summary_path = os.path.join(TABLES_DIR, "tuning_feature_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved {summary_path}")

    # Generate plots
    plot_binary_distributions(df, os.path.join(FIGURES_DIR, "feature_distributions_binary.png"))
    plot_class_boxplots(df, os.path.join(FIGURES_DIR, "feature_distributions_by_class.png"))
    plot_decision_regions(df, os.path.join(FIGURES_DIR, "feature_decision_regions.png"))
    print(f"Saved 3 distribution plots to {FIGURES_DIR}/")

    # Print tuning-split performance summary
    missing = (~df["contour_found"]).sum()
    print(f"\nMissing contours: {missing}/{len(df)} (defaulted to '{cfg.DEFAULT_LABEL}')")
    print(df.loc[~df["contour_found"], "class"].value_counts().to_dict())

    y_true = df["binary_label"]
    y_pred = df["pred_label"]
    labels = ["general", "recyclable"]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n=== Tuning Split Classification Performance (n={len(df)}) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("Confusion Matrix (rows=true [general, recyclable], cols=pred [general, recyclable]):")
    print(cm)
    print("\n" + classification_report(y_true, y_pred, labels=labels, digits=4))

    print("=== Per-Material Accuracy on Tuning Split ===")
    for cls, grp in df.groupby("class"):
        cls_acc = (grp["pred_label"] == grp["binary_label"]).mean()
        print(f"  {cls:10s}: {cls_acc:.4f} ({(grp['pred_label'] == grp['binary_label']).sum()}/{len(grp)})")


if __name__ == "__main__":
    main()
