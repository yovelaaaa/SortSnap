# SortSnap

## Dataset Split, Label Mapping, and Preprocessing

This part covers the groundwork the rest of the pipeline depends on:
which classes count as recyclable, how the data is split, and how every image is preprocessed.

## 1. Dataset setup

- Dataset: Kaggle **"Garbage Classification"** (2,527 photos, 6 classes: cardboard, glass, metal, paper, plastic, trash).
- The images are **not** in this repo (too large). Download them from Kaggle and place them here:

```
SortSnap/
└── data/
    └── Garbage classification/
        └── Garbage classification/
            ├── cardboard/
            ├── glass/
            ├── metal/
            ├── paper/
            ├── plastic/
            └── trash/
```

`data/` is listed in `.gitignore`, so it is never committed.
The dataset's own `.txt` split files are **not used** (they leave out the `trash` class).

## 2. Label mapping

The dataset is labelled by material, so each class is mapped to a binary label:

| Binary label         | Classes                 |
| -------------------- | ----------------------- |
| **recyclable** | plastic, metal, glass   |
| **general**    | paper, cardboard, trash |

Reason: we focus on rigid container materials (bottles, cans, jars) because their shapes are consistent,
and our method is shape-based. Paper and cardboard can be recycled in real life, but their shapes
(flat sheets, boxes) are not distinctive. This is a known limitation.

**The mapping is final. Do not change it after tuning has started.** It is set in `config.py` (`RECYCLABLE`).

## 3. Train/test split (`make_split.py` -> `split.csv`)

- Run **once** by one person. Everyone else just uses the committed `split.csv`.
- Stratified by class (every class keeps the same proportion), **seed 42**.
- Exact duplicate files were removed first (3 found), so the same image cannot appear in both splits.
- Result: 2,524 images, 30% tuning and 70% test.

| Class     | Tuning | Test |
| --------- | ------ | ---- |
| cardboard | 121    | 282  |
| glass     | 150    | 351  |
| metal     | 123    | 286  |
| paper     | 178    | 416  |
| plastic   | 144    | 336  |
| trash     | 41     | 96   |

| Binary label | Tuning | Test |
| ------------ | ------ | ---- |
| recyclable   | 417    | 973  |
| general      | 340    | 794  |

**Hard rule:** tune every parameter (blur, CLAHE, Canny, noise filter, feature thresholds)
**only on rows where `split == "tuning"`**. Test images are used only for final evaluation.

`split.csv` columns: `path`, `class`, `binary_label`, `split`.

## 4. Preprocessing (`preprocess.py`)

```python
resized_bgr, gray = preprocess(img_bgr)
```

- **Input:** original BGR image from `cv2.imread` (never modified).
- **Output:** `resized_bgr` (color, resized) and `gray` (HxW, uint8, ready for edge detection).

| Step                                                            | Why                                                                                                               |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Resize, keep aspect ratio (longest side = `MAX_SIDE`, 400 px) | Makes images comparable across cameras and distances. Aspect ratio is a key feature, so it must not be distorted. |
| Grayscale                                                       | Edge detection depends on intensity changes, not color.                                                           |
| Gaussian blur (5x5)                                             | Smooths noise and texture so Canny does not detect fake edges.                                                    |
| CLAHE (clip 2.0, tiles 8x8)                                     | Boosts local contrast so edges survive dim or shadowed areas, without over-brightening the whole image.           |

All numbers live in `config.py`. No numbers are hardcoded in the functions.

## 5. How to use it

```python
import cv2
from preprocess import preprocess

img = cv2.imread("data/Garbage classification/Garbage classification/plastic/plastic1.jpg")
resized_bgr, gray = preprocess(img)   # gray goes into the edge/contour step
```

## 6. Files

| File                              | Purpose                                                                                                                |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `config.py`                     | All parameters (paths, label mapping, split settings, preprocess, edge/contour, and shape classification thresholds)   |
| `make_split.py`                 | Creates `split.csv`. Already run, do not re-run                                                                      |
| `split.csv`                     | Image list with class, binary label, and split                                                                         |
| `preprocess.py`                 | The `preprocess()` function                                                                                          |
| `edges_contour.py`              | Edge detection, item contour selection, mask, and outline overlay                                                      |
| `features_classify.py`          | Shape feature extraction (`shape_features`) and two-profile classification (`classify`, `classify_with_profile`) |
| `tune_features.py`              | Extracts tuning-split features, evaluates rules, and saves summary tables and plots                                    |
| `docs/report/features_notes.md` | Report notes on shape features, classification rules, and tuning findings                                              |
| `results/`                      | Generated tuning-split CSV tables (`results/tables/`) and feature distribution plots (`results/figures/`)          |
| `requirements.txt`              | Python package dependencies (`pip install -r requirements.txt`)                                                      |

## 7. Known hard cases (for error analysis)

Seen in the tuning split during visual checks:

- **Transparent plastic container:** weak, reflective edges, so Canny may give broken outlines.
- **Torn newspaper (paper):** busy text creates many false edges, and the item touches the image border.

## 8. Edges and contour (P3)

File: `edges_contour.py` (settings in `config.py`)

```python
resized_bgr, gray = preprocess(img)
edges = detect_edges(gray)                        # Canny + morphological closing
contour = select_item_contour(edges)              # None if nothing is found
mask = contour_mask(resized_bgr.shape, contour)   # filled mask of the item
outline = draw_outline(resized_bgr, contour)      # image with green outline
```

Final values (tuned on the tuning split only):
`CANNY_SIGMA = 0.5`, `CLOSE_KSIZE = 9`, `CLOSE_ITER = 3`, `MIN_AREA_RATIO = 0.005`, `CENTER_WEIGHT = 0.5`

Result on the tuning split: no contour found for 24/757 images
(cardboard 8, plastic 8, paper 5, glass 3, metal 0, trash 0).

**`select_item_contour` returns `None` when no contour is found.** Handle this case (e.g. default to "general").

## 9. Shape features and classification (P4)

Files: `features_classify.py`, `tune_features.py` (settings in `config.py`)

```python
from preprocess import preprocess
from edges_contour import detect_edges, select_item_contour
from features_classify import shape_features, classify, classify_with_profile

resized_bgr, gray = preprocess(img)
edges = detect_edges(gray)
contour = select_item_contour(edges)
feats = shape_features(contour)                   # dict of 4 features, or None
label = classify(feats)                           # "recyclable" or "general"
label, profile = classify_with_profile(feats)     # profile: "bottle", "can", "general", or "no_contour"
```

| Feature          | Formula                                               | Purpose                                                                                                                                     |
| ---------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `aspect_ratio` | `max(rw, rh) / min(rw, rh)` via `cv2.minAreaRect` | How long the item is (`>= 1.0`). Higher for tall bottles, closer to 1 for round or square items, and unaffected when an item is tilted.   |
| `solidity`     | `area / convex_hull_area`                           | How smooth and full the outline is (`0` to `1`). Rigid bottles and cans stay close to 1, while crumpled or broken outlines score lower. |
| `extent`       | `area / (w * h)` via `cv2.boundingRect`           | How much of its bounding rectangle the item fills (`0` to `1`).                                                                         |
| `circularity`  | `4 * pi * area / perimeter^2`                       | How close the shape is to a circle (`0` to `1`). Round cans and lids score high, while long or jagged shapes score low.                 |

Final values (tuned on the tuning split only, using two recyclable profiles to avoid the flat paper cluster in between):

- Bottle profile: `BOTTLE_AR_MIN = 1.5`, `BOTTLE_AR_MAX = 6.0`, `BOTTLE_SOLIDITY_MIN = 0.40`, `BOTTLE_EXTENT_MIN = 0.20`, `BOTTLE_CIRCULARITY_MIN = 0.05`
- Can profile: `CAN_AR_MIN = 1.0`, `CAN_AR_MAX = 1.6`, `CAN_SOLIDITY_MIN = 0.85`, `CAN_EXTENT_MIN = 0.60`, `CAN_CIRCULARITY_MIN = 0.65`
- Fallback: `DEFAULT_LABEL = "general"`

Result on the tuning split (`n = 757`, run `python3 tune_features.py` to regenerate):

- Accuracy `0.6645`, Macro F1 `0.6640` (cardboard 80.2%, metal 69.1%, paper 66.3%, glass 63.3%, plastic 59.0%, trash 56.1%).
- Outputs saved to `results/tables/tuning_features.csv`, `results/tables/tuning_feature_summary.csv`, `results/figures/` (3 plots)
- Explanation about shape features, classification rules, and tuning findings in `docs/report/features_notes.md`.

**`shape_features` returns `None` when `contour` is `None` or invalid, and `classify(None)` safely returns `"general"`.**


## 10. Robustness testing (P3)

Synthetic conditions (dim light, bright light, shadow, blur, noise, occlusion, rotation, plus the unchanged original) applied to 20 test-split images. Frozen pipeline, no tuning on these images.

```bash
python make_robustness.py        # creates robustness/ images
python build_robustness_csv.py   # creates robustness.csv
python run_robustness.py         # baseline vs pipeline, saves results/tables/robustness_*.csv
```
