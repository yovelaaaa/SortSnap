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

Synthetic conditions applied to 20 test-split images (10 recyclable, 10 general): original (unchanged reference), dim light, bright light, shadow, blur, noise, occlusion, rotation. The pipeline was frozen and nothing was tuned on these images. Crushed, dirty and reflective items were **not** tested (synthetic images only).

```bash
python make_robustness.py        # creates robustness/ images (not committed)
python build_robustness_csv.py   # creates robustness.csv
python run_robustness.py         # baseline vs pipeline -> results/tables/robustness_*.csv
```

Macro F1 (n = 20 per condition, so differences are noisy):

| Condition    | Baseline | Pipeline |
| ------------ | -------- | -------- |
| original     | 0.400    | 0.649    |
| dim_light    | 0.400    | 0.600    |
| noise        | 0.400    | 0.600    |
| shadow       | 0.700    | 0.600    |
| rotation     | 0.248    | 0.596    |
| occlusion    | 0.394    | 0.540    |
| bright_light | 0.307    | 0.437    |
| blur         | 0.400    | 0.335    |

## 11. Error analysis (P3)

File: `export_failures.py`. It lists every misclassified image, re-runs the pipeline on it to get the contour and shape features, assigns an automatic cause from those numbers, and saves a three-panel preview (original, edges, outline).

```bash
python export_failures.py            # robustness failures (needs results/tables/robustness_predictions.csv)
python export_failures.py test       # test-set failures (needs results/tables/predictions_test.csv)
```

Outputs: `error_analysis_robustness.csv`, `error_analysis_test.csv`, and previews in `error_analysis/` (not committed).
`auto_cause` is computed from the feature values only, so it is a hint, not a visual check.

|                                                      | Test set    | Robustness set |
| ---------------------------------------------------- | ----------- | -------------- |
| Failures                                             | 626 / 1,767 | 72 / 160       |
| Recyclable labeled general (wasted)                  | 362         | 42             |
| General labeled recyclable (contaminates)            | 264         | 30             |
| Contour found, recyclable item rejected by the rules | 349         | 38             |
| General item accepted as bottle                      | 204         | 25             |
| General item accepted as can                         | 60          | 5              |
| No contour found                                     | 13          | 4              |

Main findings (test set):

- **Glass: poor contours.** Rejected glass has a median solidity of 0.38 and circularity of 0.12, which suggests broken or partial outlines.
- **Metal: good contours, strict rule.** Rejected metal has a median solidity of 0.81. In total 80 rejected items pass the can profile except circularity (0.29 to 0.65 against a threshold of 0.65).
- **Paper, cardboard, trash accepted as recyclable.** The bottle profile mostly needs an aspect ratio of 1.5 to 6, and compact square shapes score about 0.79 circularity, above the can threshold.
- A missing contour is rare (13 of 626).

Notes:

- The test split was used once for the final numbers. **No parameters were changed after seeing these failures.** They are reported as limitations.
- Causes were checked visually on a small number of previews, not on all failures.
- The 160 robustness images are 20 images repeated under 8 conditions, so those failures are not independent samples.
