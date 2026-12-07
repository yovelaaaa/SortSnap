# Shape Features, Classification Rules, and Tuning Findings

All analysis and threshold tuning below use only the 757 tuning images (`split == "tuning"`) from `split.csv`. No test images (`split == "test"`) were opened or used.

## 1. Shape Features (`features_classify.py`)

For each contour returned by `edges_contour.select_item_contour`, `shape_features(contour)` calculates four shape measurements:

| Feature | Formula | Purpose |
|---|---|---|
| `aspect_ratio` | `max(rw, rh) / min(rw, rh)` from `cv2.minAreaRect` | How long the item is (`>= 1.0`). Higher for tall bottles, closer to 1 for round or square items, and unaffected when an item is tilted. |
| `solidity` | `area / convex_hull_area` | How smooth and full the outline is (`0` to `1`). Rigid bottles and cans stay close to 1, while crumpled or broken outlines score lower. |
| `extent` | `area / (w * h)` from `cv2.boundingRect` | How much of its bounding rectangle the item fills (`0` to `1`). |
| `circularity` | `4π · area / perimeter²` | How close the shape is to a circle (`0` to `1`). Round cans and lids score high, while long or jagged shapes score low. |

For 24 out of 757 tuning images (8 cardboard, 8 plastic, 5 paper, 3 glass), `select_item_contour` returns `None`. When `features is None`, `classify()` returns `cfg.DEFAULT_LABEL = "general"` so uncertain items do not contaminate the recycling bin.

## 2. Tuning Distribution Findings (733 Valid Contours)

### Binary medians (`recyclable` vs. `general`)
- `aspect_ratio`: recyclable median `1.552`, general median `1.401` (ROC-AUC `0.523`)
- `solidity`: recyclable median `0.801`, general median `0.697` (ROC-AUC `0.611`)
- `extent`: recyclable median `0.576`, general median `0.463` (ROC-AUC `0.604`)
- `circularity`: recyclable median `0.348`, general median `0.259` (ROC-AUC `0.608`)

### Overlap across the six materials
Looking at the six material classes in `results/figures/feature_distributions_by_class.png` shows why shape alone leaves a lot of overlap between recyclable and general waste:

1. Cardboard separates well because open or folded boxes often give broken Canny outlines. Its median solidity (`0.360`), extent (`0.256`), and circularity (`0.090`) are all low.
2. Paper overlaps heavily with recyclables. Flat paper sheets (median `aspect_ratio` `1.334`) form clean, closed rectangles with high solidity (`0.829`), high extent (`0.617`), and medium circularity (`0.413`). Those values sit right between tall bottles and round cans.
3. Clear plastic bottles and shiny glass often produce weak or broken Canny edges. That either causes a missing contour or lowers their solidity and circularity into the general-waste range.
4. Trash contains mixed household items, including some container-shaped pieces, so its features fall in the middle of both groups.

## 3. Classification Rules and Thresholds (`config.py`)

Tall bottles and round cans sit in two different parts of the feature space, while flat paper sheets sit in the middle (`aspect_ratio` roughly `1.1` to `1.5`, `circularity` roughly `0.3` to `0.6`). Trying to cover both bottles and cans with one single threshold range also caught too many paper sheets and topped out at `0.598` Macro F1 on the tuning split.

To work around the paper cluster, `classify()` checks two separate recyclable profiles stored in `config.py`:

1. Bottle / tall container profile:
   - `1.5 <= aspect_ratio <= 6.0`
   - `solidity >= 0.40`, `extent >= 0.20`, `circularity >= 0.05`
2. Can / round container profile:
   - `1.0 <= aspect_ratio <= 1.6`
   - `solidity >= 0.85`, `extent >= 0.60`, `circularity >= 0.65`
3. Everything else (or no contour found) is labeled `general`.

The bottle profile uses a lower extent threshold (`>= 0.20`) because a bottle photographed at an angle leaves a lot of empty space inside its straight bounding box.

## 4. Tuning Split Performance (`n = 757`)

| Metric | Result |
|---|---|
| Accuracy | 0.6645 (503 / 757) |
| Macro F1 | 0.6640 (`general`: 0.6521, `recyclable`: 0.6760) |
| Nested 5-fold CV Macro F1 (thresholds re-picked on each training fold, scored on the held-out fold) | 0.6535 ± 0.0356 |
| General recall / Recyclable precision | 0.7000 / 0.7221 |

Confusion matrix (rows = true `[general, recyclable]`, columns = predicted `[general, recyclable]`):
```
[[238, 102],
 [152, 265]]
```

Per-material accuracy on the tuning split:
- `cardboard`: 80.2% (97/121)
- `metal`: 69.1% (85/123)
- `paper`: 66.3% (118/178)
- `glass`: 63.3% (95/150)
- `plastic`: 59.0% (85/144)
- `trash`: 56.1% (23/41)

### Notes for the report
- The 0.6640 Macro F1 above is measured on the same images the thresholds were picked from, so it is optimistic. The nested cross-validation score (0.6535) is a fairer estimate of how the rule will do on unseen images. The real number comes from Person 5's evaluation on the test split.
- A quick Otsu + bounding-box aspect ratio check (my own, not Person 5's official `baseline.py`) scored about `0.48` Macro F1 on the tuning split. Replace this with Person 5's baseline result once it is available.
- A depth-5 Random Forest on the same four features scored `0.660 ± 0.043` in 5-fold CV. That is close to the rule's nested CV score, which suggests the four features themselves, not the threshold choice, limit accuracy.
- The rule falls slightly short of the proposal's tentative `[0.70]` Macro F1 target. With 2D outlines alone, flat paper sheets still look similar to containers, and clear plastic or reflective glass still lose edges under Canny detection.
