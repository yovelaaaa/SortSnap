# dataset n split
DATA_ROOT = "data/Garbage classification/Garbage classification"
RECYCLABLE = {"plastic", "metal", "glass"}   # everything else = general
TUNING_FRAC = 0.3                            # 30% tuning, 70% test
SEED = 42

# preprocess
MAX_SIDE = 400            # longest side after resize
BLUR_KSIZE = (5, 5)
BLUR_SIGMA = 0
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# edges
CANNY_SIGMA = 0.5
CLOSE_KSIZE = 9
CLOSE_ITER = 3

# contour
MIN_AREA_RATIO = 0.005
CENTER_WEIGHT = 0.5

# shape classification (tuned on split == "tuning" only)
DEFAULT_LABEL = "general"

# Profile 1: elongated rigid container (bottles, tall cans)
BOTTLE_AR_MIN = 1.5
BOTTLE_AR_MAX = 6.0
BOTTLE_SOLIDITY_MIN = 0.40
BOTTLE_EXTENT_MIN = 0.20
BOTTLE_CIRCULARITY_MIN = 0.05

# Profile 2: compact/round rigid container (cans, jars, lids)
CAN_AR_MIN = 1.0
CAN_AR_MAX = 1.6
CAN_SOLIDITY_MIN = 0.85
CAN_EXTENT_MIN = 0.60
CAN_CIRCULARITY_MIN = 0.65
