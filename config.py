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