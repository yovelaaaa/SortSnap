# --- Dataset / split (B) ---
DATA_ROOT = "data/Garbage classification/Garbage classification"
RECYCLABLE = {"plastic", "metal", "glass"}   # everything else = general
TUNING_FRAC = 0.3                            # 30% tuning, 70% test
SEED = 42

# --- Preprocess (B) ---
MAX_SIDE = 400            # longest side after resize
BLUR_KSIZE = (5, 5)
BLUR_SIGMA = 0
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)