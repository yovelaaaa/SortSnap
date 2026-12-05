import cv2
import config as cfg

def resize_keep_aspect(img, max_side=cfg.MAX_SIDE):
    """Scale so the longest side == max_side. Aspect ratio is preserved."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=interp)

def preprocess(img_bgr):
    resized = resize_keep_aspect(img_bgr)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, cfg.BLUR_KSIZE, cfg.BLUR_SIGMA)
    clahe = cv2.createCLAHE(clipLimit=cfg.CLAHE_CLIP, tileGridSize=cfg.CLAHE_TILE)
    gray = clahe.apply(gray)
    return resized, gray