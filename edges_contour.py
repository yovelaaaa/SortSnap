import cv2
import numpy as np
import config as cfg

def detect_edges(gray):
    # Canny with thresholds from the median brightness
    med = np.median(gray)
    lower = int(max(0, (1 - cfg.CANNY_SIGMA) * med))
    upper = int(min(255, (1 + cfg.CANNY_SIGMA) * med))
    edges = cv2.Canny(gray, lower, upper)

    kernel = np.ones((cfg.CLOSE_KSIZE, cfg.CLOSE_KSIZE), np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=cfg.CLOSE_ITER)

def select_item_contour(edges):
    # returns the item contour, or None if nothing found
    h, w = edges.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= cfg.MIN_AREA_RATIO * h * w]
    if not contours:
        return None

    def score(c):
        x, y, cw, ch = cv2.boundingRect(c)
        dist = np.hypot(x + cw / 2 - w / 2, y + ch / 2 - h / 2) / np.hypot(w / 2, h / 2)
        return cv2.contourArea(c) / (h * w) - cfg.CENTER_WEIGHT * dist

    return max(contours, key=score)

def contour_mask(shape, contour):
    # filled mask of the item, for P4 (solidity/extent) and the app overlay
    mask = np.zeros(shape[:2], np.uint8)
    if contour is not None:
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
    return mask

def draw_outline(bgr, contour):
    out = bgr.copy()
    if contour is not None:
        cv2.drawContours(out, [contour], -1, (0, 255, 0), 2)
    return out