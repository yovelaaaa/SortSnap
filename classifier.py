"""SortSnap model integration layer (no Streamlit code in here).

The web app calls only three things from this module:

    image  = load_image(data, name, source)   # validate + decode an upload
    result = analyze(image)                   # run the existing CV pipeline
    rows   = decision_trace(result.features)  # explain the rule-based decision

INTEGRATION POINT
-----------------
`analyze()` calls `pipeline.run_pipeline(bgr)`, the team's existing glue
(preprocess -> edges/contour -> shape features -> rule classifier). If the
model is ever replaced (e.g. a CNN that predicts material classes and
probabilities), change `analyze()` so it fills the same `ScanResult`. The UI
already knows how to show a `confidence` value when one exists.

Everything shown as a *prediction* comes from the pipeline. Disposal text in
`DISPOSAL_GUIDE` is static, general guidance keyed by the model's label. It is
not model output, and the UI labels it as guidance.
"""
from __future__ import annotations

import csv
import io
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

import config as cfg
from pipeline import run_pipeline

ROOT = Path(__file__).parent

# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
ACCEPTED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]
_PIL_FORMATS = {"JPEG": "JPEG", "PNG": "PNG", "WEBP": "WEBP", "MPO": "JPEG"}  # MPO = some phone JPEGs
MAX_UPLOAD_MB = 10
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MIN_SIDE_PX = 64
MAX_PIXELS = 60_000_000


class ImageValidationError(ValueError):
    """Raised with a user-facing message when an upload can't be used."""


@dataclass(frozen=True)
class LoadedImage:
    data: bytes
    name: str
    source: str  # "upload" | "camera" | "sample"
    fmt: str
    width: int
    height: int

    @property
    def size_label(self) -> str:
        kb = len(self.data) / 1024
        return f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb:.0f} KB"

    def to_pil(self) -> Image.Image:
        """Decoded RGB image with EXIF orientation applied (phone photos)."""
        img = Image.open(io.BytesIO(self.data))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def load_image(data: bytes, name: str, source: str) -> LoadedImage:
    """Validate raw bytes and return a LoadedImage, or raise ImageValidationError."""
    if not data:
        raise ImageValidationError("That file is empty. Try another photo.")
    if len(data) > MAX_BYTES:
        raise ImageValidationError(f"That file is larger than {MAX_UPLOAD_MB} MB. Try a smaller photo.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()  # catches truncated or corrupted files
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            width, height = img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageValidationError("We couldn't read that image. It may be corrupted or not a real image file.")
    except Image.DecompressionBombError:
        raise ImageValidationError("That image is too large to process safely.")

    if fmt not in _PIL_FORMATS:
        raise ImageValidationError(f"{fmt or 'This'} format isn't supported. Use JPG, PNG or WEBP.")
    if min(width, height) < MIN_SIDE_PX:
        raise ImageValidationError(f"That image is too small ({width}×{height}px). Use at least {MIN_SIDE_PX}px per side.")
    if width * height > MAX_PIXELS:
        raise ImageValidationError("That image has too many pixels to process. Try a smaller photo.")

    return LoadedImage(data=data, name=name, source=source, fmt=_PIL_FORMATS[fmt], width=width, height=height)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
@dataclass
class ScanResult:
    scan_id: str
    status: str                 # "recyclable" | "general" | "no_item"
    profile: str                # "bottle" | "can" | "general" | "no_contour"
    features: dict
    elapsed_ms: float
    detection_rgb: np.ndarray   # overlay view
    edges_rgb: np.ndarray       # edge-map view
    original_rgb: np.ndarray
    bbox: tuple | None = None   # (x, y, w, h) in pipeline (resized) coordinates
    confidence: float | None = None  # the current rule-based model gives none
    raw: dict = field(default_factory=dict, repr=False)


def analyze(image: LoadedImage) -> ScanResult:
    """Run the existing SortSnap pipeline on an uploaded image."""
    rgb = np.asarray(image.to_pil())
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    start = time.perf_counter()
    out = run_pipeline(bgr)  # <-- the existing computer-vision model
    elapsed_ms = (time.perf_counter() - start) * 1000

    category, profile = out["category"], out["profile"]
    status = "no_item" if category is None else category
    contour = out.get("contour")
    resized = out.get("resized", out["outline"])
    bbox = cv2.boundingRect(contour) if contour is not None else None

    return ScanResult(
        scan_id=uuid.uuid4().hex[:6].upper(),
        status=status,
        profile=profile,
        features={k: float(v) for k, v in (out.get("features") or {}).items()},
        elapsed_ms=elapsed_ms,
        detection_rgb=render_detection(resized, contour, status, profile),
        edges_rgb=render_edges(out.get("edges"), contour, status),
        original_rgb=cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
        bbox=bbox,
        raw={"category": category, "profile": profile},
    )


# --------------------------------------------------------------------------- #
# Visualisation (drawn on the pipeline's own resized image)
# --------------------------------------------------------------------------- #
INK = (25, 25, 25)
IVORY = (248, 247, 242)
STATUS_RGB = {
    "recyclable": (95, 142, 110),  # muted green
    "general": (120, 120, 115),    # neutral grey
    "no_item": (176, 87, 75),      # muted red
}
_VIEW_SIDE = 800


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _scaled(img: np.ndarray, contour):
    h, w = img.shape[:2]
    s = _VIEW_SIDE / max(h, w)
    big = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    c = None if contour is None else np.round(contour.astype(np.float64) * s).astype(np.int32)
    return big, c


def _corner_brackets(draw: ImageDraw.ImageDraw, x, y, w, h, color, length=30, width=4):
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        draw.line([(cx, cy), (cx + dx * length, cy)], fill=color, width=width)
        draw.line([(cx, cy), (cx, cy + dy * length)], fill=color, width=width)


def _tag(draw: ImageDraw.ImageDraw, x, y, text, bg, fg=(255, 255, 255)):
    font = _font(24)
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    pad_x, pad_y = 12, 8
    tw, th = r - l + 2 * pad_x, b - t + 2 * pad_y
    y = max(0, y - th)
    draw.rectangle([x, y, x + tw, y + th], fill=bg)
    draw.text((x + pad_x - l, y + pad_y - t), text, font=font, fill=fg)


def render_detection(resized_bgr: np.ndarray, contour, status: str, profile: str) -> np.ndarray:
    big_bgr, c = _scaled(resized_bgr, contour)
    rgb = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2RGB)
    accent = STATUS_RGB[status]

    if c is None:
        pil = Image.fromarray(rgb)
        _tag(ImageDraw.Draw(pil), 12, 40, "NO OUTLINE FOUND", accent)
        return np.asarray(pil)

    # translucent fill of the detected item + crisp outline
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.drawContours(mask, [c], -1, 255, thickness=-1)
    tint = np.zeros_like(rgb)
    tint[:] = accent
    m = mask.astype(bool)
    rgb[m] = (rgb[m] * 0.78 + tint[m] * 0.22).astype(np.uint8)
    cv2.drawContours(rgb, [c], -1, accent, 3, lineType=cv2.LINE_AA)

    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    x, y, w, h = cv2.boundingRect(c)
    pad = 10
    x, y = max(0, x - pad), max(0, y - pad)
    w = min(pil.width - 1 - x, w + 2 * pad)
    h = min(pil.height - 1 - y, h + 2 * pad)
    _corner_brackets(draw, x, y, w, h, INK)

    # centroid crosshair
    mo = cv2.moments(c)
    if mo["m00"]:
        cx, cy = int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"])
        draw.line([(cx - 9, cy), (cx + 9, cy)], fill=INK, width=2)
        draw.line([(cx, cy - 9), (cx, cy + 9)], fill=INK, width=2)

    label = {"recyclable": "RECYCLABLE", "general": "GENERAL"}.get(status, "")
    shape = {"bottle": "BOTTLE PROFILE", "can": "CAN PROFILE"}.get(profile, "NO PROFILE MATCH")
    _tag(draw, x, y, f"{label} · {shape}", accent)
    return np.asarray(pil)


def render_edges(edges, contour, status: str) -> np.ndarray:
    if edges is None:
        return np.full((10, 10, 3), IVORY, np.uint8)
    big, c = _scaled(edges, contour)
    rgb = np.empty((*big.shape[:2], 3), np.uint8)
    rgb[:] = IVORY
    rgb[big > 127] = INK
    if c is not None:
        cv2.drawContours(rgb, [c], -1, STATUS_RGB[status], 3, lineType=cv2.LINE_AA)
    return rgb


# --------------------------------------------------------------------------- #
# Explaining the rule-based decision (thresholds come from config.py)
# --------------------------------------------------------------------------- #
FEATURE_INFO = {
    "aspect_ratio": ("Aspect ratio", "How elongated the outline is"),
    "solidity": ("Solidity", "Area ÷ convex hull: how full and smooth"),
    "extent": ("Extent", "Area ÷ bounding box"),
    "circularity": ("Circularity", "4π·area ÷ perimeter²"),
}


def _rules(prefix: str) -> dict:
    return {
        "aspect_ratio": (getattr(cfg, f"{prefix}_AR_MIN"), getattr(cfg, f"{prefix}_AR_MAX")),
        "solidity": (getattr(cfg, f"{prefix}_SOLIDITY_MIN"), None),
        "extent": (getattr(cfg, f"{prefix}_EXTENT_MIN"), None),
        "circularity": (getattr(cfg, f"{prefix}_CIRCULARITY_MIN"), None),
    }


def _check(value, rule):
    lo, hi = rule
    ok = value >= lo and (hi is None or value <= hi)
    text = f"{lo:.2f} – {hi:.2f}" if hi is not None else f"≥ {lo:.2f}"
    return ok, text


def decision_trace(features: dict) -> list[dict]:
    """One row per feature: value and whether it satisfies each profile's rule."""
    if not features:
        return []
    can, bottle = _rules("CAN"), _rules("BOTTLE")
    rows = []
    for key, (label, hint) in FEATURE_INFO.items():
        v = features[key]
        can_ok, can_txt = _check(v, can[key])
        bot_ok, bot_txt = _check(v, bottle[key])
        rows.append({"key": key, "label": label, "hint": hint, "value": v,
                     "can_ok": can_ok, "can_rule": can_txt, "bottle_ok": bot_ok, "bottle_rule": bot_txt})
    return rows


# --------------------------------------------------------------------------- #
# Copy for results (descriptive text, not predictions)
# --------------------------------------------------------------------------- #
PROFILE_COPY = {
    "bottle": ("Bottle-like container", "Elongated, rigid outline. This profile covers bottles and tall cans."),
    "can": ("Can- or jar-like container", "Compact, round, rigid outline. This profile covers cans, jars and lids."),
    "general": ("No container shape matched", "The outline didn't fit the bottle or can profile, so the model defaults to general waste."),
    "no_contour": ("No measurable outline", "An outline was found but was too small or broken to measure, so the model defaults to general waste."),
}

# The model's binary label mapping (README §2 / config.RECYCLABLE)
LABEL_GROUPS = {
    "recyclable": [("plastic", "Plastic"), ("metal", "Metal"), ("glass", "Glass")],
    "general": [("paper", "Paper"), ("paper", "Cardboard"), ("general", "Other")],
}

DISPOSAL_GUIDE = {
    "recyclable": {
        "title": "Recyclable",
        "bin": "Recycling bin",
        "recommendation": "Empty it, give it a quick rinse, and place it in your recycling bin.",
        "steps": [
            "Pour out any leftover liquid or food.",
            "A quick rinse is enough. It doesn't need to be spotless.",
            "Follow your local rule on whether caps and lids stay on.",
            "Put recyclables in the bin loose, not inside a plastic bag.",
        ],
    },
    "general": {
        "title": "General waste",
        "bin": "General waste bin",
        "recommendation": "Place it in the general waste bin, unless one of the exceptions below applies.",
        "steps": [
            "Clean, dry paper or cardboard is usually recyclable. This model groups paper with general waste because it judges shape only.",
            "Food scraps and garden waste go in compost or organics collection where it exists.",
            "Soft plastics (bags, film, wrappers) often need a separate drop-off point.",
            "If you're unsure, check your local council's sorting guide.",
        ],
    },
    "no_item": {
        "title": "No item detected",
        "bin": "Try another photo",
        "recommendation": "SortSnap couldn't find a clear outline. Retake the photo with these tips:",
        "steps": [
            "Photograph one item at a time.",
            "Use a plain, contrasting background.",
            "Keep the item centred and filling most of the frame.",
            "Avoid strong shadows and glare.",
        ],
    },
}


def load_reference_metrics() -> dict:
    """Read the pipeline's held-out evaluation numbers from results/tables (if present)."""
    metrics: dict = {}
    try:
        with open(ROOT / "results/tables/comparison_test.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["method"].lower().startswith("proposed"):
                    metrics.update(accuracy=float(row["accuracy"]), macro_f1=float(row["macro_f1"]),
                                   n=int(row["n"]), avg_ms=float(row["avg_ms_per_image"]))
    except (OSError, KeyError, ValueError):
        pass
    try:
        with open(ROOT / "results/tables/timing.csv", newline="") as f:
            metrics["timing"] = {r["step"]: float(r["mean_ms"]) for r in csv.DictReader(f)}
    except (OSError, KeyError, ValueError):
        pass
    return metrics
