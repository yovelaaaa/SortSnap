"""ASCII illustrations for the SortSnap UI (decorative only, never model output)."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from PIL import Image

RAMP = " .:-=+*#%@"  # light -> dense


def image_to_ascii(path: Path, cols: int = 30, char_aspect: float = 0.6) -> list[str]:
    """Turn a product-style photo (item on a light background) into ASCII rows.

    char_aspect = glyph width / line height (JetBrains Mono at line-height 1 is about 0.6).
    """
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    luma = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    chroma = arr.max(axis=2) - arr.min(axis=2)

    # crop to the item (anything not near-white or noticeably coloured)
    fg = (luma < 232) | (chroma > 34)
    ys, xs = np.nonzero(fg)
    if len(xs):
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    w, h = img.size
    rows = max(6, round(h / w * cols * char_aspect))
    small = np.asarray(img.resize((cols, rows), Image.Resampling.BOX), dtype=np.float32)
    s_luma = small @ np.array([0.299, 0.587, 0.114], np.float32)
    s_chroma = small.max(axis=2) - small.min(axis=2)

    lines = []
    for r in range(rows):
        line = []
        for c in range(cols):
            lum, sat = s_luma[r, c], s_chroma[r, c]
            if lum > 238 and sat < 26:
                line.append(" ")
                continue
            score = min(1.0, (255 - lum) / 255 * 1.2 + sat / 255 * 0.5 + 0.12)
            line.append(RAMP[max(1, min(len(RAMP) - 1, int(score * (len(RAMP) - 1))))])
        lines.append("".join(line).rstrip())
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return lines


# Hand-drawn step illustrations for "How it works"
SNAP = r"""
      .------.
  .---'  ()  '------.
  |   .--------.  o |
  |  /  .----.  \   |
  | |  /  __  \  |  |
  | |  | (__) |  |  |
  | |  \      /  |  |
  |  \  '----'  /   |
  |   '--------'    |
  '-----------------'
"""

IDENTIFY = r"""
  +--[ bottle? ]-------+
  |       .--.         |
  |       |  |    +    |
  |      /    \        |
  |     |      |       |
  |     |  ##  |       |
  |     |  ##  |       |
  |     '------'       |
  +--------------------+
   ar 2.3  sol 0.80
"""

SORT = r"""
   .-------.  .-------.
   |=======|  |=======|
   |       |  |       |
   |  <=>  |  |   x   |
   |       |  |       |
   |  RCY  |  |  GEN  |
   '-------'  '-------'
       ^
       '-- your item
"""

# Upload-area icon (also mirrored in styles.css for the dropzone)
UPLOAD = r"""
      /\
     /  \
      ||
  .-  ||  -.
  |  '--'  |
  '--------'
"""


def pre(text: str) -> str:
    """Strip the leading newline of a raw block for <pre> use (HTML-escaped)."""
    return html.escape(text.strip("\n"))
