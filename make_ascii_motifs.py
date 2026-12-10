import json
from PIL import Image

# Characters from darkest/densest to lightest/sparsest
ASCII_RAMP = "@%#*+=-:. "

# Update these paths to your local image files
IMAGES = {
    "plastic_bag_1": ("plastic_bag_1.jpg", "#b91c1c"),
    "paper_bag": ("paper_bag.jpg", "#b45309"),
    "can_1": ("can_1.jpg", "#dc2626"),
    "can_2": ("can_2.jpg", "#15803d"),
}


def image_to_ascii_rows(path: str, cols: int = 34, rows: int = 20) -> list[str]:
    img = Image.open(path).convert("L")

    # Trim near-white background so the trash item fills the ASCII grid nicely
    bbox = img.point(lambda px: 255 if px < 242 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)

    # Compensate for terminal/monospace character height being ~1.8x width
    resized = img.resize((cols, rows), Image.Resampling.LANCZOS)
    pixels = resized.load()

    ascii_rows = []
    for r in range(rows):
        line = []
        for c in range(cols):
            val = pixels[c, r]  # 0 (dark) .. 255 (white)
            if val > 245:
                line.append(" ")
            else:
                idx = int((val / 255) * (len(ASCII_RAMP) - 1))
                line.append(ASCII_RAMP[idx])
        ascii_rows.append("".join(line).rstrip())
    return ascii_rows


def main():
    motifs = []
    for idx, (name, (path, color)) in enumerate(IMAGES.items()):
        rows = image_to_ascii_rows(path, cols=34, rows=20)
        motifs.append(
            {
                "name": name,
                "x": 0.06 + (idx % 2) * 0.72,
                "y": 0.10 + (idx // 2) * 0.56,
                "vx": 0.05 if idx % 2 == 0 else -0.05,
                "vy": 0.025 if idx < 2 else -0.025,
                "color": color,
                "rows": rows,
            }
        )

    print("const motifs = " + json.dumps(motifs, indent=2) + ";")


if __name__ == "__main__":
    main()