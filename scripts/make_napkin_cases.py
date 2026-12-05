"""Edge case 'napkin over food': overlay a synthetic paper napkin on dataset photos.

The true dish and leftover stay known (from labels.csv), so we can check that the
pipeline sends these plates to review instead of guessing. Clearly SIMULATED: say so in the pitch.
Run: python scripts/make_napkin_cases.py
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "data/photos"
CASES = [("m09_a.jpg", "edge_napkin_1.jpg", 11), ("m12_a.jpg", "edge_napkin_2.jpg", 23)]


def napkin(img: Image.Image, seed: int) -> Image.Image:
    rnd = random.Random(seed)
    w, h = img.size
    cx, cy = w * rnd.uniform(0.45, 0.55), h * rnd.uniform(0.45, 0.55)
    r = min(w, h) * 0.30
    # crumpled outline: irregular polygon around the plate centre (covers most of the food)
    pts = []
    for i in range(14):
        a = i / 14 * 6.283
        rr = r * rnd.uniform(0.75, 1.15)
        pts.append((cx + rr * __import__("math").cos(a) * 1.25, cy + rr * __import__("math").sin(a)))
    shadow = Image.new("L", img.size, 0)
    ImageDraw.Draw(shadow).polygon([(x + 14, y + 18) for x, y in pts], fill=110)
    img = Image.composite(Image.new("RGB", img.size, (60, 60, 60)), img, shadow.filter(ImageFilter.GaussianBlur(18)))
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    paper = Image.new("RGB", img.size, (246, 245, 240))
    d = ImageDraw.Draw(paper)
    for _ in range(9):  # folds and creases
        x0, y0 = cx + rnd.uniform(-r, r), cy + rnd.uniform(-r, r)
        d.line([(x0, y0), (x0 + rnd.uniform(-r, r), y0 + rnd.uniform(-r, r))], fill=(214, 212, 205), width=4)
    paper = paper.filter(ImageFilter.GaussianBlur(2))
    return Image.composite(paper, img, mask.filter(ImageFilter.GaussianBlur(1.5)))


if __name__ == "__main__":
    for src, dst, seed in CASES:
        napkin(Image.open(PHOTOS / src).convert("RGB"), seed).save(PHOTOS / dst, quality=88)
        print(f"{src} -> {dst}")
