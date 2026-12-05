"""Demo trays: 2-3 real plate photos placed side by side on a tray background.
The dataset has one plate per photo; a canteen camera sees the whole tray.
Run: python scripts/make_demo_trays.py  ->  data/demo/tray_*.jpg
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PHOTOS, OUT = ROOT / "data/photos", ROOT / "data/demo"
TRAYS = {  # name: plates (order on the tray = order to tick in the app)
    "tray_marco.jpg": ["m08_a.jpg", "m03_a.jpg", "clean_04.jpg"],   # 55% chicken, 12% roast beef, clean
    "tray_napkin.jpg": ["edge_napkin_1.jpg", "m16_a.jpg"],           # napkin over bratwurst, pancakes 16%
}
CELL = 620


def square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((CELL, CELL))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, plates in TRAYS.items():
        pad = 30
        tray = Image.new("RGB", (len(plates) * (CELL + pad) + pad, CELL + 2 * pad), (196, 190, 178))
        ImageDraw.Draw(tray).rectangle([4, 4, tray.width - 5, tray.height - 5], outline=(150, 144, 132), width=8)
        for i, p in enumerate(plates):
            tray.paste(square(Image.open(PHOTOS / p).convert("RGB")), (pad + i * (CELL + pad), pad))
        tray.save(OUT / name, quality=88)
        print(name, tray.size)
