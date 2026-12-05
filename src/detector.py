"""Focoos detector wrapper: find plates/bowls on a tray, crop them, and route each
plate as 'clean' (no VLM needed) or 'food' (send crop to the VLM).

Usage:
    from src.detector import scan_tray, load_detector
    scan = scan_tray("photo.jpg")
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

MODEL_NAME = "fai-detr-l-obj365"

# Containers we crop (Objects365 label names).
PLATE_LABELS = {"Plate", "Bowl/Basin", "Pot/Pan", "Tray"}
NAPKIN_LABELS = {"Napkin", "Tissue", "Paper Towel"}
# Objects365 food-like classes. Anything in here inside a plate box means "food".
FOOD_LABELS = {
    "Pasta", "Rice", "Bread", "Steak", "Meat ball", "Chicken", "French Fries", "Potato",
    "Broccoli", "Carrot", "Lettuce", "Pizza", "Cheese", "Egg", "Sausage", "Dessert", "Cake",
    "Hamburger", "Sandwich", "Hot dog", "Noodles", "Dumpling", "Pie", "Cookies", "Donut",
    "Tomato", "Cucumber", "Pepper", "Onion", "Corn", "Cabbage", "Mushroom", "Green beans",
    "Eggplant", "Asparagus", "Celery", "Garlic", "Green Onion", "Spring Rolls", "Shrimp",
    "Crab", "Fish", "Scallop", "Oyster", "Sushi", "Baozi", "Rice Cooker", "Bread/bun",
    "Apple", "Banana", "Orange/Tangerine", "Lemon", "Strawberry", "Grapes", "Pear", "Peach",
    "Watermelon", "Kiwi fruit", "Pineapple", "Mango", "Cherry", "Plum", "Avocado",
    "Pomegranate", "Coconut", "Durian", "Papaya", "Hamimelon", "Red Cabbage", "Radish",
    "Okra", "Pumpkin", "Potato", "Yam", "Ginger", "Nuts", "Candy", "Chips", "Egg tart",
    "Ice cream", "Pudding",
}
FOOD_LABELS_LOWER = {s.lower() for s in FOOD_LABELS}

DET_THRESHOLD = 0.30       # global detection threshold
PLATE_MIN_CONF = 0.35      # plate/bowl confidence
FOOD_MIN_CONF = 0.30
INSIDE_FRAC = 0.5          # fraction of a food box that must lie inside a plate box
PLATE_NMS_IOU = 0.6        # merge duplicate plate/bowl boxes
# Objects365 misses amorphous leftovers (mash, sauce). Second, pixel-level check:
# fraction of inner-disc pixels whose LAB colour is far (> RESIDUE_DIST) from the plate
# rim's median colour. Above RESIDUE_MIN the plate goes to the VLM.
# Calibrated on the team's 40 photos (clean_* vs m*): it separates only part of the
# clean plates (patterned plates look "dirty"), but gives zero false cleans there.
RESIDUE_DIST = 20.0
RESIDUE_MIN = 0.64
NAPKIN_MIN_CONF = 0.5

_MODEL = None
_DEVICE = None


@dataclass
class Plate:
    idx: int
    label: str                      # Plate | Bowl/Basin | whole_image
    bbox: list[int]                 # [x1, y1, x2, y2] in original image pixels
    conf: float
    crop: Image.Image = field(repr=False)
    food_labels: list[str] = field(default_factory=list)
    food_area_frac: float = 0.0     # union-ish area of food boxes / plate area (fallback proxy)
    napkin: bool = False
    residue_frac: float = 0.0       # saturated-pixel fraction in the inner disc

    @property
    def route(self) -> str:
        """'clean' -> no VLM, leftover 0%. 'food' -> send crop to VLM."""
        return "food" if (self.food_labels or self.napkin or self.residue_frac >= RESIDUE_MIN) else "clean"


@dataclass
class TrayScan:
    plates: list[Plate]
    detector_ms: float
    image_size: tuple[int, int]
    raw: list[dict] = field(default_factory=list, repr=False)


def load_detector():
    """Load the Focoos model once (cached). Picks MPS/CUDA/CPU automatically."""
    global _MODEL
    if _MODEL is None:
        from focoos import ModelManager

        _MODEL = ModelManager.get(MODEL_NAME)
    return _MODEL


def _to_pil(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return Image.open(image).convert("RGB")


def _area(b) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def _iou(a, b) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u else 0.0


def residue_fraction(crop: Image.Image) -> float:
    lab = np.asarray(crop.convert("RGB").resize((128, 128)).convert("LAB")).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    rr = np.sqrt((xx - 64) ** 2 + (yy - 64) ** 2) / 64
    inner, ring = rr < 0.6, (rr > 0.75) & (rr < 0.92)
    ref = np.median(lab[ring], axis=0)
    dist = np.sqrt(((lab - ref) ** 2).sum(-1))
    return float((dist[inner] > RESIDUE_DIST).mean())


def _is_food(label: str) -> bool:
    return label in FOOD_LABELS or label.lower() in FOOD_LABELS_LOWER


def scan_tray(image, threshold: float = DET_THRESHOLD, pad: float = 0.03) -> TrayScan:
    """Run detection on a tray photo.

    Returns a TrayScan with one Plate per plate/bowl box. Each plate carries its crop,
    the food labels found inside, a napkin flag and its route ('clean' | 'food').
    If no plate is found, the whole image is treated as a single plate.
    """
    model = load_detector()
    pil = _to_pil(image)
    W, H = pil.size

    t0 = time.perf_counter()
    res = model.infer(np.asarray(pil), threshold=threshold)
    detector_ms = (time.perf_counter() - t0) * 1000

    dets = [
        {"label": d.label, "conf": float(d.conf), "bbox": [int(v) for v in d.bbox]}
        for d in res.detections
        if d.bbox is not None and d.label is not None
    ]

    # Plates, highest confidence first, with simple NMS (a bowl and plate on the same spot).
    cands = sorted(
        (d for d in dets if d["label"] in PLATE_LABELS and d["conf"] >= PLATE_MIN_CONF),
        key=lambda d: -d["conf"],
    )
    plate_dets: list[dict] = []
    for d in cands:
        if all(_iou(d["bbox"], p["bbox"]) < PLATE_NMS_IOU for p in plate_dets):
            # also drop a box almost fully contained in a bigger, kept plate
            if all(_inter(d["bbox"], p["bbox"]) / max(_area(d["bbox"]), 1) < 0.85 for p in plate_dets):
                plate_dets.append(d)

    if not plate_dets:
        plate_dets = [{"label": "whole_image", "conf": 0.0, "bbox": [0, 0, W, H]}]

    foods = [d for d in dets if _is_food(d["label"]) and d["conf"] >= FOOD_MIN_CONF]
    napkins = [d for d in dets if d["label"] in NAPKIN_LABELS and d["conf"] >= NAPKIN_MIN_CONF]

    # Order plates left-to-right, top-to-bottom for stable indices.
    plate_dets.sort(key=lambda d: (d["bbox"][1] // max(H // 3, 1), d["bbox"][0]))

    plates: list[Plate] = []
    for i, pd in enumerate(plate_dets):
        b = pd["bbox"]
        parea = max(_area(b), 1)
        inside = [f for f in foods if _inter(f["bbox"], b) / max(_area(f["bbox"]), 1) >= INSIDE_FRAC]
        nap = any(_inter(n["bbox"], b) / max(_area(n["bbox"]), 1) >= INSIDE_FRAC for n in napkins)
        food_frac = min(1.0, sum(_inter(f["bbox"], b) for f in inside) / parea)

        px, py = int((b[2] - b[0]) * pad), int((b[3] - b[1]) * pad)
        box = (max(0, b[0] - px), max(0, b[1] - py), min(W, b[2] + px), min(H, b[3] + py))
        crop = pil.crop(box)
        residue = residue_fraction(crop)
        plates.append(
            Plate(
                idx=i,
                label=pd["label"],
                bbox=b,
                conf=pd["conf"],
                crop=crop,
                food_labels=sorted({f["label"] for f in inside}),
                food_area_frac=round(food_frac, 3),
                napkin=nap,
                residue_frac=round(residue, 3),
            )
        )

    return TrayScan(plates=plates, detector_ms=round(detector_ms, 1), image_size=(W, H), raw=dets)


if __name__ == "__main__":
    import sys

    load_detector()
    for p in sys.argv[1:]:
        s = scan_tray(p)
        print(f"{p}: {len(s.plates)} plates, {s.detector_ms} ms")
        for pl in s.plates:
            print(f"  #{pl.idx} {pl.label} {pl.conf:.2f} {pl.bbox} route={pl.route} "
                  f"food={pl.food_labels} napkin={pl.napkin} frac={pl.food_area_frac} residue={pl.residue_frac}")
        print("  raw:", [(d["label"], round(d["conf"], 2)) for d in s.raw])
