"""Stand-ins used by app.py until the real modules are pushed.

- fake_process_tray: mimics src.pipeline.process_tray (same TrayResult shape).
- fallback_plate_metrics: mimics src.metrics.plate_metrics.
Emission factors and the grid factor below are PLACEHOLDERS: the real values are
in data/emission_factors.csv, with a cited source.
"""
import random
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image

CROPS_DIR = Path("data/crops")
LEFTOVER_STEPS = [0, 25, 50, 75, 100]

# PLACEHOLDER kg CO2e per kg of food, by menu category (cited values are in data/emission_factors.csv).
PLACEHOLDER_FACTORS = {
    "pasta": 1.6, "rice": 4.5, "poultry": 9.9, "beef": 60.0, "pork": 12.3,
    "fish": 13.6, "cheese": 23.9, "eggs": 4.7, "legumes": 1.0, "potatoes": 0.5,
    "vegetables": 0.5, "fruit": 0.9, "bread": 1.6, "dessert": 3.0,
}


def _load_image(image) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


def fake_process_tray(image, order: list[str]) -> dict:
    """Return a TrayResult with random but plausible values."""
    img = _load_image(image)
    tray_id = datetime.now().strftime("%H%M%S") + "-" + uuid.uuid4().hex[:4]
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    w, h = img.size
    plates, vlm_calls = [], 0
    for i, dish_id in enumerate(order):
        # fake crop: a vertical slice of the photo per ordered dish
        crop = img.crop((i * w // len(order), 0, (i + 1) * w // len(order), h))
        crop.thumbnail((768, 768))
        crop_path = CROPS_DIR / f"{tray_id}_{i}.jpg"
        crop.save(crop_path, quality=85)
        leftover = random.choice(LEFTOVER_STEPS)
        if leftover == 0:
            plates.append({"dish_id": dish_id, "leftover_pct": 0, "confidence": 1.0,
                           "status": "clean", "used_vlm": False, "crop_path": str(crop_path),
                           "vlm_ms": 0.0, "prompt_tokens": 0, "output_tokens": 0})
            continue
        vlm_calls += 1
        conf = round(random.uniform(0.35, 0.95), 2)
        status = "ok" if conf >= 0.5 else "to_review"
        plates.append({"dish_id": dish_id if status == "ok" else "unknown",
                       "leftover_pct": leftover, "confidence": conf, "status": status,
                       "used_vlm": True, "crop_path": str(crop_path),
                       "vlm_ms": round(random.uniform(1500, 4000), 1),
                       "prompt_tokens": random.randint(300, 450), "output_tokens": random.randint(20, 35)})
    detector_ms = round(random.uniform(200, 320), 1)
    return {"tray_id": tray_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "order": order, "detector_ms": detector_ms, "vlm_calls": vlm_calls,
            "total_ms": round(detector_ms + sum(p["vlm_ms"] for p in plates), 1),
            "plates": plates, "mock": True}


def fallback_plate_metrics(dish: dict | None, leftover_pct: int | None) -> dict:
    """Same output shape as src.metrics.plate_metrics; dish is a menu item dict."""
    zero = {"consumed_pct": 0.0, "wasted_g": 0.0, "wasted_eur": 0.0, "wasted_kg_co2e": 0.0,
            "consumed": {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}}
    if dish is None or leftover_pct is None:
        return zero
    left = leftover_pct / 100
    wasted_g = dish["portion_g"] * left
    factor = PLACEHOLDER_FACTORS.get(dish["category"], 2.0)
    return {
        "consumed_pct": 100 - leftover_pct,
        "wasted_g": round(wasted_g, 1),
        "wasted_eur": round(dish["portion_cost_eur"] * left, 2),
        "wasted_kg_co2e": round(wasted_g / 1000 * factor, 3),
        "consumed": {k: round(dish[k] * (1 - left), 1) for k in ("kcal", "protein_g", "carbs_g", "fat_g")},
    }
