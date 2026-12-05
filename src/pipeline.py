"""End-to-end tray processing.

    from src.pipeline import process_tray, warmup
    warmup()                                   # once at app start
    result = process_tray("photo.jpg", ["pasta_pomodoro", "pollo_arrosto"])

process_tray is synchronous: it returns after the VLM has answered for every plate.
image: file path, PIL.Image or numpy array (RGB).
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime
from pathlib import Path

from src import detector, vlm
from src.matcher import match_plates
from src.menu import Menu, load_emission_factors, load_menu
from src.metrics import tray_metrics

ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = ROOT / "data" / "crops"
MENU_PATHS = [ROOT / "data" / "menu_today.json", ROOT / "data" / "menu_example.json"]
FACTORS_PATH = ROOT / "data" / "emission_factors.csv"

# Plain qwen3-vl:2b ignores think=False in Ollama and spends num_predict on reasoning
# (empty answer). The instruct build answers directly.
VLM_MODEL = os.environ.get("MENSA_VLM_MODEL", "qwen3-vl:2b-instruct")

_MENU: Menu | None = None
_FACTORS = None
LAST_WARMUP: dict = {}


def vlm_config(model: str | None = None) -> vlm.VLMConfig:
    return vlm.VLMConfig(model=model or VLM_MODEL)


def get_menu() -> Menu:
    global _MENU
    if _MENU is None:
        path = next(p for p in MENU_PATHS if p.exists())
        _MENU = load_menu(path)
    return _MENU


def get_factors():
    global _FACTORS
    if _FACTORS is None:
        _FACTORS = load_emission_factors(FACTORS_PATH)
    return _FACTORS


def warmup(model: str | None = None) -> float:
    """Load Focoos and the VLM into memory so the first tray is fast. Returns total seconds;
    details (detector_s, vlm_s, vlm_error) are kept in LAST_WARMUP."""
    from PIL import Image

    t0 = time.perf_counter()
    detector.load_detector()
    detector.scan_tray(Image.new("RGB", (640, 480), "white"))
    t1 = time.perf_counter()
    cfg = vlm_config(model)
    cfg.timeout_s = 300  # cold model load from disk can take > 30 s on 8 GB
    err = None
    try:
        vlm.warmup(cfg)
    except Exception as e:  # never block app start; first tray will load it instead
        err = f"{type(e).__name__}: {e}"
    t2 = time.perf_counter()
    LAST_WARMUP.update(detector_s=round(t1 - t0, 2), vlm_s=round(t2 - t1, 2), vlm_error=err)
    return round(t2 - t0, 2)


def _vlm_dict(r: vlm.VLMResult) -> dict:
    return {
        "dish_id": r.dish_id,
        "leftover_pct": r.leftover_pct if r.leftover_pct is not None else 0,
        "confidence": r.confidence,
        "vlm_ms": round(r.vlm_ms, 1),
        "prompt_tokens": r.prompt_tokens,
        "output_tokens": r.output_tokens,
        "error": None if r.ok else (r.error or "vlm error"),
    }


def process_tray(
    image,
    order: list[str],
    tray_id: str | None = None,
    menu: Menu | None = None,
    factors=None,
    candidates: str = "order",      # "order" (cascade) | "menu" (full menu, bench "middle")
    vlm_on_clean: bool = False,     # True = send every crop to the VLM (bench "middle")
    save_crops: bool = True,
    model: str | None = None,
) -> dict:
    t_start = time.perf_counter()
    menu = menu or get_menu()
    factors = factors or get_factors()
    config = vlm_config(model)
    tray_id = tray_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

    scan = detector.scan_tray(image)
    if save_crops:
        CROPS_DIR.mkdir(parents=True, exist_ok=True)

    cand_ids = menu.ids() if candidates == "menu" else [d for d in order if d in menu.items]
    cands = menu.candidates(cand_ids)

    plates_in: list[dict] = []
    vlm_ms = 0.0
    vlm_calls = prompt_tokens = output_tokens = 0
    for pl in scan.plates:
        crop_path = None
        if save_crops:
            crop_path = str(CROPS_DIR / f"{tray_id}_{pl.idx}.jpg")
            pl.crop.save(crop_path, quality=85)
        d = {
            "plate_idx": pl.idx, "route": pl.route, "crop_path": crop_path, "bbox": pl.bbox,
            "food_labels": pl.food_labels, "napkin": pl.napkin,
            "food_area_frac": max(pl.food_area_frac, pl.residue_frac), "vlm": None,
        }
        if (pl.route == "food" or vlm_on_clean) and cands:
            v = _vlm_dict(vlm.classify_plate(pl.crop, cands, config=config))
            d["vlm"] = v
            vlm_calls += 1
            vlm_ms += v["vlm_ms"]
            prompt_tokens += v["prompt_tokens"]
            output_tokens += v["output_tokens"]
        plates_in.append(d)

    plates = match_plates(order, plates_in)
    # Extra clean plates that match no ordered dish carry no information: leave them out of totals.
    counted = [p for p in plates if not (p["status"] == "clean" and p["dish_id"] == "unknown")]
    totals = tray_metrics(counted, menu, factors)

    return {
        "tray_id": tray_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "order": list(order),
        "plates": plates,
        "totals": totals,
        "detector_ms": scan.detector_ms,
        "vlm_ms": round(vlm_ms, 1),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
        "vlm_calls": vlm_calls,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "n_plates_detected": len(scan.plates),
        "vlm_model": config.model,
    }


if __name__ == "__main__":
    import json
    import sys

    print(warmup(), LAST_WARMUP)
    order = sys.argv[2:] or get_menu().ids()[:2]
    print(json.dumps(process_tray(sys.argv[1], order), indent=1, default=str))
