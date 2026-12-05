"""Assign detected plates to the ordered dishes.

Rules (system design, section 2.5 and 7):
- VLM plates first, most confident first: a dish_id still in the order is assigned.
  confidence < 0.5 -> to_review. 'unknown' or already-assigned dish -> to_review, dish 'unknown'.
- VLM error -> fallback: leftover from the detector proxy (food area / plate area),
  dish by elimination, source 'fallback'.
- Clean plates take the remaining ordered dishes by elimination (all 0% leftover,
  so which-is-which does not matter). Extra clean plates -> dish 'unknown', status 'clean'.
- Ordered dishes never seen -> status 'not_seen', counted as eaten.
"""

from __future__ import annotations

CONF_REVIEW = 0.5
LEVELS = (0, 25, 50, 75, 100)


def _snap(pct: float) -> int:
    return min(LEVELS, key=lambda v: abs(v - pct))


def _base(p: dict) -> dict:
    return {
        "plate_idx": p.get("plate_idx"),
        "dish_id": "unknown",
        "leftover_pct": 0,
        "confidence": 0.0,
        "status": "to_review",
        "source": "detector",
        "used_vlm": False,
        "crop_path": p.get("crop_path"),
        "bbox": p.get("bbox"),
        "food_labels": p.get("food_labels", []),
        "napkin": p.get("napkin", False),
        "food_area_frac": p.get("food_area_frac"),
        "vlm_ms": 0.0,
        "prompt_tokens": 0,
        "output_tokens": 0,
    }


def match_plates(order: list[str], plates: list[dict]) -> list[dict]:
    """plates: one dict per detected plate with keys plate_idx, route ('clean'|'food'),
    crop_path, bbox, food_labels, napkin, food_area_frac and, for VLM plates, 'vlm' (the
    classify_plate() dict). Returns the final PlateResult dicts (detected plates + not_seen)."""
    remaining = list(order)
    out: list[dict] = []

    vlm_plates = [p for p in plates if p.get("vlm") is not None]
    ok_vlm = sorted((p for p in vlm_plates if not p["vlm"].get("error")),
                    key=lambda p: -p["vlm"].get("confidence", 0))
    err_vlm = [p for p in vlm_plates if p["vlm"].get("error")]
    clean = [p for p in plates if p.get("vlm") is None]

    for p in ok_vlm:
        v = p["vlm"]
        r = _base(p)
        r.update(used_vlm=True, source="vlm", leftover_pct=_snap(v["leftover_pct"]),
                 confidence=round(float(v["confidence"]), 2), vlm_ms=v.get("vlm_ms", 0.0),
                 prompt_tokens=v.get("prompt_tokens", 0), output_tokens=v.get("output_tokens", 0))
        if v["dish_id"] in remaining:
            remaining.remove(v["dish_id"])
            r["dish_id"] = v["dish_id"]
            r["status"] = "ok" if r["confidence"] >= CONF_REVIEW else "to_review"
        out.append(r)

    for p in err_vlm:
        v = p["vlm"]
        r = _base(p)
        r.update(used_vlm=True, source="fallback", vlm_ms=v.get("vlm_ms", 0.0),
                 leftover_pct=_snap(100 * p.get("food_area_frac", 0.0)), confidence=0.3)
        if remaining:
            r["dish_id"] = remaining.pop(0)
        r["status"] = "to_review"
        out.append(r)

    for p in clean:
        r = _base(p)
        r.update(status="clean", leftover_pct=0, confidence=1.0)
        if remaining:
            r["dish_id"] = remaining.pop(0)
        out.append(r)

    for d in remaining:
        r = _base({})
        r.update(dish_id=d, status="not_seen", leftover_pct=0, source="order")
        out.append(r)

    out.sort(key=lambda r: (r["plate_idx"] is None, r["plate_idx"] if r["plate_idx"] is not None else 0))
    return out
