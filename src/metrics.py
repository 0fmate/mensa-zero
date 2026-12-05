"""Consumption, nutrition and waste metrics for Mensa Zero (pure Python, no models).


Input plates are duck-typed: any object or dict exposing
    dish_id: str
    leftover_pct: int | float | None   (0..100)
    status: "ok" | "to_review" | "not_seen"
so the matcher and the SQLite rows can be passed in directly.

Rules (see the system design):
    plate_finished_pct = 100 - leftover_pct
    tray_finished_pct  = mean of observed plates, weighted by portion_g
    nutrition          = portion nutrition * finished fraction
    waste_g            = leftover_pct / 100 * portion_g  -> EUR and kg CO2e
    status "to_review" -> excluded from totals until the kitchen checks it
    status "not_seen"  -> assumed eaten for nutrition, excluded from tray % and waste, flagged
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

try:  # works both as `src.metrics` and when run from inside src/
    from .menu import EmissionFactor, Menu, MenuItem, Nutrition
except ImportError:  # pragma: no cover
    from menu import EmissionFactor, Menu, MenuItem, Nutrition

LEFTOVER_BINS = (0, 25, 50, 75, 100)
STATUS_OK, STATUS_REVIEW, STATUS_NOT_SEEN = "ok", "to_review", "not_seen"
STATUS_CLEAN = "clean"  # used by the matcher for detector-only clean plates (treated like "ok")


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


# ---------------------------------------------------------------------------
# Small helpers (also used by the detector fallback)
# ---------------------------------------------------------------------------

def snap_leftover(pct: float) -> int:
    """Snap any percentage to the nearest allowed bin (0/25/50/75/100)."""
    pct = max(0.0, min(100.0, float(pct)))
    return min(LEFTOVER_BINS, key=lambda b: abs(b - pct))


def clamp_pct(pct: float) -> float:
    """Keep a percentage in 0..100 without snapping (labels and kitchen corrections can be e.g. 23%)."""
    return max(0.0, min(100.0, float(pct)))


def proxy_to_leftover_pct(food_to_plate_area_ratio: float | None, full_plate_ratio: float = 0.7) -> int | None:
    """Detector fallback: food box area / plate box area -> leftover bin.

    `full_plate_ratio` is the area ratio of an untouched full portion (calibrate it on 3-5 photos).
    """
    if food_to_plate_area_ratio is None:
        return None
    return snap_leftover(100.0 * min(1.0, food_to_plate_area_ratio / full_plate_ratio))


def co2e_kg_for_grams(item: MenuItem, grams: float, factors: dict[str, EmissionFactor]) -> float | None:
    """kg CO2e embodied in `grams` of a served dish. None if no factor is available."""
    if item.co2e_kg_per_portion is not None:
        return item.co2e_kg_per_portion * grams / item.portion_g
    factor = factors.get(item.food_category)
    if factor is None:
        return None
    return grams / 1000.0 * item.raw_weight_ratio * factor.kgco2e_per_kg


# ---------------------------------------------------------------------------
# Per tray
# ---------------------------------------------------------------------------

@dataclass
class PlateMetrics:
    dish_id: str
    name: str
    status: str
    leftover_pct: float | None
    finished_pct: float | None
    waste_g: float
    waste_eur: float
    waste_kgco2e: float | None
    nutrition_consumed: dict[str, float]
    note: str = ""


@dataclass
class TrayMetrics:
    tray_finished_pct: float | None
    nutrition_consumed: dict[str, float]
    waste_g: float
    waste_eur: float
    waste_kgco2e: float
    plates: list[PlateMetrics] = field(default_factory=list)
    under_review: list[str] = field(default_factory=list)
    assumed_eaten: list[str] = field(default_factory=list)
    co2e_missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def compute_tray(plates: Iterable[Any], menu: Menu, factors: dict[str, EmissionFactor]) -> TrayMetrics:
    plate_rows: list[PlateMetrics] = []
    total_nutrition = Nutrition()
    weighted_finished = 0.0
    observed_weight = 0.0
    waste_g = waste_eur = waste_co2 = 0.0
    under_review, assumed_eaten, co2_missing = [], [], []

    for plate in plates:
        dish_id = _field(plate, "dish_id")
        status = _field(plate, "status", STATUS_OK) or STATUS_OK
        leftover = _field(plate, "leftover_pct")

        if dish_id in (None, "", "unknown") or dish_id not in menu.items:
            under_review.append(str(dish_id))
            plate_rows.append(PlateMetrics(str(dish_id), "Unknown dish", STATUS_REVIEW, leftover, None,
                                           0.0, 0.0, None, Nutrition().to_dict(), "dish not identified"))
            continue

        item = menu.get(dish_id)

        if status == STATUS_REVIEW or (status == STATUS_OK and leftover is None):
            under_review.append(dish_id)
            plate_rows.append(PlateMetrics(dish_id, item.name, STATUS_REVIEW, leftover, None,
                                           0.0, 0.0, None, Nutrition().to_dict(), "under review"))
            continue

        if status == STATUS_NOT_SEEN:
            assumed_eaten.append(dish_id)
            consumed = item.nutrition
            total_nutrition = total_nutrition + consumed
            plate_rows.append(PlateMetrics(dish_id, item.name, STATUS_NOT_SEEN, None, None,
                                           0.0, 0.0, 0.0, consumed.to_dict(), "not seen, assumed eaten"))
            continue

        leftover = clamp_pct(leftover)
        finished = 100 - leftover
        consumed = item.nutrition.scaled(finished / 100.0)
        total_nutrition = total_nutrition + consumed

        g = leftover / 100.0 * item.portion_g
        eur = leftover / 100.0 * item.cost_eur
        co2 = co2e_kg_for_grams(item, g, factors)
        if co2 is None:
            co2_missing.append(dish_id)
        waste_g += g
        waste_eur += eur
        waste_co2 += co2 or 0.0

        weighted_finished += finished * item.portion_g
        observed_weight += item.portion_g

        plate_rows.append(PlateMetrics(dish_id, item.name, STATUS_OK, leftover, finished,
                                       round(g, 1), round(eur, 2),
                                       None if co2 is None else round(co2, 4),
                                       consumed.to_dict()))

    return TrayMetrics(
        tray_finished_pct=round(weighted_finished / observed_weight, 1) if observed_weight else None,
        nutrition_consumed=total_nutrition.to_dict(),
        waste_g=round(waste_g, 1),
        waste_eur=round(waste_eur, 2),
        waste_kgco2e=round(waste_co2, 4),
        plates=plate_rows,
        under_review=under_review,
        assumed_eaten=assumed_eaten,
        co2e_missing=co2_missing,
    )


def format_student_display(tm: TrayMetrics) -> str:
    """Plain-text block for the canteen display (Gradio can show it as Markdown/code)."""
    lines = []
    lines.append("Tray finished: " + (f"{tm.tray_finished_pct:.0f}%" if tm.tray_finished_pct is not None else "n/a"))
    for p in tm.plates:
        if p.status == STATUS_OK:
            icon = "✔" if p.finished_pct == 100 else ("✗" if p.finished_pct == 0 else "◐")
            lines.append(f" {icon} {p.name:<24} {p.finished_pct:>3.0f}%")
        elif p.status == STATUS_NOT_SEEN:
            lines.append(f" · {p.name:<24}  not seen (assumed eaten)")
        else:
            lines.append(f" ? {p.name:<24}  under review")
    n = tm.nutrition_consumed
    fiber = f" · {n['fiber_g']:.0f} g fiber" if n.get("fiber_g") else ""
    lines.append(f"Nutrition: {n['kcal']:.0f} kcal · {n['protein_g']:.0f} g protein · "
                 f"{n['carbs_g']:.0f} g carbs · {n['fat_g']:.0f} g fat{fiber}")
    if tm.waste_g > 0:
        lines.append(f"Wasted: {tm.waste_g:.0f} g ≈ {tm.waste_kgco2e:.2f} kg CO2e (≈ €{tm.waste_eur:.2f})")
    else:
        lines.append("Clean tray, nothing wasted. Thank you!")
    if tm.under_review or tm.assumed_eaten:
        lines.append("Some plates are estimated; values may change after review.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Daily kitchen report
# ---------------------------------------------------------------------------

@dataclass
class DishReport:
    dish_id: str
    name: str
    servings: int
    evaluated: int
    to_review: int
    not_seen: int
    avg_leftover_pct: float | None
    wasted_kg: float
    wasted_eur: float
    wasted_kgco2e: float
    suggestion: str = ""


@dataclass
class DailyReport:
    date: str
    trays: int
    plates: int
    wasted_kg: float
    wasted_eur: float
    wasted_kgco2e: float
    review_rate_pct: float
    dishes: list[DishReport]
    suggestions: list[str]
    device_energy_kwh: float
    system: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def dish_rows(self) -> list[dict]:
        """Flat rows, ready for a Gradio Dataframe or CSV export."""
        return [asdict(d) for d in self.dishes]


def _suggest(avg_leftover: float | None, evaluated: int, min_servings: int) -> str:
    if avg_leftover is None or evaluated < min_servings:
        return "not enough data"
    if avg_leftover >= 40:
        return "high waste: consider smaller portions or a recipe change"
    if avg_leftover >= 25:
        return "moderate waste: monitor"
    return "ok"


def aggregate_daily(
    plate_rows: Iterable[Any],
    menu: Menu,
    factors: dict[str, EmissionFactor],
    trays: int | None = None,
    service_hours: float = 4.0,
    device_watts: float = 25.0,
    min_servings_for_suggestion: int = 3,
    system_stats: dict[str, Any] | None = None,
) -> DailyReport:
    """Aggregate all plates of a day into the kitchen report.

    plate_rows: every plate stored that day (dish_id, leftover_pct, status, optional tray_id).
    system_stats: optional dict from the pipeline (e.g. pct_trays_without_vlm, vlm_calls, tokens).
    """
    per_dish: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"servings": 0, "evaluated": 0, "to_review": 0, "not_seen": 0,
                 "leftover_sum": 0.0, "g": 0.0, "eur": 0.0, "co2": 0.0})
    tray_ids = set()
    n_plates = n_review = 0

    for row in plate_rows:
        n_plates += 1
        tray_id = _field(row, "tray_id")
        if tray_id is not None:
            tray_ids.add(tray_id)
        dish_id = _field(row, "dish_id") or "unknown"
        status = _field(row, "status", STATUS_OK) or STATUS_OK
        leftover = _field(row, "leftover_pct")
        d = per_dish[dish_id]
        d["servings"] += 1

        if dish_id not in menu.items or status == STATUS_REVIEW or (status == STATUS_OK and leftover is None):
            d["to_review"] += 1
            n_review += 1
            continue
        if status == STATUS_NOT_SEEN:
            d["not_seen"] += 1
            continue

        item = menu.get(dish_id)
        leftover = clamp_pct(leftover)
        g = leftover / 100.0 * item.portion_g
        d["evaluated"] += 1
        d["leftover_sum"] += leftover
        d["g"] += g
        d["eur"] += leftover / 100.0 * item.cost_eur
        d["co2"] += co2e_kg_for_grams(item, g, factors) or 0.0

    dishes = []
    for dish_id, d in per_dish.items():
        avg = d["leftover_sum"] / d["evaluated"] if d["evaluated"] else None
        name = menu.items[dish_id].name if dish_id in menu.items else "Unknown dish"
        dishes.append(DishReport(
            dish_id=dish_id, name=name, servings=d["servings"], evaluated=d["evaluated"],
            to_review=d["to_review"], not_seen=d["not_seen"],
            avg_leftover_pct=None if avg is None else round(avg, 1),
            wasted_kg=round(d["g"] / 1000.0, 3), wasted_eur=round(d["eur"], 2),
            wasted_kgco2e=round(d["co2"], 3),
            suggestion=_suggest(avg, d["evaluated"], min_servings_for_suggestion),
        ))
    dishes.sort(key=lambda r: r.wasted_kgco2e, reverse=True)

    review_rate = 100.0 * n_review / n_plates if n_plates else 0.0
    suggestions = [f"{r.name}: {r.suggestion} (avg leftover {r.avg_leftover_pct:.0f}%)"
                   for r in dishes if r.suggestion.startswith(("high", "moderate"))]
    if review_rate > 20:
        suggestions.append(f"{review_rate:.0f}% of plates need review: check camera angle and lighting")

    return DailyReport(
        date=menu.date,
        trays=trays if trays is not None else len(tray_ids),
        plates=n_plates,
        wasted_kg=round(sum(r.wasted_kg for r in dishes), 3),
        wasted_eur=round(sum(r.wasted_eur for r in dishes), 2),
        wasted_kgco2e=round(sum(r.wasted_kgco2e for r in dishes), 3),
        review_rate_pct=round(review_rate, 1),
        dishes=dishes,
        suggestions=suggestions,
        device_energy_kwh=round(device_watts * service_hours / 1000.0, 3),
        system=dict(system_stats or {}),
    )


# ---------------------------------------------------------------------------
# Simple API used by the app (UI + SQLite)
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {}
_REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _load_defaults(menu: Menu | None, factors: dict[str, EmissionFactor] | None):
    """Use data/menu_today.json and data/emission_factors.csv when menu/factors are not passed."""
    if menu is None:
        if "menu" not in _DEFAULTS:
            try:
                from .menu import load_menu
            except ImportError:  # pragma: no cover
                from menu import load_menu
            _DEFAULTS["menu"] = load_menu(_REPO_ROOT / "data" / "menu_today.json")
        menu = _DEFAULTS["menu"]
    if factors is None:
        if "factors" not in _DEFAULTS:
            try:
                from .menu import load_emission_factors
            except ImportError:  # pragma: no cover
                from menu import load_emission_factors
            _DEFAULTS["factors"] = load_emission_factors(_REPO_ROOT / "data" / "emission_factors.csv")
        factors = _DEFAULTS["factors"]
    return menu, factors


def _plate_dict(p: PlateMetrics) -> dict:
    return {
        "dish_id": p.dish_id,
        "name": p.name,
        "status": p.status,
        "leftover_pct": p.leftover_pct,
        "consumed_pct": p.finished_pct,
        "wasted_g": p.waste_g,
        "wasted_eur": p.waste_eur,
        "wasted_kg_co2e": p.waste_kgco2e,
        "consumed": p.nutrition_consumed,
        "note": p.note,
    }


def plate_metrics(dish_id: str, leftover_pct: float | None, status: str = STATUS_OK,
                  menu: Menu | None = None, factors: dict[str, EmissionFactor] | None = None) -> dict:
    """One plate -> consumed_pct, wasted_g, wasted_eur, wasted_kg_co2e, consumed{kcal, protein_g, ...}."""
    menu, factors = _load_defaults(menu, factors)
    tm = compute_tray([{"dish_id": dish_id, "leftover_pct": leftover_pct, "status": status}], menu, factors)
    return _plate_dict(tm.plates[0])


def tray_metrics(plates: Iterable[Any], menu: Menu | None = None,
                 factors: dict[str, EmissionFactor] | None = None) -> dict:
    """Whole tray: same fields summed over the tray (consumed_pct weighted by portion_g) + per-plate list."""
    menu, factors = _load_defaults(menu, factors)
    tm = compute_tray(plates, menu, factors)
    return {
        "consumed_pct": tm.tray_finished_pct,
        "wasted_g": tm.waste_g,
        "wasted_eur": tm.waste_eur,
        "wasted_kg_co2e": tm.waste_kgco2e,
        "consumed": tm.nutrition_consumed,
        "plates": [_plate_dict(p) for p in tm.plates],
        "under_review": tm.under_review,
        "not_seen": tm.assumed_eaten,
        "display_text": format_student_display(tm),
    }


# ISPRA, "Settore elettrico: emissioni di CO2 e altri impatti", ed. 2026 (Rapporti 430/2026), Table 1.7:
# national emission factor for electricity CONSUMPTION in Italy (incl. grid losses and imports), year 2024.
IT_GRID_KGCO2_PER_KWH = 0.1926
IT_GRID_SOURCE = ("ISPRA (2026), Settore elettrico: emissioni di CO2 e altri impatti, Rapporti 430/2026, "
                  "Tab. 1.7, consumption factor 2024 = 192.6 gCO2/kWh. "
                  "https://www.isprambiente.gov.it/files2026/pubblicazioni/rapporti/r430-2026-2.pdf")


def device_kwh_per_day(watts: float = 25.0, hours: float = 4.0) -> float:
    """Energy used by the edge device per service day (Jetson Orin Nano Super max power = 25 W)."""
    return watts * hours / 1000.0


def device_energy(kwh_per_day: float = 0.1, grid_kgco2_per_kwh: float = IT_GRID_KGCO2_PER_KWH) -> dict:
    """Device electricity -> kg CO2 per day with the Italian grid consumption factor."""
    return {
        "kwh_per_day": round(kwh_per_day, 4),
        "kg_co2e_per_day": round(kwh_per_day * grid_kgco2_per_kwh, 4),
        "grid_kgco2_per_kwh": grid_kgco2_per_kwh,
        "source": IT_GRID_SOURCE,
    }
