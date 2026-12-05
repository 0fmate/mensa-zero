"""Menu and emission-factor loading for Mensa Zero.


menu_today.json format (a list of dishes, or {"date": ..., "items": [...]}):

    {
      "date": "2026-12-05",
      "items": [
        {
          "id": "pasta_pomodoro",
          "name": "Pasta al pomodoro",
          "course": "first",                 # first | main | side | fruit | bread | dessert
          "food_category": "Wheat & Rye",    # must match a row of emission_factors.csv
          "portion_g": 250,                  # served (cooked) weight of one portion
          "cost_eur": 1.20,                  # cost of one portion for the canteen
          "nutrition": {"kcal": 380, "protein_g": 12, "carbs_g": 70, "fat_g": 6, "fiber_g": 4},
          "raw_weight_ratio": 0.45,          # optional: kg of raw product per kg served (default 1.0)
          "co2e_kg_per_portion": null,       # optional: overrides the category-based estimate
          "description": "short visual hint for the VLM, e.g. 'penne with red tomato sauce'"
        }
      ]
    }

emission_factors.csv columns: food_category,kgco2e_per_kg,source
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

VALID_COURSES = {"first", "main", "side", "fruit", "bread", "dessert", "drink", "other"}
NUTRIENT_KEYS = ("kcal", "protein_g", "carbs_g", "fat_g", "fiber_g")


class MenuError(ValueError):
    """Raised when the menu or the emission factors file is invalid."""


@dataclass(frozen=True)
class Nutrition:
    kcal: float = 0.0
    protein_g: float = 0.0
    carbs_g: float = 0.0
    fat_g: float = 0.0
    fiber_g: float = 0.0

    def scaled(self, fraction: float) -> "Nutrition":
        return Nutrition(**{k: getattr(self, k) * fraction for k in NUTRIENT_KEYS})

    def __add__(self, other: "Nutrition") -> "Nutrition":
        return Nutrition(**{k: getattr(self, k) + getattr(other, k) for k in NUTRIENT_KEYS})

    def to_dict(self, digits: int = 1) -> dict[str, float]:
        return {k: round(getattr(self, k), digits) for k in NUTRIENT_KEYS}


@dataclass(frozen=True)
class MenuItem:
    id: str
    name: str
    course: str
    food_category: str
    portion_g: float
    cost_eur: float
    nutrition: Nutrition
    raw_weight_ratio: float = 1.0
    co2e_kg_per_portion: float | None = None
    description: str = ""


@dataclass(frozen=True)
class EmissionFactor:
    food_category: str
    kgco2e_per_kg: float
    source: str


@dataclass
class Menu:
    date: str
    items: dict[str, MenuItem] = field(default_factory=dict)

    def get(self, dish_id: str) -> MenuItem:
        try:
            return self.items[dish_id]
        except KeyError as exc:
            raise MenuError(f"Unknown dish id: {dish_id!r}") from exc

    def candidates(self, dish_ids: Iterable[str] | None = None) -> list[MenuItem]:
        """Menu items to offer to the VLM. None means the full menu (baseline mode)."""
        if dish_ids is None:
            return list(self.items.values())
        return [self.get(d) for d in dish_ids]

    def ids(self) -> list[str]:
        return list(self.items.keys())


def _require(entry: dict, key: str, idx: int):
    if key not in entry or entry[key] in (None, ""):
        raise MenuError(f"Menu item #{idx} is missing required field {key!r}")
    return entry[key]


def _normalize(entry: dict) -> dict:
    """Accept the flat format too: category, portion_cost_eur and nutrients at top level."""
    entry = dict(entry)
    if "food_category" not in entry and "category" in entry:
        entry["food_category"] = entry["category"]
    if "cost_eur" not in entry and "portion_cost_eur" in entry:
        entry["cost_eur"] = entry["portion_cost_eur"]
    if "nutrition" not in entry:
        entry["nutrition"] = {k: entry[k] for k in NUTRIENT_KEYS if k in entry}
    return entry


def _parse_item(entry: dict, idx: int) -> MenuItem:
    entry = _normalize(entry)
    dish_id = str(_require(entry, "id", idx)).strip()
    course = str(entry.get("course", "other")).strip().lower()
    if course not in VALID_COURSES:
        raise MenuError(f"Dish {dish_id!r}: course {course!r} not in {sorted(VALID_COURSES)}")

    portion_g = float(_require(entry, "portion_g", idx))
    if portion_g <= 0:
        raise MenuError(f"Dish {dish_id!r}: portion_g must be > 0")

    raw_ratio = float(entry.get("raw_weight_ratio", 1.0) or 1.0)
    if raw_ratio <= 0:
        raise MenuError(f"Dish {dish_id!r}: raw_weight_ratio must be > 0")

    nut = entry.get("nutrition") or {}
    unknown = set(nut) - set(NUTRIENT_KEYS)
    if unknown:
        raise MenuError(f"Dish {dish_id!r}: unknown nutrition keys {sorted(unknown)}")

    co2_override = entry.get("co2e_kg_per_portion")
    return MenuItem(
        id=dish_id,
        name=str(_require(entry, "name", idx)).strip(),
        course=course,
        food_category=str(_require(entry, "food_category", idx)).strip(),
        portion_g=portion_g,
        cost_eur=float(entry.get("cost_eur", 0.0) or 0.0),
        nutrition=Nutrition(**{k: float(nut.get(k, 0.0) or 0.0) for k in NUTRIENT_KEYS}),
        raw_weight_ratio=raw_ratio,
        co2e_kg_per_portion=float(co2_override) if co2_override is not None else None,
        description=str(entry.get("description", "")).strip(),
    )


def load_menu(path: str | Path) -> Menu:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    if isinstance(raw, list):
        date, entries = "", raw
    elif isinstance(raw, dict) and isinstance(raw.get("items"), list):
        date, entries = str(raw.get("date", "")), raw["items"]
    else:
        raise MenuError(f"{path}: expected a list of dishes or an object with an 'items' list")

    menu = Menu(date=date)
    for idx, entry in enumerate(entries):
        item = _parse_item(entry, idx)
        if item.id in menu.items:
            raise MenuError(f"Duplicate dish id: {item.id!r}")
        menu.items[item.id] = item
    if not menu.items:
        raise MenuError(f"{path}: the menu is empty")
    return menu


def load_emission_factors(path: str | Path) -> dict[str, EmissionFactor]:
    factors: dict[str, EmissionFactor] = {}
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cat = row["food_category"].strip()
            factors[cat] = EmissionFactor(
                food_category=cat,
                kgco2e_per_kg=float(row["kgco2e_per_kg"]),
                source=row.get("source", "").strip(),
            )
    if not factors:
        raise MenuError(f"{path}: no emission factors found")
    return factors


def check_menu_against_factors(menu: Menu, factors: dict[str, EmissionFactor]) -> list[str]:
    """Return warnings for dishes whose CO2e cannot be computed."""
    warnings = []
    for item in menu.items.values():
        if item.co2e_kg_per_portion is None and item.food_category not in factors:
            warnings.append(
                f"Dish {item.id!r}: food_category {item.food_category!r} not in emission factors "
                "and no co2e_kg_per_portion override"
            )
    return warnings


if __name__ == "__main__":
    import sys

    menu_path = sys.argv[1] if len(sys.argv) > 1 else "data/menu_today.json"
    factors_path = sys.argv[2] if len(sys.argv) > 2 else "data/emission_factors.csv"
    m = load_menu(menu_path)
    f = load_emission_factors(factors_path)
    print(f"Menu {m.date or '(no date)'}: {len(m.items)} dishes")
    for it in m.items.values():
        print(f"  {it.id:<22} {it.course:<8} {it.portion_g:>5.0f} g  {it.nutrition.kcal:>5.0f} kcal  [{it.food_category}]")
    for w in check_menu_against_factors(m, f):
        print("WARNING:", w)
