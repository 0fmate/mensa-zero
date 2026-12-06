"""Build evaluation data from the public Food Waste Dataset (Hugging Face, CC BY 4.0).

Source: https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
Photos of plates AFTER the meal; per-ingredient served and returned grams measured on a scale.
16 distinct meals, each photographed many times: we keep PHOTOS_PER_MEAL photos per meal.

Outputs (deterministic, so every teammate can regenerate them):
  data/photos/mXX_Y.jpg     resized to 1280 px (git-ignored)
  data/menu_today.json      16 dishes, flat format read by src/menu.py
  data/labels.csv           filename,dish_id,leftover_pct  (true leftover = returned g / served g)

Run (after downloading the two parquet files into data/raw/, see README, "Regenerate the dataset"):
  python scripts/prepare_dataset.py
"""
import csv
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW, PHOTOS = ROOT / "data/raw", ROOT / "data/photos"
PHOTOS_PER_MEAL = 2
MAX_SIDE = 1280
COST_EUR_ASSUMED = 2.50  # food cost per portion: ASSUMPTION, no real canteen price in the dataset

# German dish name (prefix) -> id, English name, main category (must match emission_factors.csv), visual hint
DISHES = [
    ("Hähnchen mit Grüne Bohnen", "chicken_beans_mash", "Chicken, green beans, mashed potatoes, gravy", "Poultry Meat",
     "chicken pieces, green beans and a scoop of mashed potatoes with brown gravy"),
    ("Pfanne mit Zucchini Paprika", "pollock_spaetzle", "Pollock in white sauce, zucchini-pepper pan, egg spätzle", "Fish (farmed)",
     "white fish in pale sauce with yellow egg noodles and zucchini and red pepper"),
    ("Rinderbraten mit Rotkohl", "roast_beef_redcabbage", "Roast beef, red cabbage, bread dumplings, beer-mustard sauce", "Beef (beef herd)",
     "sliced roast beef with purple red cabbage and round bread dumplings"),
    ("Hühnerfrikassee", "chicken_fricassee_rice", "Chicken fricassee with peas, carrots and rice", "Poultry Meat",
     "creamy pale chicken stew with peas and carrots next to white rice"),
    ("Hähnchenbrustfilet mit Reis", "chicken_rice_paprika", "Chicken breast, rice, paprika sauce, side salad", "Poultry Meat",
     "chicken breast with orange paprika sauce, white rice and a small green salad"),
    ("Hähnchenstreifen", "chicken_curry_potatoes", "Chicken strips, diced potatoes, carrot-mushroom-lentils, tomato-curry sauce", "Poultry Meat",
     "chicken strips in orange curry sauce with potato cubes and lentil-mushroom vegetables"),
    ("Hähnchenbrustfilet mit Erbsen", "chicken_peas_mash", "Chicken breast, peas and carrots, mashed potatoes, gravy", "Poultry Meat",
     "chicken breast, peas and diced carrots, mashed potatoes with brown gravy"),
    ("Hähnchen mit Kartoffeln", "chicken_potatoes_peas", "Chicken, potatoes, peas and carrots, brown sauce", "Poultry Meat",
     "chicken with boiled potatoes, peas and carrots and brown sauce"),
    ("Rostbratwurst mit Sauerkraut", "bratwurst_sauerkraut", "Bratwurst, sauerkraut, potatoes, brown sauce", "Pig Meat",
     "grilled sausage with pale sauerkraut and boiled potatoes"),
    ("Rostbratwurst mit Rotkohl", "bratwurst_redcabbage", "Bratwurst, red cabbage, mashed potatoes, brown sauce", "Pig Meat",
     "grilled sausage with purple red cabbage and mashed potatoes"),
    ("Schweineschnitzel", "schnitzel_mushroom", "Pork schnitzel with mushroom cream sauce, potatoes, peas and carrots", "Pig Meat",
     "pork cutlet in creamy mushroom sauce with potatoes, peas and carrots"),
    ("Paniertes Fischfilet", "fish_cauliflower_rice", "Breaded fish fillet, cauliflower, rice, white sauce", "Fish (farmed)",
     "golden breaded fish fillet with white cauliflower, rice and pale sauce"),
    ("Pfanne mit Kartoffelpüree", "meatballs_savoy_mash", "Meatballs, savoy cabbage, mashed potatoes, white sauce", "Pig Meat",
     "pale boiled meatballs with green savoy cabbage and mashed potatoes in white sauce"),
    ("Klassischer Linseneintopf", "lentil_stew_sausage", "Lentil stew with smoked sausage", "Other Pulses",
     "brown lentil stew in a deep plate with sausage slices"),
    ("Schweinenackenbraten", "pork_roast_sauerkraut", "Pork neck roast, sauerkraut, potatoes, brown sauce", "Pig Meat",
     "sliced pork roast with sauerkraut, potatoes and brown sauce"),
    ("Reibekuchen", "potato_pancakes_applesauce", "Potato pancakes with apple sauce", "Potatoes",
     "golden fried potato pancakes with pale apple sauce"),
]

# Ingredient (German) -> (emission category, raw-to-cooked weight ratio). Sauces use low-impact proxies.
INGREDIENTS = {
    "Apfelmus": ("Apples", 1.0), "Blumenkohl": ("Brassicas", 1.0), "Bratenjus": ("Other Vegetables", 1.0),
    "Braune Sauce": ("Other Vegetables", 1.0), "Dressing Portion": ("Other Vegetables", 1.0),
    "Eierspätzle": ("Wheat & Rye", 0.45), "Eisbergsalat": ("Other Vegetables", 1.0), "Erbsen": ("Peas", 1.0),
    "Fleischbällchen gebrüht": ("Pig Meat", 1.3), "Grüne Bohnen": ("Other Vegetables", 1.0),
    "Helle Sauce": ("Milk", 1.0), "Hähnchen": ("Poultry Meat", 1.3), "Hähnchenstreifen": ("Poultry Meat", 1.3),
    "Kartoffeln": ("Potatoes", 1.0), "Kartoffelpüree": ("Potatoes", 1.0), "Kartoffelwürfel": ("Potatoes", 1.0),
    "Krautsalat": ("Brassicas", 1.0), "Linsen": ("Other Pulses", 0.4), "Linseneintopf": ("Other Pulses", 0.3),
    "Malzbier-Senf-Sauce": ("Other Vegetables", 1.0), "Möhre": ("Root Vegetables", 1.0),
    "Paniertes Fischfilet": ("Fish (farmed)", 1.2), "Paprika": ("Other Vegetables", 1.0),
    "Pflanzencreme": ("Other Vegetables", 1.0), "Pilze": ("Other Vegetables", 1.0), "Reibekuchen": ("Potatoes", 1.0),
    "Reis": ("Rice", 0.35), "Rinderbraten": ("Beef (beef herd)", 1.4), "Rostbratwurst": ("Pig Meat", 1.2),
    "Rotkohl": ("Brassicas", 1.0), "Sahne": ("Milk", 1.0), "Sauerkraut": ("Brassicas", 1.0),
    "Schinken Mettwurst": ("Pig Meat", 1.2), "Schnitzel": ("Pig Meat", 1.3), "Schweinenackenbraten": ("Pig Meat", 1.4),
    "Seelachs": ("Fish (farmed)", 1.2), "Semmelknödel": ("Wheat & Rye", 0.6), "Tomaten-Curry-Sauce": ("Tomatoes", 1.0),
    "Wirsing": ("Brassicas", 1.0), "Zucchini": ("Other Vegetables", 1.0), "Zwiebel": ("Onions & Leeks", 1.0),
}


def num(x) -> float:
    return float(str(x).replace(",", ".")) if x not in (None, "") else 0.0


def main() -> None:
    factors = {r["food_category"]: float(r["kgco2e_per_kg"])
               for r in csv.DictReader(open(ROOT / "data/emission_factors.csv", encoding="utf-8"))}
    df = pd.concat([pd.read_parquet(RAW / f"{s}.parquet") for s in ("train", "test")], ignore_index=True)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    menu, labels = [], []
    for k, (prefix, dish_id, name, category, hint) in enumerate(DISHES, start=1):
        rows = df[df["Gericht"].str.strip().str.startswith(prefix)]
        assert len(rows), f"dish not found: {prefix}"
        r = rows.iloc[0]
        served = [float(w) for w in r["Gewicht_Teller"]]
        returned = [float(g) for g in r["Menge_Rückläufer"]]
        co2 = 0.0
        for art, grams in zip(r["Artikel"], served):
            cat, ratio = INGREDIENTS[art.strip()]
            co2 += grams / 1000 * ratio * factors[cat]
        menu.append({
            "id": dish_id, "name": name, "course": "main", "category": category,
            "portion_g": int(r["Gewicht_vorher"]), "portion_cost_eur": COST_EUR_ASSUMED,
            "co2e_kg_per_portion": round(co2, 3),
            "kcal": round(num(r["kcal_vorher"])), "protein_g": round(num(r["Eiweiß_vorher"]), 1),
            "carbs_g": round(num(r["Kohlenhydrate_vorher"]), 1), "fat_g": round(num(r["Fett_vorher"]), 1),
            "description": hint, "source": "food-waste-dataset (HF, CC BY 4.0); cost assumed",
        })
        leftover = round(100 * sum(returned) / int(r["Gewicht_vorher"]))
        picks = [rows.iloc[i] for i in sorted({0, len(rows) // 2})][:PHOTOS_PER_MEAL]
        for j, pr in enumerate(picks):
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(pr["image"]["bytes"]))).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            fname = f"m{k:02d}_{'ab'[j]}.jpg"
            img.save(PHOTOS / fname, quality=88)
            labels.append({"filename": fname, "dish_id": dish_id, "leftover_pct": leftover})
    (ROOT / "data/menu_today.json").write_text(
        "[\n" + ",\n".join("  " + json.dumps(m, ensure_ascii=False) for m in menu) + "\n]\n", encoding="utf-8")
    with open(ROOT / "data/labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "dish_id", "leftover_pct"])
        w.writeheader()
        w.writerows(labels)
    print(f"{len(menu)} dishes, {len(labels)} photos -> data/photos, data/menu_today.json, data/labels.csv")


if __name__ == "__main__":
    main()
