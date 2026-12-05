"""Run the full pipeline (cascade) on the labelled photos -> results/predictions.csv for eval.py.

    python predict.py [--labels data/labels.csv] [--orders data/crops_labels.csv]

One row per photo: filename,dish_id,leftover_pct,status,source,confidence,
plus timing/routing columns. The student order comes from crops_labels.csv when the
photo is listed there (3-dish orders), otherwise it is just the labelled dish.
Also prints the food/plate area ratio (detector proxy) for calibration of the fallback.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.pipeline import process_tray, warmup

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--orders", default="data/crops_labels.csv")
    ap.add_argument("--edge", default="data/edge_cases.csv")
    ap.add_argument("--out", default="results/predictions.csv")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    orders = {}
    if (ROOT / args.orders).exists():
        for r in csv.DictReader(open(ROOT / args.orders)):
            orders[Path(r["crop_path"]).name] = [d for d in r["order"].split("|") if d]

    print("warmup", warmup(args.model))
    jobs = []
    for r in csv.DictReader(open(ROOT / args.labels)):
        jobs.append((r["filename"], orders.get(r["filename"]) or [r["dish_id"]], r["dish_id"], r["leftover_pct"]))
    if (ROOT / args.edge).exists():
        for r in csv.DictReader(open(ROOT / args.edge)):
            jobs.append((r["filename"], [d for d in r["order"].split("|") if d],
                         r["true_dish_id"], r["true_leftover_pct"]))

    rows = []
    for fn, order, true_dish, true_left in jobs:
        res = process_tray(ROOT / "data" / "photos" / fn, order, tray_id=Path(fn).stem, model=args.model)
        seen = [p for p in res["plates"] if p["status"] != "not_seen"]
        p = seen[0] if seen else res["plates"][0]
        rows.append({
            "filename": fn, "dish_id": p["dish_id"], "leftover_pct": p["leftover_pct"],
            "status": p["status"], "source": p["source"], "confidence": p["confidence"],
            "order": "|".join(order), "food_area_frac": p.get("food_area_frac"), "n_plates": res["n_plates_detected"],
            "vlm_calls": res["vlm_calls"], "detector_ms": res["detector_ms"],
            "vlm_ms": res["vlm_ms"], "total_ms": res["total_ms"],
            "prompt_tokens": res["prompt_tokens"], "output_tokens": res["output_tokens"],
        })
        print(f"{fn}: {p['dish_id']} ({true_dish}) left={p['leftover_pct']} ({true_left}) "
              f"{p['status']}/{p['source']} {res['total_ms']:.0f} ms", flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
