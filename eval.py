"""Accuracy evaluation for Mensa Zero.


Two modes:

1) pipeline: compare the full pipeline output with the hand labels (one row per plate).
     python eval.py pipeline --labels data/labels.csv --pred results/predictions.csv
   labels.csv       : filename,dish_id,leftover_pct
   predictions.csv  : filename,dish_id,leftover_pct,status,source[,confidence]
                      source = detector (clean plate, no VLM) | vlm | fallback
   Plates are matched per tray (filename) by dish_id, since the order is known.
   Saved to docs/eval.json.

3) edge: VLM alone on data/edge_cases.csv, judged only on the expected status.
     python eval.py edge [--model ...]

2) vlm: evaluate the VLM alone on hand-cropped plates (true dish accuracy, latency, tokens).
     python eval.py vlm --crops data/crops_labels.csv --menu data/menu_today.json [--model qwen3-vl:4b-instruct]
   crops_labels.csv : crop_path,dish_id,leftover_pct,order      (order = dish ids separated by "|")

Both print a Markdown table for the slides and save a JSON file in docs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from src.menu import load_menu
from src.metrics import snap_leftover

RESULTS_DIR = Path("docs")


def _read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(fh)]


def _pct(value: str) -> float | None:
    """Raw percentage (labels can be continuous, e.g. 23)."""
    if value in ("", "None", "null"):
        return None
    return max(0.0, min(100.0, float(value)))


GOOD_STATUSES = ("ok", "clean")
FALSE_CLEAN_MIN_PCT = 12.5  # a true leftover >= 12.5% would round to the 25% bin or more


def leftover_stats(pairs: list[tuple[int, int]]) -> dict:
    """pairs = [(true_pct, pred_pct)]"""
    if not pairs:
        return {"n": 0, "mae_pct_points": None, "exact_bin_acc": None, "within_25_acc": None}
    errors = [abs(t - p) for t, p in pairs]
    return {
        "n": len(pairs),
        "mae_pct_points": round(statistics.mean(errors), 1),
        "exact_bin_acc": round(sum(snap_leftover(t) == snap_leftover(p) for t, p in pairs) / len(pairs), 3),
        "within_25_acc": round(sum(e <= 25 for e in errors) / len(errors), 3),
    }


# ---------------------------------------------------------------------------
# Mode 1: pipeline output vs labels
# ---------------------------------------------------------------------------

def eval_pipeline(labels_path: str, pred_path: str, menu_path: str | None) -> dict:
    labels = _read_csv(labels_path)
    preds = _read_csv(pred_path)
    menu = load_menu(menu_path) if menu_path else None

    pred_by_tray: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for p in preds:
        pred_by_tray[p["filename"]][p["dish_id"]].append(p)

    pairs, statuses = [], Counter()
    missing = 0
    dish_ok = 0
    has_source = bool(preds) and "source" in preds[0]
    false_clean = []
    true_waste_g = pred_waste_g = 0.0
    per_dish_err: dict[str, list[int]] = defaultdict(list)

    for lab in labels:
        true = _pct(lab["leftover_pct"])
        candidates = pred_by_tray.get(lab["filename"], {}).get(lab["dish_id"], [])
        if not candidates:  # plate found but dish not recognised -> count it, not "missing"
            candidates = pred_by_tray.get(lab["filename"], {}).get("unknown", [])
        if not candidates:
            missing += 1
            statuses["missing"] += 1
            continue
        pred = candidates.pop(0)  # one prediction per labeled plate
        status = pred.get("status", "ok") or "ok"
        statuses[status] += 1
        pred_pct = _pct(pred.get("leftover_pct", ""))
        # The matcher marks detector-only clean plates as status "clean"
        if status not in GOOD_STATUSES or pred_pct is None or true is None:
            continue
        if pred.get("dish_id") != lab["dish_id"]:
            continue
        dish_ok += 1
        if has_source and pred.get("source") == "detector" and pred_pct == 0 and true >= FALSE_CLEAN_MIN_PCT:
            false_clean.append({"filename": lab["filename"], "dish_id": lab["dish_id"], "true_leftover_pct": true})
        pairs.append((true, pred_pct))
        per_dish_err[lab["dish_id"]].append(abs(true - pred_pct))
        if menu and lab["dish_id"] in menu.items:
            portion = menu.items[lab["dish_id"]].portion_g
            true_waste_g += true / 100 * portion
            pred_waste_g += pred_pct / 100 * portion

    n_labels = len(labels)
    result = {
        "mode": "pipeline",
        "labeled_plates": n_labels,
        "trays": len({lab["filename"] for lab in labels}),
        "status_counts": dict(statuses),
        "coverage": round((n_labels - missing) / n_labels, 3) if n_labels else None,
        "evaluated_ok": len(pairs),
        "dish_accuracy": round(dish_ok / n_labels, 3) if n_labels else None,
        "sent_to_vlm_pct": (round(100 * sum(p.get("source") in ("vlm", "fallback") for p in preds) / len(preds), 1)
                            if has_source and preds else None),
        "false_clean": len(false_clean) if has_source else None,
        "false_clean_rate": (round(len(false_clean) / max(1, sum((_pct(lab["leftover_pct"]) or 0) >= FALSE_CLEAN_MIN_PCT
                                                                 for lab in labels)), 3)
                             if has_source else None),
        "false_clean_cases": false_clean[:10],
        "leftover": leftover_stats(pairs),
        "per_dish_mae": {d: round(statistics.mean(e), 1) for d, e in per_dish_err.items()},
    }
    edge_path = Path(labels_path).with_name("edge_cases.csv")
    if edge_path.exists():
        result["edge_cases"] = _edge_from_predictions(edge_path, preds)
    if menu:
        result["waste_g_true"] = round(true_waste_g, 1)
        result["waste_g_pred"] = round(pred_waste_g, 1)
        result["waste_rel_error"] = (round((pred_waste_g - true_waste_g) / true_waste_g, 3)
                                     if true_waste_g else None)
    return result


def _edge_from_predictions(edge_path: Path, preds: list[dict]) -> dict:
    """Edge cases are judged only on the expected status (e.g. napkin -> to_review)."""
    by_file = defaultdict(list)
    for p in preds:
        by_file[p["filename"]].append(p)
    cases = []
    for e in _read_csv(edge_path):
        got = [p.get("status", "") for p in by_file.get(e["filename"], [])]
        passed = e["expected_status"] in got
        cases.append({"filename": e["filename"], "expected": e["expected_status"],
                      "got": got or ["missing"], "passed": passed, "note": e.get("note", "")})
    return {"passed": sum(c["passed"] for c in cases), "total": len(cases), "cases": cases}


# ---------------------------------------------------------------------------
# Mode 3: edge cases with the VLM alone
# ---------------------------------------------------------------------------

def eval_edge(edge_path: str, menu_path: str, model: str | None, photos_dir: str = "data/photos") -> dict:
    from src.vlm import VLMConfig, classify_plate, make_client

    menu = load_menu(menu_path)
    config = VLMConfig(model=model) if model else VLMConfig()
    client = make_client(config)
    cases = []
    for e in _read_csv(edge_path):
        order = [d for d in e["order"].split("|") if d]
        res = classify_plate(Path(photos_dir) / e["filename"], menu.candidates(order), config, client)
        cases.append({"filename": e["filename"], "expected": e["expected_status"], "got": res.status,
                      "passed": res.status == e["expected_status"], "dish_id": res.dish_id,
                      "leftover_pct": res.leftover_pct, "confidence": res.confidence,
                      "error": res.error, "note": e.get("note", "")})
    return {"mode": "edge", "model": config.model, "passed": sum(c["passed"] for c in cases),
            "total": len(cases), "cases": cases}


# ---------------------------------------------------------------------------
# Mode 2: VLM alone on labeled crops
# ---------------------------------------------------------------------------

def eval_vlm(crops_path: str, menu_path: str, model: str | None, min_conf: float) -> dict:
    from src.vlm import VLMConfig, classify_plate, make_client, needs_review, warmup

    menu = load_menu(menu_path)
    rows = _read_csv(crops_path)
    config = VLMConfig(model=model) if model else VLMConfig()
    client = make_client(config)
    warm_ms = warmup(config, client)

    dish_correct = n_ok = n_review = 0
    n_with_food = 0
    clean_pairs = []
    pairs, latencies, p_tokens, o_tokens = [], [], [], []
    confusion = Counter()
    errors = []

    for row in rows:
        order = [d for d in row.get("order", "").split("|") if d] or menu.ids()
        res = classify_plate(row["crop_path"], menu.candidates(order), config, client)
        latencies.append(res.vlm_ms)
        p_tokens.append(res.prompt_tokens)
        o_tokens.append(res.output_tokens)
        if not res.ok:
            errors.append(res.error)
            n_review += 1
            continue
        n_ok += 1
        if needs_review(res, min_conf):
            n_review += 1
        true = _pct(row["leftover_pct"])
        if true == 0:
            # clean plate: the dish cannot be recognised, only check that the VLM says ~0% left
            if res.leftover_pct is not None:
                clean_pairs.append((true, res.leftover_pct))
            continue
        n_with_food += 1
        confusion[(row["dish_id"], res.dish_id)] += 1
        if res.dish_id == row["dish_id"]:
            dish_correct += 1
            if true is not None and res.leftover_pct is not None:
                pairs.append((true, res.leftover_pct))

    n = len(rows)
    lat_sorted = sorted(latencies)
    return {
        "mode": "vlm",
        "model": config.model,
        "crops": n,
        "warmup_ms": round(warm_ms),
        "ok_rate": round(n_ok / n, 3) if n else None,
        "dish_accuracy": round(dish_correct / n_with_food, 3) if n_with_food else None,
        "plates_with_food": n_with_food,
        "clean_plates": len(clean_pairs),
        "clean_said_0_pct": (round(sum(p == 0 for _, p in clean_pairs) / len(clean_pairs), 3)
                             if clean_pairs else None),
        "review_rate": round(n_review / n, 3) if n else None,
        "leftover_on_correct_dish": leftover_stats(pairs),
        "latency_ms_mean": round(statistics.mean(latencies)) if latencies else None,
        "latency_ms_p90": round(lat_sorted[int(0.9 * (len(lat_sorted) - 1))]) if lat_sorted else None,
        "prompt_tokens_mean": round(statistics.mean(p_tokens), 1) if p_tokens else None,
        "output_tokens_mean": round(statistics.mean(o_tokens), 1) if o_tokens else None,
        "confusion": {f"{t} -> {p}": c for (t, p), c in confusion.items() if t != p},
        "errors": errors[:5],
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def to_markdown(result: dict) -> str:
    rows = []
    if result["mode"] == "pipeline":
        lo = result["leftover"]
        rows += [
            ("Trays / labeled plates", f"{result['trays']} / {result['labeled_plates']}"),
            ("Coverage (plate found)", f"{result['coverage']:.0%}" if result["coverage"] is not None else "n/a"),
            ("Plates evaluated (status ok)", str(result["evaluated_ok"])),
            ("Dish accuracy (right dish found, status ok)",
             f"{result['dish_accuracy']:.0%}" if result["dish_accuracy"] is not None else "n/a"),
            ("Plates sent to VLM", f"{result['sent_to_vlm_pct']}%" if result["sent_to_vlm_pct"] is not None else "n/a"),
            ("False clean (true leftover >= 12.5% but skipped VLM)",
             f"{result['false_clean']} ({result['false_clean_rate']:.0%} of plates with leftovers)"
             if result["false_clean"] is not None else "n/a"),
            ("Leftover MAE (% points)", str(lo["mae_pct_points"])),
            ("Exact bin accuracy", f"{lo['exact_bin_acc']:.0%}" if lo["exact_bin_acc"] is not None else "n/a"),
            ("Within ±25 points", f"{lo['within_25_acc']:.0%}" if lo["within_25_acc"] is not None else "n/a"),
            ("Status counts", ", ".join(f"{k}: {v}" for k, v in result["status_counts"].items())),
        ]
        if "waste_g_true" in result:
            rows.append(("Total waste true vs predicted (g)", f"{result['waste_g_true']} vs {result['waste_g_pred']}"))
        if "edge_cases" in result:
            ec = result["edge_cases"]
            rows.append(("Edge cases (expected status)", f"{ec['passed']} / {ec['total']} passed"))
    elif result["mode"] == "edge":
        rows.append(("Model", result["model"]))
        rows.append(("Edge cases passed", f"{result['passed']} / {result['total']}"))
        for c in result["cases"]:
            rows.append((c["filename"], f"expected {c['expected']}, got {c['got']} "
                                        f"(dish {c['dish_id']}, conf {c['confidence']:.2f})"))
    else:
        lo = result["leftover_on_correct_dish"]
        rows += [
            ("Model", result["model"]),
            ("Crops", str(result["crops"])),
            ("Dish accuracy (plates with food)",
             f"{result['dish_accuracy']:.0%}" if result["dish_accuracy"] is not None else "n/a"),
            ("Clean plates answered 0%",
             f"{result['clean_said_0_pct']:.0%} of {result['clean_plates']}"
             if result["clean_said_0_pct"] is not None else "n/a"),
            ("Leftover MAE (% points)", str(lo["mae_pct_points"])),
            ("Within ±25 points", f"{lo['within_25_acc']:.0%}" if lo["within_25_acc"] is not None else "n/a"),
            ("Sent to review", f"{result['review_rate']:.0%}" if result["review_rate"] is not None else "n/a"),
            ("Latency mean / p90 (ms)", f"{result['latency_ms_mean']} / {result['latency_ms_p90']}"),
            ("Tokens per plate (prompt / output)", f"{result['prompt_tokens_mean']} / {result['output_tokens_mean']}"),
        ]
    lines = ["| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mensa Zero accuracy evaluation")
    sub = parser.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("pipeline", help="pipeline predictions vs hand labels")
    p1.add_argument("--labels", default="data/labels.csv")
    p1.add_argument("--pred", default="results/predictions.csv")
    p1.add_argument("--menu", default="data/menu_today.json")

    p2 = sub.add_parser("vlm", help="VLM alone on labeled plate crops")
    p2.add_argument("--crops", default="data/crops_labels.csv")
    p2.add_argument("--menu", default="data/menu_today.json")
    p2.add_argument("--model", default=None)
    p2.add_argument("--min-conf", type=float, default=0.5)

    p3 = sub.add_parser("edge", help="VLM alone on the edge cases (expected status only)")
    p3.add_argument("--edge", default="data/edge_cases.csv")
    p3.add_argument("--menu", default="data/menu_today.json")
    p3.add_argument("--model", default=None)

    args = parser.parse_args()
    if args.mode == "edge":
        result = eval_edge(args.edge, args.menu, args.model)
        out = RESULTS_DIR / f"eval_edge_{result['model'].replace(':', '_').replace('/', '_')}.json"
    elif args.mode == "pipeline":
        menu_path = args.menu if Path(args.menu).exists() else None
        result = eval_pipeline(args.labels, args.pred, menu_path)
        out = RESULTS_DIR / "eval.json"
    else:
        result = eval_vlm(args.crops, args.menu, args.model, args.min_conf)
        out = RESULTS_DIR / f"eval_vlm_{result['model'].replace(':', '_').replace('/', '_')}.json"

    RESULTS_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(to_markdown(result))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
