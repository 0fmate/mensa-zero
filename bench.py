"""Benchmark: BASELINE vs MIDDLE vs CASCADE on dataset photos.

BASELINE : VLM on the full image, full menu as choices, every tray.
MIDDLE   : detector -> VLM on every plate crop, full menu as choices.
CASCADE  : detector -> VLM only on non-clean crops, order-only choices.

Logs per tray: latency, VLM calls, prompt/output tokens; per mode: peak RAM
(this process + Ollama runner), % trays with zero VLM calls, dish accuracy, leftover MAE.
Writes docs/bench.json (summary) and docs/bench_trays.csv (per tray).

    python bench.py --n 12 [--model qwen3-vl:2b] [--modes baseline,middle,cascade]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import threading
import time
from pathlib import Path

import psutil
import pyarrow.parquet as pq
from PIL import Image

from src import detector, vlm
from src.menu import Menu, MenuItem, Nutrition
from src.pipeline import VLM_MODEL, get_factors, process_tray, vlm_config

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
PARQUETS = [ROOT / "data" / "raw" / "train-00000-of-00001.parquet",
            ROOT / "data" / "raw" / "test-00000-of-00001-64762f3000d1dde2.parquet"]


class RamSampler:
    """Samples RSS of this process + Ollama processes every 200 ms; keeps the peak (MB)."""

    def __init__(self):
        self.peak_self = self.peak_ollama = self.peak_total = 0.0
        self._stop = threading.Event()
        self._me = psutil.Process()

    def _ollama_rss(self) -> float:
        tot = 0
        for p in psutil.process_iter(["name"]):
            n = (p.info.get("name") or "").lower()
            if "ollama" in n or "llama" in n:
                try:
                    tot += p.memory_info().rss
                except psutil.Error:
                    pass
        return tot / 2**20

    def _run(self):
        while not self._stop.is_set():
            s = self._me.memory_info().rss / 2**20
            o = self._ollama_rss()
            self.peak_self = max(self.peak_self, s)
            self.peak_ollama = max(self.peak_ollama, o)
            self.peak_total = max(self.peak_total, s + o)
            time.sleep(0.2)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def load_photo_samples(n: int):
    """Team photos (data/photos + data/labels.csv) with the real menu_today.json."""
    from src.pipeline import get_menu

    menu = get_menu()
    with open(ROOT / "data" / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    # one photo per dish (the _a shots) + the clean plates, so the cascade's skip path is measured
    rows = [r for r in rows if not r["filename"].endswith("_b.jpg")]
    clean = [r for r in rows if r["filename"].startswith("clean")]
    food = [r for r in rows if not r["filename"].startswith("clean")]
    n_clean = min(len(clean), n // 2)
    rows = food[: n - n_clean] + clean[:n_clean]  # half food, half clean (a real tray return mix)
    samples = []
    for r in rows:
        img = Image.open(ROOT / "data" / "photos" / r["filename"]).convert("RGB")
        samples.append({"bonid": r["filename"], "dish_id": r["dish_id"],
                        "gt_leftover": float(r["leftover_pct"]), "image": img})
    return samples, menu


def load_samples(n: int):
    """One image per distinct tray (bonid). Ground truth leftover = portion-weighted mean."""
    rows = [r for p in PARQUETS for r in pq.read_table(p).to_pylist()]
    seen, picked = set(), []
    for r in rows:
        if r["bonid"] in seen:
            continue
        seen.add(r["bonid"])
        picked.append(r)
    # spread over the dataset
    step = max(1, len(picked) // n)
    picked = picked[::step][:n]

    dishes = {}
    samples = []
    for r in picked:
        name = r["Gericht"].strip()
        did = dishes.setdefault(name, f"dish_{len(dishes):02d}")
        w = [float(x or 0) for x in r["Gewicht_Teller"]]
        p = [float(x or 0) for x in r["Prozent_Rückläufer"]]
        gt = sum(a * b for a, b in zip(w, p)) / sum(w) if sum(w) else 0.0
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        img.thumbnail((1280, 1280))  # same size the app gets from data/photos
        samples.append({"bonid": r["bonid"], "dish_id": did, "gt_leftover": gt, "image": img})
    menu = Menu(date="dataset", items={
        did: MenuItem(id=did, name=name, course="main", food_category="Other Vegetables",
                      portion_g=350, cost_eur=3.0, nutrition=Nutrition(kcal=500))
        for name, did in dishes.items()})
    return samples, menu


def run_baseline(s, menu, model):
    """classify_tray_full: whole image + full menu in one VLM call."""
    t0 = time.perf_counter()
    v = vlm.classify_tray_full(s["image"], menu.candidates(), config=vlm_config(model))
    p0 = v.plates[0] if v.plates else {}
    return {
        "total_ms": (time.perf_counter() - t0) * 1000, "detector_ms": 0.0, "vlm_ms": v.vlm_ms,
        "vlm_calls": 1, "prompt_tokens": v.prompt_tokens, "output_tokens": v.output_tokens,
        "pred_dish": p0.get("dish_id", "unknown"), "pred_leftover": p0.get("leftover_pct") or 0,
        "error": None if v.ok else v.error,
    }


def run_pipeline(s, menu, mode, model):
    kw = {"candidates": "menu", "vlm_on_clean": True} if mode == "middle" else {}
    r = process_tray(s["image"], [s["dish_id"]], menu=menu, factors=get_factors(),
                     save_crops=False, model=model, **kw)
    seen = [p for p in r["plates"] if p["status"] != "not_seen"]
    # main plate = largest detected plate's result; tray leftover = mean over detected plates
    pred_dish = next((p["dish_id"] for p in seen if p["dish_id"] != "unknown"), "unknown")
    pred_left = statistics.mean(p["leftover_pct"] for p in seen) if seen else 0
    return {
        "total_ms": r["total_ms"], "detector_ms": r["detector_ms"], "vlm_ms": r["vlm_ms"],
        "vlm_calls": r["vlm_calls"], "prompt_tokens": r["prompt_tokens"],
        "output_tokens": r["output_tokens"], "pred_dish": pred_dish, "pred_leftover": pred_left,
        "n_plates": r["n_plates_detected"],
        "routes": ",".join(p["status"] for p in r["plates"]),
        "error": None,
    }


def summarize(mode, rows, ram, trays_per_day):
    lat = [r["total_ms"] for r in rows]
    calls = [r["vlm_calls"] for r in rows]
    pt = [r["prompt_tokens"] for r in rows]
    ot = [r["output_tokens"] for r in rows]
    q = statistics.quantiles(lat, n=20) if len(lat) >= 2 else lat * 2
    return {
        "mode": mode,
        "trays": len(rows),
        "latency_ms_mean": round(statistics.mean(lat), 1),
        "latency_ms_p50": round(statistics.median(lat), 1),
        "latency_ms_p95": round(q[-1], 1),
        "detector_ms_mean": round(statistics.mean(r["detector_ms"] for r in rows), 1),
        "vlm_ms_mean": round(statistics.mean(r["vlm_ms"] for r in rows), 1),
        "vlm_calls_per_tray": round(statistics.mean(calls), 2),
        "prompt_tokens_per_tray": round(statistics.mean(pt), 1),
        "output_tokens_per_tray": round(statistics.mean(ot), 1),
        "pct_trays_zero_vlm": round(100 * sum(c == 0 for c in calls) / len(calls), 1),
        "vlm_calls_per_day": round(statistics.mean(calls) * trays_per_day),
        "tokens_per_day": round((statistics.mean(pt) + statistics.mean(ot)) * trays_per_day),
        "peak_ram_mb_python": round(ram.peak_self),
        "peak_ram_mb_ollama": round(ram.peak_ollama),
        "peak_ram_mb_total": round(ram.peak_total),
        "dish_accuracy": round(sum(r["pred_dish"] == r["gt_dish"] for r in rows) / len(rows), 3),
        "leftover_mae": round(statistics.mean(abs(r["pred_leftover"] - r["gt_leftover"]) for r in rows), 1),
        "errors": sum(1 for r in rows if r.get("error")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--parquet", action="store_true", help="use data/raw parquet instead of data/photos")
    ap.add_argument("--model", default=VLM_MODEL)
    ap.add_argument("--modes", default="baseline,middle,cascade")
    ap.add_argument("--trays-per-day", type=int, default=1000)
    args = ap.parse_args()
    default_model = VLM_MODEL

    use_photos = (ROOT / "data" / "labels.csv").exists() and not args.parquet
    samples, menu = load_photo_samples(args.n) if use_photos else load_samples(args.n)
    print(f"{len(samples)} trays, full menu = {len(menu.items)} dishes, model {args.model}")
    t = time.perf_counter()
    detector.load_detector()
    detector.scan_tray(samples[0]["image"])
    from src.pipeline import LAST_WARMUP, warmup as pipeline_warmup
    pipeline_warmup(args.model)  # long timeout for the cold model load
    print("warmup detail", LAST_WARMUP)
    print(f"warmup {time.perf_counter() - t:.1f}s")

    DOCS.mkdir(exist_ok=True)
    summaries, all_rows = [], []
    for mode in args.modes.split(","):
        rows = []
        with RamSampler() as ram:
            for i, s in enumerate(samples):
                r = run_baseline(s, menu, args.model) if mode == "baseline" else run_pipeline(s, menu, mode, args.model)
                r.update(mode=mode, bonid=s["bonid"], gt_dish=s["dish_id"], gt_leftover=round(s["gt_leftover"], 1))
                rows.append(r)
                print(f"[{mode}] {i + 1}/{len(samples)} {r['total_ms']:.0f} ms calls={r['vlm_calls']} "
                      f"tok={r['prompt_tokens']}+{r['output_tokens']} dish={r['pred_dish']}/{s['dish_id']} "
                      f"left={r['pred_leftover']}/{s['gt_leftover']:.0f} {r.get('routes', '')}", flush=True)
        summ = summarize(mode, rows, ram, args.trays_per_day)
        summaries.append(summ)
        all_rows += rows
        print(json.dumps(summ))

    out = {
        "model": args.model, "device": "MacBook Air M2 8GB", "detector": detector.MODEL_NAME,
        "trays": len(samples), "full_menu_size": len(menu.items), "trays_per_day": args.trays_per_day,
        "dataset": "data/photos + data/labels.csv" if use_photos else "data/raw parquet, one photo per tray",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "modes": summaries,
    }
    tag = "" if args.model == default_model else "_" + args.model.replace(":", "-").replace("/", "-")
    (DOCS / f"bench{tag}.json").write_text(json.dumps(out, indent=1))
    keys = ["mode", "bonid", "total_ms", "detector_ms", "vlm_ms", "vlm_calls", "prompt_tokens",
            "output_tokens", "pred_dish", "gt_dish", "pred_leftover", "gt_leftover", "n_plates", "routes", "error"]
    with open(DOCS / f"bench_trays{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote docs/bench{tag}.json")


if __name__ == "__main__":
    main()
