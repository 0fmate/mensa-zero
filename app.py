"""Mensa Zero demo UI: Student tab (scan a tray) and Kitchen tab (daily report + review queue).

Uses the real modules when they exist (src/pipeline.py, src/metrics.py),
otherwise the stand-ins in src/mock.py. A banner always says which one is running.
Run:  .venv\\Scripts\\python app.py   ->  http://127.0.0.1:7860
"""
import base64
import io
import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

from src import store
from src.mock import fake_process_tray, fallback_plate_metrics

ROOT = Path(__file__).parent
MENU = {d["id"]: d for d in json.loads((ROOT / "data/menu_today.json").read_text(encoding="utf-8"))}
LEFTOVER_STEPS = [0, 25, 50, 75, 100]

# Device assumptions for the kitchen panel (Jetson Orin Nano Super class).
DEVICE_W, SERVICE_H = 25, 4

if (ROOT / "src/pipeline.py").exists():
    import torch
    if torch.cuda.is_available() and "GTX 16" in torch.cuda.get_device_name(0):
        import gpu_fix  # noqa: F401  Focoos fp16 gives no detections on GTX 16xx: force fp32
    from src.pipeline import process_tray, warmup
    PIPELINE = "real"
else:
    process_tray, warmup, PIPELINE = fake_process_tray, None, "MOCK"


def used_vlm(p: dict) -> bool:
    return bool(p.get("used_vlm", p.get("source") == "vlm"))

if (ROOT / "src/metrics.py").exists():
    from src.metrics import device_energy, device_kwh_per_day  # cited grid factor
    from src.metrics import plate_metrics as _plate_metrics    # plate_metrics(dish_id, leftover_pct, status)
    METRICS = "real"
else:
    _plate_metrics, METRICS = None, "PLACEHOLDER"


def plate_metrics(dish_id: str, leftover_pct: int | None, status: str = "ok") -> dict:
    if dish_id not in MENU or leftover_pct is None or status in ("to_review", "not_seen"):
        return fallback_plate_metrics(None, None)  # excluded from waste totals
    if _plate_metrics is not None:
        return _plate_metrics(dish_id, leftover_pct)
    return fallback_plate_metrics(MENU[dish_id], leftover_pct)


def device_footprint() -> dict:
    if METRICS == "real":
        e = device_energy(device_kwh_per_day(DEVICE_W, SERVICE_H))
        return {"kwh": e["kwh_per_day"], "kg": e["kg_co2e_per_day"], "grid": e["grid_kgco2_per_kwh"],
                "note": e["source"]}
    kwh = DEVICE_W * SERVICE_H / 1000
    return {"kwh": kwh, "kg": kwh * 0.27, "grid": 0.27, "note": "placeholder grid factor"}


con = store.connect(ROOT / "data/mensa.db")

# Palette of the pitch slides
CSS = """
.gradio-container {background:#F4F3EE !important; font-family:'Inter',system-ui,sans-serif;}
#hero {background:#2F5530; color:#fff; border-radius:16px; padding:22px 28px; margin-bottom:6px;}
#hero h1 {color:#fff; margin:0; font-size:2.4em;} #hero p {color:#DDE8D3; margin:4px 0 0; font-size:1.1em;}
.tiles {display:flex; gap:14px; margin:8px 0 14px;}
.tile {flex:1; background:#fff; border-radius:14px; padding:16px 18px; border-top:6px solid #6E9E5A;
       box-shadow:0 1px 4px rgba(0,0,0,.06);}
.tile .v {font-size:2.1em; font-weight:800; color:#2F5530; line-height:1.1;} .tile .l {color:#555; font-size:.95em;}
.tile.warn {border-top-color:#D9A441;} .tile.warn .v {color:#9A6B12;}
.plate {display:flex; gap:14px; align-items:center; background:#fff; border-radius:14px; padding:10px 14px;
        margin-bottom:10px; box-shadow:0 1px 4px rgba(0,0,0,.06);}
.plate img {width:96px; height:96px; object-fit:cover; border-radius:10px;}
.plate .name {font-weight:700; color:#2F2F2F; font-size:1.05em;} .plate .txt {color:#444; margin-top:2px;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8em; font-weight:700; margin-left:6px;}
.b-clean {background:#DDE8D3; color:#2F5530;} .b-low {background:#E6F0DC; color:#3F6E35;}
.b-high {background:#F6E3C3; color:#8A5A0B;} .b-review {background:#E4E4E4; color:#444;} .b-miss {background:#F1F1F1; color:#888;}
.bar {height:8px; background:#EEE; border-radius:4px; margin-top:6px; width:260px;}
.bar > div {height:8px; border-radius:4px; background:#D9A441;}
.foot {color:#777; font-size:.85em; margin-top:6px;}
button.primary {background:#2F5530 !important; border-color:#2F5530 !important;}
"""
THEME = gr.themes.Soft(primary_hue="green", neutral_hue="stone")
DEMO_TRAYS = [  # sample trays (data/demo, made by scripts/make_demo_trays.py) and the dishes to tick
    [str(ROOT / "data/demo/tray_marco.jpg"), ["chicken_potatoes_peas", "roast_beef_redcabbage", "potato_pancakes_applesauce"]],
    [str(ROOT / "data/demo/tray_napkin.jpg"), ["bratwurst_sauerkraut", "potato_pancakes_applesauce"]],
]


def dish_name(dish_id: str) -> str:
    return MENU[dish_id]["name"] if dish_id in MENU else "Unknown dish"


def thumb(path: str | None) -> str:
    if not path or not Path(path).exists():
        return ""
    im = Image.open(path).convert("RGB")
    im.thumbnail((200, 200))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def tiles(items: list[tuple[str, str, bool]]) -> str:
    return '<div class="tiles">' + "".join(
        f'<div class="tile{" warn" if warn else ""}"><div class="v">{v}</div><div class="l">{l}</div></div>'
        for v, l, warn in items) + "</div>"


def plate_card(p: dict, m: dict, i: int) -> str:
    name, left = dish_name(p["dish_id"]), p.get("leftover_pct") or 0
    if p["status"] == "clean":
        badge, txt = '<span class="badge b-clean">CLEAN PLATE</span>', "Nothing wasted. Well done!"
    elif p["status"] == "not_seen":
        return (f'<div class="plate"><div><div class="name">{name}<span class="badge b-miss">NOT ON TRAY</span></div>'
                f'<div class="txt">We could not find this plate in the photo.</div></div></div>')
    elif p["status"] == "to_review":
        name = f"Plate {i}"
        badge, txt = '<span class="badge b-review">KITCHEN WILL CHECK</span>', "We are not sure about this one, so we do not guess."
    else:
        badge = f'<span class="badge {"b-high" if left >= 50 else "b-low"}">{left}% LEFT</span>'
        txt = (f"{m['wasted_g']:.0f} g wasted · {m['wasted_kg_co2e'] * 1000:.0f} g CO₂e · €{m['wasted_eur']:.2f}"
               f'<div class="bar"><div style="width:{left}%"></div></div>')
    return (f'<div class="plate">{thumb(p.get("crop_path"))}<div><div class="name">{name}{badge}</div>'
            f'<div class="txt">{txt}</div></div></div>')


# ---------- Student tab ----------
def scan(image, order):
    if image is None:
        raise gr.Error("Take or upload a photo of your tray first.")
    if not order or len(order) > 4:
        raise gr.Error("Select the 1-4 dishes you ordered.")
    result = process_tray(image, list(order))
    for p in result["plates"]:
        p["used_vlm"] = used_vlm(p)
    result.setdefault("vlm_calls", sum(p["used_vlm"] for p in result["plates"]))
    result.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    result.setdefault("tray_id", datetime.now().strftime("%H%M%S%f"))
    result.setdefault("order", list(order))
    result.setdefault("detector_ms", 0.0)
    result.setdefault("total_ms", result["detector_ms"] + sum(p.get("vlm_ms", 0) for p in result["plates"]))
    metrics = [plate_metrics(p["dish_id"], p.get("leftover_pct"), p["status"]) for p in result["plates"]]
    store.save_tray(con, result, metrics)

    rows = [[dish_name(p["dish_id"]), p.get("leftover_pct"), p.get("confidence"), p["status"],
             "yes" if p.get("used_vlm") else "no", m["wasted_g"], m["wasted_eur"], m["wasted_kg_co2e"]]
            for p, m in zip(result["plates"], metrics)]
    tot_g = sum(m["wasted_g"] for m in metrics)
    tot_co2 = sum(m["wasted_kg_co2e"] for m in metrics)
    tot_eur = sum(m["wasted_eur"] for m in metrics)
    html = ("<h3 style='margin:0 0 4px;color:#2F2F2F'>Your tray</h3>" +
            tiles([(f"{tot_g:.0f} g", "food wasted", tot_g > 0), (f"{tot_co2 * 1000:.0f} g", "CO₂e", tot_g > 0),
                   (f"€{tot_eur:.2f}", "thrown away", tot_g > 0)]) +
            "".join(plate_card(p, m, i + 1) for i, (p, m) in enumerate(zip(result["plates"], metrics))) +
            f"<div class='foot'>Detector {result['detector_ms']:.0f} ms · AI calls {result['vlm_calls']} · "
            f"total {result['total_ms'] / 1000:.1f} s · all on this device, no cloud</div>")
    table = pd.DataFrame(rows, columns=["Dish", "Leftover %", "Confidence", "Status", "Used VLM",
                                        "Wasted g", "Wasted €", "Wasted kg CO₂e"])
    return html, table


def bench_html() -> str:
    """Baseline vs cascade from the benchmark (docs/bench.json), if present."""
    f = ROOT / "docs/bench.json"
    if not f.exists():
        return ""
    b = json.loads(f.read_text(encoding="utf-8"))
    m = {x["mode"]: x for x in b["modes"]}
    if not {"baseline", "cascade"} <= m.keys():
        return ""
    base, cas = m["baseline"], m["cascade"]
    return ("<h3 style='margin:18px 0 4px;color:#2F2F2F'>Why the cascade: measured vs the baseline</h3>" +
            tiles([(f"−{100 * (1 - cas['latency_ms_mean'] / base['latency_ms_mean']):.0f}%",
                    f"time per tray ({base['latency_ms_mean'] / 1000:.1f} → {cas['latency_ms_mean'] / 1000:.1f} s)", False),
                   (f"{cas['pct_trays_zero_vlm']:.0f}%", "of trays need no AI call", False),
                   (f"{cas['dish_accuracy'] * 100:.0f}%", f"dish accuracy (baseline {base['dish_accuracy'] * 100:.0f}%)", False),
                   (f"{cas['peak_ram_mb_total'] / 1000:.1f} GB", "peak memory", False)]) +
            f"<div class='foot'>{b['trays']} trays · {b['model']} · {b['device']} · baseline = AI on the whole photo "
            f"with the full menu · leftover error {base['leftover_mae']} → {cas['leftover_mae']} points</div>")


# ---------- Kitchen tab ----------
def refresh():
    rep = store.daily_report(con, MENU)
    t = rep["totals"]
    dev = device_footprint()
    kwh, device_co2 = dev["kwh"], dev["kg"]
    breakeven = (100 * device_co2 / t["wasted_kg_co2e"]) if t["wasted_kg_co2e"] else None
    html = (f"<h3 style='margin:0 0 4px;color:#2F2F2F'>Today ({rep['day']}): {t['trays']} trays, {t['plates']} plates</h3>" +
            tiles([(f"{t['wasted_kg']} kg", "food wasted", True), (f"{t['wasted_kg_co2e']} kg", "CO₂e", True),
                   (f"€{t['wasted_eur']}", "thrown away", True), (str(t["to_review"]), "plates to check", False)]) +
            f"<div class='foot'>AI used on {t['pct_plates_vlm']}% of plates · avg detector {t['avg_detector_ms']} ms · "
            f"avg AI {t['avg_vlm_ms'] / 1000:.1f} s · {t['tokens']} tokens · device {DEVICE_W} W × {SERVICE_H} h = "
            f"{kwh:.2f} kWh/day ≈ {device_co2 * 1000:.0f} g CO₂e/day ({dev['grid']} kg CO₂/kWh, Italian grid)" +
            (f". The device pays back its own emissions if plate waste drops by <b>{breakeven:.1f}%</b>."
             if breakeven is not None else ".") + "</div>" + bench_html())
    review = store.list_to_review(con)
    cards = "".join(f'<div class="plate">{thumb(r.crop_path)}<div><div class="name">Plate #{r.plate_id}'
                    f'<span class="badge b-review">TO CHECK</span></div><div class="txt">Tray {r.tray_id}</div></div></div>'
                    for r in review.itertuples())
    return html, rep["ranking"], cards or "<div class='foot'>Nothing to check. 🎉</div>"


def save_label(plate_id, dish_id, leftover):
    if plate_id is None or not dish_id or leftover is None:
        raise gr.Error("Pick a plate id, the correct dish and the leftover.")
    store.label_plate(con, int(plate_id), dish_id, int(leftover), plate_metrics(dish_id, int(leftover)))
    return refresh()


def reset_demo():
    store.reset(con)
    return refresh()


with gr.Blocks(title="Mensa Zero", theme=THEME, css=CSS) as demo:
    gr.HTML(f"<div id='hero'><h1>Mensa Zero</h1><p>From tray photo to actionable insight · 100% offline"
            f"<span style='float:right;font-size:.8em;opacity:.7'>pipeline {PIPELINE} · metrics {METRICS}</span></p></div>")
    with gr.Tab("🍽️ Student"):
        with gr.Row():
            with gr.Column(scale=4):
                photo = gr.Image(sources=["upload", "webcam"], type="pil", label="1 · Photo of your tray", height=300)
                order = gr.CheckboxGroup(choices=[(d["name"], i) for i, d in MENU.items()],
                                         label="2 · What did you order?")
                scan_btn = gr.Button("3 · Scan my tray", variant="primary", size="lg")
                gr.Examples(DEMO_TRAYS, [photo, order], label="Sample trays")
            with gr.Column(scale=5):
                summary = gr.HTML("<div class='foot'>Your result will appear here.</div>")
        with gr.Accordion("Details", open=False):
            details = gr.Dataframe(interactive=False)
        scan_btn.click(scan, [photo, order], [summary, details])

    with gr.Tab("👩‍🍳 Kitchen") as kitchen_tab:
        report = gr.HTML()
        ranking = gr.Dataframe(label="Most wasted dishes today", interactive=False)
        gr.Markdown("### Plates to check: the system was not sure, so it did not guess")
        review = gr.HTML()
        with gr.Row():
            plate_id = gr.Number(label="Plate #", precision=0)
            true_dish = gr.Dropdown(choices=[(d["name"], i) for i, d in MENU.items()], label="Correct dish")
            true_left = gr.Radio(LEFTOVER_STEPS, label="Leftover %")
            label_btn = gr.Button("Save", variant="primary")
        with gr.Row():
            refresh_btn = gr.Button("Refresh report")
            reset_btn = gr.Button("Reset demo data", variant="stop")
        outs = [report, ranking, review]
        refresh_btn.click(refresh, None, outs)
        kitchen_tab.select(refresh, None, outs)
        label_btn.click(save_label, [plate_id, true_dish, true_left], outs)
        reset_btn.click(reset_demo, None, outs)

if __name__ == "__main__":
    if warmup is not None:
        print(f"Models warmed up in {warmup():.1f} s")
    demo.launch(server_name="127.0.0.1", allowed_paths=[str(ROOT / "data")])
