"""Mensa Zero demo UI: Student tab (scan a tray) and Kitchen tab (daily report + review queue).

Uses the real modules when they exist (src/pipeline.py, src/metrics.py),
otherwise the stand-ins in src/mock.py. A banner always says which one is running.
Run:  .venv\\Scripts\\python app.py   ->  http://127.0.0.1:7860
"""
import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd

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


def dish_name(dish_id: str) -> str:
    return MENU[dish_id]["name"] if dish_id in MENU else "Unknown dish"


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

    lines, gallery, rows = [], [], []
    for p, m in zip(result["plates"], metrics):
        name = dish_name(p["dish_id"])
        if p["status"] == "clean":
            text = f"**{name}**: clean plate, nothing wasted. Well done!"
        elif p["status"] == "not_seen":
            text = f"**{name}**: we could not find this plate on the tray."
        elif p["status"] == "to_review":
            text = f"**Plate {len(lines) + 1}**: we are not sure about this one, the kitchen will check it."
        else:
            text = (f"**{name}**: you left {p['leftover_pct']}%, so {m['wasted_g']:.0f} g wasted "
                    f"({m['wasted_kg_co2e'] * 1000:.0f} g CO₂e, €{m['wasted_eur']:.2f}).")
        lines.append("- " + text)
        if p.get("crop_path"):
            gallery.append((p["crop_path"], f"{name} · {p.get('leftover_pct', '?')}% left"))
        rows.append([name, p.get("leftover_pct"), p.get("confidence"), p["status"], "yes" if p.get("used_vlm") else "no",
                     m["wasted_g"], m["wasted_eur"], m["wasted_kg_co2e"]])
    tot_g = sum(m["wasted_g"] for m in metrics)
    tot_co2 = sum(m["wasted_kg_co2e"] for m in metrics)
    summary = (f"### Your tray: {tot_g:.0f} g wasted, {tot_co2 * 1000:.0f} g CO₂e\n" + "\n".join(lines) +
               f"\n\n<small>Detector {result['detector_ms']:.0f} ms · VLM calls {result['vlm_calls']} · "
               f"total {result['total_ms'] / 1000:.1f} s</small>")
    table = pd.DataFrame(rows, columns=["Dish", "Leftover %", "Confidence", "Status", "Used VLM",
                                        "Wasted g", "Wasted €", "Wasted kg CO₂e"])
    return summary, gallery, table


# ---------- Kitchen tab ----------
def refresh():
    rep = store.daily_report(con, MENU)
    t = rep["totals"]
    dev = device_footprint()
    kwh, device_co2 = dev["kwh"], dev["kg"]
    breakeven = (100 * device_co2 / t["wasted_kg_co2e"]) if t["wasted_kg_co2e"] else None
    md = (f"### Today ({rep['day']}): {t['trays']} trays, {t['plates']} plates\n"
          f"**Wasted:** {t['wasted_kg']} kg of food · €{t['wasted_eur']} · {t['wasted_kg_co2e']} kg CO₂e  \n"
          f"**Pipeline:** {t['vlm_calls']} VLM calls · {t['pct_plates_vlm']}% of plates needed the VLM · "
          f"avg detector {t['avg_detector_ms']} ms · avg VLM {t['avg_vlm_ms']} ms · {t['tokens']} tokens  \n"
          f"**To review:** {t['to_review']} plates\n\n"
          f"#### Device footprint\n{DEVICE_W} W × {SERVICE_H} h = {kwh:.2f} kWh/day ≈ {device_co2:.3f} kg CO₂e/day "
          f"(grid factor {dev['grid']} kg CO₂/kWh; <small>{dev['note']}</small>)." +
          (f" The device pays back its own emissions if plate waste drops by **{breakeven:.1f}%**."
           if breakeven is not None else ""))
    review = store.list_to_review(con)
    review_gallery = [(r.crop_path, f"Plate #{r.plate_id}") for r in review.itertuples() if r.crop_path]
    return md, rep["ranking"], review.drop(columns="crop_path"), review_gallery


def save_label(plate_id, dish_id, leftover):
    if plate_id is None or not dish_id or leftover is None:
        raise gr.Error("Pick a plate id, the correct dish and the leftover.")
    store.label_plate(con, int(plate_id), dish_id, int(leftover), plate_metrics(dish_id, int(leftover)))
    return refresh()


def reset_demo():
    store.reset(con)
    return refresh()


with gr.Blocks(title="Mensa Zero") as demo:
    gr.Markdown(f"# Mensa Zero\nOffline plate-waste scanner · pipeline: **{PIPELINE}** · metrics: **{METRICS}**")
    with gr.Tab("Student"):
        with gr.Row():
            with gr.Column():
                photo = gr.Image(sources=["upload", "webcam"], type="pil", label="Tray photo")
                order = gr.CheckboxGroup(choices=[(d["name"], i) for i, d in MENU.items()],
                                         label="What did you order?")
                scan_btn = gr.Button("Scan my tray", variant="primary")
            with gr.Column():
                summary = gr.Markdown()
                crops = gr.Gallery(label="Detected plates", columns=3, height=260)
        details = gr.Dataframe(label="Details", interactive=False)
        scan_btn.click(scan, [photo, order], [summary, crops, details])

    with gr.Tab("Kitchen") as kitchen_tab:
        refresh_btn = gr.Button("Refresh report")
        report_md = gr.Markdown()
        ranking = gr.Dataframe(label="Most wasted dishes today", interactive=False)
        gr.Markdown("### Review queue: plates the system was not sure about")
        review_df = gr.Dataframe(interactive=False)
        review_gallery = gr.Gallery(columns=4, height=200)
        with gr.Row():
            plate_id = gr.Number(label="Plate id", precision=0)
            true_dish = gr.Dropdown(choices=[(d["name"], i) for i, d in MENU.items()], label="Correct dish")
            true_left = gr.Radio(LEFTOVER_STEPS, label="Leftover %")
        label_btn = gr.Button("Save label")
        reset_btn = gr.Button("Reset demo data", variant="stop")
        outs = [report_md, ranking, review_df, review_gallery]
        refresh_btn.click(refresh, None, outs)
        kitchen_tab.select(refresh, None, outs)
        label_btn.click(save_label, [plate_id, true_dish, true_left], outs)
        reset_btn.click(reset_demo, None, outs)

if __name__ == "__main__":
    if warmup is not None:
        print(f"Models warmed up in {warmup():.1f} s")
    demo.launch(server_name="127.0.0.1", allowed_paths=[str(ROOT / "data")])
