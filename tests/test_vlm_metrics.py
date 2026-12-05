"""Tests for the menu, metrics, VLM and eval modules. No Ollama needed: the client is faked.

Run: python -m pytest tests/test_vlm_metrics.py -q
"""

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

import eval as evaluation
from src import vlm
from src.menu import MenuError, check_menu_against_factors, load_emission_factors, load_menu
from src.metrics import (aggregate_daily, compute_tray, device_energy, format_student_display, plate_metrics,
                         proxy_to_leftover_pct, snap_leftover, tray_metrics)

ROOT = Path(__file__).resolve().parents[1]
MENU = ROOT / "data" / "menu_example.json"
FACTORS = ROOT / "data" / "emission_factors.csv"


@pytest.fixture()
def menu():
    return load_menu(MENU)


@pytest.fixture()
def factors():
    return load_emission_factors(FACTORS)


# ---------------------------------------------------------------- menu

def test_menu_loads_and_matches_factors(menu, factors):
    assert len(menu.items) == 8
    assert check_menu_against_factors(menu, factors) == []
    assert factors["Rice"].kgco2e_per_kg == 4.45


def test_menu_rejects_duplicates(tmp_path):
    p = tmp_path / "m.json"
    item = {"id": "a", "name": "A", "course": "first", "food_category": "Rice", "portion_g": 100}
    p.write_text(json.dumps([item, item]))
    with pytest.raises(MenuError):
        load_menu(p)


# ---------------------------------------------------------------- metrics

def test_snap_and_proxy():
    assert snap_leftover(37) == 25
    assert snap_leftover(40) == 50
    assert snap_leftover(-5) == 0 and snap_leftover(130) == 100
    assert proxy_to_leftover_pct(0.7) == 100
    assert proxy_to_leftover_pct(0.35) == 50
    assert proxy_to_leftover_pct(None) is None


def test_compute_tray(menu, factors):
    plates = [
        {"dish_id": "pasta_pomodoro", "leftover_pct": 0, "status": "ok"},
        {"dish_id": "pollo_arrosto", "leftover_pct": 25, "status": "ok"},
        {"dish_id": "insalata_mista", "leftover_pct": 100, "status": "ok"},
        {"dish_id": "pane", "leftover_pct": None, "status": "not_seen"},
    ]
    tm = compute_tray(plates, menu, factors)
    # weighted: (100*250 + 75*150 + 0*100) / 500 = 72.5
    assert tm.tray_finished_pct == 72.5
    # nutrition: pasta 390 + chicken 0.75*290 + salad 0 + bread 135 (assumed eaten)
    assert tm.nutrition_consumed["kcal"] == pytest.approx(390 + 217.5 + 135, abs=0.1)
    # waste: chicken 37.5 g + salad 100 g
    assert tm.waste_g == 137.5
    expected_co2 = 0.0375 * 1.3 * 9.87 + 0.1 * 1.0 * 0.53
    assert tm.waste_kgco2e == pytest.approx(expected_co2, abs=1e-3)
    assert tm.assumed_eaten == ["pane"]
    text = format_student_display(tm)
    assert "Tray finished: 72%" in text or "Tray finished: 73%" in text
    assert "Insalata mista" in text


def test_review_plates_excluded(menu, factors):
    plates = [
        {"dish_id": "pasta_pomodoro", "leftover_pct": 50, "status": "to_review"},
        {"dish_id": "unknown", "leftover_pct": 50, "status": "ok"},
    ]
    tm = compute_tray(plates, menu, factors)
    assert tm.tray_finished_pct is None
    assert tm.waste_g == 0
    assert len(tm.under_review) == 2


def test_daily_report(menu, factors):
    rows = []
    for t in range(6):
        rows.append({"tray_id": t, "dish_id": "insalata_mista", "leftover_pct": 75, "status": "ok"})
        rows.append({"tray_id": t, "dish_id": "pasta_pomodoro", "leftover_pct": 0, "status": "ok"})
    rows.append({"tray_id": 6, "dish_id": "pollo_arrosto", "leftover_pct": None, "status": "to_review"})
    rep = aggregate_daily(rows, menu, factors, system_stats={"pct_trays_without_vlm": 60})
    assert rep.trays == 7 and rep.plates == 13
    top = rep.dishes[0]
    assert top.dish_id == "insalata_mista"
    assert top.avg_leftover_pct == 75 and top.suggestion.startswith("high")
    assert rep.wasted_kg == pytest.approx(0.45)
    assert rep.device_energy_kwh == 0.1
    assert any("Insalata" in s for s in rep.suggestions)


# ---------------------------------------------------------------- vlm (fake client)

class FakeClient:
    def __init__(self, content=None, exc=None, reject_think=False):
        self.content, self.exc, self.reject_think = content, exc, reject_think
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_think and "think" in kwargs:
            raise RuntimeError("model does not support think")
        if self.exc:
            raise self.exc
        return {"message": {"content": self.content}, "prompt_eval_count": 312,
                "eval_count": 28, "model": "fake-vl"}


def _crop():
    return Image.new("RGB", (1600, 1200), "red")


def test_classify_plate_ok(menu):
    client = FakeClient(json.dumps({"dish_id": "pollo_arrosto", "leftover_pct": 40, "confidence": 0.9}))
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro", "pollo_arrosto"]), client=client)
    assert res.ok and res.dish_id == "pollo_arrosto" and res.leftover_pct == 50
    assert res.prompt_tokens == 312 and res.output_tokens == 28
    call = client.calls[0]
    schema_enum = call["format"]["properties"]["dish_id"]["enum"]
    assert schema_enum == ["pasta_pomodoro", "pollo_arrosto", "unknown"]
    assert call["options"]["num_predict"] == 100 and call["think"] is False
    sent = Image.open(__import__("io").BytesIO(call["messages"][0]["images"][0]))
    assert max(sent.size) == 768
    assert not vlm.needs_review(res)


def test_classify_plate_out_of_order_dish_becomes_unknown(menu):
    client = FakeClient('Sure! {"dish_id": "mela", "leftover_pct": 50, "confidence": 0.8}')
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro"]), client=client)
    assert res.ok and res.dish_id == "unknown" and vlm.needs_review(res)


def test_classify_plate_errors_never_raise(menu):
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro"]), client=FakeClient(exc=TimeoutError("slow")))
    assert not res.ok and "TimeoutError" in res.error and vlm.needs_review(res)
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro"]), client=FakeClient("not json"))
    assert not res.ok


def test_think_flag_retry(menu):
    client = FakeClient(json.dumps({"dish_id": "pasta_pomodoro", "leftover_pct": 0, "confidence": 1}),
                        reject_think=True)
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro"]), client=client)
    assert res.ok and len(client.calls) == 2


def test_full_tray_baseline(menu):
    content = json.dumps({"plates": [{"dish_id": "pasta_pomodoro", "leftover_pct": 0, "confidence": 0.9},
                                     {"dish_id": "mela", "leftover_pct": 100, "confidence": 0.7}]})
    res = vlm.classify_tray_full(_crop(), menu.candidates(), client=FakeClient(content))
    assert res.ok and len(res.plates) == 2 and res.plates[1]["dish_id"] == "mela"


# ---------------------------------------------------------------- eval

def _write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_eval_pipeline(tmp_path):
    labels = tmp_path / "labels.csv"
    preds = tmp_path / "pred.csv"
    _write_csv(labels, ["filename", "dish_id", "leftover_pct"],
               [["t1.jpg", "pasta_pomodoro", 0], ["t1.jpg", "insalata_mista", 100], ["t2.jpg", "pollo_arrosto", 50]])
    _write_csv(preds, ["filename", "dish_id", "leftover_pct", "status", "source"],
               [["t1.jpg", "pasta_pomodoro", 0, "ok", "detector"], ["t1.jpg", "insalata_mista", 75, "ok", "vlm"],
                ["t2.jpg", "pollo_arrosto", "", "to_review", "vlm"]])
    res = evaluation.eval_pipeline(str(labels), str(preds), str(MENU))
    assert res["evaluated_ok"] == 2
    assert res["leftover"]["mae_pct_points"] == 12.5
    assert res["status_counts"]["to_review"] == 1
    assert res["sent_to_vlm_pct"] == pytest.approx(66.7)
    assert res["false_clean"] == 0 and res["dish_accuracy"] == pytest.approx(0.667, abs=1e-3)
    md = evaluation.to_markdown(res)
    assert "| Leftover MAE (% points) | 12.5 |" in md


def test_eval_false_clean(tmp_path):
    labels, preds = tmp_path / "l.csv", tmp_path / "p.csv"
    _write_csv(labels, ["filename", "dish_id", "leftover_pct"], [["t1.jpg", "pane", 50]])
    _write_csv(preds, ["filename", "dish_id", "leftover_pct", "status", "source"], [["t1.jpg", "pane", 0, "ok", "detector"]])
    res = evaluation.eval_pipeline(str(labels), str(preds), None)
    assert res["false_clean"] == 1 and res["false_clean_rate"] == 1.0


# ---------------------------------------------------------------- API used by the app

def test_flat_menu_format(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps([{"id": "pasta_pomodoro", "name": "Pasta al pomodoro", "category": "Wheat & Rye",
                              "portion_g": 300, "portion_cost_eur": 1.50,
                              "kcal": 450, "protein_g": 14, "carbs_g": 80, "fat_g": 8}]))
    m = load_menu(p)
    it = m.get("pasta_pomodoro")
    assert it.food_category == "Wheat & Rye" and it.cost_eur == 1.5 and it.nutrition.kcal == 450


def test_plate_and_tray_metrics(menu, factors):
    pm = plate_metrics("pollo_arrosto", 50, menu=menu, factors=factors)
    assert pm["consumed_pct"] == 50 and pm["wasted_g"] == 75
    assert pm["consumed"]["kcal"] == 145 and pm["wasted_eur"] == 0.9
    assert pm["wasted_kg_co2e"] == pytest.approx(0.075 * 1.3 * 9.87, abs=1e-3)
    tm = tray_metrics([{"dish_id": "pollo_arrosto", "leftover_pct": 50},
                       {"dish_id": "pasta_pomodoro", "leftover_pct": 0}], menu=menu, factors=factors)
    assert tm["wasted_g"] == 75 and tm["consumed"]["kcal"] == pytest.approx(145 + 390)
    assert tm["consumed_pct"] == pytest.approx((50 * 150 + 100 * 250) / 400, abs=0.1)
    assert "Tray finished" in tm["display_text"]


def test_device_energy():
    e = device_energy(0.1)
    assert e["kg_co2e_per_day"] == pytest.approx(0.0193, abs=1e-4) and "ISPRA" in e["source"]


def test_vlm_status_field(menu):
    client = FakeClient(json.dumps({"dish_id": "pasta_pomodoro", "leftover_pct": 25, "confidence": 0.3}))
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro"]), client=client)
    assert res.status == "to_review" and res.to_dict()["status"] == "to_review"


def test_continuous_leftover_not_snapped(menu, factors):
    pm = plate_metrics("pasta_pomodoro", 23, menu=menu, factors=factors)
    assert pm["consumed_pct"] == 77 and pm["wasted_g"] == pytest.approx(57.5)


def test_eval_continuous_labels(tmp_path):
    labels, preds = tmp_path / "l.csv", tmp_path / "p.csv"
    _write_csv(labels, ["filename", "dish_id", "leftover_pct"], [["a.jpg", "pane", 23], ["b.jpg", "pane", 6]])
    _write_csv(preds, ["filename", "dish_id", "leftover_pct", "status", "source"],
               [["a.jpg", "pane", 25, "ok", "vlm"], ["b.jpg", "pane", 0, "ok", "detector"]])
    res = evaluation.eval_pipeline(str(labels), str(preds), None)
    assert res["leftover"]["mae_pct_points"] == 4.0          # (2 + 6) / 2
    assert res["leftover"]["exact_bin_acc"] == 1.0
    assert res["false_clean"] == 0                            # 6% is below the 12.5% threshold


def test_eval_edge_and_clean(tmp_path, monkeypatch):
    # edge cases judged on status, from predictions
    labels, preds, edge = tmp_path / "labels.csv", tmp_path / "p.csv", tmp_path / "edge_cases.csv"
    _write_csv(labels, ["filename", "dish_id", "leftover_pct"], [["a.jpg", "pane", 0]])
    _write_csv(edge, ["filename", "order", "true_dish_id", "true_leftover_pct", "expected_status", "note"],
               [["e1.jpg", "pane", "pane", 40, "to_review", "napkin"]])
    _write_csv(preds, ["filename", "dish_id", "leftover_pct", "status", "source"],
               [["a.jpg", "pane", 0, "ok", "detector"], ["e1.jpg", "pane", "", "to_review", "vlm"]])
    res = evaluation.eval_pipeline(str(labels), str(preds), None)
    assert res["edge_cases"]["passed"] == 1

    # VLM mode: clean plates excluded from dish accuracy, checked for 0%
    img = tmp_path / "x.jpg"
    _crop().save(img)
    crops = tmp_path / "crops.csv"
    _write_csv(crops, ["crop_path", "dish_id", "leftover_pct", "order"],
               [[str(img), "pane", 0, "pane|mela"], [str(img), "mela", 50, "pane|mela"]])
    answers = iter([{"dish_id": "mela", "leftover_pct": 0, "confidence": 0.9},     # clean plate
                    {"dish_id": "mela", "leftover_pct": 50, "confidence": 0.9}])   # food plate
    fake = FakeClient("{}")
    fake.chat = lambda **kw: {"message": {"content": json.dumps(next(answers, {"ok": True}))},
                              "prompt_eval_count": 1, "eval_count": 1}
    monkeypatch.setattr(vlm, "make_client", lambda config: fake)
    monkeypatch.setattr(vlm, "warmup", lambda config, client: 0.0)
    r = evaluation.eval_vlm(str(crops), str(MENU), None, 0.5)
    assert r["dish_accuracy"] == 1.0 and r["plates_with_food"] == 1
    assert r["clean_said_0_pct"] == 1.0


def test_status_clean_from_matcher(tmp_path, menu, factors):
    labels, preds = tmp_path / "l.csv", tmp_path / "p.csv"
    _write_csv(labels, ["filename", "dish_id", "leftover_pct"], [["c.jpg", "pane", 0], ["d.jpg", "pane", 30]])
    _write_csv(preds, ["filename", "dish_id", "leftover_pct", "status", "source"],
               [["c.jpg", "pane", 0, "clean", "detector"], ["d.jpg", "pane", 0, "clean", "detector"]])
    res = evaluation.eval_pipeline(str(labels), str(preds), None)
    assert res["evaluated_ok"] == 2 and res["false_clean"] == 1
    tm = tray_metrics([{"dish_id": "pane", "leftover_pct": 0, "status": "clean"}], menu=menu, factors=factors)
    assert tm["consumed_pct"] == 100 and tm["wasted_g"] == 0


def test_empty_plate_unknown_dish_is_not_review(menu):
    client = FakeClient(json.dumps({"dish_id": "unknown", "leftover_pct": 0, "confidence": 0.8}))
    res = vlm.classify_plate(_crop(), menu.candidates(["pasta_pomodoro", "pane"]), client=client)
    assert res.status == "ok"
