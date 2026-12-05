"""SQLite storage for trays and plates + kitchen daily report."""
import json
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/mensa.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS trays (
    tray_id TEXT PRIMARY KEY, ts TEXT, day TEXT, order_json TEXT,
    detector_ms REAL, total_ms REAL, vlm_calls INTEGER, mock INTEGER,
    wasted_g REAL, wasted_eur REAL, wasted_kg_co2e REAL, kcal_consumed REAL
);
CREATE TABLE IF NOT EXISTS plates (
    plate_id INTEGER PRIMARY KEY AUTOINCREMENT, tray_id TEXT, idx INTEGER,
    dish_id TEXT, leftover_pct INTEGER, confidence REAL, status TEXT,
    used_vlm INTEGER, crop_path TEXT, vlm_ms REAL, prompt_tokens INTEGER, output_tokens INTEGER,
    wasted_g REAL, wasted_eur REAL, wasted_kg_co2e REAL, kcal_consumed REAL,
    reviewed INTEGER DEFAULT 0
);
"""


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


def save_tray(con: sqlite3.Connection, result: dict, metrics: list[dict]) -> None:
    """Store one TrayResult; metrics[i] are the plate metrics of result['plates'][i]."""
    for i, (p, m) in enumerate(zip(result["plates"], metrics)):
        con.execute(
            "INSERT INTO plates (tray_id, idx, dish_id, leftover_pct, confidence, status, used_vlm,"
            " crop_path, vlm_ms, prompt_tokens, output_tokens, wasted_g, wasted_eur, wasted_kg_co2e,"
            " kcal_consumed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (result["tray_id"], i, p["dish_id"], p.get("leftover_pct"), p.get("confidence"), p["status"],
             int(p.get("used_vlm", False)), p.get("crop_path"), p.get("vlm_ms", 0), p.get("prompt_tokens", 0),
             p.get("output_tokens", 0), m["wasted_g"], m["wasted_eur"], m["wasted_kg_co2e"], m["consumed"]["kcal"]))
    con.execute(
        "INSERT OR REPLACE INTO trays VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (result["tray_id"], result["timestamp"], result["timestamp"][:10], json.dumps(result.get("order", [])),
         result.get("detector_ms"), result.get("total_ms"), result.get("vlm_calls"), int(result.get("mock", False)),
         sum(m["wasted_g"] for m in metrics), sum(m["wasted_eur"] for m in metrics),
         sum(m["wasted_kg_co2e"] for m in metrics), sum(m["consumed"]["kcal"] for m in metrics)))
    con.commit()


def _today() -> str:
    return date.today().isoformat()  # local date


def daily_report(con: sqlite3.Connection, menu: dict, day: str | None = None) -> dict:
    """Totals, per-dish waste ranking and pipeline stats for one day."""
    day = day or _today()
    plates = pd.read_sql_query(
        "SELECT p.* FROM plates p JOIN trays t USING (tray_id) WHERE t.day = ?", con, params=(day,))
    trays = pd.read_sql_query("SELECT * FROM trays WHERE day = ?", con, params=(day,))
    totals = {
        "trays": len(trays), "plates": len(plates),
        "wasted_kg": round(plates["wasted_g"].sum() / 1000, 2) if len(plates) else 0.0,
        "wasted_eur": round(plates["wasted_eur"].sum(), 2) if len(plates) else 0.0,
        "wasted_kg_co2e": round(plates["wasted_kg_co2e"].sum(), 2) if len(plates) else 0.0,
        "vlm_calls": int(trays["vlm_calls"].sum()) if len(trays) else 0,
        "pct_plates_vlm": round(100 * plates["used_vlm"].mean(), 1) if len(plates) else 0.0,
        "avg_detector_ms": round(trays["detector_ms"].mean(), 1) if len(trays) else 0.0,
        "avg_vlm_ms": round(plates.loc[plates["used_vlm"] == 1, "vlm_ms"].mean(), 1)
        if (len(plates) and plates["used_vlm"].any()) else 0.0,
        "tokens": int(plates["prompt_tokens"].sum() + plates["output_tokens"].sum()) if len(plates) else 0,
        "to_review": int((plates["status"] == "to_review").sum()) if len(plates) else 0,
    }
    known = plates[plates["dish_id"].isin(menu.keys())]
    if len(known):
        ranking = (known.groupby("dish_id")
                   .agg(servings=("plate_id", "count"), avg_leftover_pct=("leftover_pct", "mean"),
                        wasted_kg=("wasted_g", lambda s: s.sum() / 1000), wasted_eur=("wasted_eur", "sum"),
                        wasted_kg_co2e=("wasted_kg_co2e", "sum"))
                   .reset_index())
        ranking.insert(0, "dish", ranking["dish_id"].map(lambda d: menu[d]["name"]))
        ranking = ranking.drop(columns="dish_id").sort_values("wasted_kg", ascending=False).round(2)
    else:
        ranking = pd.DataFrame(columns=["dish", "servings", "avg_leftover_pct", "wasted_kg", "wasted_eur", "wasted_kg_co2e"])
    return {"day": day, "totals": totals, "ranking": ranking}


def list_to_review(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT plate_id, tray_id, dish_id, leftover_pct, confidence, crop_path FROM plates"
        " WHERE status = 'to_review' ORDER BY plate_id", con)


def label_plate(con: sqlite3.Connection, plate_id: int, dish_id: str, leftover_pct: int, metrics: dict) -> None:
    """Kitchen staff correction: set the true dish/leftover and recompute stored metrics."""
    con.execute(
        "UPDATE plates SET dish_id=?, leftover_pct=?, status='ok', reviewed=1, wasted_g=?, wasted_eur=?,"
        " wasted_kg_co2e=?, kcal_consumed=? WHERE plate_id=?",
        (dish_id, leftover_pct, metrics["wasted_g"], metrics["wasted_eur"], metrics["wasted_kg_co2e"],
         metrics["consumed"]["kcal"], plate_id))
    tray_id = con.execute("SELECT tray_id FROM plates WHERE plate_id=?", (plate_id,)).fetchone()[0]
    con.execute(
        "UPDATE trays SET wasted_g=(SELECT SUM(wasted_g) FROM plates WHERE tray_id=?),"
        " wasted_eur=(SELECT SUM(wasted_eur) FROM plates WHERE tray_id=?),"
        " wasted_kg_co2e=(SELECT SUM(wasted_kg_co2e) FROM plates WHERE tray_id=?) WHERE tray_id=?",
        (tray_id, tray_id, tray_id, tray_id))
    con.commit()


def reset(con: sqlite3.Connection) -> None:
    con.executescript("DELETE FROM plates; DELETE FROM trays;")
    con.commit()
