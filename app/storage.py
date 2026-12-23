"""SQLite log of predictions and human decisions. Uploaded photos are never stored."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY, created TEXT, photo_hash TEXT, embedding BLOB,
    suggested_id TEXT, score REAL, latency_ms REAL, model_version TEXT);
CREATE TABLE IF NOT EXISTS decisions (
    prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),
    created TEXT, final_id TEXT, accepted INTEGER);
"""


def _connect():
    path = os.environ.get("CARDSIGHT_DB", Path(__file__).resolve().parents[1] / "cardsight.db")
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return closing(con)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_prediction(photo_hash, embedding, suggested_id, score, latency_ms, model_version) -> int:
    with _connect() as con, con:
        return con.execute(
            "INSERT INTO predictions (created, photo_hash, embedding, suggested_id, score, latency_ms, model_version)"
            " VALUES (?,?,?,?,?,?,?)",
            (_now(), photo_hash, np.asarray(embedding, np.float32).tobytes(), suggested_id,
             float(score), float(latency_ms), str(model_version))).lastrowid


def log_decision(prediction_id: int, final_id: str | None, accepted: bool):
    """final_id is None when the card is not in the index. A second decision replaces the first."""
    with _connect() as con, con:
        con.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?)",
                    (prediction_id, _now(), final_id, int(accepted)))


def history() -> list[dict]:
    with _connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT p.id, p.created, p.suggested_id, p.score, p.latency_ms, p.model_version,"
            " d.final_id, d.accepted FROM predictions p LEFT JOIN decisions d ON d.prediction_id = p.id"
            " ORDER BY p.id")]


def export_corrections() -> str:
    """Overridden predictions with a known right answer, ready for scripts/retrain.py."""
    with _connect() as con:
        rows = con.execute(
            "SELECT p.embedding, p.suggested_id, p.model_version, d.final_id, d.created"
            " FROM predictions p JOIN decisions d ON d.prediction_id = p.id"
            " WHERE d.accepted = 0 AND d.final_id IS NOT NULL").fetchall()
    return json.dumps([{**{k: r[k] for k in ("suggested_id", "final_id", "model_version", "created")},
                        "embedding": [round(float(x), 6) for x in np.frombuffer(r["embedding"], np.float32)]}
                       for r in rows])
