"""Historique des prédictions dans une base SQLite (aucune image n'est conservée)."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path


def _path() -> str:
    return os.environ.get("DB_PATH", str(Path(__file__).resolve().parent / "predictions.db"))


def _connect() -> sqlite3.Connection:
    db = sqlite3.connect(_path(), timeout=10)
    db.row_factory = sqlite3.Row
    return db


def init() -> None:
    with closing(_connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, filename TEXT NOT NULL,
            predicted_class TEXT NOT NULL, confidence REAL NOT NULL, top3 TEXT NOT NULL,
            processing_time_ms REAL NOT NULL, is_correct INTEGER)""")


def add(filename: str, result: dict) -> tuple[int, str]:
    created = datetime.now().isoformat(timespec="seconds")
    with closing(_connect()) as db, db:
        cursor = db.execute(
            "INSERT INTO predictions (created_at, filename, predicted_class, confidence, top3, processing_time_ms)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (created, filename, result["predicted_class"], result["confidence"],
             json.dumps(result["top3"], ensure_ascii=False), result["processing_time_ms"]))
        return cursor.lastrowid, created


def _row(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["top3"] = json.loads(item["top3"])
    item["is_correct"] = None if item["is_correct"] is None else bool(item["is_correct"])
    return item


def history(limit: int) -> list[dict]:
    with closing(_connect()) as db:
        return [_row(r) for r in db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))]


def set_feedback(prediction_id: int, is_correct: bool) -> bool:
    with closing(_connect()) as db, db:
        return db.execute("UPDATE predictions SET is_correct = ? WHERE id = ?",
                          (int(is_correct), prediction_id)).rowcount > 0


def stats() -> dict:
    with closing(_connect()) as db:
        total = db.execute("""SELECT COUNT(*) total, AVG(confidence) average_confidence,
            AVG(processing_time_ms) average_time_ms, COUNT(is_correct) feedback_count,
            SUM(is_correct) correct_count FROM predictions""").fetchone()
        classes = db.execute("""SELECT predicted_class, COUNT(*) n FROM predictions
            GROUP BY predicted_class ORDER BY n DESC""").fetchall()
    return {**dict(total), "correct_count": total["correct_count"] or 0,
            "by_class": {r["predicted_class"]: r["n"] for r in classes}}
