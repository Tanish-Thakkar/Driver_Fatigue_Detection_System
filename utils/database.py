"""
utils/database.py
──────────────────
Local Data Storage Layer (SQLite)
Stores all fatigue readings and alert events for historical analysis.
"""

import os
import time
import logging
import sqlite3
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

from config import DB_PATH

logger = logging.getLogger(__name__)


# ── Schema ────────────────────────────────────────────────────────────────────

CREATE_READINGS_TABLE = """
CREATE TABLE IF NOT EXISTS fatigue_readings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       REAL    NOT NULL,
    driver_id       TEXT    NOT NULL DEFAULT 'D01',
    fatigue_score   REAL    NOT NULL,
    fatigue_label   TEXT    NOT NULL,
    ear             REAL,
    blink_rate      REAL,
    mar             REAL,
    yawn_flag       INTEGER,
    head_pitch      REAL,
    head_roll       REAL,
    head_yaw        REAL,
    heart_rate      REAL,
    hrv             REAL,
    spo2            REAL,
    nod_count       INTEGER,
    abnormal_motion REAL
);
"""

CREATE_ALERTS_TABLE = """
CREATE TABLE IF NOT EXISTS alert_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       REAL    NOT NULL,
    driver_id       TEXT    NOT NULL DEFAULT 'D01',
    fatigue_score   REAL    NOT NULL,
    fatigue_label   TEXT    NOT NULL,
    acknowledged    INTEGER NOT NULL DEFAULT 0
);
"""

CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_readings_ts ON fatigue_readings(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_ts   ON alert_events(timestamp);
"""


class FatigueDatabase:
    """
    Thread-safe SQLite wrapper for local event history.
    Uses WAL mode for concurrent read performance.
    """

    def __init__(self, db_path: str = DB_PATH):
        self._path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        logger.info("FatigueDatabase initialised at %s", db_path)

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(CREATE_READINGS_TABLE)
            conn.execute(CREATE_ALERTS_TABLE)
            for stmt in CREATE_INDEX.strip().split(";"):
                if stmt.strip():
                    conn.execute(stmt)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.commit()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self._path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # ── Write ─────────────────────────────────────────────────────────────────

    def log_reading(self, record) -> bool:
        """Insert a FatigueRecord (from firebase_client) into local DB."""
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO fatigue_readings
                    (timestamp, driver_id, fatigue_score, fatigue_label,
                     ear, blink_rate, mar, yawn_flag, head_pitch, head_roll,
                     head_yaw, heart_rate, hrv, spo2, nod_count, abnormal_motion)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    record.timestamp, record.driver_id,
                    record.fatigue_score, record.fatigue_label,
                    record.ear, record.blink_rate, record.mar, 0,
                    record.head_pitch, 0.0, record.head_yaw,
                    record.heart_rate, record.hrv, record.spo2,
                    record.nod_count, 0.0,
                ))
                conn.commit()
            return True
        except Exception as e:
            logger.error("DB write error: %s", e)
            return False

    def log_alert(self,
                  driver_id: str,
                  score: float,
                  label: str) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("""
                    INSERT INTO alert_events (timestamp, driver_id, fatigue_score, fatigue_label)
                    VALUES (?,?,?,?)
                """, (time.time(), driver_id, score, label))
                conn.commit()
            return True
        except Exception as e:
            logger.error("DB alert write error: %s", e)
            return False

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_recent_readings(self,
                            limit: int = 200,
                            driver_id: str = "D01") -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT * FROM fatigue_readings
                WHERE driver_id = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (driver_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_recent_alerts(self,
                          limit: int = 50,
                          driver_id: str = "D01") -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT * FROM alert_events
                WHERE driver_id = ?
                ORDER BY timestamp DESC LIMIT ?
            """, (driver_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_session_stats(self, driver_id: str = "D01") -> Dict[str, Any]:
        """Summary stats for the current session (last 2 hours)."""
        since = time.time() - 7200
        with self._connect() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total_readings,
                    AVG(fatigue_score) as avg_score,
                    MAX(fatigue_score) as peak_score,
                    AVG(heart_rate)    as avg_hr,
                    AVG(hrv)           as avg_hrv,
                    AVG(spo2)          as avg_spo2,
                    SUM(CASE WHEN fatigue_label='Dangerous' THEN 1 ELSE 0 END) as danger_count
                FROM fatigue_readings
                WHERE driver_id = ? AND timestamp >= ?
            """, (driver_id, since)).fetchone()

            alert_count = conn.execute("""
                SELECT COUNT(*) FROM alert_events
                WHERE driver_id = ? AND timestamp >= ?
            """, (driver_id, since)).fetchone()[0]

        stats = dict(row) if row else {}
        stats["alert_count"] = alert_count
        return stats

    def clear_old_records(self, days: int = 7):
        cutoff = time.time() - days * 86400
        with self._connect() as conn:
            conn.execute("DELETE FROM fatigue_readings WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM alert_events WHERE timestamp < ?", (cutoff,))
            conn.commit()
        logger.info("Cleared records older than %d days.", days)
