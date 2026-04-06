"""
utils/firebase_client.py
──────────────────────────
Cloud Communication Layer
Manages Firebase Realtime Database integration:
  • Push fatigue readings every N seconds
  • Write critical alerts immediately
  • Graceful fallback if Firebase is unavailable
"""

import time
import logging
import threading
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict

from config import (
    FIREBASE_CONFIG, DRIVER_ID,
    FIREBASE_UPLOAD_INTERVAL, SCORE_ALERT
)

logger = logging.getLogger(__name__)


@dataclass
class FatigueRecord:
    """Single data record pushed to Firebase."""
    driver_id:     str   = DRIVER_ID
    timestamp:     float = 0.0
    fatigue_score: float = 0.0
    fatigue_label: str   = "Alert"
    ear:           float = 0.0
    blink_rate:    float = 0.0
    mar:           float = 0.0
    heart_rate:    float = 0.0
    hrv:           float = 0.0
    spo2:          float = 0.0
    nod_count:     int   = 0
    head_pitch:    float = 0.0
    head_yaw:      float = 0.0
    alert_active:  bool  = False

    def to_firebase_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.timestamp)
        )
        return d


class FirebaseClient:
    """
    Thread-safe Firebase Realtime Database client.
    Uploads happen on a background thread so they never block the main loop.
    Falls back gracefully if firebase_admin is not configured.
    """

    def __init__(self):
        self._db    = None
        self._ready = False
        self._lock  = threading.Lock()

        # Pending record for next upload
        self._pending: Optional[FatigueRecord] = None
        self._last_upload = 0.0

        # Background upload thread
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._connect()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _connect(self):
        """Attempt to initialise Firebase Admin SDK."""
        try:
            import firebase_admin
            from firebase_admin import credentials, db

            cred_path = FIREBASE_CONFIG.get("credential_path", "")
            db_url    = FIREBASE_CONFIG.get("databaseURL", "")

            if not cred_path or not db_url:
                logger.warning(
                    "Firebase credentials/URL not configured. "
                    "Running in offline mode."
                )
                return

            import os
            if not os.path.exists(cred_path):
                logger.warning(
                    "Firebase credential file not found at %s. "
                    "Running in offline mode.", cred_path
                )
                return

            if not firebase_admin._apps:
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred, {"databaseURL": db_url})

            self._db    = db
            self._ready = True
            logger.info("Firebase connected → %s", db_url)

        except ImportError:
            logger.warning("firebase-admin not installed. Running offline.")
        except Exception as e:
            logger.error("Firebase connection error: %s", e)

    def start(self):
        """Start background upload thread."""
        self._running = True
        self._thread  = threading.Thread(
            target=self._upload_loop, daemon=True, name="FirebaseUploader"
        )
        self._thread.start()
        logger.info("Firebase upload thread started (interval=%.1fs).",
                    FIREBASE_UPLOAD_INTERVAL)

    def stop(self):
        self._running = False

    # ── Data Ingestion ────────────────────────────────────────────────────────

    def push_record(self, record: FatigueRecord):
        """
        Queue a fatigue record for upload.
        Alerts are pushed immediately regardless of interval.
        """
        with self._lock:
            self._pending = record

        if record.alert_active:
            self._write_alert(record)

    # ── Background Upload ─────────────────────────────────────────────────────

    def _upload_loop(self):
        while self._running:
            now = time.time()
            if now - self._last_upload >= FIREBASE_UPLOAD_INTERVAL:
                with self._lock:
                    record = self._pending
                if record is not None:
                    self._write_data(record)
                    self._last_upload = now
            time.sleep(0.1)

    def _write_data(self, record: FatigueRecord):
        if not self._ready or self._db is None:
            self._log_offline(record)
            return
        try:
            path = f"drivers/{record.driver_id}/data"
            ref  = self._db.reference(path)
            ref.push(record.to_firebase_dict())
            logger.debug("Firebase ← data pushed (score=%.3f)", record.fatigue_score)
        except Exception as e:
            logger.error("Firebase write error: %s", e)

    def _write_alert(self, record: FatigueRecord):
        if not self._ready or self._db is None:
            logger.warning("[OFFLINE ALERT] score=%.3f label=%s",
                           record.fatigue_score, record.fatigue_label)
            return
        try:
            path = f"drivers/{record.driver_id}/alerts"
            ref  = self._db.reference(path)
            alert_payload = {
                "timestamp":     record.to_firebase_dict()["timestamp"],
                "fatigue_score": record.fatigue_score,
                "fatigue_label": record.fatigue_label,
                "driver_id":     record.driver_id,
            }
            ref.push(alert_payload)
            logger.warning("Firebase ← ALERT pushed (score=%.3f)", record.fatigue_score)
        except Exception as e:
            logger.error("Firebase alert write error: %s", e)

    def _log_offline(self, record: FatigueRecord):
        logger.debug(
            "[OFFLINE] score=%.3f | label=%s | HR=%.0f | HRV=%.1f",
            record.fatigue_score, record.fatigue_label,
            record.heart_rate, record.hrv,
        )

    @property
    def is_connected(self) -> bool:
        return self._ready
