"""
pipeline.py
────────────
Core Pipeline Orchestrator
Runs the full end-to-end processing loop in a background thread:

  Webcam → MediaPipe → Feature Extraction → Sensor Simulation
  → Feature Fusion → LSTM → Firebase → SQLite → Dashboard signals

Emits a PipelineOutput dataclass every frame for the GUI to consume.
"""

import time
import logging
import threading
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np

from config import (
    CAMERA_INDEX, SCORE_ALERT, DRIVER_ID
)
from modules.camera_module      import CameraModule, FrameFeatures
from modules.sensor_simulator   import SensorSimulator
from modules.feature_extractor  import FeatureExtractor
from modules.feature_fusion     import FeatureFusion
from models.lstm_model          import FatiguePredictor
from utils.firebase_client      import FirebaseClient, FatigueRecord
from utils.database             import FatigueDatabase

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Snapshot of all pipeline state for one frame."""
    # ── Visual ────────────────────────────────────────────────────────────────
    frame:          Optional[np.ndarray] = field(default=None, repr=False)
    face_detected:  bool   = False
    ear:            float  = 0.30
    mar:            float  = 0.20
    blink_rate:     float  = 0.0
    yawn_detected:  bool   = False
    head_pitch:     float  = 0.0
    head_roll:      float  = 0.0
    head_yaw:       float  = 0.0

    # ── Sensors ───────────────────────────────────────────────────────────────
    heart_rate:     float  = 72.0
    hrv:            float  = 55.0
    spo2:           float  = 98.0
    nod_count:      int    = 0

    # ── Model ─────────────────────────────────────────────────────────────────
    fatigue_score:  float  = 0.0
    fatigue_label:  str    = "Alert"
    alert_active:   bool   = False
    warmup_ratio:   float  = 0.0    # 0→1 as buffer fills

    # ── Meta ──────────────────────────────────────────────────────────────────
    fps:            float  = 0.0
    timestamp:      float  = field(default_factory=time.time)
    firebase_ok:    bool   = False


class FatiguePipeline:
    """
    Manages the full processing pipeline.
    Call start() to begin capture in a background thread.
    Register a callback with on_output() to receive PipelineOutput every frame.
    """

    def __init__(self):
        self._camera    = CameraModule(camera_index=CAMERA_INDEX)
        self._sensor    = SensorSimulator()
        self._extractor = FeatureExtractor()
        self._fusion    = FeatureFusion(self._extractor)
        self._predictor = FatiguePredictor()
        self._firebase  = FirebaseClient()
        self._db        = FatigueDatabase()

        self._callback: Optional[Callable[[PipelineOutput], None]] = None
        self._running   = False
        self._thread:   Optional[threading.Thread] = None

        # Alert state with hysteresis
        self._alert_active = False
        self._alert_start  = 0.0
        self._last_db_write = 0.0
        self._db_write_interval = 1.0   # write to SQLite every 1s

        logger.info("FatiguePipeline created.")

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self, warmup_model: bool = True):
        """Open camera, load model, start processing thread."""
        logger.info("Pipeline starting …")

        if not self._camera.open():
            raise RuntimeError("Could not open camera. Check CAMERA_INDEX in config.py")

        if warmup_model:
            logger.info("Loading / training LSTM model …")
            self._predictor.load_or_train()

        self._firebase.start()

        self._running = True
        self._thread  = threading.Thread(
            target=self._run_loop, daemon=True, name="PipelineThread"
        )
        self._thread.start()
        logger.info("Pipeline running.")

    def stop(self):
        logger.info("Pipeline stopping …")
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        self._camera.release()
        self._firebase.stop()
        logger.info("Pipeline stopped.")

    def on_output(self, callback: Callable[[PipelineOutput], None]):
        """Register callback invoked every frame with PipelineOutput."""
        self._callback = callback

    # ── Main Loop ─────────────────────────────────────────────────────────────

    def _run_loop(self):
        while self._running:
            try:
                frame, frame_feat = self._camera.read_frame()

                # ── Visual fatigue index for sensor simulation ────────────────
                vis_fi = SensorSimulator.compute_visual_fatigue_index(
                    ear        = frame_feat.ear,
                    blink_rate = frame_feat.blink_rate,
                    mar        = frame_feat.mar,
                    pitch      = frame_feat.pitch,
                    roll       = frame_feat.roll,
                )

                # ── Sensor simulation ─────────────────────────────────────────
                sensors = self._sensor.update(
                    fatigue_index = vis_fi,
                    nod_event     = frame_feat.nod_event,
                    head_pitch    = frame_feat.pitch,
                    head_yaw      = frame_feat.yaw,
                )

                # ── Feature fusion ────────────────────────────────────────────
                sequence, warmup = self._fusion.ingest(frame_feat, sensors)

                # ── LSTM inference ────────────────────────────────────────────
                fatigue_score = 0.0
                if sequence is not None and self._predictor.is_loaded:
                    fatigue_score = self._predictor.predict(sequence)
                elif warmup < 1.0:
                    # Proxy score while warming up
                    fatigue_score = vis_fi * 0.5

                label        = FatiguePredictor.score_to_label(fatigue_score)
                alert_active = fatigue_score >= SCORE_ALERT
                self._update_alert_state(alert_active)

                # ── Build output ──────────────────────────────────────────────
                out = PipelineOutput(
                    frame         = frame,
                    face_detected = frame_feat.face_detected,
                    ear           = frame_feat.ear,
                    mar           = frame_feat.mar,
                    blink_rate    = frame_feat.blink_rate,
                    yawn_detected = frame_feat.yawn_detected,
                    head_pitch    = frame_feat.pitch,
                    head_roll     = frame_feat.roll,
                    head_yaw      = frame_feat.yaw,
                    heart_rate    = sensors.heart_rate,
                    hrv           = sensors.hrv,
                    spo2          = sensors.spo2,
                    nod_count     = sensors.nod_count,
                    fatigue_score = fatigue_score,
                    fatigue_label = label,
                    alert_active  = self._alert_active,
                    warmup_ratio  = warmup,
                    fps           = self._camera.current_fps,
                    timestamp     = frame_feat.timestamp,
                    firebase_ok   = self._firebase.is_connected,
                )

                # ── Cloud + local persistence ─────────────────────────────────
                self._persist(out)

                # ── Emit to GUI ───────────────────────────────────────────────
                if self._callback:
                    self._callback(out)

            except Exception as exc:
                logger.exception("Pipeline loop error: %s", exc)
                time.sleep(0.05)

    def _update_alert_state(self, triggered: bool):
        """Hysteresis: require 10 consecutive alert frames to activate."""
        if triggered:
            if not self._alert_active:
                if self._alert_start == 0.0:
                    self._alert_start = time.time()
                elif time.time() - self._alert_start >= 0.5:  # ~15 frames @ 30fps
                    self._alert_active = True
        else:
            self._alert_active = False
            self._alert_start  = 0.0

    def _persist(self, out: PipelineOutput):
        """Write to Firebase and SQLite (rate-limited)."""
        record = FatigueRecord(
            driver_id     = DRIVER_ID,
            timestamp     = out.timestamp,
            fatigue_score = out.fatigue_score,
            fatigue_label = out.fatigue_label,
            ear           = out.ear,
            blink_rate    = out.blink_rate,
            mar           = out.mar,
            heart_rate    = out.heart_rate,
            hrv           = out.hrv,
            spo2          = out.spo2,
            nod_count     = out.nod_count,
            head_pitch    = out.head_pitch,
            head_yaw      = out.head_yaw,
            alert_active  = out.alert_active,
        )
        self._firebase.push_record(record)

        # SQLite — throttled to avoid thrashing disk
        now = time.time()
        if now - self._last_db_write >= self._db_write_interval:
            self._db.log_reading(record)
            if out.alert_active:
                self._db.log_alert(DRIVER_ID, out.fatigue_score, out.fatigue_label)
            self._last_db_write = now
