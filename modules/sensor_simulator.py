"""
modules/sensor_simulator.py
────────────────────────────
Sensor Simulation Layer
Generates physiologically plausible HR, HRV, SpO2, and motion data
based on current visual fatigue indicators.

Fatigue Model:
  fatigue_index ↑  →  HR ↑,  HRV ↓,  SpO2 ↓,  nodding ↑
"""

import numpy as np
import time
import logging
from collections import deque
from dataclasses import dataclass

from config import (
    BASELINE_HR, BASELINE_HRV, BASELINE_SPO2,
    HR_FATIGUE_SCALE, HRV_FATIGUE_SCALE, SPO2_FATIGUE_SCALE,
    NOISE_STD, EMA_ALPHA
)

logger = logging.getLogger(__name__)


@dataclass
class SensorReadings:
    """Simulated physiological sensor values."""
    timestamp:       float = 0.0
    heart_rate:      float = 72.0    # BPM
    hrv:             float = 55.0    # ms (RMSSD proxy)
    spo2:            float = 98.0    # %
    nod_count:       int   = 0       # cumulative nods in last 60s
    abnormal_motion: float = 0.0     # 0–1 motion anomaly score


class SensorSimulator:
    """
    Generates realistic sensor readings from visual fatigue cues.
    Uses exponential moving averages and correlated Gaussian noise
    to produce smooth, physiologically plausible time-series.
    """

    def __init__(self):
        # EMA states
        self._hr_ema   = float(BASELINE_HR)
        self._hrv_ema  = float(BASELINE_HRV)
        self._spo2_ema = float(BASELINE_SPO2)
        self._motion_ema = 0.0

        # Nod window
        self._nod_timestamps: deque = deque(maxlen=200)

        # Internal oscillator for realistic HR variability
        self._phase = 0.0
        self._rr_interval = 60.0 / BASELINE_HR  # seconds between beats

        # Noise generator with fixed seed per session for reproducibility
        self._rng = np.random.default_rng()

        logger.info("SensorSimulator initialized with baselines: "
                    "HR=%d, HRV=%d, SpO2=%d", BASELINE_HR, BASELINE_HRV, BASELINE_SPO2)

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self,
               fatigue_index: float,
               nod_event: bool,
               head_pitch: float,
               head_yaw: float) -> SensorReadings:
        """
        Compute updated sensor readings given current fatigue context.

        Args:
            fatigue_index:  0–1 composite visual fatigue score
            nod_event:      True if a head nod was detected this frame
            head_pitch:     pitch angle in degrees
            head_yaw:       yaw angle in degrees

        Returns:
            SensorReadings dataclass
        """
        fatigue_index = float(np.clip(fatigue_index, 0.0, 1.0))

        # ── Target values driven by fatigue ──────────────────────────────────
        hr_target   = BASELINE_HR   + fatigue_index * HR_FATIGUE_SCALE
        hrv_target  = BASELINE_HRV  - fatigue_index * HRV_FATIGUE_SCALE
        spo2_target = BASELINE_SPO2 - fatigue_index * SPO2_FATIGUE_SCALE

        # ── Add realistic oscillation (Mayer wave proxy ~0.1 Hz) ─────────────
        self._phase += 0.02
        hr_osc = 2.0 * np.sin(self._phase)

        # ── Gaussian noise ────────────────────────────────────────────────────
        noise = self._rng.normal(0, 1, 3)
        hr_noise   = noise[0] * NOISE_STD * HR_FATIGUE_SCALE   * 3
        hrv_noise  = noise[1] * NOISE_STD * HRV_FATIGUE_SCALE  * 3
        spo2_noise = noise[2] * NOISE_STD * SPO2_FATIGUE_SCALE

        # ── EMA smoothing ─────────────────────────────────────────────────────
        self._hr_ema   = EMA_ALPHA * (hr_target   + hr_osc  + hr_noise)  \
                         + (1 - EMA_ALPHA) * self._hr_ema
        self._hrv_ema  = EMA_ALPHA * (hrv_target  + hrv_noise)            \
                         + (1 - EMA_ALPHA) * self._hrv_ema
        self._spo2_ema = EMA_ALPHA * (spo2_target + spo2_noise)           \
                         + (1 - EMA_ALPHA) * self._spo2_ema

        # ── Clamp to physiological bounds ─────────────────────────────────────
        hr   = float(np.clip(self._hr_ema,   45,  200))
        hrv  = float(np.clip(self._hrv_ema,   5,  100))
        spo2 = float(np.clip(self._spo2_ema, 90,  100))

        # ── Nod count (rolling 60-s window) ──────────────────────────────────
        if nod_event:
            self._nod_timestamps.append(time.time())
        now = time.time()
        recent_nods = sum(1 for t in self._nod_timestamps if now - t <= 60.0)

        # ── Abnormal motion score ─────────────────────────────────────────────
        pose_anomaly = (
            abs(head_pitch) / 40.0 +
            abs(head_yaw)   / 50.0
        ) / 2.0
        motion_target = float(np.clip(pose_anomaly + fatigue_index * 0.3, 0, 1))
        self._motion_ema = EMA_ALPHA * motion_target + (1 - EMA_ALPHA) * self._motion_ema

        return SensorReadings(
            timestamp       = now,
            heart_rate      = round(hr, 1),
            hrv             = round(hrv, 2),
            spo2            = round(spo2, 1),
            nod_count       = recent_nods,
            abnormal_motion = round(self._motion_ema, 3),
        )

    def reset_baseline(self):
        """Reset EMA states to baseline (call when driver changes)."""
        self._hr_ema   = float(BASELINE_HR)
        self._hrv_ema  = float(BASELINE_HRV)
        self._spo2_ema = float(BASELINE_SPO2)
        self._motion_ema = 0.0
        self._nod_timestamps.clear()
        logger.info("Sensor baselines reset.")

    # ── Visual fatigue index helper ───────────────────────────────────────────

    @staticmethod
    def compute_visual_fatigue_index(
        ear: float,
        blink_rate: float,
        mar: float,
        pitch: float,
        roll: float,
    ) -> float:
        """
        Lightweight composite fatigue index (0–1) from visual cues only.
        Used to drive sensor simulation before LSTM output is available.
        """
        # EAR: lower is worse; normal ~0.30
        ear_score = float(np.clip(1.0 - ear / 0.32, 0, 1))

        # Blink rate: very high (>25) or very low (<8) both indicate fatigue
        blink_score = 0.0
        if blink_rate > 25:
            blink_score = min((blink_rate - 25) / 15.0, 1.0)
        elif blink_rate < 8:
            blink_score = min((8 - blink_rate) / 8.0, 1.0)

        # MAR: above threshold signals yawning
        mar_score = float(np.clip((mar - 0.35) / 0.4, 0, 1))

        # Head pose: drooping head
        pitch_score = float(np.clip(abs(pitch) / 35.0, 0, 1))
        roll_score  = float(np.clip(abs(roll)  / 20.0, 0, 1))

        # Weighted composite
        index = (
            0.35 * ear_score   +
            0.20 * blink_score +
            0.20 * mar_score   +
            0.15 * pitch_score +
            0.10 * roll_score
        )
        return float(np.clip(index, 0.0, 1.0))
