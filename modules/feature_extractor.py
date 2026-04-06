"""
modules/feature_extractor.py
──────────────────────────────
Feature Extraction Layer
Combines camera features + sensor readings into the canonical 12-feature vector:
  F = [EAR, blink_rate, MAR, yawn_flag, pitch, roll, yaw,
       HR, HRV, SpO2, nod_count, abnormal_motion]
"""

import numpy as np
import logging
from dataclasses import dataclass, asdict
from typing import Optional

from config import (
    FEATURE_NAMES, NUM_FEATURES,
    BASELINE_HR, BASELINE_HRV, BASELINE_SPO2,
    EAR_THRESHOLD, MAR_THRESHOLD
)

logger = logging.getLogger(__name__)


@dataclass
class FeatureVector:
    """Canonical 12-feature snapshot for one timestep."""
    ear:             float = 0.30
    blink_rate:      float = 15.0
    mar:             float = 0.20
    yawn_flag:       float = 0.0
    head_pitch:      float = 0.0
    head_roll:       float = 0.0
    head_yaw:        float = 0.0
    heart_rate:      float = float(BASELINE_HR)
    hrv:             float = float(BASELINE_HRV)
    spo2:            float = float(BASELINE_SPO2)
    nod_count:       float = 0.0
    abnormal_motion: float = 0.0

    def to_array(self) -> np.ndarray:
        """Return ordered numpy array matching FEATURE_NAMES."""
        return np.array([
            self.ear, self.blink_rate, self.mar, self.yawn_flag,
            self.head_pitch, self.head_roll, self.head_yaw,
            self.heart_rate, self.hrv, self.spo2,
            self.nod_count, self.abnormal_motion
        ], dtype=np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


class FeatureExtractor:
    """
    Merges camera frame features and sensor readings into
    normalized feature vectors ready for the LSTM model.
    """

    def __init__(self):
        # Running statistics for online normalization
        self._means  = np.zeros(NUM_FEATURES, dtype=np.float64)
        self._m2     = np.ones(NUM_FEATURES,  dtype=np.float64)
        self._count  = 0

        # Default normalisation stats (computed from expected ranges)
        self._norm_mean = np.array([
            0.28,  15.0, 0.30, 0.0,   # ear, blink_rate, mar, yawn
            2.0,   1.5,  3.0,          # pitch, roll, yaw
            75.0,  45.0, 97.5,         # HR, HRV, SpO2
            1.0,   0.15                 # nod_count, abnormal_motion
        ], dtype=np.float32)

        self._norm_std = np.array([
            0.08,  8.0,  0.20, 0.5,   # ear, blink_rate, mar, yawn
            12.0,  8.0,  15.0,         # pitch, roll, yaw
            15.0,  20.0, 2.0,          # HR, HRV, SpO2
            2.0,   0.25                 # nod_count, abnormal_motion
        ], dtype=np.float32)

        logger.info("FeatureExtractor initialized (%d features).", NUM_FEATURES)

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self,
                frame_feat,       # FrameFeatures from camera_module
                sensor_readings,  # SensorReadings from sensor_simulator
                ) -> FeatureVector:
        """
        Build a FeatureVector from camera + sensor data.
        Also updates online normalisation statistics.
        """
        fv = FeatureVector(
            ear             = float(np.clip(frame_feat.ear,        0.0, 1.0)),
            blink_rate      = float(np.clip(frame_feat.blink_rate, 0.0, 60.0)),
            mar             = float(np.clip(frame_feat.mar,        0.0, 2.0)),
            yawn_flag       = 1.0 if frame_feat.yawn_detected else 0.0,
            head_pitch      = float(np.clip(frame_feat.pitch, -60.0, 60.0)),
            head_roll       = float(np.clip(frame_feat.roll,  -45.0, 45.0)),
            head_yaw        = float(np.clip(frame_feat.yaw,   -60.0, 60.0)),
            heart_rate      = float(np.clip(sensor_readings.heart_rate, 40, 200)),
            hrv             = float(np.clip(sensor_readings.hrv,         5, 100)),
            spo2            = float(np.clip(sensor_readings.spo2,       88, 100)),
            nod_count       = float(min(sensor_readings.nod_count, 20)),
            abnormal_motion = float(np.clip(sensor_readings.abnormal_motion, 0, 1)),
        )

        arr = fv.to_array()
        self._update_online_stats(arr)
        return fv

    def normalize(self, feature_array: np.ndarray) -> np.ndarray:
        """
        Z-score normalization using calibrated statistics.
        Returns array of same shape.
        """
        return (feature_array - self._norm_mean) / (self._norm_std + 1e-8)

    def update_norm_stats(self, mean: np.ndarray, std: np.ndarray):
        """Override default normalization stats (e.g., from saved calibration)."""
        self._norm_mean = mean.astype(np.float32)
        self._norm_std  = std.astype(np.float32)
        logger.info("Normalization stats updated from external source.")

    # ── Online Statistics ─────────────────────────────────────────────────────

    def _update_online_stats(self, arr: np.ndarray):
        """Welford's online algorithm for incremental mean/variance."""
        self._count += 1
        delta         = arr - self._means
        self._means  += delta / self._count
        delta2        = arr - self._means
        self._m2     += delta * delta2

    @property
    def online_mean(self) -> np.ndarray:
        return self._means.astype(np.float32)

    @property
    def online_std(self) -> np.ndarray:
        if self._count < 2:
            return self._norm_std
        return np.sqrt(self._m2 / (self._count - 1)).astype(np.float32)
