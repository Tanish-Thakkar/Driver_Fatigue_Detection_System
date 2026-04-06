"""
modules/feature_fusion.py
──────────────────────────
Feature Fusion + Temporal Buffer
Accumulates per-frame feature vectors into a sliding window sequence
suitable for LSTM input: (SEQUENCE_LENGTH × NUM_FEATURES).

Also applies:
  • Exponential Moving Average (EMA) smoothing per feature
  • Z-score normalisation via FeatureExtractor
"""

import numpy as np
import logging
from collections import deque
from typing import Optional, Tuple

from config import (
    SEQUENCE_LENGTH, NUM_FEATURES, EMA_ALPHA, BUFFER_OVERLAP
)

logger = logging.getLogger(__name__)


class TemporalBuffer:
    """
    Ring buffer that stores the last SEQUENCE_LENGTH normalised feature vectors.
    Exposes a ready flag and sequence accessor for the LSTM.
    """

    def __init__(self,
                 sequence_length: int = SEQUENCE_LENGTH,
                 num_features: int    = NUM_FEATURES):
        self._seq_len  = sequence_length
        self._n_feat   = num_features
        self._buffer: deque = deque(maxlen=sequence_length)

        # EMA state (one per feature)
        self._ema = np.zeros(num_features, dtype=np.float32)
        self._ema_initialized = False

        logger.info("TemporalBuffer: window=%d, features=%d",
                    sequence_length, num_features)

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def push(self, feature_vec: np.ndarray):
        """
        Accept a raw (unnormalised) feature array, apply EMA smoothing,
        and append to the buffer.
        """
        if feature_vec.shape != (self._n_feat,):
            raise ValueError(f"Expected ({self._n_feat},) got {feature_vec.shape}")

        # Initialise EMA on first call
        if not self._ema_initialized:
            self._ema = feature_vec.copy()
            self._ema_initialized = True
        else:
            self._ema = EMA_ALPHA * feature_vec + (1 - EMA_ALPHA) * self._ema

        self._buffer.append(self._ema.copy())

    # ── Sequence Retrieval ────────────────────────────────────────────────────

    @property
    def ready(self) -> bool:
        """True when the buffer holds a full sequence."""
        return len(self._buffer) >= self._seq_len

    def get_sequence(self,
                     normalizer=None,
                     ) -> Optional[np.ndarray]:
        """
        Return the buffered sequence as (1, seq_len, n_features) for the model.
        Optionally normalises using the supplied callable.
        Returns None if not ready.
        """
        if not self.ready:
            return None

        seq = np.array(list(self._buffer), dtype=np.float32)  # (seq_len, n_feat)

        if normalizer is not None:
            # Normalise each timestep independently
            seq = np.apply_along_axis(normalizer, 1, seq)

        return seq[np.newaxis, :, :]  # (1, seq_len, n_feat)

    def get_partial_sequence(self) -> np.ndarray:
        """Return whatever is buffered (for diagnostics), shape (n, n_feat)."""
        return np.array(list(self._buffer), dtype=np.float32)

    # ── Inspection ────────────────────────────────────────────────────────────

    @property
    def fill_ratio(self) -> float:
        return len(self._buffer) / self._seq_len

    @property
    def current_ema(self) -> np.ndarray:
        return self._ema.copy()

    def reset(self):
        self._buffer.clear()
        self._ema_initialized = False
        logger.debug("TemporalBuffer reset.")


class FeatureFusion:
    """
    Orchestrates the full fusion pipeline:
      FeatureVector → EMA → TemporalBuffer → LSTM-ready tensor
    """

    def __init__(self, feature_extractor):
        self._extractor = feature_extractor
        self._buffer    = TemporalBuffer()
        self._step      = 0

    def ingest(self,
               frame_feat,
               sensor_readings,
               ) -> Tuple[Optional[np.ndarray], float]:
        """
        Full pipeline step.

        Returns:
            sequence:   (1, 30, 12) numpy array if ready, else None
            fill_ratio: 0–1 warmup progress
        """
        fv  = self._extractor.extract(frame_feat, sensor_readings)
        arr = fv.to_array()
        self._buffer.push(arr)
        self._step += 1

        sequence = self._buffer.get_sequence(
            normalizer=self._extractor.normalize
        )
        return sequence, self._buffer.fill_ratio

    def reset(self):
        self._buffer.reset()
        self._step = 0

    @property
    def latest_features(self) -> Optional[np.ndarray]:
        """Most recent EMA-smoothed feature vector."""
        if not self._buffer._ema_initialized:
            return None
        return self._buffer.current_ema
