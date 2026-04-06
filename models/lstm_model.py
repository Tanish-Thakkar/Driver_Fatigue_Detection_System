
"""
models/lstm_model.py
──────────────────────
AI Model Layer — LSTM Neural Network (FIXED for TF/Keras compatibility)
"""

import os
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

# Lazy TensorFlow import
_tf = None
_keras = None

def _get_tf():
    global _tf, _keras
    if _tf is None:
        import tensorflow as tf
        _tf = tf
        _keras = tf.keras
    return _tf, _keras


from config import (
    SEQUENCE_LENGTH, NUM_FEATURES,
    LSTM_UNITS_1, LSTM_UNITS_2,
    DENSE_UNITS_1, DENSE_UNITS_2,
    DROPOUT_RATE, LEARNING_RATE,
    BATCH_SIZE, EPOCHS,
    MODEL_PATH,
    SCORE_ALERT, SCORE_MILD,
)


# ── Synthetic Dataset ─────────────────────────────────────────

def generate_synthetic_dataset(n_samples=3000, seq_len=SEQUENCE_LENGTH, n_feat=NUM_FEATURES):
    rng = np.random.default_rng(42)
    X, y = [], []

    for _ in range(n_samples):
        seq = rng.normal(0, 1, (seq_len, n_feat)).astype(np.float32)
        label = rng.choice([0.0, 0.4, 1.0])
        X.append(seq)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    idx = rng.permutation(len(X))
    return X[idx], y[idx]


# ── Model Builder ─────────────────────────────────────────────

def build_model():
    tf, keras = _get_tf()

    model = keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES)),

        keras.layers.LSTM(LSTM_UNITS_1, return_sequences=True),
        keras.layers.Dropout(DROPOUT_RATE),

        keras.layers.LSTM(LSTM_UNITS_2),
        keras.layers.Dropout(DROPOUT_RATE),

        keras.layers.Dense(DENSE_UNITS_1, activation="relu"),
        keras.layers.Dense(DENSE_UNITS_2, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )

    logger.info("Model built successfully")
    return model


# ── Training ─────────────────────────────────────────────────

def train_model(save=True):
    tf, keras = _get_tf()

    logger.info("Generating training data...")
    X, y = generate_synthetic_dataset()

    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_model()

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=1
    )

    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        model.save(MODEL_PATH)
        logger.info("Model saved at %s", MODEL_PATH)

    return model, {}


# ── Predictor ────────────────────────────────────────────────

class FatiguePredictor:

    def __init__(self):
        self._model: Optional[object] = None
        self._loaded = False

    def load_or_train(self):
        tf, keras = _get_tf()

        if os.path.exists(MODEL_PATH):
            logger.info("Loading model from %s", MODEL_PATH)
            try:
                # 🔥 FIXED LOADING
                self._model = keras.models.load_model(
                    MODEL_PATH,
                    compile=False,
                    safe_mode=False
                )
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error("Model load failed: %s", e)
                logger.warning("Re-training model due to incompatibility...")
                self._model, _ = train_model(save=True)
        else:
            logger.warning("No model found. Training new model...")
            self._model, _ = train_model(save=True)

        self._loaded = True

    def predict(self, sequence: np.ndarray) -> float:
        if not self._loaded or self._model is None:
            raise RuntimeError("Model not loaded")

        score = float(self._model.predict(sequence, verbose=0)[0][0])
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def score_to_label(score: float) -> str:
        if score >= SCORE_ALERT:
            return "Dangerous"
        elif score >= SCORE_MILD:
            return "Mild"
        return "Alert"

    @property
    def is_loaded(self):
        return self._loaded
