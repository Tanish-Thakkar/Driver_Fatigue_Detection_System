"""
train.py
─────────
Standalone LSTM Training Script
Run this once before launching the dashboard to pre-train the model.

Usage:
    python train.py [--samples N] [--epochs E]

The trained model is saved to models/lstm_fatigue_model.h5
"""

import argparse
import logging
import os
import sys

from utils.logger_setup import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train LSTM fatigue model")
    parser.add_argument("--samples", type=int, default=4000,
                        help="Number of synthetic training samples (default: 4000)")
    parser.add_argument("--epochs",  type=int, default=60,
                        help="Maximum training epochs (default: 60)")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save the model after training")
    args = parser.parse_args()

    logger.info("Starting LSTM training: %d samples, up to %d epochs",
                args.samples, args.epochs)

    # Patch config epochs
    import config
    config.EPOCHS = args.epochs

    from models.lstm_model import train_model, generate_synthetic_dataset
    import numpy as np

    logger.info("Generating synthetic dataset …")
    X, y = generate_synthetic_dataset(n_samples=args.samples)
    logger.info("Dataset: X=%s, y=%s  |  label dist: alert=%.0f%% mild=%.0f%% danger=%.0f%%",
                X.shape, y.shape,
                100 * np.mean(y == 0.0),
                100 * np.mean(y == 0.4),
                100 * np.mean(y == 1.0))

    model, history = train_model(save=not args.no_save, n_samples=args.samples)

    final_loss = history["val_loss"][-1]
    final_mae  = history["val_mae"][-1]
    epochs_run = len(history["val_loss"])

    logger.info("Training complete: %d epochs | val_loss=%.4f | val_mae=%.4f",
                epochs_run, final_loss, final_mae)

    if not args.no_save:
        from config import MODEL_PATH
        logger.info("Model saved → %s", MODEL_PATH)
        logger.info("You can now run:  python main.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
