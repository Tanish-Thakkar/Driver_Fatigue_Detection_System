"""
main.py
────────
Application Entry Point
Initialises logging, starts the pipeline, launches the PyQt5 dashboard.
"""

import sys
import logging

from utils.logger_setup import setup_logging
setup_logging()

logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 70)
    logger.info("  Driver Fatigue Detection System — Starting")
    logger.info("=" * 70)

    # ── Qt application must be created before any Qt objects ─────────────────
    from PyQt5.QtWidgets import QApplication, QSplashScreen
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QPixmap, QColor

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # ── Splash screen ──────────────────────────────────────────────────────
    splash_pix = QPixmap(480, 240)
    splash_pix.fill(QColor("#0A0E17"))
    splash = QSplashScreen(splash_pix, Qt.WindowStaysOnTopHint)
    from PyQt5.QtGui import QPainter, QFont, QPen
    painter = QPainter(splash_pix)
    painter.setPen(QPen(QColor("#00D4FF")))
    painter.setFont(QFont("Segoe UI", 18, QFont.Bold))
    painter.drawText(splash_pix.rect(), Qt.AlignCenter,
                     "Driver Fatigue Detection\nLoading model …")
    painter.end()
    splash.setPixmap(splash_pix)
    splash.show()
    app.processEvents()

    # ── Create main window ────────────────────────────────────────────────────
    from dashboard.main_window import MainWindow
    window = MainWindow()

    # ── Create and start pipeline ─────────────────────────────────────────────
    from pipeline import FatiguePipeline
    pipeline = FatiguePipeline()

    # Wire pipeline output to dashboard via Qt signal (thread-safe)
    def on_output(out):
        window.update_signal.emit(out)

    pipeline.on_output(on_output)

    try:
        pipeline.start(warmup_model=True)
        logger.info("Pipeline started successfully.")
    except RuntimeError as e:
        logger.error("Pipeline start failed: %s", e)
        from PyQt5.QtWidgets import QMessageBox
        splash.close()
        QMessageBox.critical(None, "Camera Error",
            f"{e}\n\nPlease check your webcam connection and CAMERA_INDEX in config.py.")
        sys.exit(1)

    splash.close()
    window.show()

    # ── Run event loop ────────────────────────────────────────────────────────
    try:
        exit_code = app.exec_()
    finally:
        logger.info("Shutting down pipeline …")
        pipeline.stop()
        logger.info("Application exited cleanly.")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
