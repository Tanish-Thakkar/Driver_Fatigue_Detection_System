"""
demo.py
────────
Demo / Headless Test Mode
Runs the full pipeline with a synthetic video stream (no webcam required).
Useful for testing model inference, Firebase, and DB integrations in CI/CD
or on machines without a camera.

Usage:
    python demo.py [--duration 60] [--scenario tired]
"""

import argparse
import logging
import time
import sys
import threading
import numpy as np

from utils.logger_setup import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


# ── Synthetic Frame Generator ─────────────────────────────────────────────────

class SyntheticCameraModule:
    """
    Drop-in replacement for CameraModule that generates synthetic FrameFeatures
    following a predefined fatigue scenario.
    """

    SCENARIOS = {
        "alert":   dict(ear=0.31, blink_rate=13, mar=0.22, pitch=1.0,  roll=0.5),
        "mild":    dict(ear=0.24, blink_rate=21, mar=0.42, pitch=8.0,  roll=3.0),
        "tired":   dict(ear=0.18, blink_rate=27, mar=0.68, pitch=17.0, roll=6.0),
        "ramping": None,   # gradually increases fatigue over the session
    }

    def __init__(self, scenario: str = "ramping"):
        self._scenario = scenario
        self._t0 = time.time()
        self._frame_count = 0
        self.current_fps  = 25.0
        self.is_open      = True
        logger.info("SyntheticCameraModule: scenario='%s'", scenario)

    def open(self) -> bool:
        return True

    def release(self):
        self.is_open = False

    def read_frame(self):
        from modules.camera_module import FrameFeatures
        rng = np.random.default_rng(self._frame_count)
        self._frame_count += 1

        elapsed = time.time() - self._t0
        t_norm  = min(elapsed / 300.0, 1.0)   # 0→1 over 5 minutes

        if self._scenario == "ramping":
            base = dict(
                ear        = np.interp(t_norm, [0, 1], [0.31, 0.16]),
                blink_rate = np.interp(t_norm, [0, 1], [12,   30  ]),
                mar        = np.interp(t_norm, [0, 1], [0.22, 0.72]),
                pitch      = np.interp(t_norm, [0, 1], [0,    22  ]),
                roll       = np.interp(t_norm, [0, 1], [0,    8   ]),
            )
        else:
            base = self.SCENARIOS.get(self._scenario, self.SCENARIOS["alert"])

        feat = FrameFeatures(
            timestamp      = time.time(),
            ear            = float(base["ear"]        + rng.normal(0, 0.012)),
            blink_rate     = float(base["blink_rate"] + rng.normal(0, 1.5)),
            mar            = float(base["mar"]        + rng.normal(0, 0.04)),
            yawn_detected  = base["mar"] > 0.55,
            pitch          = float(base["pitch"]      + rng.normal(0, 2)),
            roll           = float(base["roll"]       + rng.normal(0, 1.5)),
            yaw            = float(rng.normal(0, 6)),
            blink_detected = rng.random() < 0.08,
            nod_event      = rng.random() < (0.01 + t_norm * 0.05),
            face_detected  = True,
        )

        # Synthetic blank frame (640×480 dark)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        import cv2
        cv2.putText(frame, f"[DEMO] {self._scenario.upper()}  t={elapsed:.0f}s",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 200), 2)
        cv2.putText(frame, f"EAR={feat.ear:.3f}  MAR={feat.mar:.3f}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        cv2.putText(frame, f"Pitch={feat.pitch:.1f}  Blinks={feat.blink_rate:.0f}/min",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

        time.sleep(1.0 / 25)   # simulate 25 fps
        return frame, feat


def run_demo(duration: int = 60, scenario: str = "ramping"):
    """Run demo pipeline for `duration` seconds."""

    logger.info("=" * 60)
    logger.info("  DEMO MODE  —  scenario='%s'  duration=%ds", scenario, duration)
    logger.info("=" * 60)

    # Patch the pipeline's camera import
    import modules.camera_module as cam_mod
    _orig_cls = cam_mod.CameraModule

    synthetic = SyntheticCameraModule(scenario=scenario)

    class PatchedModule:
        """Thin wrapper so pipeline._camera.open() and read_frame() work."""
        def open(self): return synthetic.open()
        def release(self): synthetic.release()
        def read_frame(self): return synthetic.read_frame()
        @property
        def current_fps(self): return synthetic.current_fps
        @property
        def is_open(self): return synthetic.is_open

    # Monkey-patch
    cam_mod.CameraModule = lambda *a, **kw: PatchedModule()

    from pipeline import FatiguePipeline, PipelineOutput
    pipeline = FatiguePipeline()

    results = []
    lock = threading.Lock()

    def on_output(out: PipelineOutput):
        with lock:
            results.append({
                "t":     time.time(),
                "score": out.fatigue_score,
                "label": out.fatigue_label,
                "hr":    out.heart_rate,
                "hrv":   out.hrv,
                "ear":   out.ear,
            })
        if len(results) % 50 == 0:
            logger.info("[t=%3.0fs]  score=%.3f  label=%-9s  HR=%.0f  HRV=%.1f  EAR=%.3f",
                        time.time() - start_t,
                        out.fatigue_score, out.fatigue_label,
                        out.heart_rate, out.hrv, out.ear)

    pipeline.on_output(on_output)
    pipeline.start(warmup_model=True)

    start_t = time.time()
    try:
        while time.time() - start_t < duration:
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user.")
    finally:
        pipeline.stop()
        cam_mod.CameraModule = _orig_cls

    # ── Summary ───────────────────────────────────────────────────────────────
    if results:
        scores = [r["score"] for r in results]
        labels = [r["label"] for r in results]
        logger.info("=" * 60)
        logger.info("  DEMO SUMMARY")
        logger.info("  Frames processed : %d", len(results))
        logger.info("  Avg fatigue score: %.3f", np.mean(scores))
        logger.info("  Peak score       : %.3f", np.max(scores))
        logger.info("  Alert frames     : %d (%.1f%%)",
                    sum(1 for l in labels if l == "Dangerous"),
                    100 * sum(1 for l in labels if l == "Dangerous") / len(labels))
        logger.info("=" * 60)

    return results


def main():
    parser = argparse.ArgumentParser(description="Driver Fatigue System — Demo Mode")
    parser.add_argument("--duration", type=int, default=60,
                        help="Demo duration in seconds (default: 60)")
    parser.add_argument("--scenario", type=str, default="ramping",
                        choices=["alert", "mild", "tired", "ramping"],
                        help="Fatigue scenario to simulate (default: ramping)")
    args = parser.parse_args()

    run_demo(duration=args.duration, scenario=args.scenario)
    return 0


if __name__ == "__main__":
    sys.exit(main())
