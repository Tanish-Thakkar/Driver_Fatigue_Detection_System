"""
tests/test_pipeline.py
──────────────────────
Unit + integration tests for the fatigue detection pipeline.
Run with:  python -m pytest tests/ -v
"""

import time
import sys
import os
import pytest
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Camera Module
# ─────────────────────────────────────────────────────────────────────────────

class TestEyeAspectRatio:
    def test_open_eye(self):
        from modules.camera_module import _eye_aspect_ratio
        # Construct landmarks for a wide-open eye
        lm = np.zeros((468, 3))
        idx = [33, 160, 158, 133, 153, 144]
        # p0, p3 = horizontal (wide apart), p1,p2,p4,p5 = vertical (far apart)
        lm[idx[0]] = [0,   0,   0]
        lm[idx[3]] = [40,  0,   0]
        lm[idx[1]] = [10,  10,  0]
        lm[idx[5]] = [10,  -10, 0]
        lm[idx[2]] = [30,  10,  0]
        lm[idx[4]] = [30,  -10, 0]
        ear = _eye_aspect_ratio(lm, idx)
        assert ear > 0.3, "Open eye EAR should be > 0.3"

    def test_closed_eye(self):
        from modules.camera_module import _eye_aspect_ratio
        lm = np.zeros((468, 3))
        idx = [33, 160, 158, 133, 153, 144]
        lm[idx[0]] = [0,  0, 0]
        lm[idx[3]] = [40, 0, 0]
        # Vertical points collapsed (closed eye)
        lm[idx[1]] = [10, 0.5, 0]
        lm[idx[5]] = [10, -0.5, 0]
        lm[idx[2]] = [30, 0.5, 0]
        lm[idx[4]] = [30, -0.5, 0]
        ear = _eye_aspect_ratio(lm, idx)
        assert ear < 0.15, "Closed eye EAR should be < 0.15"


class TestMouthAspectRatio:
    def test_closed_mouth(self):
        from modules.camera_module import _mouth_aspect_ratio
        lm = np.zeros((468, 3))
        from modules.camera_module import MOUTH_IDX
        # Horizontal wide, vertical narrow
        pts = [[0,0,0], [60,0,0], [15,2,0], [15,-2,0],
               [30,3,0], [30,-3,0], [45,2,0], [45,-2,0]]
        for i, idx in enumerate(MOUTH_IDX):
            lm[idx] = pts[i]
        mar = _mouth_aspect_ratio(lm)
        assert mar < 0.3, f"Closed mouth MAR should be < 0.3, got {mar:.3f}"

    def test_yawning(self):
        from modules.camera_module import _mouth_aspect_ratio
        lm = np.zeros((468, 3))
        from modules.camera_module import MOUTH_IDX
        # Wide open vertically
        pts = [[0,0,0], [60,0,0], [15,20,0], [15,-20,0],
               [30,25,0], [30,-25,0], [45,20,0], [45,-20,0]]
        for i, idx in enumerate(MOUTH_IDX):
            lm[idx] = pts[i]
        mar = _mouth_aspect_ratio(lm)
        assert mar > 0.5, f"Yawning MAR should be > 0.5, got {mar:.3f}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Sensor Simulator
# ─────────────────────────────────────────────────────────────────────────────

class TestSensorSimulator:
    def setup_method(self):
        from modules.sensor_simulator import SensorSimulator
        self.sim = SensorSimulator()

    def test_alert_state_baselines(self):
        readings = self.sim.update(0.0, False, 0.0, 0.0)
        assert 60 <= readings.heart_rate <= 85, "Alert HR should be near baseline"
        assert readings.hrv >= 35,              "Alert HRV should be high"
        assert readings.spo2 >= 96,             "Alert SpO2 should be near 98"

    def test_fatigue_drives_hr_up(self):
        for _ in range(30):
            self.sim.update(1.0, False, 0.0, 0.0)
        r = self.sim.update(1.0, False, 0.0, 0.0)
        assert r.heart_rate > 80, "Fatigued HR should be above baseline"

    def test_fatigue_drives_hrv_down(self):
        for _ in range(30):
            self.sim.update(1.0, False, 0.0, 0.0)
        r = self.sim.update(1.0, False, 0.0, 0.0)
        assert r.hrv < 40, "Fatigued HRV should be below alert baseline"

    def test_spo2_bounded(self):
        for _ in range(50):
            r = self.sim.update(1.0, False, 30.0, 20.0)
        assert r.spo2 >= 90.0, "SpO2 should never drop below 90"

    def test_nod_count_increases(self):
        for _ in range(5):
            self.sim.update(0.8, True, 15.0, 5.0)
        r = self.sim.update(0.8, False, 15.0, 5.0)
        assert r.nod_count > 0, "Nod events should be counted"

    def test_visual_fatigue_index(self):
        from modules.sensor_simulator import SensorSimulator
        alert_fi = SensorSimulator.compute_visual_fatigue_index(
            ear=0.32, blink_rate=12, mar=0.20, pitch=0.0, roll=0.0
        )
        tired_fi = SensorSimulator.compute_visual_fatigue_index(
            ear=0.16, blink_rate=28, mar=0.72, pitch=20.0, roll=8.0
        )
        assert alert_fi < 0.25,  f"Alert VFI too high: {alert_fi:.3f}"
        assert tired_fi > 0.60,  f"Tired VFI too low:  {tired_fi:.3f}"
        assert tired_fi > alert_fi


# ─────────────────────────────────────────────────────────────────────────────
# 3. Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureExtractor:
    def _make_frame_feat(self, **overrides):
        from modules.camera_module import FrameFeatures
        defaults = dict(
            timestamp=time.time(), ear=0.29, blink_rate=14.0,
            mar=0.25, yawn_detected=False, pitch=2.0, roll=1.0, yaw=3.0,
            blink_detected=False, nod_event=False, face_detected=True,
        )
        defaults.update(overrides)
        return FrameFeatures(**defaults)

    def _make_sensor(self, **overrides):
        from modules.sensor_simulator import SensorReadings
        defaults = dict(
            timestamp=time.time(), heart_rate=73.0, hrv=52.0,
            spo2=98.0, nod_count=0, abnormal_motion=0.05,
        )
        defaults.update(overrides)
        return SensorReadings(**defaults)

    def setup_method(self):
        from modules.feature_extractor import FeatureExtractor
        self.ext = FeatureExtractor()

    def test_feature_shape(self):
        from config import NUM_FEATURES
        ff = self._make_frame_feat()
        sr = self._make_sensor()
        fv = self.ext.extract(ff, sr)
        arr = fv.to_array()
        assert arr.shape == (NUM_FEATURES,), f"Expected ({NUM_FEATURES},), got {arr.shape}"

    def test_values_bounded(self):
        ff = self._make_frame_feat(ear=0.30, mar=0.25)
        sr = self._make_sensor()
        fv = self.ext.extract(ff, sr)
        arr = fv.to_array()
        assert np.all(np.isfinite(arr)), "Feature vector contains non-finite values"
        assert 0.0 <= fv.ear <= 1.0
        assert 0.0 <= fv.mar <= 2.0
        assert 40  <= fv.heart_rate <= 200

    def test_yawn_flag(self):
        ff = self._make_frame_feat(yawn_detected=True)
        sr = self._make_sensor()
        fv = self.ext.extract(ff, sr)
        assert fv.yawn_flag == 1.0

    def test_normalize_shape(self):
        from config import NUM_FEATURES
        ff = self._make_frame_feat()
        sr = self._make_sensor()
        fv = self.ext.extract(ff, sr)
        norm = self.ext.normalize(fv.to_array())
        assert norm.shape == (NUM_FEATURES,)

    def test_online_stats_update(self):
        ff = self._make_frame_feat()
        sr = self._make_sensor()
        for _ in range(10):
            self.ext.extract(ff, sr)
        mean = self.ext.online_mean
        assert mean.shape[0] == 12
        assert np.all(np.isfinite(mean))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature Fusion / Temporal Buffer
# ─────────────────────────────────────────────────────────────────────────────

class TestTemporalBuffer:
    def setup_method(self):
        from modules.feature_fusion import TemporalBuffer
        from config import NUM_FEATURES, SEQUENCE_LENGTH
        self.buf = TemporalBuffer()
        self.n   = NUM_FEATURES
        self.sl  = SEQUENCE_LENGTH

    def test_not_ready_initially(self):
        assert not self.buf.ready

    def test_ready_after_full(self):
        vec = np.ones(self.n, dtype=np.float32)
        for _ in range(self.sl):
            self.buf.push(vec)
        assert self.buf.ready

    def test_sequence_shape(self):
        vec = np.random.rand(self.n).astype(np.float32)
        for _ in range(self.sl):
            self.buf.push(vec)
        seq = self.buf.get_sequence()
        assert seq.shape == (1, self.sl, self.n), f"Wrong shape: {seq.shape}"

    def test_fill_ratio(self):
        vec = np.zeros(self.n, dtype=np.float32)
        for i in range(self.sl // 2):
            self.buf.push(vec)
        assert abs(self.buf.fill_ratio - 0.5) < 0.05

    def test_ema_smoothing(self):
        """EMA output should be between consecutive inputs."""
        from modules.feature_fusion import TemporalBuffer
        buf = TemporalBuffer()
        low  = np.zeros(self.n, dtype=np.float32)
        high = np.ones(self.n,  dtype=np.float32)
        buf.push(low)
        buf.push(high)
        ema = buf.current_ema
        assert np.all(ema > 0) and np.all(ema < 1), "EMA should lie between 0 and 1"


# ─────────────────────────────────────────────────────────────────────────────
# 5. LSTM Model
# ─────────────────────────────────────────────────────────────────────────────

class TestLSTMModel:
    def test_build_model(self):
        from models.lstm_model import build_model
        model = build_model()
        assert model is not None
        assert model.count_params() > 0

    def test_model_output_shape(self):
        from models.lstm_model import build_model
        from config import SEQUENCE_LENGTH, NUM_FEATURES
        model = build_model()
        x = np.random.rand(1, SEQUENCE_LENGTH, NUM_FEATURES).astype(np.float32)
        out = model.predict(x, verbose=0)
        assert out.shape == (1, 1), f"Expected (1,1) got {out.shape}"

    def test_output_in_range(self):
        from models.lstm_model import build_model
        from config import SEQUENCE_LENGTH, NUM_FEATURES
        model = build_model()
        x = np.random.rand(4, SEQUENCE_LENGTH, NUM_FEATURES).astype(np.float32)
        out = model.predict(x, verbose=0)
        assert np.all(out >= 0.0) and np.all(out <= 1.0), "Scores must be in [0,1]"

    def test_score_to_label(self):
        from models.lstm_model import FatiguePredictor
        assert FatiguePredictor.score_to_label(0.1)  == "Alert"
        assert FatiguePredictor.score_to_label(0.45) == "Mild"
        assert FatiguePredictor.score_to_label(0.75) == "Dangerous"

    def test_synthetic_data_shapes(self):
        from models.lstm_model import generate_synthetic_dataset
        from config import SEQUENCE_LENGTH, NUM_FEATURES
        X, y = generate_synthetic_dataset(n_samples=60)
        assert X.shape == (60, SEQUENCE_LENGTH, NUM_FEATURES)
        assert y.shape == (60,)
        assert np.all(np.isin(y, [0.0, 0.4, 1.0])), "Labels must be 0, 0.4, or 1"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Database
# ─────────────────────────────────────────────────────────────────────────────

class TestDatabase:
    def setup_method(self, tmp_path=None):
        import tempfile
        self._tmpdir = tempfile.mkdtemp()
        db_path = os.path.join(self._tmpdir, "test_fatigue.db")
        from utils.database import FatigueDatabase
        self.db = FatigueDatabase(db_path=db_path)

    def _make_record(self, score=0.5, label="Mild"):
        from utils.firebase_client import FatigueRecord
        return FatigueRecord(
            timestamp=time.time(), fatigue_score=score,
            fatigue_label=label, ear=0.28, blink_rate=15.0,
            mar=0.30, heart_rate=74.0, hrv=50.0, spo2=98.0,
            nod_count=1, head_pitch=2.0, head_yaw=3.0,
        )

    def test_write_and_read(self):
        rec = self._make_record(0.72, "Dangerous")
        ok  = self.db.log_reading(rec)
        assert ok, "DB write should succeed"

        rows = self.db.get_recent_readings(limit=10)
        assert len(rows) == 1
        assert abs(rows[0]["fatigue_score"] - 0.72) < 0.001

    def test_alert_logging(self):
        ok = self.db.log_alert("D01", 0.85, "Dangerous")
        assert ok
        alerts = self.db.get_recent_alerts(limit=10)
        assert len(alerts) == 1
        assert alerts[0]["fatigue_label"] == "Dangerous"

    def test_session_stats(self):
        for s in [0.1, 0.4, 0.8]:
            self.db.log_reading(self._make_record(s))
        stats = self.db.get_session_stats()
        assert stats["total_readings"] == 3
        assert abs(stats["avg_score"] - (0.1 + 0.4 + 0.8) / 3) < 0.01

    def test_multiple_writes(self):
        for i in range(20):
            self.db.log_reading(self._make_record(i * 0.05))
        rows = self.db.get_recent_readings(limit=100)
        assert len(rows) == 20


# ─────────────────────────────────────────────────────────────────────────────
# 7. Integration — Full Pipeline (headless, synthetic camera)
# ─────────────────────────────────────────────────────────────────────────────

class TestPipelineIntegration:
    """
    Runs the pipeline for 5 seconds using the synthetic camera
    and verifies PipelineOutput fields are valid.
    """

    def test_pipeline_produces_output(self):
        # Use demo's synthetic camera
        import modules.camera_module as cam_mod
        from demo import SyntheticCameraModule

        _orig = cam_mod.CameraModule
        synthetic = SyntheticCameraModule("alert")

        class Patch:
            def open(self): return synthetic.open()
            def release(self): synthetic.release()
            def read_frame(self): return synthetic.read_frame()
            @property
            def current_fps(self): return synthetic.current_fps
            @property
            def is_open(self): return True

        cam_mod.CameraModule = lambda *a, **kw: Patch()

        try:
            from pipeline import FatiguePipeline
            pipe = FatiguePipeline()

            outputs = []
            pipe.on_output(outputs.append)
            pipe.start(warmup_model=True)
            time.sleep(5)
            pipe.stop()
        finally:
            cam_mod.CameraModule = _orig

        assert len(outputs) > 0, "Pipeline produced no outputs"

        last = outputs[-1]
        assert 0.0 <= last.fatigue_score <= 1.0
        assert last.fatigue_label in ("Alert", "Mild", "Dangerous")
        assert last.heart_rate > 0
        assert last.hrv > 0
        assert 0 <= last.spo2 <= 100


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
