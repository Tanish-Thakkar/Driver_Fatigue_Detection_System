"""
config.py — Central configuration for Driver Fatigue Detection System
All tunable parameters, thresholds, and paths defined here.
"""

import os

# ─── Project Paths ────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, "models", "lstm_fatigue_model.h5")
SCALER_PATH     = os.path.join(BASE_DIR, "models", "feature_scaler.pkl")
DB_PATH         = os.path.join(BASE_DIR, "data", "fatigue_history.db")
LOG_PATH        = os.path.join(BASE_DIR, "logs", "system.log")

# ─── Camera Settings ──────────────────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
TARGET_FPS          = 30

# ─── MediaPipe Face Mesh ──────────────────────────────────────────────────────
MAX_FACES           = 1
REFINE_LANDMARKS    = True
MIN_DETECTION_CONF  = 0.7
MIN_TRACKING_CONF   = 0.6

# ─── EAR / MAR Thresholds ─────────────────────────────────────────────────────
EAR_THRESHOLD       = 0.25      # Eye Aspect Ratio — below = closed
MAR_THRESHOLD       = 0.6       # Mouth Aspect Ratio — above = yawning
EAR_CONSEC_FRAMES   = 3         # Consecutive frames for blink detection
BLINK_RATE_WINDOW   = 60        # Seconds for blink rate calculation

# ─── Head Pose Thresholds ─────────────────────────────────────────────────────
PITCH_THRESHOLD_DOWN = 20       # Head drooping forward (degrees)
PITCH_THRESHOLD_UP   = -15      # Head tilting back
ROLL_THRESHOLD       = 15       # Head tilt left/right
YAW_THRESHOLD        = 25       # Head turning left/right

# ─── Feature Vector ───────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "ear", "blink_rate", "mar", "yawn_flag",
    "head_pitch", "head_roll", "head_yaw",
    "heart_rate", "hrv", "spo2",
    "nod_count", "abnormal_motion"
]
NUM_FEATURES        = len(FEATURE_NAMES)  # 12

# ─── Temporal Buffer (LSTM Input) ─────────────────────────────────────────────
SEQUENCE_LENGTH     = 30        # 30 timesteps
BUFFER_OVERLAP      = 15        # Sliding window overlap
EMA_ALPHA           = 0.3       # Exponential moving average smoothing factor

# ─── Simulated Sensor Baselines ───────────────────────────────────────────────
BASELINE_HR         = 72        # BPM (alert state)
BASELINE_HRV        = 55        # ms (alert state)
BASELINE_SPO2       = 98        # % (alert state)

HR_FATIGUE_SCALE    = 18        # Max HR increase under fatigue
HRV_FATIGUE_SCALE   = 35        # Max HRV decrease under fatigue
SPO2_FATIGUE_SCALE  = 3         # Max SpO2 drop under fatigue
NOISE_STD           = 0.015     # Gaussian noise std for simulation

# ─── LSTM Model Architecture ──────────────────────────────────────────────────
LSTM_UNITS_1        = 64
LSTM_UNITS_2        = 32
DENSE_UNITS_1       = 32
DENSE_UNITS_2       = 16
DROPOUT_RATE        = 0.3
LEARNING_RATE       = 0.001
BATCH_SIZE          = 32
EPOCHS              = 60

# ─── Fatigue Score Thresholds ─────────────────────────────────────────────────
SCORE_ALERT         = 0.6
SCORE_MILD          = 0.3

FATIGUE_LABELS = {
    "alert":     (0.0,  0.3),
    "mild":      (0.3,  0.6),
    "dangerous": (0.6,  1.0),
}

# ─── Firebase Configuration ───────────────────────────────────────────────────
# Replace with your actual Firebase project credentials
FIREBASE_CONFIG = {
    "databaseURL": "https://fatiguedetectionsystem-47d65-default-rtdb.firebaseio.com/",
    "credential_path": os.path.join(BASE_DIR, "firebase_credentials.json"),
}

DRIVER_ID           = "D01"
FIREBASE_UPLOAD_INTERVAL = 2.0  # seconds between cloud pushes

# ─── Dashboard Settings ───────────────────────────────────────────────────────
DASHBOARD_TITLE     = "Driver Fatigue Detection System"
DASHBOARD_WIDTH     = 1400
DASHBOARD_HEIGHT    = 900
PLOT_HISTORY_LEN    = 120       # Data points shown in live charts
ALERT_SOUND_PATH    = os.path.join(BASE_DIR, "assets", "alert.wav")

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL           = "INFO"
LOG_MAX_BYTES       = 5 * 1024 * 1024   # 5 MB
LOG_BACKUP_COUNT    = 3
