# Driver Fatigue Detection System

A real-time driver fatigue monitoring system using computer vision, physiological sensor simulation, and LSTM-based deep learning. Runs entirely on a laptop webcam — no dedicated hardware required.

---

## System Architecture

```
Webcam (OpenCV)
     ↓
Computer Vision Layer  ← MediaPipe Face Mesh (468 landmarks)
     ↓
Feature Extraction     ← EAR · MAR · Head Pose · Blink Rate
     ↓
Sensor Simulation      ← HR · HRV · SpO₂ · Nodding Events
     ↓
Feature Fusion         ← 12-feature vector + Temporal Buffer (30 frames)
     ↓
LSTM Model             ← Input(30×12) → LSTM(64) → LSTM(32) → Dense → Sigmoid
     ↓
Fatigue Score ∈ [0,1]
     ↓
Firebase Realtime DB   ← Cloud sync + alert events
     ↓
PyQt5 Dashboard        ← Live video · Gauge · Charts · Vitals · Event Log
     ↓
SQLite (local history)
```

---

## Features

| Layer | Details |
|-------|---------|
| **Camera** | Webcam capture at 640×480 / 30fps via OpenCV |
| **Face Mesh** | MediaPipe 468-point landmarks, real-time |
| **EAR** | Eye Aspect Ratio — detects eye closure & blinks |
| **MAR** | Mouth Aspect Ratio — detects yawning |
| **Head Pose** | Pitch / Roll / Yaw via solvePnP |
| **Sensor Sim** | Physiologically plausible HR, HRV, SpO₂ from fatigue index |
| **LSTM** | 2-layer LSTM trained on 3000 synthetic sequences |
| **Scoring** | Alert (0–0.3) · Mild (0.3–0.6) · Dangerous (0.6–1.0) |
| **Firebase** | Realtime DB push every 2s; instant alert writes |
| **SQLite** | Local history with session statistics |
| **Dashboard** | Dark-theme PyQt5 GUI with live charts and alert overlay |

---

## Installation

### Prerequisites
- Python **3.9 – 3.11**  
- Webcam (built-in or USB)  
- (Optional) Firebase project for cloud sync

### Steps

```bash
# 1. Clone / download the project
cd driver_fatigue_system

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pre-train the LSTM model  (~1–3 minutes)
python train.py --samples 4000 --epochs 60

# 5. Launch the dashboard
python main.py
```

---

## Firebase Setup (Optional)

The system runs fully offline without Firebase. To enable cloud sync:

1. Go to [Firebase Console](https://console.firebase.google.com/) → Create project
2. Enable **Realtime Database** (start in test mode)
3. Go to **Project Settings → Service Accounts → Generate New Private Key**
4. Save the downloaded JSON as `firebase_credentials.json` in the project root
5. Edit `config.py`:

```python
FIREBASE_CONFIG = {
    "databaseURL":    "https://YOUR_PROJECT_ID-default-rtdb.firebaseio.com",
    "credential_path": "firebase_credentials.json",
}
```

Firebase Database structure written by the system:

```
drivers/
  D01/
    data/
      <push_id>:
        driver_id:     "D01"
        timestamp:     "2025-01-15T10:30:00Z"
        fatigue_score: 0.72
        fatigue_label: "Dangerous"
        ear:           0.18
        blink_rate:    28
        heart_rate:    85
        hrv:           15
        spo2:          96.8
    alerts/
      <push_id>:
        timestamp:     "2025-01-15T10:30:05Z"
        fatigue_score: 0.74
        fatigue_label: "Dangerous"
```

---

## Demo Mode (no webcam required)

```bash
# Run with ramping fatigue scenario (default, 60 seconds)
python demo.py

# Specific scenario
python demo.py --scenario tired --duration 120

# Available scenarios: alert | mild | tired | ramping
```

---

## Training

```bash
# Default: 4000 samples, 60 epochs
python train.py

# Custom
python train.py --samples 6000 --epochs 80

# Preview without saving
python train.py --no-save
```

Model is saved to `models/lstm_fatigue_model.h5`.  
On next `python main.py`, it is loaded automatically.

---

## Configuration

All tunable parameters are in **`config.py`**:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CAMERA_INDEX` | `0` | Webcam index (try `1` for external cam) |
| `EAR_THRESHOLD` | `0.25` | Eye closure detection threshold |
| `MAR_THRESHOLD` | `0.6` | Yawn detection threshold |
| `SEQUENCE_LENGTH` | `30` | LSTM temporal window (frames) |
| `SCORE_ALERT` | `0.6` | Fatigue score → ALERT threshold |
| `SCORE_MILD` | `0.3` | Fatigue score → MILD threshold |
| `FIREBASE_UPLOAD_INTERVAL` | `2.0` | Cloud push interval (seconds) |
| `DRIVER_ID` | `"D01"` | Driver identifier for Firebase |

---

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

Tests cover: EAR/MAR computation · Sensor simulation · Feature extraction ·  
Temporal buffer · LSTM model I/O · SQLite persistence · Full pipeline integration.

---

## Project Structure

```
driver_fatigue_system/
├── main.py                         # Application entry point
├── pipeline.py                     # Core processing pipeline
├── config.py                       # All configuration parameters
├── train.py                        # Standalone LSTM training script
├── demo.py                         # Demo mode (no webcam)
├── requirements.txt
├── setup.py
│
├── modules/
│   ├── camera_module.py            # Webcam + MediaPipe + EAR/MAR/pose
│   ├── sensor_simulator.py         # Synthetic HR/HRV/SpO₂ generation
│   ├── feature_extractor.py        # 12-feature vector construction
│   └── feature_fusion.py           # EMA smoothing + temporal buffer
│
├── models/
│   ├── lstm_model.py               # LSTM architecture + training + inference
│   └── lstm_fatigue_model.h5       # Saved weights (after training)
│
├── dashboard/
│   └── main_window.py              # PyQt5 dashboard (all widgets)
│
├── utils/
│   ├── firebase_client.py          # Firebase Realtime DB integration
│   ├── database.py                 # SQLite local history
│   └── logger_setup.py             # Rotating file + console logging
│
├── data/
│   └── fatigue_history.db          # SQLite database (auto-created)
│
├── logs/
│   └── system.log                  # Rotating log file (auto-created)
│
├── tests/
│   └── test_pipeline.py            # 25+ unit + integration tests
│
└── firebase_credentials.template.json
```

---

## Fatigue Score Interpretation

| Score | State | Dashboard Color | Action |
|-------|-------|-----------------|--------|
| 0.0 – 0.3 | **Alert** | 🟢 Green | Normal driving |
| 0.3 – 0.6 | **Mild Fatigue** | 🟠 Orange | Consider a break |
| 0.6 – 1.0 | **Dangerous** | 🔴 Red | **Pull over immediately** |

---

## Feature Vector

```python
F = [
  EAR,           # Eye Aspect Ratio (0–1)
  blink_rate,    # Blinks per minute
  MAR,           # Mouth Aspect Ratio
  yawn_flag,     # Binary yawn indicator
  head_pitch,    # Forward/backward tilt (degrees)
  head_roll,     # Left/right tilt (degrees)
  head_yaw,      # Left/right turn (degrees)
  heart_rate,    # BPM (simulated)
  HRV,           # Heart Rate Variability — RMSSD ms (simulated)
  SpO2,          # Blood oxygen % (simulated)
  nod_count,     # Head nods in last 60s
  abnormal_motion  # Pose anomaly score (0–1)
]
```

---

## Notes

- **Sensor data is simulated** — no physical sensors are used. Values are generated from a physiological model driven by visual fatigue cues. See `modules/sensor_simulator.py`.
- The LSTM is trained on **synthetic data** designed to cover realistic fatigue trajectories. For production use, replace with real labelled data.
- Firebase credentials file is **never committed to version control** (add `firebase_credentials.json` to `.gitignore`).

---

## License

MIT License — see `LICENSE` for details.
