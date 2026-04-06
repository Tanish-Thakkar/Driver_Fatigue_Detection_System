"""
modules/camera_module.py
─────────────────────────
Data Acquisition Layer
Handles webcam stream, MediaPipe face mesh, and raw feature computation:
  EAR, MAR, head pose (pitch/roll/yaw), blink detection.
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from collections import deque

from config import (
    FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS,
    MAX_FACES, REFINE_LANDMARKS, MIN_DETECTION_CONF, MIN_TRACKING_CONF,
    EAR_THRESHOLD, MAR_THRESHOLD, EAR_CONSEC_FRAMES,
    PITCH_THRESHOLD_DOWN, ROLL_THRESHOLD, YAW_THRESHOLD
)

logger = logging.getLogger(__name__)

# ─── Landmark Index Maps ──────────────────────────────────────────────────────
# MediaPipe 468-point face mesh indices

# Left eye: upper/lower pairs for EAR
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

# Mouth: outer vertical + horizontal for MAR
MOUTH_IDX = [61, 291, 39, 181, 0, 17, 269, 405]

# Head pose reference landmarks (nose tip, chin, L/R corners, L/R eye corners)
HEAD_POSE_IDX = [1, 152, 263, 33, 287, 57]

# 3D model points for solvePnP (standard face model in mm)
MODEL_3D_POINTS = np.array([
    (0.0,    0.0,    0.0),      # Nose tip
    (0.0,   -63.6, -12.5),      # Chin
    (-43.3,  32.7, -26.0),      # Left eye corner
    (43.3,   32.7, -26.0),      # Right eye corner
    (-28.9, -28.9, -24.1),      # Left mouth corner
    (28.9,  -28.9, -24.1),      # Right mouth corner
], dtype=np.float64)


@dataclass
class FrameFeatures:
    """All raw visual features extracted from a single frame."""
    timestamp:      float = 0.0
    ear:            float = 0.3
    mar:            float = 0.0
    blink_detected: bool  = False
    yawn_detected:  bool  = False
    pitch:          float = 0.0
    roll:           float = 0.0
    yaw:            float = 0.0
    blink_rate:     float = 0.0     # blinks/min over rolling window
    nod_event:      bool  = False
    landmarks:      Optional[np.ndarray] = field(default=None, repr=False)
    face_detected:  bool  = False


def _eye_aspect_ratio(landmarks: np.ndarray, eye_indices: List[int]) -> float:
    """
    Compute Eye Aspect Ratio (EAR).
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    pts = landmarks[eye_indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def _mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    """
    Compute Mouth Aspect Ratio (MAR) for yawn detection.
    MAR = vertical_dist / horizontal_dist
    """
    pts = landmarks[MOUTH_IDX]
    # Vertical: avg of two inner vertical pairs
    vert = (np.linalg.norm(pts[2] - pts[6]) + np.linalg.norm(pts[3] - pts[7])) / 2.0
    # Horizontal
    horiz = np.linalg.norm(pts[0] - pts[1])
    return vert / (horiz + 1e-6)


def _head_pose(landmarks: np.ndarray, frame_shape: Tuple[int, int]) -> Tuple[float, float, float]:
    """
    Estimate head pose via solvePnP.
    Returns (pitch, roll, yaw) in degrees.
    """
    h, w = frame_shape[:2]
    image_points = landmarks[HEAD_POSE_IDX][:, :2].astype(np.float64)

    focal_length = w
    cam_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rot_vec, _ = cv2.solvePnP(
        MODEL_3D_POINTS, image_points, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    # Decompose rotation matrix to Euler angles
    sy = np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        roll  = np.degrees(np.arctan2(rot_mat[2, 1], rot_mat[2, 2]))
        yaw   = np.degrees(np.arctan2(rot_mat[1, 0], rot_mat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        roll  = np.degrees(np.arctan2(-rot_mat[1, 2], rot_mat[1, 1]))
        yaw   = 0.0

    return float(pitch), float(roll), float(yaw)


class CameraModule:
    """
    Manages webcam capture and per-frame feature extraction.
    Thread-safe: call read_frame() from the capture thread.
    """

    def __init__(self, camera_index: int = 0):
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            max_num_faces=MAX_FACES,
            refine_landmarks=REFINE_LANDMARKS,
            min_detection_confidence=MIN_DETECTION_CONF,
            min_tracking_confidence=MIN_TRACKING_CONF,
        )
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index = camera_index

        # Blink tracking
        self._blink_counter   = 0
        self._ear_below_count = 0
        self._blink_timestamps: deque = deque(maxlen=500)

        # Nod detection (pitch history)
        self._pitch_history: deque = deque(maxlen=15)
        self._nod_cooldown = 0

        self._frame_count = 0
        self._fps_start   = time.time()
        self.current_fps  = 0.0

        logger.info("CameraModule initialized (camera index=%d)", camera_index)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self._camera_index)
        if not self._cap.isOpened():
            logger.error("Cannot open camera %d", self._camera_index)
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
        logger.info("Camera opened: %dx%d @ %d fps", FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS)
        return True

    def release(self):
        if self._cap:
            self._cap.release()
        self._face_mesh.close()
        logger.info("Camera released.")

    # ── Frame Processing ─────────────────────────────────────────────────────

    def read_frame(self) -> Tuple[Optional[np.ndarray], FrameFeatures]:
        """
        Read one frame and return (annotated_frame, FrameFeatures).
        Returns (None, default_features) on failure.
        """
        if not self._cap or not self._cap.isOpened():
            return None, FrameFeatures(timestamp=time.time())

        ret, frame = self._cap.read()
        if not ret:
            return None, FrameFeatures(timestamp=time.time())

        frame = cv2.flip(frame, 1)  # Mirror for natural UX
        self._update_fps()

        features = self._process_frame(frame)
        annotated = self._draw_overlay(frame.copy(), features)
        return annotated, features

    def _process_frame(self, frame: np.ndarray) -> FrameFeatures:
        feat = FrameFeatures(timestamp=time.time())

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return feat

        feat.face_detected = True
        raw_lm = results.multi_face_landmarks[0].landmark
        h, w   = frame.shape[:2]

        # Convert to pixel coordinates (x, y, z)
        lm = np.array([[p.x * w, p.y * h, p.z * w] for p in raw_lm])
        feat.landmarks = lm

        # ── EAR ──────────────────────────────────────────────────────────────
        left_ear  = _eye_aspect_ratio(lm, LEFT_EYE_IDX)
        right_ear = _eye_aspect_ratio(lm, RIGHT_EYE_IDX)
        feat.ear  = (left_ear + right_ear) / 2.0

        # ── Blink detection ──────────────────────────────────────────────────
        if feat.ear < EAR_THRESHOLD:
            self._ear_below_count += 1
        else:
            if self._ear_below_count >= EAR_CONSEC_FRAMES:
                feat.blink_detected = True
                self._blink_counter += 1
                self._blink_timestamps.append(time.time())
            self._ear_below_count = 0

        # Blink rate: blinks in the last 60 s
        now = time.time()
        recent = [t for t in self._blink_timestamps if now - t <= 60.0]
        feat.blink_rate = float(len(recent))

        # ── MAR / Yawn ────────────────────────────────────────────────────────
        feat.mar = _mouth_aspect_ratio(lm)
        feat.yawn_detected = feat.mar > MAR_THRESHOLD

        # ── Head Pose ─────────────────────────────────────────────────────────
        feat.pitch, feat.roll, feat.yaw = _head_pose(lm, frame.shape)

        # ── Nod Detection ────────────────────────────────────────────────────
        self._pitch_history.append(feat.pitch)
        feat.nod_event = self._detect_nod()

        return feat

    def _detect_nod(self) -> bool:
        """Detect a head-nod event: rapid pitch rise then fall."""
        if self._nod_cooldown > 0:
            self._nod_cooldown -= 1
            return False
        if len(self._pitch_history) < 10:
            return False
        arr = list(self._pitch_history)
        # Look for pitch > PITCH_THRESHOLD_DOWN (head drooping)
        if max(arr[-5:]) > PITCH_THRESHOLD_DOWN and min(arr[:5]) < PITCH_THRESHOLD_DOWN / 2:
            self._nod_cooldown = 20  # suppress for ~20 frames
            return True
        return False

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _draw_overlay(self, frame: np.ndarray, feat: FrameFeatures) -> np.ndarray:
        """Draw minimal HUD overlay on the camera frame."""
        h, w = frame.shape[:2]

        if feat.face_detected and feat.landmarks is not None:
            lm = feat.landmarks
            # Draw eye contours
            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                x, y = int(lm[idx][0]), int(lm[idx][1])
                cv2.circle(frame, (x, y), 1, (0, 255, 180), -1)

            # Draw mouth corners
            for idx in MOUTH_IDX:
                x, y = int(lm[idx][0]), int(lm[idx][1])
                cv2.circle(frame, (x, y), 1, (255, 180, 0), -1)

        # HUD text
        color = (0, 60, 220) if feat.ear < EAR_THRESHOLD else (0, 220, 60)
        cv2.putText(frame, f"EAR: {feat.ear:.3f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        cv2.putText(frame, f"MAR: {feat.mar:.3f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 1)
        cv2.putText(frame, f"P:{feat.pitch:.1f} R:{feat.roll:.1f} Y:{feat.yaw:.1f}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(frame, f"Blinks: {int(feat.blink_rate)}/min",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}",
                    (w - 85, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

        if feat.yawn_detected:
            cv2.putText(frame, "YAWN", (w // 2 - 30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 100, 255), 2)
        if not feat.face_detected:
            cv2.putText(frame, "NO FACE DETECTED", (w // 2 - 90, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame

    def _update_fps(self):
        self._frame_count += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self.current_fps  = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start   = time.time()

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()
