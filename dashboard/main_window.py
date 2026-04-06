"""
dashboard/main_window.py
──────────────────────────
PyQt5 Dashboard — Main Window
Professional dark-theme UI with:
  • Live annotated camera feed
  • Animated fatigue score gauge
  • Real-time vital signs panel
  • Scrolling time-series charts
  • Event log with severity colouring
  • Alert overlay with sound
"""

import sys
import time
import logging
from collections import deque
from typing import Optional

import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QFrame, QTextEdit, QSizePolicy, QProgressBar,
    QPushButton, QSplitter, QScrollArea,
)
from PyQt5.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, pyqtSlot,
    QPropertyAnimation, QEasingCurve, QSize,
)
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QBrush,
    QColor, QFont, QFontDatabase, QLinearGradient,
    QPalette, QIcon, QRadialGradient,
)

from config import (
    DASHBOARD_TITLE, DASHBOARD_WIDTH, DASHBOARD_HEIGHT,
    PLOT_HISTORY_LEN, SCORE_ALERT, SCORE_MILD,
    FEATURE_NAMES
)

logger = logging.getLogger(__name__)

# ── Palette ───────────────────────────────────────────────────────────────────
COLORS = {
    "bg":           "#0A0E17",
    "panel":        "#111827",
    "panel_border": "#1E2A3A",
    "accent":       "#00D4FF",
    "accent2":      "#0066FF",
    "green":        "#00E676",
    "orange":       "#FF9100",
    "red":          "#FF1744",
    "yellow":       "#FFEA00",
    "text":         "#E0E6F0",
    "muted":        "#5A6A7E",
    "header":       "#0D1420",
}

FONT_MONO   = "Courier New"
FONT_SANS   = "Segoe UI"


# ── Helper Widgets ────────────────────────────────────────────────────────────

class SectionFrame(QFrame):
    """Styled dark panel with optional title bar."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['panel']};
                border: 1px solid {COLORS['panel_border']};
                border-radius: 8px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        if title:
            lbl = QLabel(title.upper())
            lbl.setStyleSheet(f"""
                color: {COLORS['accent']};
                font-family: '{FONT_SANS}';
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 2px;
                padding-bottom: 4px;
                border-bottom: 1px solid {COLORS['panel_border']};
            """)
            layout.addWidget(lbl)

        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 4, 0, 0)
        self.content_layout.setSpacing(4)
        layout.addLayout(self.content_layout)

    def add(self, widget):
        self.content_layout.addWidget(widget)


class MetricCard(QWidget):
    """Single metric display: label / value / unit / trend bar."""

    def __init__(self, label: str, unit: str = "",
                 warn_above: float = None, warn_below: float = None,
                 parent=None):
        super().__init__(parent)
        self._warn_above = warn_above
        self._warn_below = warn_below
        self.setFixedHeight(72)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(2)

        self._lbl = QLabel(label.upper())
        self._lbl.setStyleSheet(f"""
            color: {COLORS['muted']};
            font-size: 9px;
            font-weight: 600;
            letter-spacing: 1.5px;
            font-family: '{FONT_SANS}';
        """)

        self._val = QLabel("—")
        self._val.setStyleSheet(f"""
            color: {COLORS['text']};
            font-size: 22px;
            font-weight: 700;
            font-family: '{FONT_MONO}';
        """)

        self._unit_lbl = QLabel(unit)
        self._unit_lbl.setStyleSheet(f"""
            color: {COLORS['muted']};
            font-size: 9px;
            font-family: '{FONT_SANS}';
        """)

        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(self._val)
        row.addWidget(self._unit_lbl, alignment=Qt.AlignBottom)
        row.addStretch()

        layout.addWidget(self._lbl)
        layout.addLayout(row)

        self.setStyleSheet(f"""
            background: {COLORS['panel']};
            border: 1px solid {COLORS['panel_border']};
            border-radius: 6px;
        """)

    def set_value(self, value, fmt: str = ".1f"):
        txt = f"{value:{fmt}}"
        self._val.setText(txt)

        color = COLORS["text"]
        if self._warn_above is not None and float(value) >= self._warn_above:
            color = COLORS["orange"]
        if self._warn_below is not None and float(value) <= self._warn_below:
            color = COLORS["red"]
        self._val.setStyleSheet(f"""
            color: {color};
            font-size: 22px;
            font-weight: 700;
            font-family: '{FONT_MONO}';
        """)


class FatigueGauge(QWidget):
    """
    Animated circular arc gauge showing fatigue score 0–1.
    Arc color transitions green→orange→red.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._score = 0.0
        self._target = 0.0
        self.setMinimumSize(200, 200)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start(16)  # ~60 fps animation

    def set_score(self, score: float):
        self._target = float(np.clip(score, 0.0, 1.0))

    def _animate(self):
        diff = self._target - self._score
        if abs(diff) > 0.001:
            self._score += diff * 0.12  # lerp speed
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h   = self.width(), self.height()
        cx, cy = w / 2, h / 2
        radius = min(w, h) / 2 - 20
        pen_w  = 14

        # Background arc
        bg_pen = QPen(QColor(COLORS["panel_border"]), pen_w, Qt.SolidLine, Qt.RoundCap)
        painter.setPen(bg_pen)
        painter.drawArc(
            int(cx - radius), int(cy - radius),
            int(radius * 2), int(radius * 2),
            -210 * 16, -300 * 16
        )

        # Colored progress arc
        arc_span = int(-300 * self._score * 16)
        if arc_span != 0:
            r = int(np.interp(self._score, [0, 0.5, 1.0], [0, 255, 255]))
            g = int(np.interp(self._score, [0, 0.5, 1.0], [230, 145, 23]))
            b = int(np.interp(self._score, [0, 0.5, 1.0], [100,   0,  68]))
            fg_pen = QPen(QColor(r, g, b), pen_w, Qt.SolidLine, Qt.RoundCap)
            painter.setPen(fg_pen)
            painter.drawArc(
                int(cx - radius), int(cy - radius),
                int(radius * 2), int(radius * 2),
                -210 * 16, arc_span
            )

        # Score text
        score_pct = int(self._score * 100)
        label_txt = FatiguePredictorHelper.score_to_label(self._score)
        label_clr = FatiguePredictorHelper.score_to_qcolor(self._score)

        painter.setPen(QPen(QColor(COLORS["text"])))
        f = QFont(FONT_MONO, 32, QFont.Bold)
        painter.setFont(f)
        painter.drawText(
            int(cx - 50), int(cy - 8), 100, 44,
            Qt.AlignCenter, f"{score_pct}"
        )

        painter.setPen(QPen(label_clr))
        f2 = QFont(FONT_SANS, 10, QFont.Bold)
        painter.setFont(f2)
        painter.drawText(
            int(cx - 50), int(cy + 36), 100, 24,
            Qt.AlignCenter, label_txt.upper()
        )

        # Min / max labels
        painter.setPen(QPen(QColor(COLORS["muted"])))
        f3 = QFont(FONT_SANS, 8)
        painter.setFont(f3)
        painter.drawText(int(cx - radius - 10), int(cy + radius - 5), "0")
        painter.drawText(int(cx + radius - 5),  int(cy + radius - 5), "100")

        painter.end()


class FatiguePredictorHelper:
    @staticmethod
    def score_to_label(score: float) -> str:
        if score >= SCORE_ALERT:
            return "Dangerous"
        elif score >= SCORE_MILD:
            return "Mild"
        return "Alert"

    @staticmethod
    def score_to_qcolor(score: float) -> QColor:
        if score >= SCORE_ALERT:
            return QColor(COLORS["red"])
        elif score >= SCORE_MILD:
            return QColor(COLORS["orange"])
        return QColor(COLORS["green"])


class MiniChart(QWidget):
    """Lightweight scrolling line chart (pure Qt, no matplotlib)."""

    def __init__(self,
                 label:   str   = "",
                 color:   str   = COLORS["accent"],
                 min_val: float = 0.0,
                 max_val: float = 1.0,
                 history: int   = PLOT_HISTORY_LEN,
                 parent=None):
        super().__init__(parent)
        self._label   = label
        self._color   = QColor(color)
        self._min_val = min_val
        self._max_val = max_val
        self._data: deque = deque([0.0] * history, maxlen=history)
        self.setMinimumHeight(70)

    def push(self, value: float):
        self._data.append(float(value))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        margin_left, margin_right = 36, 8
        margin_top, margin_bottom = 6, 20
        plot_w = w - margin_left - margin_right
        plot_h = h - margin_top - margin_bottom

        # Background
        painter.fillRect(0, 0, w, h, QColor(COLORS["bg"]))

        # Y axis labels
        painter.setPen(QPen(QColor(COLORS["muted"])))
        f = QFont(FONT_MONO, 7)
        painter.setFont(f)
        painter.drawText(0, margin_top + 2,     margin_left - 2, 14,
                         Qt.AlignRight, f"{self._max_val:.0f}")
        painter.drawText(0, h - margin_bottom - 8, margin_left - 2, 14,
                         Qt.AlignRight, f"{self._min_val:.0f}")

        # Grid line
        mid_y = margin_top + plot_h / 2
        dashed = QPen(QColor(COLORS["panel_border"]), 1, Qt.DotLine)
        painter.setPen(dashed)
        painter.drawLine(margin_left, int(mid_y), w - margin_right, int(mid_y))

        # Label
        painter.setPen(QPen(QColor(COLORS["muted"])))
        f2 = QFont(FONT_SANS, 8)
        painter.setFont(f2)
        painter.drawText(margin_left, h - margin_bottom, plot_w, margin_bottom,
                         Qt.AlignLeft, self._label)

        # Data line + fill
        data = list(self._data)
        if len(data) < 2:
            painter.end()
            return

        val_range = self._max_val - self._min_val or 1.0

        def to_xy(i, v):
            x = margin_left + int(i / (len(data) - 1) * plot_w)
            y = margin_top + int((1 - (v - self._min_val) / val_range) * plot_h)
            return x, y

        # Fill gradient
        from PyQt5.QtGui import QPainterPath
        path = QPainterPath()
        x0, y0 = to_xy(0, data[0])
        path.moveTo(x0, margin_top + plot_h)
        path.lineTo(x0, y0)
        for i, v in enumerate(data[1:], 1):
            x, y = to_xy(i, v)
            path.lineTo(x, y)
        xe, ye = to_xy(len(data) - 1, data[-1])
        path.lineTo(xe, margin_top + plot_h)
        path.closeSubpath()

        grad = QLinearGradient(0, margin_top, 0, margin_top + plot_h)
        fill_color = QColor(self._color)
        fill_color.setAlpha(55)
        grad.setColorAt(0, fill_color)
        fill_color.setAlpha(0)
        grad.setColorAt(1, fill_color)
        painter.fillPath(path, QBrush(grad))

        # Line
        line_pen = QPen(self._color, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(line_pen)
        px, py = to_xy(0, data[0])
        for i, v in enumerate(data[1:], 1):
            nx, ny = to_xy(i, v)
            painter.drawLine(px, py, nx, ny)
            px, py = nx, ny

        # Current value dot
        dot_pen = QPen(self._color, 3)
        painter.setPen(dot_pen)
        painter.setBrush(QBrush(self._color))
        painter.drawEllipse(px - 3, py - 3, 6, 6)

        painter.end()


class AlertOverlay(QWidget):
    """Full-screen pulsing alert banner."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setVisible(False)
        self._opacity = 0.0
        self._rising  = True

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._pulse)
        self._timer.start(30)

    def set_active(self, active: bool):
        self.setVisible(active)
        if active and not self._timer.isActive():
            self._timer.start(30)

    def _pulse(self):
        step = 0.04
        if self._rising:
            self._opacity = min(1.0, self._opacity + step)
            if self._opacity >= 1.0:
                self._rising = False
        else:
            self._opacity = max(0.0, self._opacity - step)
            if self._opacity <= 0.0:
                self._rising = True
        self.update()

    def paintEvent(self, event):
        if not self.isVisible():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        alpha = int(60 * self._opacity)
        painter.fillRect(self.rect(), QColor(255, 23, 68, alpha))

        painter.setPen(QPen(QColor(255, 23, 68, int(200 * self._opacity)), 3))
        f = QFont(FONT_SANS, 22, QFont.Bold)
        painter.setFont(f)
        painter.drawText(self.rect(), Qt.AlignTop | Qt.AlignHCenter,
                         "\n\n⚠  FATIGUE ALERT — PULL OVER  ⚠")
        painter.end()


# ── Main Window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    # Signal to safely update UI from pipeline thread
    update_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(DASHBOARD_TITLE)
        self.resize(DASHBOARD_WIDTH, DASHBOARD_HEIGHT)
        self._apply_global_style()
        self._build_ui()

        self.update_signal.connect(self._on_pipeline_output)

        # Log queue
        self._log_lines = []

        logger.info("Dashboard window created.")

    # ── Styling ───────────────────────────────────────────────────────────────

    def _apply_global_style(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background-color: {COLORS['bg']};
                color: {COLORS['text']};
                font-family: '{FONT_SANS}';
            }}
            QScrollBar:vertical {{
                background: {COLORS['panel']};
                width: 8px;
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical {{
                background: {COLORS['muted']};
                border-radius: 4px;
                min-height: 20px;
            }}
        """)

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(8)

        # ── Header bar ────────────────────────────────────────────────────────
        root.addWidget(self._build_header())

        # ── Main content row ──────────────────────────────────────────────────
        content = QHBoxLayout()
        content.setSpacing(8)

        # Left column: camera + gauge
        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(self._build_camera_panel(), stretch=3)
        left.addWidget(self._build_gauge_panel(),  stretch=2)
        content.addLayout(left, stretch=4)

        # Middle column: vitals + charts
        mid = QVBoxLayout()
        mid.setSpacing(8)
        mid.addWidget(self._build_vitals_panel(),  stretch=2)
        mid.addWidget(self._build_charts_panel(),  stretch=3)
        content.addLayout(mid, stretch=3)

        # Right column: pose + event log
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self._build_pose_panel(),  stretch=2)
        right.addWidget(self._build_log_panel(),   stretch=3)
        content.addLayout(right, stretch=3)

        root.addLayout(content, stretch=1)

        # ── Alert overlay (parented to central widget) ────────────────────────
        self._alert_overlay = AlertOverlay(central)
        self._alert_overlay.setGeometry(central.rect())

    # ── Sub-panels ────────────────────────────────────────────────────────────

    def _build_header(self) -> QWidget:
        frame = QFrame()
        frame.setFixedHeight(52)
        frame.setStyleSheet(f"""
            background: {COLORS['header']};
            border: 1px solid {COLORS['panel_border']};
            border-radius: 8px;
        """)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(16, 0, 16, 0)

        # Logo + title
        title_lbl = QLabel("🚗  DRIVER FATIGUE DETECTION SYSTEM")
        title_lbl.setStyleSheet(f"""
            color: {COLORS['accent']};
            font-size: 15px;
            font-weight: 700;
            letter-spacing: 2px;
        """)

        self._status_lbl = QLabel("INITIALISING …")
        self._status_lbl.setStyleSheet(f"""
            color: {COLORS['muted']};
            font-size: 11px;
        """)

        self._driver_lbl = QLabel("DRIVER: D01")
        self._driver_lbl.setStyleSheet(f"""
            color: {COLORS['muted']};
            font-size: 11px;
        """)

        self._time_lbl = QLabel()
        self._time_lbl.setStyleSheet(f"""
            color: {COLORS['muted']};
            font-family: '{FONT_MONO}';
            font-size: 12px;
        """)

        # Clock update
        clock = QTimer(self)
        clock.timeout.connect(self._update_clock)
        clock.start(1000)
        self._update_clock()

        self._cloud_lbl = QLabel("☁ OFFLINE")
        self._cloud_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")

        layout.addWidget(title_lbl)
        layout.addStretch()
        layout.addWidget(self._status_lbl)
        layout.addSpacing(20)
        layout.addWidget(self._driver_lbl)
        layout.addSpacing(20)
        layout.addWidget(self._cloud_lbl)
        layout.addSpacing(20)
        layout.addWidget(self._time_lbl)
        return frame

    def _build_camera_panel(self) -> SectionFrame:
        panel = SectionFrame("Live Feed")
        self._camera_lbl = QLabel()
        self._camera_lbl.setAlignment(Qt.AlignCenter)
        self._camera_lbl.setStyleSheet("background: #050810; border-radius: 4px;")
        self._camera_lbl.setMinimumSize(320, 240)
        panel.add(self._camera_lbl)

        # Warmup bar
        self._warmup_bar = QProgressBar()
        self._warmup_bar.setRange(0, 100)
        self._warmup_bar.setValue(0)
        self._warmup_bar.setFixedHeight(6)
        self._warmup_bar.setTextVisible(False)
        self._warmup_bar.setStyleSheet(f"""
            QProgressBar {{ background: {COLORS['panel_border']}; border-radius: 3px; }}
            QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 3px; }}
        """)
        panel.add(self._warmup_bar)

        self._warmup_lbl = QLabel("Warming up LSTM buffer …")
        self._warmup_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10px;")
        panel.add(self._warmup_lbl)
        return panel

    def _build_gauge_panel(self) -> SectionFrame:
        panel = SectionFrame("Fatigue Score")
        self._gauge = FatigueGauge()
        panel.add(self._gauge)

        # Status row
        row_layout = QHBoxLayout()
        self._fps_lbl = QLabel("FPS: —")
        self._fps_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10px;")
        self._face_lbl = QLabel("● FACE")
        self._face_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10px;")
        row_layout.addWidget(self._fps_lbl)
        row_layout.addStretch()
        row_layout.addWidget(self._face_lbl)
        panel.content_layout.addLayout(row_layout)
        return panel

    def _build_vitals_panel(self) -> SectionFrame:
        panel = SectionFrame("Vital Signs")
        grid = QGridLayout()
        grid.setSpacing(6)

        self._card_hr   = MetricCard("Heart Rate",  "BPM",  warn_above=95)
        self._card_hrv  = MetricCard("HRV",         "ms",   warn_below=25)
        self._card_spo2 = MetricCard("SpO₂",        "%",    warn_below=95)
        self._card_ear  = MetricCard("EAR",         "",     warn_below=0.22)
        self._card_blink = MetricCard("Blinks/min", "",     warn_above=28)
        self._card_nod  = MetricCard("Nods/min",    "",     warn_above=3)

        for i, card in enumerate([
            self._card_hr, self._card_hrv, self._card_spo2,
            self._card_ear, self._card_blink, self._card_nod
        ]):
            grid.addWidget(card, i // 2, i % 2)

        panel.content_layout.addLayout(grid)
        return panel

    def _build_charts_panel(self) -> SectionFrame:
        panel = SectionFrame("Time Series")
        self._chart_fatigue = MiniChart("Fatigue Score", COLORS["red"],
                                         0, 1, PLOT_HISTORY_LEN)
        self._chart_hr = MiniChart("Heart Rate (BPM)", COLORS["orange"],
                                    55, 105, PLOT_HISTORY_LEN)
        self._chart_hrv = MiniChart("HRV (ms)", COLORS["accent"],
                                     5, 80, PLOT_HISTORY_LEN)
        self._chart_ear = MiniChart("EAR", COLORS["green"],
                                     0.1, 0.45, PLOT_HISTORY_LEN)
        for chart in [self._chart_fatigue, self._chart_hr,
                      self._chart_hrv, self._chart_ear]:
            panel.add(chart)
        return panel

    def _build_pose_panel(self) -> SectionFrame:
        panel = SectionFrame("Head Pose")
        grid = QGridLayout()
        grid.setSpacing(6)

        self._card_pitch = MetricCard("Pitch", "°", warn_above=18)
        self._card_roll  = MetricCard("Roll",  "°", warn_above=12)
        self._card_yaw   = MetricCard("Yaw",   "°", warn_above=22)
        self._card_yawn  = MetricCard("Yawn",  "")
        self._card_mar   = MetricCard("MAR",   "", warn_above=0.6)

        for i, card in enumerate([
            self._card_pitch, self._card_roll, self._card_yaw,
            self._card_mar,   self._card_yawn,
        ]):
            grid.addWidget(card, i // 2, i % 2)

        panel.content_layout.addLayout(grid)
        return panel

    def _build_log_panel(self) -> SectionFrame:
        panel = SectionFrame("Event Log")
        self._log_widget = QTextEdit()
        self._log_widget.setReadOnly(True)
        self._log_widget.setStyleSheet(f"""
            QTextEdit {{
                background: {COLORS['bg']};
                color: {COLORS['text']};
                font-family: '{FONT_MONO}';
                font-size: 10px;
                border: none;
                border-radius: 4px;
            }}
        """)
        panel.add(self._log_widget)
        return panel

    # ── Data Update ───────────────────────────────────────────────────────────

    @pyqtSlot(object)
    def _on_pipeline_output(self, out):
        """Update all widgets from a PipelineOutput. Called on GUI thread."""
        try:
            self._update_camera(out)
            self._update_gauge(out)
            self._update_vitals(out)
            self._update_charts(out)
            self._update_pose(out)
            self._update_header(out)
            self._update_alert(out)
            self._maybe_log_event(out)
        except Exception as e:
            logger.debug("Dashboard update error: %s", e)

    def _update_camera(self, out):
        if out.frame is None:
            return
        import cv2
        frame = out.frame
        h, w, ch = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img)
        lbl = self._camera_lbl
        pix = pix.scaled(lbl.width(), lbl.height(),
                         Qt.KeepAspectRatio, Qt.SmoothTransformation)
        lbl.setPixmap(pix)

        # Warmup bar
        pct = int(out.warmup_ratio * 100)
        self._warmup_bar.setValue(pct)
        if pct >= 100:
            self._warmup_lbl.setText("LSTM ready — live prediction active")
            self._warmup_lbl.setStyleSheet(f"color: {COLORS['green']}; font-size: 10px;")
        else:
            self._warmup_lbl.setText(f"Buffering: {pct}%  —  LSTM warms up in {30 - int(30*out.warmup_ratio)} timesteps")

    def _update_gauge(self, out):
        self._gauge.set_score(out.fatigue_score)
        self._fps_lbl.setText(f"FPS: {out.fps:.1f}")
        if out.face_detected:
            self._face_lbl.setText("● FACE DETECTED")
            self._face_lbl.setStyleSheet(f"color: {COLORS['green']}; font-size: 10px;")
        else:
            self._face_lbl.setText("● NO FACE")
            self._face_lbl.setStyleSheet(f"color: {COLORS['red']}; font-size: 10px;")

    def _update_vitals(self, out):
        self._card_hr.set_value(out.heart_rate,  ".0f")
        self._card_hrv.set_value(out.hrv,        ".1f")
        self._card_spo2.set_value(out.spo2,      ".1f")
        self._card_ear.set_value(out.ear,        ".3f")
        self._card_blink.set_value(out.blink_rate, ".0f")
        self._card_nod.set_value(out.nod_count,  ".0f")

    def _update_charts(self, out):
        self._chart_fatigue.push(out.fatigue_score)
        self._chart_hr.push(out.heart_rate)
        self._chart_hrv.push(out.hrv)
        self._chart_ear.push(out.ear)

    def _update_pose(self, out):
        self._card_pitch.set_value(out.head_pitch, ".1f")
        self._card_roll.set_value(out.head_roll,   ".1f")
        self._card_yaw.set_value(out.head_yaw,     ".1f")
        self._card_mar.set_value(out.mar,          ".3f")
        self._card_yawn.set_value(1 if out.yawn_detected else 0, ".0f")

    def _update_header(self, out):
        label = FatiguePredictorHelper.score_to_label(out.fatigue_score)
        color = FatiguePredictorHelper.score_to_qcolor(out.fatigue_score).name()
        self._status_lbl.setText(f"● {label.upper()}")
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")

        cloud_txt  = "☁ LIVE" if out.firebase_ok else "☁ OFFLINE"
        cloud_col  = COLORS["green"] if out.firebase_ok else COLORS["muted"]
        self._cloud_lbl.setText(cloud_txt)
        self._cloud_lbl.setStyleSheet(f"color: {cloud_col}; font-size: 11px;")

    def _update_alert(self, out):
        self._alert_overlay.set_active(out.alert_active)

    def _maybe_log_event(self, out):
        """Append notable events to the event log."""
        now_str = time.strftime("%H:%M:%S")
        events  = []

        if out.alert_active:
            events.append((f"[{now_str}] 🔴 DANGER — score {out.fatigue_score:.2f}", COLORS["red"]))
        elif out.yawn_detected:
            events.append((f"[{now_str}] 🟡 Yawn detected (MAR {out.mar:.2f})", COLORS["yellow"]))
        elif out.nod_count > 3:
            events.append((f"[{now_str}] 🟠 Head nodding  (×{out.nod_count})", COLORS["orange"]))

        for text, color in events:
            self._log_widget.append(
                f'<span style="color:{color};">{text}</span>'
            )

    # ── Clock ─────────────────────────────────────────────────────────────────

    def _update_clock(self):
        self._time_lbl.setText(time.strftime("%Y-%m-%d  %H:%M:%S"))

    # ── Overlay resize ────────────────────────────────────────────────────────

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_alert_overlay"):
            self._alert_overlay.setGeometry(self.centralWidget().rect())
