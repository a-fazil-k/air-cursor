"""Compact translucent bottom-edge HUD showing live AirCursor Pinch mode."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSlot
from PyQt6.QtGui import QBrush, QColor, QFont, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import QWidget


COLOR_BG = QColor(18, 18, 24, 222)
COLOR_TEXT = QColor(236, 240, 248, 245)

MODE_ACCENTS = {
    "idle": QColor(90, 96, 118, 190),
    "cursor": QColor("#00D4FF"),
    "drag": QColor("#00FF88"),
    "right_click": QColor("#FF6B9D"),
    "scroll": QColor("#FFB800"),
    "zoom": QColor("#B975FF"),
    "paused": QColor(148, 154, 174, 210),
}


class CursorHUD(QWidget):
    """Frameless, click-through compact status pill pinned near the bottom-center of the screen."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mode = "idle"
        self._label = "AirCursor Hazır"

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(270, 46)
        self._position_bottom_center()

    def _position_bottom_center(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 18
        self.move(x, y)

    @pyqtSlot(str, str)
    def set_mode(self, mode: str, label: str) -> None:
        self._mode = mode
        self._label = label
        if mode == "idle":
            self.hide()
            return
        self._position_bottom_center()
        if not self.isVisible():
            self.show()
            self.raise_()
        self.update()

    @pyqtSlot()
    def close_hud(self) -> None:
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        accent = MODE_ACCENTS.get(self._mode, QColor("#00D4FF"))
        rect = QRectF(4.0, 4.0, self.width() - 8.0, self.height() - 8.0)

        painter.setBrush(QBrush(COLOR_BG))
        painter.setPen(QPen(accent, 1.8))
        painter.drawRoundedRect(rect, 14.0, 14.0)

        # Status dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(accent))
        painter.drawEllipse(QRectF(18.0, (self.height() - 10.0) / 2.0, 10.0, 10.0))

        painter.setFont(QFont("Sans Serif", 9, QFont.Weight.DemiBold))
        painter.setPen(COLOR_TEXT)
        painter.drawText(
            QRectF(36.0, 4.0, self.width() - 48.0, self.height() - 8.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._label,
        )
        painter.end()
