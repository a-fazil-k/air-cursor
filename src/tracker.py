"""Background hand-tracking thread for touchless cursor, pinch-drag, scroll, and two-hand zoom."""

from __future__ import annotations

import logging
import math
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
from PyQt6.QtCore import QThread, pyqtSignal

from src.mouse_engine import VirtualMouse

logger = logging.getLogger(__name__)

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
)

WRIST = 0
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_PIP = 18
PINKY_TIP = 20


def ensure_hand_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    logger.info("Downloading MediaPipe hand_landmarker.task model to %s ...", model_path)
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    logger.info("Model downloaded successfully.")
    return model_path


def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_states(landmarks) -> Tuple[bool, bool, bool, bool]:
    """Return (index_open, middle_open, ring_open, pinky_open) using wrist-distance ratios."""
    wrist = landmarks[WRIST]
    pairs = (
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    )
    return tuple(_dist(landmarks[t], wrist) > _dist(landmarks[p], wrist) * 1.15 for t, p in pairs)


def pinch_ratios(landmarks) -> Tuple[float, float]:
    """Return scale-invariant (thumb-index ratio, thumb-middle ratio) normalized by palm size."""
    palm_scale = max(_dist(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)
    idx_ratio = _dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm_scale
    mid_ratio = _dist(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]) / palm_scale
    return idx_ratio, mid_ratio


class AirCursorTracker(QThread):
    """QThread translating MediaPipe hand landmarks into low-latency virtual mouse events."""

    mode_changed = pyqtSignal(str, str)  # (mode_id, human_label)
    error_occurred = pyqtSignal(str)

    MODE_IDLE = "idle"
    MODE_CURSOR = "cursor"
    MODE_DRAG = "drag"
    MODE_RIGHT_CLICK = "right_click"
    MODE_SCROLL = "scroll"
    MODE_ZOOM = "zoom"
    MODE_PAUSED = "paused"

    MODE_LABELS = {
        MODE_IDLE: "El Bekleniyor",
        MODE_CURSOR: "🎯 İmleç Aktif",
        MODE_DRAG: "🖱 Sol Tık / Sürükle",
        MODE_RIGHT_CLICK: "🖱 Sağ Tık",
        MODE_SCROLL: "📜 Sayfa Kaydırma",
        MODE_ZOOM: "🔍 Pinch-to-Zoom",
        MODE_PAUSED: "⏸ Duraklatıldı (Yumruk)",
    }

    def __init__(
        self,
        mouse: VirtualMouse,
        camera_index: int = 0,
        sensitivity: float = 2.4,
        screen_width: int = 1920,
        screen_height: int = 1080,
        pinch_close_ratio: float = 0.36,
        pinch_open_ratio: float = 0.48,
        scroll_step: float = 0.025,
        zoom_step: float = 0.035,
        deadzone: float = 0.0025,
        model_path: Optional[Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.mouse = mouse
        self.camera_index = camera_index
        self.sensitivity = sensitivity
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.pinch_close_ratio = pinch_close_ratio
        self.pinch_open_ratio = pinch_open_ratio
        self.scroll_step = scroll_step
        self.zoom_step = zoom_step
        self.deadzone = deadzone
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

        self._running = False
        self._mode = self.MODE_IDLE
        self._left_pinched = False
        self._right_click_cooldown_until = 0.0

        # Smooth pointer tracking state
        self._smooth_pos: Optional[Tuple[float, float]] = None
        self._prev_smooth: Optional[Tuple[float, float]] = None
        self._rem_x = 0.0
        self._rem_y = 0.0

        # Scroll & zoom accumulators
        self._scroll_ref_y: Optional[float] = None
        self._zoom_ref_dist: Optional[float] = None

    def _set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self._mode = mode
            self.mode_changed.emit(mode, self.MODE_LABELS.get(mode, mode))

    def _reset_pointer_anchor(self) -> None:
        self._smooth_pos = None
        self._prev_smooth = None
        self._rem_x = 0.0
        self._rem_y = 0.0

    def _release_drag_if_needed(self) -> None:
        if self._left_pinched:
            self._left_pinched = False
            self.mouse.set_left_button(False)

    def _apply_cursor_move(self, raw_x: float, raw_y: float) -> None:
        """Adaptive smoothing (steady on tiny motion, fast on broad sweeps) -> relative mouse move."""
        if self._smooth_pos is None:
            self._smooth_pos = (raw_x, raw_y)
            self._prev_smooth = (raw_x, raw_y)
            return

        px, py = self._smooth_pos
        raw_delta = math.hypot(raw_x - px, raw_y - py)

        # Tiny jitter stays inside deadzone for rock-solid clicking
        if raw_delta < self.deadzone:
            return

        # Adaptive alpha: low alpha when hovering precisely, higher alpha when sweeping fast
        alpha = min(0.70, max(0.22, raw_delta * 10.0))
        sx = px + alpha * (raw_x - px)
        sy = py + alpha * (raw_y - py)
        self._smooth_pos = (sx, sy)

        assert self._prev_smooth is not None
        dx_norm = sx - self._prev_smooth[0]
        dy_norm = sy - self._prev_smooth[1]
        self._prev_smooth = (sx, sy)

        # Subtle acceleration curve for fast sweeps across wide monitors
        speed_boost = 1.0 + min(0.85, math.hypot(dx_norm, dy_norm) * 18.0)
        fx = dx_norm * self.screen_width * self.sensitivity * speed_boost + self._rem_x
        fy = dy_norm * self.screen_height * self.sensitivity * speed_boost + self._rem_y

        ix = int(round(fx))
        iy = int(round(fy))
        self._rem_x = fx - ix
        self._rem_y = fy - iy

        if ix != 0 or iy != 0:
            self.mouse.move(ix, iy)

    def process_hands(self, hands: List[object], now: Optional[float] = None) -> None:
        """Advance the AirCursor state machine for 0, 1, or 2 detected hands."""
        ts = now if now is not None else time.monotonic()

        if not hands:
            self._release_drag_if_needed()
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._zoom_ref_dist = None
            self._set_mode(self.MODE_IDLE)
            return

        # Two-hand Pinch-to-Zoom when both hands are pinched simultaneously
        if len(hands) >= 2:
            r1, _ = pinch_ratios(hands[0])
            r2, _ = pinch_ratios(hands[1])
            both_pinched = r1 < self.pinch_open_ratio and r2 < self.pinch_open_ratio
            if both_pinched and (
                self._mode == self.MODE_ZOOM
                or (r1 < self.pinch_close_ratio and r2 < self.pinch_close_ratio)
            ):
                self._release_drag_if_needed()
                self._reset_pointer_anchor()
                self._scroll_ref_y = None
                self._set_mode(self.MODE_ZOOM)

                p1 = hands[0][INDEX_TIP]
                p2 = hands[1][INDEX_TIP]
                cur_dist = _dist(p1, p2)
                if self._zoom_ref_dist is None:
                    self._zoom_ref_dist = cur_dist
                    return

                diff = cur_dist - self._zoom_ref_dist
                if abs(diff) >= self.zoom_step:
                    steps = int(diff / self.zoom_step)
                    if steps != 0:
                        self.mouse.zoom(steps)
                        self._zoom_ref_dist += steps * self.zoom_step
                return

        self._zoom_ref_dist = None
        lm = hands[0]
        idx_open, mid_open, ring_open, pinky_open = finger_states(lm)
        open_count = int(idx_open) + int(mid_open) + int(ring_open) + int(pinky_open)
        idx_pinch, mid_pinch = pinch_ratios(lm)

        # Hysteresis for left pinch (click / drag)
        if self._left_pinched:
            if idx_pinch > self.pinch_open_ratio:
                self._left_pinched = False
                self.mouse.set_left_button(False)
        else:
            # Enter left pinch only if not a closed fist and thumb is closer to index than middle
            if idx_pinch < self.pinch_close_ratio and idx_pinch <= mid_pinch and open_count >= 1:
                self._left_pinched = True
                self.mouse.set_left_button(True)

        if self._left_pinched:
            self._scroll_ref_y = None
            self._set_mode(self.MODE_DRAG)
            # Track midpoint of thumb & index tip while dragging for rock-steady grip
            cx = (lm[THUMB_TIP].x + lm[INDEX_TIP].x) * 0.5
            cy = (lm[THUMB_TIP].y + lm[INDEX_TIP].y) * 0.5
            self._apply_cursor_move(cx, cy)
            return

        # Closed fist -> Pause / clutch (lets you reposition your hand freely)
        if open_count == 0:
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._set_mode(self.MODE_PAUSED)
            return

        # Middle-finger pinch -> Right click
        if mid_pinch < self.pinch_close_ratio and idx_open and ts >= self._right_click_cooldown_until:
            self._scroll_ref_y = None
            self._right_click_cooldown_until = ts + 0.45
            self._set_mode(self.MODE_RIGHT_CLICK)
            self.mouse.right_click()
            return

        # Two-finger peace pose (Index + Middle open, Ring + Pinky closed) -> Smooth Scroll
        if idx_open and mid_open and not ring_open and not pinky_open:
            self._reset_pointer_anchor()
            self._set_mode(self.MODE_SCROLL)
            mid_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) * 0.5
            if self._scroll_ref_y is None:
                self._scroll_ref_y = mid_y
                return
            dy = self._scroll_ref_y - mid_y  # Hand up -> positive wheel (scroll up)
            if abs(dy) >= self.scroll_step:
                steps = int(dy / self.scroll_step)
                if steps != 0:
                    self.mouse.scroll(steps)
                    self._scroll_ref_y -= steps * self.scroll_step
            return

        # Default active pose (1 finger pointing or open hand) -> Precision cursor glide
        self._scroll_ref_y = None
        if ts >= self._right_click_cooldown_until - 0.15:
            self._set_mode(self.MODE_CURSOR)
        self._apply_cursor_move(lm[INDEX_TIP].x, lm[INDEX_TIP].y)

    def _create_detector(self):
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.65,
            )
            return ("solutions", hands)

        from mediapipe.tasks.python import BaseOptions, vision

        model_file = ensure_hand_landmarker_model(self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        return ("tasks", vision.HandLandmarker.create_from_options(options))

    def run(self) -> None:
        self._running = True
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error_occurred.emit(
                f"Failed to open camera at index {self.camera_index}. "
                "Check camera connection or update 'camera_index' in config.json."
            )
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        detector = None
        try:
            backend, detector = self._create_detector()
            last_ts_ms = -1

            while self._running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.015)
                    continue

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                detected: List[object] = []
                if backend == "solutions":
                    rgb_frame.flags.writeable = False
                    results = detector.process(rgb_frame)
                    if results.multi_hand_landmarks:
                        detected = [h.landmark for h in results.multi_hand_landmarks]
                else:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    ts_ms = int(time.monotonic() * 1000)
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                    last_ts_ms = ts_ms
                    results = detector.detect_for_video(mp_image, ts_ms)
                    if results.hand_landmarks:
                        detected = list(results.hand_landmarks)

                self.process_hands(detected)
        except Exception as exc:
            self.error_occurred.emit(f"AirCursorTracker runtime error: {exc}")
        finally:
            self._release_drag_if_needed()
            if detector is not None:
                detector.close()
            cap.release()
            self._running = False

    def stop(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(2000)
