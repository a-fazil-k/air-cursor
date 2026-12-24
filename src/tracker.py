"""Background hand-tracking thread for gun-gesture cursor, thumb-trigger click/drag, peace scroll, and dual-L zoom."""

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
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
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


def _palm_scale(landmarks) -> float:
    return max(_dist(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)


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


def index_middle_spread(landmarks) -> float:
    """Normalized distance between index tip and middle tip (small = together/gun, large = peace V)."""
    return _dist(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / _palm_scale(landmarks)


def thumb_to_barrel_metrics(landmarks) -> Tuple[float, float]:
    """Return (min_dist_ratio, angle_deg) between thumb and the index finger barrel.

    - Gun L-pose (thumb perpendicular/raised): large distance (> 0.36) & wide angle (~50..125 deg)
    - Scoped gun (thumb parallel/pressed onto index): small distance (< 0.30) & narrow angle (< 36 deg)
    """
    scale = _palm_scale(landmarks)
    thumb_tip = landmarks[THUMB_TIP]
    thumb_mcp = landmarks[THUMB_MCP]
    idx_mcp = landmarks[INDEX_MCP]
    idx_pip = landmarks[INDEX_PIP]
    idx_dip = landmarks[INDEX_DIP]
    idx_tip = landmarks[INDEX_TIP]

    min_dist = min(
        _dist(thumb_tip, idx_mcp),
        _dist(thumb_tip, idx_pip),
        _dist(thumb_tip, idx_dip),
    ) / scale

    vt_x = thumb_tip.x - thumb_mcp.x
    vt_y = thumb_tip.y - thumb_mcp.y
    vi_x = idx_tip.x - idx_mcp.x
    vi_y = idx_tip.y - idx_mcp.y
    lt = math.hypot(vt_x, vt_y)
    li = math.hypot(vi_x, vi_y)
    if lt < 1e-4 or li < 1e-4:
        angle_deg = 0.0
    else:
        cos_a = max(-1.0, min(1.0, (vt_x * vi_x + vt_y * vi_y) / (lt * li)))
        angle_deg = math.degrees(math.acos(cos_a))
    return min_dist, angle_deg


def is_gun_l_hand(landmarks, together_threshold: float = 0.36) -> bool:
    """Return True if the hand forms the Gun L-shape (index+middle open & together, thumb perpendicular)."""
    idx_open, mid_open, ring_open, pinky_open = finger_states(landmarks)
    if not (idx_open and mid_open and not ring_open and not pinky_open):
        return False
    if index_middle_spread(landmarks) > together_threshold:
        return False
    t_dist, t_angle = thumb_to_barrel_metrics(landmarks)
    return t_dist >= 0.32 and 38.0 <= t_angle <= 145.0


def thumbs_facing_each_other(lm_a, lm_b) -> bool:
    """Return True when the two hands' thumbs point inward toward one another."""
    tip_dist = _dist(lm_a[THUMB_TIP], lm_b[THUMB_TIP])
    mcp_dist = _dist(lm_a[THUMB_MCP], lm_b[THUMB_MCP])
    return tip_dist < mcp_dist


class AirCursorTracker(QThread):
    """QThread translating Gun/Scoped-Gun/Peace/Fist/Dual-L gestures into virtual mouse events."""

    mode_changed = pyqtSignal(str, str)  # (mode_id, human_label)
    error_occurred = pyqtSignal(str)

    MODE_IDLE = "idle"
    MODE_CURSOR = "cursor"
    MODE_DRAG = "drag"
    MODE_SCROLL = "scroll"
    MODE_ZOOM = "zoom"
    MODE_PAUSED = "paused"

    MODE_LABELS = {
        MODE_IDLE: "El Bekleniyor",
        MODE_CURSOR: "🔫 İmleç (Silah L)",
        MODE_DRAG: "🔭 Tıklama / Sürükle",
        MODE_SCROLL: "✌️ Sayfa Kaydırma",
        MODE_ZOOM: "🔍 Zoom (Çift L)",
        MODE_PAUSED: "✊ Yeniden Konumlandırma",
    }

    def __init__(
        self,
        mouse: VirtualMouse,
        camera_index: int = 0,
        sensitivity: float = 2.4,
        screen_width: int = 1920,
        screen_height: int = 1080,
        fingers_together_ratio: float = 0.35,
        peace_spread_ratio: float = 0.40,
        thumb_click_dist: float = 0.30,
        thumb_release_dist: float = 0.38,
        thumb_parallel_angle: float = 36.0,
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
        self.fingers_together_ratio = fingers_together_ratio
        self.peace_spread_ratio = peace_spread_ratio
        self.thumb_click_dist = thumb_click_dist
        self.thumb_release_dist = thumb_release_dist
        self.thumb_parallel_angle = thumb_parallel_angle
        self.scroll_step = scroll_step
        self.zoom_step = zoom_step
        self.deadzone = deadzone
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

        self._running = False
        self._mode = self.MODE_IDLE
        self._left_down = False
        self._in_scroll_pose = False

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
            logger.info("Mode -> %s", self.MODE_LABELS.get(mode, mode))
            self.mode_changed.emit(mode, self.MODE_LABELS.get(mode, mode))

    def _reset_pointer_anchor(self) -> None:
        self._smooth_pos = None
        self._prev_smooth = None
        self._rem_x = 0.0
        self._rem_y = 0.0

    def _release_click_if_needed(self) -> None:
        if self._left_down:
            self._left_down = False
            self.mouse.set_left_button(False)

    def _apply_cursor_move(self, raw_x: float, raw_y: float) -> None:
        """Adaptive smoothing (steady for tiny targets, fast for wide sweeps) -> relative mouse move."""
        if self._smooth_pos is None:
            self._smooth_pos = (raw_x, raw_y)
            self._prev_smooth = (raw_x, raw_y)
            return

        px, py = self._smooth_pos
        raw_delta = math.hypot(raw_x - px, raw_y - py)

        if raw_delta < self.deadzone:
            return

        alpha = min(0.70, max(0.22, raw_delta * 10.0))
        sx = px + alpha * (raw_x - px)
        sy = py + alpha * (raw_y - py)
        self._smooth_pos = (sx, sy)

        assert self._prev_smooth is not None
        dx_norm = sx - self._prev_smooth[0]
        dy_norm = sy - self._prev_smooth[1]
        self._prev_smooth = (sx, sy)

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
        """Advance the Air Cursor state machine for 0, 1, or 2 detected hands."""
        del now

        if not hands:
            self._release_click_if_needed()
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._zoom_ref_dist = None
            self._in_scroll_pose = False
            self._set_mode(self.MODE_IDLE)
            return

        # 1. Two-hand Dual-L Gun Zoom (both hands in gun-L with thumbs facing each other)
        if len(hands) >= 2:
            h0, h1 = hands[0], hands[1]
            if (
                is_gun_l_hand(h0, self.fingers_together_ratio + 0.04)
                and is_gun_l_hand(h1, self.fingers_together_ratio + 0.04)
                and thumbs_facing_each_other(h0, h1)
            ):
                self._release_click_if_needed()
                self._reset_pointer_anchor()
                self._scroll_ref_y = None
                self._in_scroll_pose = False
                self._set_mode(self.MODE_ZOOM)

                cur_dist = _dist(h0[MIDDLE_MCP], h1[MIDDLE_MCP])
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

        # 2. Fist (0 fingers open) -> Pause / Reposition hand freely
        if open_count == 0:
            self._release_click_if_needed()
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._in_scroll_pose = False
            self._set_mode(self.MODE_PAUSED)
            return

        # 3. Two-finger poses (Index + Middle open, Ring + Pinky closed)
        if idx_open and mid_open and not ring_open and not pinky_open:
            spread = index_middle_spread(lm)

            # Hysteresis between Gun (fingers together) and Peace V (fingers spread)
            if self._in_scroll_pose:
                if spread < self.fingers_together_ratio:
                    self._in_scroll_pose = False
            else:
                if spread > self.peace_spread_ratio and not self._left_down:
                    self._in_scroll_pose = True

            # 3a. Peace sign (V) -> Smooth Vertical Scroll
            if self._in_scroll_pose:
                self._release_click_if_needed()
                self._reset_pointer_anchor()
                self._set_mode(self.MODE_SCROLL)

                mid_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) * 0.5
                if self._scroll_ref_y is None:
                    self._scroll_ref_y = mid_y
                    return
                dy = self._scroll_ref_y - mid_y  # Move hand up -> scroll up
                if abs(dy) >= self.scroll_step:
                    steps = int(dy / self.scroll_step)
                    if steps != 0:
                        self.mouse.scroll(steps)
                        self._scroll_ref_y -= steps * self.scroll_step
                return

            # 3b. Gun barrel (Index + Middle together):
            #     Thumb perpendicular (L) -> Cursor glide
            #     Thumb parallel/pressed onto index (scoped gun) -> Left click / drag
            self._scroll_ref_y = None
            t_dist, t_angle = thumb_to_barrel_metrics(lm)

            if self._left_down:
                # Release when thumb lifts clearly back into L-pose
                if t_dist > self.thumb_release_dist and t_angle > self.thumb_parallel_angle + 6.0:
                    self._left_down = False
                    self.mouse.set_left_button(False)
            else:
                # Engage click when thumb folds parallel & close to index finger
                if t_dist < self.thumb_click_dist or (
                    t_dist < self.thumb_release_dist and t_angle < self.thumb_parallel_angle
                ):
                    self._left_down = True
                    self.mouse.set_left_button(True)

            self._set_mode(self.MODE_DRAG if self._left_down else self.MODE_CURSOR)

            # Track midpoint of the two pressed-together fingertips -> zero cursor jump on thumb click!
            aim_x = (lm[INDEX_TIP].x + lm[MIDDLE_TIP].x) * 0.5
            aim_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) * 0.5
            self._apply_cursor_move(aim_x, aim_y)
            return

        # Any other hand pose (e.g. open palm) -> hold steady without unintended clicks
        self._release_click_if_needed()
        self._reset_pointer_anchor()
        self._scroll_ref_y = None
        self._in_scroll_pose = False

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
            self._release_click_if_needed()
            if detector is not None:
                detector.close()
            cap.release()
            self._running = False

    def stop(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(2000)
