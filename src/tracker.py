"""Two-hand split-control tracker for Air Cursor.

- Right Hand (Movement):
    * Index + Middle together -> smooth cursor glide
    * Peace sign (V spread)   -> vertical scroll
    * Fist                    -> pause / reposition hand
- Left Hand (Buttons — zero cursor shake!):
    * 1 finger (Index)        -> Left Click (single)
    * 2 fingers (Peace V)     -> Double Click (open apps/folders)
    * 3 fingers               -> Right Click
    * 4 fingers open          -> Hold Left Button (Drag & Drop with Right Hand)
    * Fist / out of frame     -> Neutral (release drag)
- Both Hands Together:
    * Dual Gun-L with thumbs facing each other -> Ctrl+Wheel Zoom In / Out
"""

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
    """Normalized distance between index tip and middle tip (small = together, large = V)."""
    return _dist(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / _palm_scale(landmarks)


def thumb_to_barrel_metrics(landmarks) -> Tuple[float, float]:
    """Return (min_dist_ratio, angle_deg) between thumb and index finger."""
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


def is_gun_l_hand(landmarks, together_threshold: float = 0.38) -> bool:
    """Return True if the hand forms a Gun-L shape (index+middle together, thumb perpendicular)."""
    idx_open, mid_open, ring_open, pinky_open = finger_states(landmarks)
    if not (idx_open and mid_open and not ring_open and not pinky_open):
        return False
    if index_middle_spread(landmarks) > together_threshold:
        return False
    t_dist, t_angle = thumb_to_barrel_metrics(landmarks)
    return t_dist >= 0.30 and 35.0 <= t_angle <= 150.0


def thumbs_facing_each_other(lm_a, lm_b) -> bool:
    """Return True when the two hands' thumbs point inward toward each other."""
    return _dist(lm_a[THUMB_TIP], lm_b[THUMB_TIP]) < _dist(lm_a[THUMB_MCP], lm_b[THUMB_MCP])


def normalize_handedness(raw_label: Optional[str], backend: str, swap: bool = False) -> str:
    """Map MediaPipe handedness label to the user's real hand ('left' or 'right') on mirrored video."""
    label = (raw_label or "right").strip().lower()
    if backend == "tasks":
        hand = "left" if label == "right" else "right"
    else:
        hand = "left" if label == "left" else "right"
    if swap:
        hand = "right" if hand == "left" else "left"
    return hand


def classify_left_button(landmarks, peace_spread: float = 0.36) -> str:
    """Classify Left Hand button gesture: 'neutral', 'click', 'double_click', 'right_click', or 'drag'."""
    idx_open, mid_open, ring_open, pinky_open = finger_states(landmarks)
    open_count = int(idx_open) + int(mid_open) + int(ring_open) + int(pinky_open)

    if open_count == 0:
        return "neutral"
    if open_count == 4:
        return "drag"
    if idx_open and mid_open and ring_open and not pinky_open:
        return "right_click"
    if idx_open and mid_open and not ring_open and not pinky_open:
        # Peace V (fingers spread) = double_click (kept distinct from Gun-L zoom)
        if index_middle_spread(landmarks) >= peace_spread:
            return "double_click"
        return "neutral"
    if idx_open and not mid_open and not ring_open and not pinky_open:
        return "click"
    return "neutral"


class AirCursorTracker(QThread):
    """QThread running the two-hand split-control Air Cursor state machine."""

    mode_changed = pyqtSignal(str, str)
    error_occurred = pyqtSignal(str)

    MODE_IDLE = "idle"
    MODE_CURSOR = "cursor"
    MODE_DRAG = "drag"
    MODE_CLICK = "click"
    MODE_DOUBLE_CLICK = "double_click"
    MODE_RIGHT_CLICK = "right_click"
    MODE_SCROLL = "scroll"
    MODE_ZOOM = "zoom"
    MODE_PAUSED = "paused"

    MODE_LABELS = {
        MODE_IDLE: "El Bekleniyor",
        MODE_CURSOR: "🔫 Sağ El: İmleç",
        MODE_DRAG: "🖐 Sol El: Sürükle-Bırak",
        MODE_CLICK: "☝️ Sol El: Sol Tık",
        MODE_DOUBLE_CLICK: "✌️ Sol El: Çift Tık",
        MODE_RIGHT_CLICK: "🤟 Sol El: Sağ Tık",
        MODE_SCROLL: "✌️ Sağ El: Kaydırma",
        MODE_ZOOM: "🔍 Çift L: Zoom",
        MODE_PAUSED: "✊ Sağ El: Yeniden Konumlandır",
    }

    def __init__(
        self,
        mouse: VirtualMouse,
        camera_index: int = 0,
        sensitivity: float = 2.4,
        screen_width: int = 1920,
        screen_height: int = 1080,
        swap_handedness: bool = False,
        fingers_together_ratio: float = 0.36,
        peace_spread_ratio: float = 0.40,
        button_hold_time: float = 0.11,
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
        self.swap_handedness = swap_handedness
        self.fingers_together_ratio = fingers_together_ratio
        self.peace_spread_ratio = peace_spread_ratio
        self.button_hold_time = button_hold_time
        self.scroll_step = scroll_step
        self.zoom_step = zoom_step
        self.deadzone = deadzone
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

        self._running = False
        self._mode = self.MODE_IDLE

        # Right-hand pointer & scroll state
        self._in_scroll_pose = False
        self._smooth_pos: Optional[Tuple[float, float]] = None
        self._prev_smooth: Optional[Tuple[float, float]] = None
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._scroll_ref_y: Optional[float] = None
        self._click_freeze_until: float = 0.0

        # Left-hand button state (debounced + edge-triggered)
        self._left_pending_gesture: str = "neutral"
        self._left_pending_since: float = 0.0
        self._left_fired_gesture: str = "neutral"
        self._left_drag_active: bool = False
        self._left_missing_frames: int = 0

        # Dual-hand zoom state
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

    def _release_drag(self) -> None:
        if self._left_drag_active:
            self._left_drag_active = False
            self.mouse.set_left_button(False)
            logger.info("Drag released")

    def _reset_left_buttons(self) -> None:
        self._release_drag()
        self._left_pending_gesture = "neutral"
        self._left_fired_gesture = "neutral"
        self._left_missing_frames = 0

    def _apply_cursor_move(self, raw_x: float, raw_y: float, now: float) -> None:
        """Adaptive smoothing (steady for tiny targets, fast for wide sweeps) -> relative mouse move."""
        if now < self._click_freeze_until:
            # Keep anchor synced without emitting jitter during click moment
            self._smooth_pos = (raw_x, raw_y)
            self._prev_smooth = (raw_x, raw_y)
            return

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

    def _process_left_hand(self, left_lm, now: float) -> None:
        """Handle Left Hand discrete buttons (1=Click, 2V=DoubleClick, 3=RightClick) and 4=Drag."""
        if left_lm is None:
            self._left_missing_frames += 1
            if self._left_missing_frames >= 4:
                self._reset_left_buttons()
            return

        self._left_missing_frames = 0
        gesture = classify_left_button(left_lm, peace_spread=self.peace_spread_ratio - 0.04)

        # While dragging (4 fingers held open), stay locked until user closes hand to fist (<=1 open)
        if self._left_drag_active:
            open_cnt = sum(int(v) for v in finger_states(left_lm))
            if open_cnt <= 1:
                self._release_drag()
                self._left_pending_gesture = "neutral"
                self._left_fired_gesture = "neutral"
            return

        if gesture == "neutral":
            self._left_pending_gesture = "neutral"
            self._left_fired_gesture = "neutral"
            return

        # Debounce transitions (prevents firing 1/2/3 when opening smoothly from 0 -> 4 fingers!)
        if gesture != self._left_pending_gesture:
            self._left_pending_gesture = gesture
            self._left_pending_since = now
            return

        if gesture == self._left_fired_gesture:
            return

        if (now - self._left_pending_since) < self.button_hold_time:
            return

        # Gesture held stably -> fire!
        self._left_fired_gesture = gesture
        if gesture == "click":
            self._click_freeze_until = now + 0.10
            self.mouse.left_click()
            self._set_mode(self.MODE_CLICK)
            logger.info("Action: Left Click (1 finger)")
        elif gesture == "double_click":
            self._click_freeze_until = now + 0.14
            self.mouse.double_click()
            self._set_mode(self.MODE_DOUBLE_CLICK)
            logger.info("Action: Double Click (2 fingers V)")
        elif gesture == "right_click":
            self._click_freeze_until = now + 0.10
            self.mouse.right_click()
            self._set_mode(self.MODE_RIGHT_CLICK)
            logger.info("Action: Right Click (3 fingers)")
        elif gesture == "drag":
            self._left_drag_active = True
            self.mouse.set_left_button(True)
            self._set_mode(self.MODE_DRAG)
            logger.info("Action: Drag started (4 fingers open)")

    def _process_right_hand(self, right_lm, now: float) -> None:
        """Handle Right Hand pure movement: cursor glide, peace scroll, and fist reposition."""
        if right_lm is None:
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._in_scroll_pose = False
            if not self._left_drag_active:
                self._set_mode(self.MODE_IDLE)
            return

        idx_open, mid_open, ring_open, pinky_open = finger_states(right_lm)
        open_count = int(idx_open) + int(mid_open) + int(ring_open) + int(pinky_open)

        # Fist -> Pause / reposition hand cleanly
        if open_count == 0:
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._in_scroll_pose = False
            if not self._left_drag_active:
                self._set_mode(self.MODE_PAUSED)
            return

        # Two-finger poses (Index + Middle open, Ring + Pinky closed)
        if idx_open and mid_open and not ring_open and not pinky_open:
            spread = index_middle_spread(right_lm)

            if self._in_scroll_pose:
                if spread < self.fingers_together_ratio:
                    self._in_scroll_pose = False
            else:
                if spread > self.peace_spread_ratio and not self._left_drag_active:
                    self._in_scroll_pose = True

            if self._in_scroll_pose:
                self._reset_pointer_anchor()
                self._set_mode(self.MODE_SCROLL)
                mid_y = (right_lm[INDEX_TIP].y + right_lm[MIDDLE_TIP].y) * 0.5
                if self._scroll_ref_y is None:
                    self._scroll_ref_y = mid_y
                    return
                dy = self._scroll_ref_y - mid_y
                if abs(dy) >= self.scroll_step:
                    steps = int(dy / self.scroll_step)
                    if steps != 0:
                        self.mouse.scroll(steps)
                        self._scroll_ref_y -= steps * self.scroll_step
                return

            # Pure Cursor Glide (Index + Middle together — thumb completely free!)
            self._scroll_ref_y = None
            if self._left_drag_active:
                self._set_mode(self.MODE_DRAG)
            elif now >= self._click_freeze_until:
                self._set_mode(self.MODE_CURSOR)

            aim_x = (right_lm[INDEX_TIP].x + right_lm[MIDDLE_TIP].x) * 0.5
            aim_y = (right_lm[INDEX_TIP].y + right_lm[MIDDLE_TIP].y) * 0.5
            self._apply_cursor_move(aim_x, aim_y, now)
            return

        # Ignore other transient right-hand poses without jumping
        self._reset_pointer_anchor()
        self._scroll_ref_y = None
        self._in_scroll_pose = False

    def process_frame_hands(
        self,
        hands: List[Tuple[str, object]],
        now: Optional[float] = None,
    ) -> None:
        """Advance the split-control state machine for detected (side, landmarks) pairs."""
        ts = now if now is not None else time.monotonic()

        left_lm = None
        right_lm = None
        for side, lm in hands:
            if side == "left" and left_lm is None:
                left_lm = lm
            elif side == "right" and right_lm is None:
                right_lm = lm

        if left_lm is None and right_lm is None:
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._zoom_ref_dist = None
            self._in_scroll_pose = False
            self._process_left_hand(None, ts)
            self._set_mode(self.MODE_IDLE)
            return

        # Dual-hand Zoom: both hands in Gun-L pose with thumbs facing each other
        if (
            left_lm is not None
            and right_lm is not None
            and is_gun_l_hand(left_lm, self.fingers_together_ratio + 0.04)
            and is_gun_l_hand(right_lm, self.fingers_together_ratio + 0.04)
            and thumbs_facing_each_other(left_lm, right_lm)
        ):
            self._reset_left_buttons()
            self._reset_pointer_anchor()
            self._scroll_ref_y = None
            self._in_scroll_pose = False
            self._set_mode(self.MODE_ZOOM)

            cur_dist = _dist(left_lm[MIDDLE_MCP], right_lm[MIDDLE_MCP])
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
        # Process Left Hand buttons first (sets click-freeze / drag state), then Right Hand movement
        self._process_left_hand(left_lm, ts)
        self._process_right_hand(right_lm, ts)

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

                detected: List[Tuple[str, object]] = []
                if backend == "solutions":
                    rgb_frame.flags.writeable = False
                    results = detector.process(rgb_frame)
                    if results.multi_hand_landmarks:
                        for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                            raw_label = None
                            if results.multi_handedness and idx < len(results.multi_handedness):
                                raw_label = results.multi_handedness[idx].classification[0].label
                            side = normalize_handedness(
                                raw_label, backend="solutions", swap=self.swap_handedness
                            )
                            detected.append((side, hand_lm.landmark))
                else:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    ts_ms = int(time.monotonic() * 1000)
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                    last_ts_ms = ts_ms
                    results = detector.detect_for_video(mp_image, ts_ms)
                    if results.hand_landmarks:
                        for idx, hand_lm in enumerate(results.hand_landmarks):
                            raw_label = None
                            if results.handedness and idx < len(results.handedness) and results.handedness[idx]:
                                raw_label = results.handedness[idx][0].category_name
                            side = normalize_handedness(
                                raw_label, backend="tasks", swap=self.swap_handedness
                            )
                            detected.append((side, hand_lm))

                self.process_frame_hands(detected)
        except Exception as exc:
            self.error_occurred.emit(f"AirCursorTracker runtime error: {exc}")
        finally:
            self._release_drag()
            if detector is not None:
                detector.close()
            cap.release()
            self._running = False

    def stop(self) -> None:
        self._running = False
        if self.isRunning():
            self.wait(2000)
