"""Kernel-level virtual mouse + Ctrl-zoom device via Linux /dev/uinput (Wayland & X11)."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class VirtualMouse:
    """Emits relative cursor movement, left/right clicks, drag-and-drop, scroll, and Ctrl+wheel zoom."""

    def __init__(self) -> None:
        self._uinput: Optional[Any] = None
        self._ecodes: Optional[Any] = None
        self._uinput_unavailable = False
        self._left_down = False
        self._pynput_mouse: Optional[Any] = None
        self._pynput_button: Optional[Any] = None
        self._pynput_kb: Optional[Any] = None
        self._pynput_key: Optional[Any] = None

    def _ensure_uinput(self) -> bool:
        if self._uinput_unavailable or not sys.platform.startswith("linux"):
            return False
        if self._uinput is not None:
            return True
        try:
            import evdev
            from evdev import ecodes as e

            capabilities = {
                e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE, e.KEY_LEFTCTRL],
                e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_HWHEEL],
            }
            self._ecodes = e
            self._uinput = evdev.UInput(capabilities, name="Air Cursor Virtual Mouse")
            time.sleep(0.08)
            logger.info("Initialized /dev/uinput virtual mouse for Wayland/X11.")
            return True
        except Exception as exc:
            logger.debug("evdev.UInput mouse unavailable, falling back to pynput: %s", exc)
            self._uinput_unavailable = True
            return False

    def _ensure_pynput(self) -> None:
        if self._pynput_mouse is None:
            from pynput.keyboard import Controller as KbController
            from pynput.keyboard import Key
            from pynput.mouse import Button, Controller as MouseController

            self._pynput_mouse = MouseController()
            self._pynput_button = Button
            self._pynput_kb = KbController()
            self._pynput_key = Key

    def move(self, dx: int, dy: int) -> None:
        if dx == 0 and dy == 0:
            return
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            if dx:
                self._uinput.write(e.EV_REL, e.REL_X, int(dx))
            if dy:
                self._uinput.write(e.EV_REL, e.REL_Y, int(dy))
            self._uinput.syn()
            return

        self._ensure_pynput()
        self._pynput_mouse.move(int(dx), int(dy))

    def set_left_button(self, pressed: bool) -> None:
        if pressed == self._left_down:
            return
        self._left_down = pressed

        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            self._uinput.write(e.EV_KEY, e.BTN_LEFT, 1 if pressed else 0)
            self._uinput.syn()
            return

        self._ensure_pynput()
        if pressed:
            self._pynput_mouse.press(self._pynput_button.left)
        else:
            self._pynput_mouse.release(self._pynput_button.left)

    def left_click(self) -> None:
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            self._uinput.write(e.EV_KEY, e.BTN_LEFT, 1)
            self._uinput.syn()
            time.sleep(0.025)
            self._uinput.write(e.EV_KEY, e.BTN_LEFT, 0)
            self._uinput.syn()
            return

        self._ensure_pynput()
        self._pynput_mouse.click(self._pynput_button.left, 1)

    def double_click(self) -> None:
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            for idx in range(2):
                self._uinput.write(e.EV_KEY, e.BTN_LEFT, 1)
                self._uinput.syn()
                time.sleep(0.022)
                self._uinput.write(e.EV_KEY, e.BTN_LEFT, 0)
                self._uinput.syn()
                if idx == 0:
                    time.sleep(0.055)
            return

        self._ensure_pynput()
        self._pynput_mouse.click(self._pynput_button.left, 2)

    def right_click(self) -> None:
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            self._uinput.write(e.EV_KEY, e.BTN_RIGHT, 1)
            self._uinput.syn()
            time.sleep(0.025)
            self._uinput.write(e.EV_KEY, e.BTN_RIGHT, 0)
            self._uinput.syn()
            return

        self._ensure_pynput()
        self._pynput_mouse.click(self._pynput_button.right, 1)

    def scroll(self, steps: int) -> None:
        if steps == 0:
            return
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            self._uinput.write(e.EV_REL, e.REL_WHEEL, int(steps))
            self._uinput.syn()
            return

        self._ensure_pynput()
        self._pynput_mouse.scroll(0, int(steps))

    def zoom(self, steps: int) -> None:
        """Emit Ctrl + Mouse Wheel for universal pinch-to-zoom in browsers, PDFs, and editors."""
        if steps == 0:
            return
        if self._ensure_uinput():
            assert self._uinput is not None and self._ecodes is not None
            e = self._ecodes
            self._uinput.write(e.EV_KEY, e.KEY_LEFTCTRL, 1)
            self._uinput.syn()
            time.sleep(0.015)
            self._uinput.write(e.EV_REL, e.REL_WHEEL, int(steps))
            self._uinput.syn()
            time.sleep(0.015)
            self._uinput.write(e.EV_KEY, e.KEY_LEFTCTRL, 0)
            self._uinput.syn()
            return

        self._ensure_pynput()
        self._pynput_kb.press(self._pynput_key.ctrl)
        try:
            self._pynput_mouse.scroll(0, int(steps))
        finally:
            self._pynput_kb.release(self._pynput_key.ctrl)

    def close(self) -> None:
        if self._left_down:
            try:
                self.set_left_button(False)
            except Exception:
                pass
        if self._uinput is not None:
            try:
                self._uinput.close()
            except Exception:
                pass
            self._uinput = None
