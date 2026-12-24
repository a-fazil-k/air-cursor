# Air Cursor

> Touchless precision cursor, pinch-to-click & drag-and-drop, two-finger scrolling, and two-hand pinch-to-zoom for Ubuntu Linux (Wayland & X11).

![Version](https://img.shields.io/badge/version-0.1.0-00FF88?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Ubuntu%20Linux%20(Wayland%20%26%20X11)-E95420?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

**Air Cursor** turns your standard webcam into a smooth, kernel-level virtual mouse via `/dev/uinput` (`evdev`), MediaPipe Hands, and a subtle PyQt6 status HUD.

## Gestures (Two-Hand Split Control)

### Right Hand — Pure Movement (Zero Click Shake)
- **🔫 Index + Middle Together:** Adaptive-smoothed cursor movement (thumb stays relaxed).
- **✌️ Peace Sign (V Spread):** Move hand up/down for smooth vertical scrolling.
- **✊ Closed Fist:** Pause/clutch cursor to reposition your hand without moving the pointer.

### Left Hand — Buttons (Debounced & Edge-Triggered)
- **☝️ 1 Finger (Index):** Left click (single tap).
- **✌️ 2 Fingers (Peace V):** Double click (opens apps/folders cleanly at the exact pixel).
- **🤟 3 Fingers (Index + Middle + Ring):** Right click.
- **🖐 4 Fingers Open:** Hold left button down for **Drag & Drop** while moving with Right Hand; close Left Hand to drop.
- **✊ Fist / Out of Frame:** Neutral (all buttons released).

### Both Hands Together
- **🔍 Dual Gun-L (Thumbs Facing Each Other):** Spread or bring hands closer for `Ctrl + Wheel` **Zoom In / Zoom Out**.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Press `Ctrl+C` in the terminal for a clean shutdown.

## Configuration

Tune cursor feel in `config.json`:

```json
{
  "camera_index": 0,
  "sensitivity": 2.4,
  "pinch_close_ratio": 0.36,
  "pinch_open_ratio": 0.48,
  "scroll_step": 0.025,
  "zoom_step": 0.035,
  "deadzone": 0.0025,
  "show_hud": true
}
```

## License

Released under the [MIT License](LICENSE).
