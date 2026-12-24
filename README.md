# Air Cursor

> Touchless precision cursor, pinch-to-click & drag-and-drop, two-finger scrolling, and two-hand pinch-to-zoom for Ubuntu Linux (Wayland & X11).

![Version](https://img.shields.io/badge/version-0.1.0-00FF88?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Ubuntu%20Linux%20(Wayland%20%26%20X11)-E95420?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

**Air Cursor** turns your standard webcam into a smooth, kernel-level virtual mouse via `/dev/uinput` (`evdev`), MediaPipe Hands, and a subtle PyQt6 status HUD.

## Gestures

- **Gun L-Pose (`🔫` — Index + Middle together, Thumb perpendicular):** Adaptive-smoothed cursor movement.
- **Scoped Gun (`🔭` — Fold Thumb parallel onto Index + Middle):** Left click — keep parallel and move to **Drag & Drop**, lift thumb back to L-pose to release.
- **Peace Sign (`✌️` — Index + Middle spread in a V):** Move hand up/down for smooth vertical scrolling.
- **Dual Gun L-Pose (`🔍` — Both hands in Gun L-shape with thumbs facing each other):** Spread or bring hands closer for `Ctrl + Wheel` **Zoom In / Zoom Out**.
- **Closed Fist (`✊`):** Pause/clutch cursor to reposition your hand without moving the pointer.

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
