# Air Cursor

> Two-hand split-control touchless mouse for Ubuntu Linux (Wayland & X11): Right Hand aims & scrolls smoothly while Left Hand clicks, double-clicks, right-clicks, and drags with zero cursor jitter.

![Version](https://img.shields.io/badge/version-0.1.0-00D4FF?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Ubuntu%20Linux%20(Wayland%20%26%20X11)-E95420?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

**Air Cursor** solves the #1 flaw of single-hand webcam mice (cursor shake while clicking) by splitting movement and buttons across both hands — driven natively through Linux kernel `/dev/uinput` (`evdev`) so it works seamlessly on both Ubuntu Wayland and X11.

## Demo

<!-- Drop your recorded GIF at docs/demo.gif -->
![Air Cursor Demo](docs/demo.gif)

---

## Features

- **Two-Hand Split Control (Zero Click Shake):** Aim effortlessly with your **Right Hand** while firing rock-steady single clicks, double clicks, right clicks, and drag-and-drop holds with your **Left Hand**.
- **Adaptive Cursor Smoothing:** Slow movements get surgical pixel precision over tiny buttons; fast sweeps accelerate smoothly across wide/multi-monitor setups.
- **Debounced Transitions & Micro Aim-Lock:** Left-hand button gestures require a brief `0.11s` stability hold so transitioning from `0 → 4` fingers for Drag & Drop never triggers accidental clicks, and clicks briefly lock cursor jitter for `0.10s`.
- **Kernel-Level Virtual Mouse (`/dev/uinput`):** Emits real `EV_REL` pointer movement, `BTN_LEFT`/`BTN_RIGHT`, `REL_WHEEL` scroll, and `Ctrl + Wheel` zoom directly to `libinput` (100% Wayland & X11 native, with `pynput` fallback).

---

## Gesture Map

### Right Hand — Movement Only
| Gesture | Action |
|---|---|
| **🔫 Index + Middle Together** *(thumb relaxed)* | Adaptive-smoothed cursor movement |
| **✌️ Peace Sign (`V` spread)** | Move hand up/down for smooth vertical scrolling |
| **✊ Closed Fist** | Pause / clutch cursor to reposition your hand in front of the camera |

### Left Hand — Buttons Only
| Gesture | Action |
|---|---|
| **☝️ 1 Finger *(Index)*** | Single Left Click *(edge-triggered — fires once per raise)* |
| **✌️ 2 Fingers *(Peace `V`)*** | **Double Click** *(opens apps & folders cleanly at the exact pixel)* |
| **🤟 3 Fingers *(Index + Middle + Ring)*** | Right Click |
| **🖐 4 Fingers Open** | **Drag & Drop** *(holds Left Button while Right Hand moves; close Left Hand to drop)* |
| **✊ Fist / Out of Frame** | Neutral *(all buttons released)* |

### Both Hands Together
| Gesture | Action |
|---|---|
| **🔍 Dual Gun-L** *(index+middle together, thumbs facing each other)* | Spread / bring hands closer for `Ctrl + Wheel` **Zoom In / Zoom Out** |

---

## Installation (Ubuntu Linux)

### 1. System Prerequisites

Ensure Python 3.10+ and `/dev/uinput` access are available (Ubuntu desktop sessions grant `/dev/uinput` ACL access automatically; otherwise add your user to the `input` group):

```bash
sudo apt update
sudo apt install -y python3-venv
```

### 2. Clone & Install

```bash
git clone https://github.com/a-fazil-k/air-cursor.git
cd air-cursor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run

```bash
python main.py
```

On the first run, MediaPipe's `hand_landmarker.task` model is downloaded automatically into `models/`. Press `Ctrl+C` for a clean exit.

---

## Configuration (`config.json`)

```json
{
  "camera_index": 0,
  "sensitivity": 2.4,
  "swap_handedness": false,
  "fingers_together_ratio": 0.36,
  "peace_spread_ratio": 0.40,
  "button_hold_time": 0.11,
  "scroll_step": 0.025,
  "zoom_step": 0.035,
  "deadzone": 0.0025,
  "show_hud": false
}
```

- Set `"swap_handedness": true` if your webcam applies hardware mirroring or if you prefer left-handed aiming.
- Keep `"show_hud": false` on GNOME Wayland to avoid focus stealing; enable `"show_hud": true` on Xorg if you want the compact bottom status pill.

---

## Project Structure

```text
air-cursor/
├── main.py               # Entry point & signal wiring
├── config.json           # Sensitivity, debounce & gesture thresholds
├── requirements.txt
├── LICENSE
├── CONTRIBUTING.md
└── src/
    ├── __init__.py
    ├── tracker.py        # OpenCV + MediaPipe two-hand split-control tracker
    ├── mouse_engine.py   # /dev/uinput virtual mouse + Ctrl+Wheel zoom engine
    └── hud.py            # Optional translucent PyQt6 bottom status pill
```

---

## Related Projects

Part of a lightweight Ubuntu desktop suite:
- **[air-menu](https://github.com/a-fazil-k/air-menu)** — Webcam hand-gesture radial menu & two-hand screenshot viewfinder
- **[air-cursor](https://github.com/a-fazil-k/air-cursor)** — Two-hand touchless virtual mouse, drag-and-drop, scroll & zoom
- **[sound-halo](https://github.com/a-fazil-k/sound-halo)** — Live 60 FPS neon desktop-edge audio aurora & Now Playing HUD

---

## License

Released under the [MIT License](LICENSE).
