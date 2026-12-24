"""Entry point for Air Cursor."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Any, Dict

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication

from src import __version__
from src.hud import CursorHUD
from src.mouse_engine import VirtualMouse
from src.tracker import AirCursorTracker

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("air-cursor")


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="air-cursor",
        description="Touchless webcam mouse, drag-and-drop, scroll, and pinch-to-zoom for Ubuntu Linux.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.json",
        help="Path to config.json (default: ./config.json)",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except Exception as exc:
        logger.error("Failed to load config: %s", exc)
        return 1

    app = QApplication(sys.argv)
    app.setApplicationName("Air Cursor")
    app.setApplicationVersion(__version__)
    app.setQuitOnLastWindowClosed(False)

    screen = QGuiApplication.primaryScreen()
    screen_w = screen.geometry().width() if screen is not None else 1920
    screen_h = screen.geometry().height() if screen is not None else 1080

    mouse = VirtualMouse()
    hud = CursorHUD() if bool(config.get("show_hud", False)) else None
    tracker = AirCursorTracker(
        mouse=mouse,
        camera_index=int(config.get("camera_index", 0)),
        sensitivity=float(config.get("sensitivity", 2.4)),
        screen_width=screen_w,
        screen_height=screen_h,
        fingers_together_ratio=float(config.get("fingers_together_ratio", 0.35)),
        peace_spread_ratio=float(config.get("peace_spread_ratio", 0.40)),
        thumb_click_dist=float(config.get("thumb_click_dist", 0.30)),
        thumb_release_dist=float(config.get("thumb_release_dist", 0.38)),
        thumb_parallel_angle=float(config.get("thumb_parallel_angle", 36.0)),
        scroll_step=float(config.get("scroll_step", 0.025)),
        zoom_step=float(config.get("zoom_step", 0.035)),
        deadzone=float(config.get("deadzone", 0.0025)),
    )

    if hud is not None:
        tracker.mode_changed.connect(hud.set_mode)

    def handle_error(message: str) -> None:
        logger.error("%s", message)
        if hud is not None:
            hud.close_hud()
        app.quit()

    tracker.error_occurred.connect(handle_error)

    def shutdown() -> None:
        logger.info("Shutting down Air Cursor...")
        if hud is not None:
            hud.close_hud()
        tracker.stop()
        mouse.close()

    app.aboutToQuit.connect(shutdown)

    def handle_sigint(signum, frame) -> None:
        del signum, frame
        logger.info("Received SIGINT (Ctrl+C), exiting cleanly...")
        app.quit()

    signal.signal(signal.SIGINT, handle_sigint)
    sigint_timer = QTimer()
    sigint_timer.start(200)
    sigint_timer.timeout.connect(lambda: None)

    logger.info(
        "Air Cursor v%s started (camera=%s, screen=%dx%d). Ctrl+C to quit.",
        __version__,
        tracker.camera_index,
        screen_w,
        screen_h,
    )
    tracker.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
