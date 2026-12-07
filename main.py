"""Entry point for the Card Inspection Application (HALCON 26.11 + PyQt6)."""

from __future__ import annotations

import os
import sys

# Ensure project root is on sys.path
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

# Bootstrap HALCON DLL directory before importing PyQt6/halcon
from core.halcon_env import ensure_halcon_dll_path  # noqa: E402

ensure_halcon_dll_path()

from PyQt6.QtWidgets import QApplication  # noqa: E402
from ui.main_window import DARK_STYLESHEET, MainWindow  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Automated Card Inspection System")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
