"""Reusable Qt widgets for card inspection controls."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLineEdit


class ScaleRangeLineEdit(QLineEdit):
    """Free-typing numeric box (0..255): supports full erasing and maps >255 to 255."""

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        initial: float = 0.0,
        min_val: float = 0.0,
        max_val: float = 255.0,
        decimals: int = 1,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._min_val = float(min_val)
        self._max_val = float(max_val)
        self._decimals = max(0, int(decimals))
        self._value = max(self._min_val, min(self._max_val, float(initial)))
        self.setText(self._format(self._value))
        self.editingFinished.connect(self._commit_text)

    def _format(self, val: float) -> str:
        return f"{val:.{self._decimals}f}"

    def value(self) -> float:
        """Return parsed/clamped numeric value (maps >255 to 255, <0 to 0)."""
        raw = self.text().strip()
        if raw:
            try:
                parsed = float(raw)
                return max(self._min_val, min(self._max_val, parsed))
            except ValueError:
                pass
        return self._value

    def setValue(self, val: float) -> None:
        """Set numeric value programmatically without emitting valueChanged."""
        clamped = max(self._min_val, min(self._max_val, float(val)))
        self._value = clamped
        self.setText(self._format(clamped))

    def _commit_text(self) -> None:
        raw = self.text().strip()
        if not raw:
            self.setText(self._format(self._value))
            return
        try:
            parsed = float(raw)
        except ValueError:
            self.setText(self._format(self._value))
            return
        clamped = max(self._min_val, min(self._max_val, parsed))
        changed = abs(clamped - self._value) > 1e-6
        self._value = clamped
        self.setText(self._format(clamped))
        if changed:
            self.valueChanged.emit(clamped)
