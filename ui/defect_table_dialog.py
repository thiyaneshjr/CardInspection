"""Defect details table dialog with click-to-zoom and CSV export."""

from __future__ import annotations

import csv
from typing import List

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.models import DefectRecord


class DefectTableDialog(QDialog):
    """Displays full structured defect metadata per BRD Section 14."""

    zoom_to_defect = pyqtSignal(tuple)  # bbox_rc

    COLUMNS = [
        "ID",
        "Master",
        "Lighting",
        "Defect Type",
        "Location (R, C)",
        "Area (px)",
        "Size (W x H)",
        "Contrast",
        "CNR",
        "Methodology",
        "BBox (r1, c1, r2, c2)",
    ]

    def __init__(self, defects: List[DefectRecord], title_suffix: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Inspection Defect Details {title_suffix}".strip())
        self.resize(980, 460)
        self._defects = list(defects)
        self._build_ui()
        self.update_defects(self._defects)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        self.lbl_summary = QLabel("Double-click a row to focus on that defect in the viewer.")
        layout.addWidget(self.lbl_summary)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(self._on_row_double_click)
        layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        self.btn_export = QPushButton("Export CSV...")
        self.btn_close = QPushButton("Close")
        self.btn_export.clicked.connect(self._export_csv)
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_export)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def update_defects(self, defects: List[DefectRecord]) -> None:
        self._defects = list(defects)
        self.table.setRowCount(len(self._defects))
        for r, d in enumerate(self._defects):
            vals = [
                str(d.defect_id),
                d.master_name,
                d.lighting_mode,
                d.defect_type,
                f"({d.centroid_rc[0]:.1f}, {d.centroid_rc[1]:.1f})",
                str(d.area_px),
                f"{d.width_px} x {d.height_px}",
                f"{d.local_contrast:.2f}",
                f"{d.cnr:.2f}",
                d.methodology,
                str(d.bbox_rc),
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c in (0, 5, 7, 8):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r, c, item)
        self.lbl_summary.setText(
            f"Total validated defects: {len(self._defects)}  •  Double-click any row to zoom to defect."
        )

    def _on_row_double_click(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._defects):
            self.zoom_to_defect.emit(self._defects[row].bbox_rc)

    def _export_csv(self) -> None:
        if not self._defects:
            QMessageBox.information(self, "No Data", "No defects to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Defect Report", "defects_report.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.COLUMNS)
            for d in self._defects:
                writer.writerow([
                    d.defect_id,
                    d.master_name,
                    d.lighting_mode,
                    d.defect_type,
                    f"{d.centroid_rc[0]:.1f}, {d.centroid_rc[1]:.1f}",
                    d.area_px,
                    f"{d.width_px}x{d.height_px}",
                    d.local_contrast,
                    d.cnr,
                    d.methodology,
                    str(d.bbox_rc),
                ])
        QMessageBox.information(self, "Exported", f"Saved defect report to:\n{path}")
