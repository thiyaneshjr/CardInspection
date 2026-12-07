"""Multi-panel synchronized defect inspection dialog (Master, Sample, Defect Region, Difference, Heat Map)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QLinearGradient, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.models import DefectRecord, LightingInspectionResult
from ui.image_viewer import SyncedImageViewer


class _MiniHeatLegend(QWidget):
    """Compact Delta E heatmap scale bar for the All-Views dialog footer."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(24)
        self.setMinimumWidth(300)
        self.setMaximumWidth(400)
        self._max_val = 90.0

    def set_max_val(self, val: float) -> None:
        self._max_val = max(1.0, float(val))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        bar_x = 80
        bar_w = max(80, w - 180)
        bar_y = 6
        bar_h = 11

        painter.setPen(QColor("#94a3b8"))
        painter.drawText(4, 16, "Heat Map:")

        grad = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        grad.setColorAt(0.0, QColor(0, 0, 140))
        grad.setColorAt(0.25, QColor(0, 180, 255))
        grad.setColorAt(0.50, QColor(0, 230, 80))
        grad.setColorAt(0.75, QColor(255, 220, 0))
        grad.setColorAt(1.0, QColor(235, 30, 20))
        painter.fillRect(bar_x, bar_y, bar_w, bar_h, grad)
        painter.setPen(QColor("#334155"))
        painter.drawRect(bar_x, bar_y, bar_w, bar_h)

        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(bar_x + bar_w + 8, 16, f"0 .. {int(self._max_val)}+ ΔE")


class AllDefectViewsDialog(QDialog):
    """5-panel synchronized defect viewer: Master, Sample, Sample + Defect Region, Difference, Heat Map."""

    def __init__(
        self,
        res: LightingInspectionResult,
        defect_id: int,
        zoom_level: float = 4.0,
        rect_pad: float = 0.0,
        master_fallback_rgb: Optional[np.ndarray] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("All Defect Views — Synchronized Inspection")
        screen = parent.screen() if (parent is not None and parent.screen() is not None) else QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.resize(int(geo.width() * 0.90), int(geo.height() * 0.86))
        else:
            self.resize(1280, 820)

        self._res = res
        self._zoom_level = max(1.0, float(zoom_level))
        self._rect_pad = float(rect_pad)
        self._master_fallback_rgb = master_fallback_rgb
        self._syncing = False
        self._sync_enabled = True
        self._defects: List[DefectRecord] = list(res.defects or [])
        self._cur_idx = 0
        for idx, d in enumerate(self._defects):
            if d.defect_id == defect_id:
                self._cur_idx = idx
                break

        self._build_ui()
        self._load_images()
        QTimer.singleShot(0, self._focus_current_defect)

    def _make_panel(self, title: str) -> tuple[QFrame, SyncedImageViewer]:
        card = QFrame()
        card.setObjectName("PanelCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(5)
        hdr = QLabel(title)
        hdr.setObjectName("PanelHeader")
        hdr.setFixedHeight(22)
        viewer = SyncedImageViewer()
        viewer.set_left_pan(True)
        viewer.view_changed.connect(lambda z, cx, cy, src=viewer: self._on_view_changed(src, z, cx, cy))
        viewer.pixel_hovered.connect(self._on_pixel_hovered)
        lay.addWidget(hdr)
        lay.addWidget(viewer, stretch=1)
        return card, viewer

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Top control & defect summary bar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.lbl_info = QLabel("")
        self.lbl_info.setStyleSheet("color: #e2e8f0; font-weight: 600; font-size: 13px;")

        self.btn_prev_def = QPushButton("← Prev Defect")
        self.btn_next_def = QPushButton("Next Defect →")
        self.btn_refocus = QPushButton("Refocus Defect")
        self.btn_reset = QPushButton("Reset Zoom")
        self.btn_sync = QPushButton("Sync Views")
        self.btn_sync.setObjectName("TogglePill")
        self.btn_sync.setCheckable(True)
        self.btn_sync.setChecked(True)
        self.btn_close = QPushButton("Close")

        self.btn_prev_def.clicked.connect(self._on_prev_defect)
        self.btn_next_def.clicked.connect(self._on_next_defect)
        self.btn_refocus.clicked.connect(self._focus_current_defect)
        self.btn_reset.clicked.connect(self._reset_all_zoom)
        self.btn_sync.toggled.connect(self._on_sync_toggled)
        self.btn_close.clicked.connect(self.accept)

        top.addWidget(self.lbl_info, stretch=1)
        top.addWidget(self.btn_prev_def)
        top.addWidget(self.btn_next_def)
        top.addWidget(self.btn_refocus)
        top.addWidget(self.btn_reset)
        top.addWidget(self.btn_sync)
        top.addWidget(self.btn_close)
        root.addLayout(top)

        # 5 Panels in 2x3 Grid (Row 0: Master, Sample, Sample + Defect Region | Row 1: Difference Image, Heat Map)
        grid = QGridLayout()
        grid.setSpacing(8)

        c_master, self.v_master = self._make_panel("1. Master (Colour Corrected)")
        c_sample, self.v_sample = self._make_panel("2. Sample")
        c_region, self.v_region = self._make_panel("3. Sample + Defect Region")
        c_diff, self.v_diff = self._make_panel("4. Difference Image (Gray Diff)")
        c_heat, self.v_heat = self._make_panel("5. Heat Map (Delta E)")

        self._viewers: List[SyncedImageViewer] = [
            self.v_master,
            self.v_sample,
            self.v_region,
            self.v_diff,
            self.v_heat,
        ]

        grid.addWidget(c_master, 0, 0)
        grid.addWidget(c_sample, 0, 1)
        grid.addWidget(c_region, 0, 2)
        grid.addWidget(c_diff, 1, 0)
        grid.addWidget(c_heat, 1, 1)

        # Info / Shortcut Legend Card in slot (1, 2)
        help_card = QFrame()
        help_card.setObjectName("PanelCard")
        h_lay = QVBoxLayout(help_card)
        h_lay.setContentsMargins(12, 12, 12, 12)
        h_lay.setSpacing(6)
        h_title = QLabel("Defect & Viewer Guide")
        h_title.setObjectName("PanelHeader")
        self.lbl_detail_box = QLabel("")
        self.lbl_detail_box.setWordWrap(True)
        self.lbl_detail_box.setStyleSheet("color: #cbd5e1; font-size: 12px; line-height: 1.4;")
        tips = QLabel(
            "Controls:\n"
            "• Scroll Wheel: Zoom in/out (synced across all 5 views)\n"
            "• Left-Drag / Middle-Drag: Pan / Move image\n"
            "• Right-Click: Fit full card\n"
            "• Ctrl + Hover: Read Gray, RGB, Gray Diff (ΔI), and ΔE values"
        )
        tips.setWordWrap(True)
        tips.setStyleSheet("color: #94a3b8; font-size: 11px;")
        h_lay.addWidget(h_title)
        h_lay.addWidget(self.lbl_detail_box)
        h_lay.addStretch(1)
        h_lay.addWidget(tips)
        grid.addWidget(help_card, 1, 2)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        root.addLayout(grid, stretch=1)

        # Bottom Status Bar
        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        self.heat_legend = _MiniHeatLegend()
        self.heat_legend.set_max_val(self._res.difference_max_val)
        self.lbl_pixel_readout = QLabel("Ctrl + Hover on any view: Gray / RGB / ΔI / ΔE")
        self.lbl_pixel_readout.setStyleSheet("color: #94a3b8; font-size: 12px;")
        bottom.addWidget(self.heat_legend)
        bottom.addStretch(1)
        bottom.addWidget(self.lbl_pixel_readout)
        root.addLayout(bottom)

    def _load_images(self) -> None:
        master_rgb = (
            self._res.master_aligned_rgb
            if self._res.master_aligned_rgb is not None
            else (
                self._res.master_raw_aligned_rgb
                if self._res.master_raw_aligned_rgb is not None
                else self._master_fallback_rgb
            )
        )
        sample_rgb = self._res.sample_aligned_rgb

        contrast_map = self._res.difference_contrast_map
        if contrast_map is None and sample_rgb is not None and master_rgb is not None:
            if sample_rgb.shape[:2] == master_rgb.shape[:2]:
                sg = np.dot(sample_rgb[..., :3], [0.299, 0.587, 0.114])
                mg = np.dot(master_rgb[..., :3], [0.299, 0.587, 0.114])
                contrast_map = np.clip(np.rint(np.abs(sg - mg)), 0, 255).astype(np.uint8)

        diff_gray_rgb = (
            np.stack([contrast_map, contrast_map, contrast_map], axis=-1)
            if contrast_map is not None
            else None
        )

        self.v_master.set_image(master_rgb, preserve_view=False)
        self.v_sample.set_image(sample_rgb, preserve_view=False)
        self.v_region.set_image(sample_rgb, preserve_view=False)
        self.v_region.set_defect_region_overlay(self._res.defect_region_overlay_rgba, visible=True)

        self.v_diff.set_image(
            diff_gray_rgb,
            preserve_view=False,
            contrast_map=contrast_map,
            is_diff_mode=True,
            contrast_label="Gray Diff (ΔI)",
        )
        self.v_heat.set_image(
            self._res.difference_heatmap_rgb,
            preserve_view=False,
            contrast_map=contrast_map,
            is_diff_mode=True,
            delta_e_map=self._res.difference_delta_e_map,
            is_delta_e_mode=True,
        )

    def _current_defect(self) -> Optional[DefectRecord]:
        if not self._defects or not (0 <= self._cur_idx < len(self._defects)):
            return None
        return self._defects[self._cur_idx]

    def _focus_current_defect(self) -> None:
        d = self._current_defect()
        self.btn_prev_def.setEnabled(len(self._defects) > 1 and self._cur_idx > 0)
        self.btn_next_def.setEnabled(len(self._defects) > 1 and self._cur_idx + 1 < len(self._defects))

        if d is None:
            self.lbl_info.setText("No defect selected")
            self.lbl_detail_box.setText("No defects detected.")
            return

        self.lbl_info.setText(
            f"Defect #{d.defect_id} ({self._cur_idx + 1} of {len(self._defects)}) — "
            f"{d.defect_type} | {d.lighting_mode} | Zoom: {self._zoom_level:.1f}×"
        )
        self.lbl_detail_box.setText(
            f"ID: #{d.defect_id}\n"
            f"Type: {d.defect_type} ({d.polarity})\n"
            f"Bounding Box: {d.bbox_rc}\n"
            f"Area: {d.area_px} px ({d.width_px}×{d.height_px} px)\n"
            f"Contrast: {d.local_contrast:.2f} | CNR: {d.cnr:.2f}\n"
            f"Method: {d.methodology}"
        )

        # Highlight selected defect in Sample + Defect Region (and show clean box in Master/Sample? keep Master & Sample clean, highlight in v_region!)
        self.v_region.set_defects(
            self._defects, visible=True, rect_pad=self._rect_pad, selected_id=d.defect_id
        )

        self._syncing = True
        try:
            for v in self._viewers:
                v.focus_on_bbox(d.bbox_rc, zoom=self._zoom_level)
        finally:
            self._syncing = False

    def _on_prev_defect(self) -> None:
        if self._cur_idx > 0:
            self._cur_idx -= 1
            self._focus_current_defect()

    def _on_next_defect(self) -> None:
        if self._cur_idx + 1 < len(self._defects):
            self._cur_idx += 1
            self._focus_current_defect()

    def _on_sync_toggled(self, checked: bool) -> None:
        self._sync_enabled = bool(checked)

    def _on_view_changed(
        self, source: SyncedImageViewer, rel_zoom: float, norm_cx: float, norm_cy: float
    ) -> None:
        if self._syncing or not self._sync_enabled:
            return
        self._syncing = True
        try:
            for v in self._viewers:
                if v is not source:
                    v.apply_normalized_view(rel_zoom, norm_cx, norm_cy, emit=False)
        finally:
            self._syncing = False

    def _reset_all_zoom(self) -> None:
        self._syncing = True
        try:
            for v in self._viewers:
                v.reset_zoom(emit=False)
        finally:
            self._syncing = False

    def _on_pixel_hovered(self, text: str) -> None:
        if text:
            self.lbl_pixel_readout.setText(text)
            self.lbl_pixel_readout.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_pixel_readout.setText("Ctrl + Hover on any view: Gray / RGB / ΔI / ΔE")
            self.lbl_pixel_readout.setStyleSheet("color: #94a3b8; font-size: 12px;")
