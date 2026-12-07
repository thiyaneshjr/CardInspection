"""Main desktop window for the HALCON 26.11 Card Inspection System."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import os
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QLinearGradient, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.config_manager import load_config, save_config
from core.image_loader import (
    expand_master_paths,
    list_supported_images,
    list_supported_master_files,
    validate_image_paths,
)
from core.inspection_engine import InspectionEngine
from core.job_manager import JobManager
from core.models import InspectionParameters, LightingInspectionResult
from ui.advanced_settings_dialog import AdvancedSettingsDialog
from ui.all_defect_views_dialog import AllDefectViewsDialog
from ui.defect_table_dialog import DefectTableDialog
from ui.image_viewer import SyncedImageViewer
from ui.widgets import ScaleRangeLineEdit


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0e131d;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QFrame#PanelCard {
    background-color: #161d2b;
    border: 1px solid #242f44;
    border-radius: 8px;
}
QFrame#ControlCard {
    background-color: #161d2b;
    border: 1px solid #242f44;
    border-radius: 8px;
}
QLabel#PanelHeader {
    color: #e2e8f0;
    font-size: 13px;
    font-weight: 600;
}
QLabel#PanelFooter {
    color: #94a3b8;
    font-size: 12px;
}
QLabel#HeroTitle {
    color: #f8fafc;
    font-size: 24px;
    font-weight: 700;
}
QLabel#HeroSub {
    color: #94a3b8;
    font-size: 13px;
}
QPushButton {
    background-color: #1f293d;
    color: #e2e8f0;
    border: 1px solid #2e3b55;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #28354f;
    border-color: #3d4f73;
}
QPushButton:pressed {
    background-color: #1a2334;
}
QPushButton:disabled {
    background-color: #151c29;
    color: #526079;
    border-color: #1e2738;
}
QPushButton#PrimaryButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover {
    background-color: #3b82f6;
}
QPushButton#PrimaryButton:disabled {
    background-color: #1d3566;
    color: #93c5fd;
    border-color: #1d3566;
}
QPushButton#ModeButton {
    background-color: #1c2436;
    color: #cbd5e1;
    border: 1px solid #2b3750;
    padding: 7px 18px;
    font-weight: 600;
}
QPushButton#ModeButton:checked {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #60a5fa;
}
QPushButton#TogglePill {
    background-color: #1c2436;
    color: #94a3b8;
    border: 1px solid #2b3750;
}
QPushButton#TogglePill:checked {
    background-color: #1e3a5f;
    color: #93c5fd;
    border: 1px solid #3b82f6;
}
QLineEdit {
    background-color: #0e131d;
    color: #f1f5f9;
    border: 1px solid #2e3b55;
    border-radius: 6px;
    padding: 8px 10px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #27324a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #dbeafe;
    border: 2px solid #3b82f6;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
}
QSpinBox, QDoubleSpinBox {
    background-color: #0e131d;
    color: #f1f5f9;
    border: 1px solid #2e3b55;
    border-radius: 5px;
    padding: 4px 8px;
    font-weight: 600;
}
QCheckBox {
    color: #cbd5e1;
    spacing: 6px;
}
QProgressBar {
    background-color: #0e131d;
    border: 1px solid #242f44;
    border-radius: 4px;
    text-align: center;
    color: #e2e8f0;
    height: 14px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 3px;
}
QGroupBox {
    border: 1px solid #28354e;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QTableWidget {
    background-color: #101622;
    color: #e2e8f0;
    gridline-color: #242f44;
    border: 1px solid #242f44;
}
QHeaderView::section {
    background-color: #1c2436;
    color: #cbd5e1;
    border: 1px solid #242f44;
    padding: 5px;
    font-weight: 600;
}
QScrollArea {
    background-color: transparent;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background-color: transparent;
}
QScrollBar:vertical {
    background: #0e131d;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #2e3b55;
    min-height: 28px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #3b4f73;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QMenu {
    background-color: #161d2c;
    color: #e2e8f0;
    border: 1px solid #2e3b55;
    padding: 4px;
}
QMenu::item {
    padding: 6px 16px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}
"""


class HeatmapLegendWidget(QWidget):
    """Compact Jet color scale legend shown below the Difference Image viewer."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(26)
        self._max_val = 90.0

    def set_max_val(self, max_val: float) -> None:
        self._max_val = max(1.0, float(max_val))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        bar_x = 95
        bar_w = max(80, w - 210)
        bar_y = 6
        bar_h = 12

        painter.setPen(QColor("#94a3b8"))
        painter.drawText(6, 17, "Delta E Map:")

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
        painter.drawText(bar_x + bar_w + 8, 17, f"0  ..  {int(self._max_val)}+ ΔE")


class InspectionWorker(QThread):
    """Background worker running full HALCON inspection across loaded masters."""

    progress = pyqtSignal(int, int, str)
    step_completed = pyqtSignal(int, str)
    finished_all = pyqtSignal(bool)
    failed = pyqtSignal(str)

    def __init__(self, engine: InspectionEngine, start_index: int = 0, force: bool = False) -> None:
        super().__init__()
        self.engine = engine
        self.start_index = start_index
        self.force = force
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            n = len(self.engine.master_paths)
            if n == 0:
                self.finished_all.emit(False)
                return
            order = [(self.start_index + k) % n for k in range(n)]
            modes = []
            if self.engine.dome_paths:
                modes.append("dome")
            if self.engine.bf_paths:
                modes.append("bf")
            if self.engine.scanned_paths:
                modes.append("scanned")
            total = max(1, len(order) * len(modes))
            done = 0

            for idx in order:
                if self._cancelled:
                    self.finished_all.emit(True)
                    return
                name = self.engine.cache[idx].master_name
                for mode in modes:
                    if self._cancelled:
                        self.finished_all.emit(True)
                        return
                    label = "Dome Light" if mode == "dome" else ("Bright Field" if mode == "bf" else "Scanned Sample")
                    self.progress.emit(done, total, f"Inspecting {name} ({label})...")
                    self.engine.inspect_master_lighting(idx, mode, force=self.force, auto_contrast=True)
                    done += 1
                    self.step_completed.emit(idx, mode)
                    self.progress.emit(done, total, f"Inspected {name} ({label})")

            self.finished_all.emit(False)
        except Exception as exc:
            self.failed.emit(str(exc))


class ReinspectWorker(QThread):
    """Fast background worker re-running edge masking & validation on cached aligned images."""

    done = pyqtSignal(int)
    failed = pyqtSignal(str)

    def __init__(
        self,
        engine: InspectionEngine,
        master_index: int,
        params: InspectionParameters,
        all_masters: bool = False,
        ask_save: bool = False,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.master_index = master_index
        self.params = params.copy()
        self.all_masters = all_masters
        self.ask_save = ask_save

    def run(self) -> None:
        try:
            indices = (
                list(range(len(self.engine.master_paths)))
                if self.all_masters
                else [self.master_index]
            )
            for idx in indices:
                for mode in ("dome", "bf", "scanned"):
                    self.engine.reinspect_from_cache(idx, mode, self.params)
            self.done.emit(self.master_index)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Home Launcher + Split-Screen Automated Card Inspection Desktop Application."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Automated Inspection System — HALCON 26.11")
        self.resize(1380, 880)

        params, saved_paths = load_config()
        self.engine = InspectionEngine(params)
        self._saved_paths = saved_paths
        self.job_manager = JobManager()

        self._current_index: int = 0
        self._active_mode: str = "dome"       # "dome" | "bf" | "diff"
        self._last_lighting: str = "dome"     # "dome" | "bf"
        self._toggle_master_ref: bool = False
        self._toggle_diff_sample: bool = False
        self._manual_norm_override: bool = False
        self._selected_defect_id: Optional[int] = None
        self._sync_zoom: bool = True

        # Job & Saved Memory State
        self._current_job_name: str = ""
        self._is_saved_job: bool = False
        self._saved_job_baseline_params: Optional[InspectionParameters] = None
        self._pending_ask_save_after_full: bool = False

        self._inspect_worker: Optional[InspectionWorker] = None
        self._reinspect_worker: Optional[ReinspectWorker] = None
        self._reinspect_pending: bool = False
        self._defect_dialog: Optional[DefectTableDialog] = None

        self._slider_debounce = QTimer(self)
        self._slider_debounce.setSingleShot(True)
        self._slider_debounce.setInterval(350)
        self._slider_debounce.timeout.connect(self._apply_slider_reinspect)

        self._build_ui()
        self._connect_signals()
        self._sync_controls_from_params()
        self._refresh_saved_jobs_table()
        self._update_navigation_buttons()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        self.stack = QStackedWidget()
        outer_layout.addWidget(self.stack)

        self._home_page = self._build_home_page()
        self._workspace_page = self._build_workspace_page()
        self.stack.addWidget(self._home_page)       # Page 0: Home Screen
        self.stack.addWidget(self._workspace_page)  # Page 1: Inspection Workspace
        self.stack.setCurrentIndex(0)

    def _build_home_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(36, 28, 36, 28)
        layout.setSpacing(20)

        title = QLabel("Automated Card Inspection System — HALCON 26.11")
        title.setObjectName("HeroTitle")
        sub = QLabel(
            "Start a New Inspection Job or open a Saved Job to replay cached results immediately without re-inspecting."
        )
        sub.setObjectName("HeroSub")
        layout.addWidget(title)
        layout.addWidget(sub)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(20)

        # Left Card: New Inspection Job
        new_card = QFrame()
        new_card.setObjectName("PanelCard")
        new_card.setMaximumWidth(440)
        new_layout = QVBoxLayout(new_card)
        new_layout.setContentsMargins(24, 24, 24, 24)
        new_layout.setSpacing(14)

        lbl_new_hdr = QLabel("New Inspection Job")
        lbl_new_hdr.setStyleSheet("font-size: 17px; font-weight: 700; color: #f1f5f9;")
        lbl_new_desc = QLabel(
            "Create a new inspection job, load Master / Dome / Bright Field images, inspect defects, and save results to job memory."
        )
        lbl_new_desc.setWordWrap(True)
        lbl_new_desc.setStyleSheet("color: #94a3b8;")

        lbl_jname = QLabel("Job Name:")
        lbl_jname.setStyleSheet("font-weight: 600; color: #cbd5e1;")
        self.edit_new_job_name = QLineEdit()
        self.edit_new_job_name.setPlaceholderText("e.g. Card_Batch_01")
        self.edit_new_job_name.setText(datetime.now().strftime("Job_%Y%m%d_%H%M"))

        self.btn_create_job = QPushButton("Start New Inspection")
        self.btn_create_job.setObjectName("PrimaryButton")
        self.btn_create_job.setMinimumHeight(40)

        new_layout.addWidget(lbl_new_hdr)
        new_layout.addWidget(lbl_new_desc)
        new_layout.addSpacing(6)
        new_layout.addWidget(lbl_jname)
        new_layout.addWidget(self.edit_new_job_name)
        new_layout.addSpacing(8)
        new_layout.addWidget(self.btn_create_job)
        new_layout.addStretch()

        # Right Card: Saved Jobs
        saved_card = QFrame()
        saved_card.setObjectName("PanelCard")
        saved_layout = QVBoxLayout(saved_card)
        saved_layout.setContentsMargins(24, 24, 24, 24)
        saved_layout.setSpacing(12)

        saved_hdr_row = QHBoxLayout()
        lbl_saved_hdr = QLabel("Saved Inspection Jobs (Cached Memory)")
        lbl_saved_hdr.setStyleSheet("font-size: 17px; font-weight: 700; color: #f1f5f9;")
        self.btn_refresh_jobs = QPushButton("Refresh")
        saved_hdr_row.addWidget(lbl_saved_hdr)
        saved_hdr_row.addStretch()
        saved_hdr_row.addWidget(self.btn_refresh_jobs)

        self.tbl_saved_jobs = QTableWidget(0, 4)
        self.tbl_saved_jobs.setHorizontalHeaderLabels(["Job Name", "Updated", "Masters", "Total Defects"])
        self.tbl_saved_jobs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_saved_jobs.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_saved_jobs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_saved_jobs.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_saved_jobs.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_saved_jobs.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_saved_jobs.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        saved_btn_row = QHBoxLayout()
        self.btn_delete_job = QPushButton("Delete Job")
        self.btn_open_saved_job = QPushButton("Open Saved Job")
        self.btn_open_saved_job.setObjectName("PrimaryButton")
        self.btn_open_saved_job.setMinimumHeight(36)
        saved_btn_row.addWidget(self.btn_delete_job)
        saved_btn_row.addStretch()
        saved_btn_row.addWidget(self.btn_open_saved_job)

        saved_layout.addLayout(saved_hdr_row)
        saved_layout.addWidget(self.tbl_saved_jobs, stretch=1)
        saved_layout.addLayout(saved_btn_row)

        cards_row.addWidget(new_card, stretch=1)
        cards_row.addWidget(saved_card, stretch=2)
        layout.addLayout(cards_row, stretch=1)
        return page

    def _build_workspace_page(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        # --- Top Toolbar Row 1: Home, Loaders | TOP CENTER: Prev/Next | Right: Tools & Actions ---
        top_row1 = QHBoxLayout()
        top_row1.setSpacing(6)
        self.btn_home = QPushButton("← Home")
        self.lbl_job_badge = QLabel("New Job")
        self.lbl_job_badge.setStyleSheet(
            "background-color: #1c2436; color: #93c5fd; border: 1px solid #2e3b55; "
            "border-radius: 6px; padding: 6px 10px; font-weight: 600;"
        )

        self.btn_load_masters = QPushButton("Load Master")
        m_menu = QMenu(self.btn_load_masters)
        m_menu.addAction("Select Master Folder...", self._on_load_masters_folder)
        m_menu.addAction("Select Master Image(s) / PDF...", self._on_load_masters_files)
        self.btn_load_masters.setMenu(m_menu)

        def _make_sample_btn(text: str, mode_key: str) -> QPushButton:
            btn = QPushButton(text)
            menu = QMenu(btn)
            menu.addAction("Select Folder...", lambda: self._on_load_sample_folder(mode_key))
            menu.addAction("Select Image(s)...", lambda: self._on_load_sample_files(mode_key))
            btn.setMenu(menu)
            return btn

        self.btn_load_dome = _make_sample_btn("Load Dome", "dome")
        self.btn_load_bf = _make_sample_btn("Load Bright Field", "bf")
        self.btn_load_scanned = _make_sample_btn("Load Sample", "scanned")

        self.btn_prev = QPushButton("← Previous")
        self.btn_prev.setMinimumWidth(96)
        self.btn_next = QPushButton("Next →")
        self.btn_next.setObjectName("PrimaryButton")
        self.btn_next.setMinimumWidth(96)

        self.btn_sync_zoom = QPushButton("Sync Zoom")
        self.btn_sync_zoom.setObjectName("TogglePill")
        self.btn_sync_zoom.setCheckable(True)
        self.btn_sync_zoom.setChecked(True)

        self.btn_advanced = QPushButton("Advanced Settings")
        self.btn_defects = QPushButton("Defect Details")
        self.btn_save_job = QPushButton("Save Job")
        self.btn_start = QPushButton("Start Inspection")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.setMinimumWidth(132)

        top_row1.addWidget(self.btn_home)
        top_row1.addWidget(self.lbl_job_badge)
        top_row1.addStretch(1)
        top_row1.addWidget(self.btn_prev)
        top_row1.addWidget(self.btn_next)
        top_row1.addStretch(1)
        top_row1.addWidget(self.btn_sync_zoom)
        top_row1.addWidget(self.btn_advanced)
        top_row1.addWidget(self.btn_defects)
        top_row1.addWidget(self.btn_save_job)
        top_row1.addWidget(self.btn_start)
        root.addLayout(top_row1)

        # --- Top Toolbar Row 2: Centered View Mode & Equalize Image Controls ---
        top_row2 = QHBoxLayout()
        top_row2.setSpacing(10)

        self.btn_mode_dome = QPushButton("Dome Light")
        self.btn_mode_bf = QPushButton("Bright Field")
        self.btn_mode_scanned = QPushButton("Scanned Sample")
        self.btn_mode_diff = QPushButton("Difference Image")
        for b in (self.btn_mode_dome, self.btn_mode_bf, self.btn_mode_scanned, self.btn_mode_diff):
            b.setObjectName("ModeButton")
            b.setCheckable(True)
            b.setMinimumWidth(132)
        self.btn_mode_dome.setChecked(True)

        self.btn_equalize = QPushButton("Equalize Image")
        self.btn_equalize.setObjectName("TogglePill")
        self.btn_equalize.setCheckable(True)
        self.btn_equalize.setMinimumWidth(128)
        self.btn_equalize.setToolTip(
            "Apply HALCON equ_histo_image_rect to the Sample Image (Mask W/H configurable in Advanced Settings)"
        )

        self.btn_dev_view = QPushButton("Scaled Deviation")
        self.btn_dev_view.setObjectName("TogglePill")
        self.btn_dev_view.setCheckable(True)
        self.btn_dev_view.setMinimumWidth(132)
        self.btn_dev_view.setVisible(False)
        self.btn_dev_view.setToolTip(
            "View the 0–255 Scaled Deviation Image (scale_image_range) to verify Low-Contrast Defect thresholding"
        )

        self.btn_view_all = QPushButton("All")
        self.btn_view_all.setObjectName("TogglePill")
        self.btn_view_all.setMinimumWidth(72)
        self.btn_view_all.setToolTip(
            "Select a defect rectangle and click 'All' to view zoomed Master, Sample, Defect Region, Difference, and Heat Map together"
        )

        top_row2.addStretch()
        top_row2.addWidget(self.btn_mode_dome)
        top_row2.addWidget(self.btn_mode_bf)
        top_row2.addWidget(self.btn_mode_scanned)
        top_row2.addWidget(self.btn_mode_diff)
        top_row2.addWidget(self.btn_equalize)
        top_row2.addWidget(self.btn_dev_view)
        top_row2.addWidget(self.btn_view_all)
        top_row2.addStretch()
        root.addLayout(top_row2)

        # --- Split Viewers (Left: Master, Right: Sample / Diff) ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(8)

        # Left Panel
        left_card = QFrame()
        left_card.setObjectName("PanelCard")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 10, 12, 10)
        left_layout.setSpacing(8)

        self.lbl_left_header = QLabel("Master Image — No Folder Loaded")
        self.lbl_left_header.setObjectName("PanelHeader")
        self.lbl_left_header.setFixedHeight(26)

        left_load_widget = QWidget()
        left_load_widget.setFixedHeight(30)
        left_load_row = QHBoxLayout(left_load_widget)
        left_load_row.setContentsMargins(0, 0, 0, 0)
        left_load_row.setSpacing(6)
        left_load_row.addWidget(self.btn_load_masters)
        left_load_row.addStretch()

        self.viewer_master = SyncedImageViewer()
        self.lbl_left_footer = QLabel("Master 0 of 0")
        self.lbl_left_footer.setObjectName("PanelFooter")
        self.lbl_left_footer.setFixedHeight(20)

        left_layout.addWidget(self.lbl_left_header)
        left_layout.addWidget(left_load_widget)
        left_layout.addWidget(self.viewer_master, stretch=1)
        left_layout.addWidget(self.lbl_left_footer)

        # Right Panel
        right_card = QFrame()
        right_card.setObjectName("PanelCard")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(12, 10, 12, 10)
        right_layout.setSpacing(8)

        right_hdr_widget = QWidget()
        right_hdr_widget.setFixedHeight(26)
        right_hdr_row = QHBoxLayout(right_hdr_widget)
        right_hdr_row.setContentsMargins(0, 0, 0, 0)
        self.lbl_right_header = QLabel("Dome Light — Inspected Sample")
        self.lbl_right_header.setObjectName("PanelHeader")
        self.cb_show_rects = QCheckBox("Defect Rect")
        self.cb_show_rects.setChecked(True)
        self.cb_show_rects.setToolTip("Show/hide defect bounding rectangles across Dome, BF, and Difference views")
        self.cb_show_regions = QCheckBox("Defect Region")
        self.cb_show_regions.setChecked(True)
        self.cb_show_regions.setToolTip(
            "Show/hide exact pixel-level union defect region across Dome, BF, and Difference views"
        )
        self.cb_delta_e = QCheckBox("Delta E")
        self.cb_delta_e.setChecked(False)
        self.cb_delta_e.setVisible(False)
        self.cb_delta_e.setToolTip(
            "Enable/disable Delta E (CIELAB) color difference heatmap in Difference Image view (default: direct gray difference)"
        )
        self.lbl_match_badge = QLabel("")
        self.lbl_match_badge.setStyleSheet("color: #94a3b8; font-size: 12px;")

        right_hdr_row.addWidget(self.lbl_right_header)
        right_hdr_row.addStretch()
        right_hdr_row.addWidget(self.cb_delta_e)
        right_hdr_row.addSpacing(8)
        right_hdr_row.addWidget(self.cb_show_rects)
        right_hdr_row.addSpacing(8)
        right_hdr_row.addWidget(self.cb_show_regions)
        right_hdr_row.addSpacing(12)
        right_hdr_row.addWidget(self.lbl_match_badge)

        right_load_widget = QWidget()
        right_load_widget.setFixedHeight(30)
        right_load_row = QHBoxLayout(right_load_widget)
        right_load_row.setContentsMargins(0, 0, 0, 0)
        right_load_row.setSpacing(6)
        right_load_row.addWidget(self.btn_load_dome)
        right_load_row.addWidget(self.btn_load_bf)
        right_load_row.addWidget(self.btn_load_scanned)
        right_load_row.addStretch()

        self.viewer_sample = SyncedImageViewer()
        self.lbl_right_footer = QLabel("Load master folder and captured sample images to begin.")
        self.lbl_right_footer.setObjectName("PanelFooter")
        self.lbl_right_footer.setFixedHeight(20)

        right_layout.addWidget(right_hdr_widget)
        right_layout.addWidget(right_load_widget)
        right_layout.addWidget(self.viewer_sample, stretch=1)
        right_layout.addWidget(self.lbl_right_footer)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([660, 660])
        root.addWidget(splitter, stretch=1)

        # --- Bottom Control Card: ONLY TWO Defect Contrast Sliders alone (#1, #10) ---
        ctrl_card = QFrame()
        ctrl_card.setObjectName("ControlCard")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
        ctrl_layout.setSpacing(24)

        # Slider 1: Normal Print Contrast (0..255, default 60)
        norm_col = QVBoxLayout()
        norm_col.setSpacing(4)
        norm_lbl_row = QHBoxLayout()
        self.cb_enable_normal = QCheckBox("Normal Inspection")
        self.cb_enable_normal.setStyleSheet("font-weight: 600; color: #cbd5e1;")
        self.cb_enable_normal.setToolTip(
            "Enable/disable whole-card Normal Print Contrast inspection (gray-value diff)."
        )
        norm_hint = QLabel("(0–255 Gray Diff threshold, no edge mask)")
        norm_hint.setStyleSheet("color: #64748b; font-size: 11px;")
        norm_lbl_row.addWidget(self.cb_enable_normal)
        norm_lbl_row.addWidget(norm_hint)
        norm_lbl_row.addStretch()

        norm_row = QHBoxLayout()
        self.slider_normal_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_normal_contrast.setRange(0, 255)
        self.slider_normal_contrast.setToolTip(
            "Threshold (0–255, default 60) directly on the gray-value difference image without edge masking."
        )
        self.spin_normal_contrast = QSpinBox()
        self.spin_normal_contrast.setRange(0, 255)
        self.spin_normal_contrast.setFixedWidth(68)
        self.spin_normal_contrast.setToolTip(self.slider_normal_contrast.toolTip())
        norm_row.addWidget(self.slider_normal_contrast, stretch=1)
        norm_row.addWidget(self.spin_normal_contrast)
        norm_col.addLayout(norm_lbl_row)
        norm_col.addLayout(norm_row)

        # Slider 2: Low-Contrast Defect (Dome default 30, Bright Field default 70)
        low_col = QVBoxLayout()
        low_col.setSpacing(4)
        low_lbl_row = QHBoxLayout()
        self.cb_enable_low_contrast = QCheckBox("Low-Contrast Inspection")
        self.cb_enable_low_contrast.setStyleSheet("font-weight: 600; color: #cbd5e1;")
        self.cb_enable_low_contrast.setToolTip(
            "Enable/disable edge-masked Low-Contrast inspection (Scaled Deviation image only)."
        )
        low_hint = QLabel("(0–255 Scaled Deviation threshold, edge-masked)")
        low_hint.setStyleSheet("color: #64748b; font-size: 11px;")
        low_lbl_row.addWidget(self.cb_enable_low_contrast)
        low_lbl_row.addWidget(low_hint)
        low_lbl_row.addStretch()

        low_row_dome = QHBoxLayout()
        lbl_dome_c = QLabel("Dome:")
        lbl_dome_c.setFixedWidth(74)
        lbl_dome_c.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(0, 255)
        self.slider_contrast.setToolTip(
            "Dome / Scanned threshold (0–255, default 30) on the edge-masked Scaled Deviation Image."
        )
        self.spin_contrast = QSpinBox()
        self.spin_contrast.setRange(0, 255)
        self.spin_contrast.setFixedWidth(68)
        self.spin_contrast.setToolTip(self.slider_contrast.toolTip())
        low_row_dome.addWidget(lbl_dome_c)
        low_row_dome.addWidget(self.slider_contrast, stretch=1)
        low_row_dome.addWidget(self.spin_contrast)

        low_row_bf = QHBoxLayout()
        lbl_bf_c = QLabel("Bright Field:")
        lbl_bf_c.setFixedWidth(74)
        lbl_bf_c.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.slider_bf_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_bf_contrast.setRange(0, 255)
        self.slider_bf_contrast.setToolTip(
            "Bright Field threshold (0–255, default 70) on the edge-masked Scaled Deviation Image."
        )
        self.spin_bf_contrast = QSpinBox()
        self.spin_bf_contrast.setRange(0, 255)
        self.spin_bf_contrast.setFixedWidth(68)
        self.spin_bf_contrast.setToolTip(self.slider_bf_contrast.toolTip())
        low_row_bf.addWidget(lbl_bf_c)
        low_row_bf.addWidget(self.slider_bf_contrast, stretch=1)
        low_row_bf.addWidget(self.spin_bf_contrast)

        low_col.addLayout(low_lbl_row)
        low_col.addLayout(low_row_dome)
        low_col.addLayout(low_row_bf)

        self.dev_scale_widget = QWidget()
        dev_scale_row = QHBoxLayout(self.dev_scale_widget)
        dev_scale_row.setContentsMargins(0, 2, 0, 0)
        dev_scale_row.setSpacing(6)
        scale_lbl = QLabel("Deviation Scale Range:")
        scale_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_main_dev_mode = scale_lbl
        lbl_min = QLabel("Min:")
        lbl_min.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.sp_main_dev_min = ScaleRangeLineEdit(0.0, 0.0, 255.0, decimals=1)
        self.sp_main_dev_min.setFixedWidth(60)
        self.sp_main_dev_min.setToolTip("Type 0–255 (values > 255 map to 255; press Enter or click away to apply)")
        lbl_max = QLabel("Max:")
        lbl_max.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.sp_main_dev_max = ScaleRangeLineEdit(50.0, 0.0, 255.0, decimals=1)
        self.sp_main_dev_max.setFixedWidth(60)
        self.sp_main_dev_max.setToolTip("Type 0–255 (values > 255 map to 255; press Enter or click away to apply)")
        dev_scale_row.addWidget(scale_lbl)
        dev_scale_row.addWidget(lbl_min)
        dev_scale_row.addWidget(self.sp_main_dev_min)
        dev_scale_row.addWidget(lbl_max)
        dev_scale_row.addWidget(self.sp_main_dev_max)
        dev_scale_row.addStretch()
        self.dev_scale_widget.setVisible(False)
        low_col.addWidget(self.dev_scale_widget)

        ctrl_layout.addLayout(norm_col, stretch=1)
        ctrl_layout.addLayout(low_col, stretch=1)
        root.addWidget(ctrl_card)

        # --- Bottom Status Bar (Fixed height so Heatmap Legend never shifts image alignment) ---
        bottom_widget = QWidget()
        bottom_widget.setFixedHeight(28)
        bottom_bar = QHBoxLayout(bottom_widget)
        bottom_bar.setContentsMargins(0, 0, 0, 0)
        bottom_bar.setSpacing(12)
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet("color: #64748b; font-size: 14px;")
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setStyleSheet("color: #cbd5e1;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setVisible(False)

        self.heatmap_legend = HeatmapLegendWidget()
        self.heatmap_legend.setMinimumWidth(340)
        self.heatmap_legend.setMaximumWidth(460)
        self.heatmap_legend.setVisible(False)

        self.lbl_pixel_info = QLabel("Ctrl + Hover on image: Gray / Contrast")
        self.lbl_pixel_info.setStyleSheet("color: #94a3b8; font-size: 12px;")

        bottom_bar.addWidget(self.status_dot)
        bottom_bar.addWidget(self.lbl_status)
        bottom_bar.addWidget(self.progress_bar)
        bottom_bar.addStretch()
        bottom_bar.addWidget(self.heatmap_legend)
        bottom_bar.addSpacing(8)
        bottom_bar.addWidget(self.lbl_pixel_info)
        root.addWidget(bottom_widget)
        return page

    def _connect_signals(self) -> None:
        # Home screen
        self.btn_create_job.clicked.connect(self._on_create_new_job)
        self.btn_refresh_jobs.clicked.connect(self._refresh_saved_jobs_table)
        self.btn_open_saved_job.clicked.connect(self._on_open_selected_job)
        self.tbl_saved_jobs.doubleClicked.connect(lambda _idx: self._on_open_selected_job())
        self.btn_delete_job.clicked.connect(self._on_delete_selected_job)

        # Workspace navigation & loaders
        self.btn_home.clicked.connect(self._on_back_home)
        self.btn_save_job.clicked.connect(self._on_save_job_clicked)
        self.btn_start.clicked.connect(self._on_start_inspection)

        # Mode buttons + Top-Center Prev/Next + Equalize + Scaled Deviation + All
        self.btn_mode_dome.clicked.connect(lambda: self._on_mode_clicked("dome"))
        self.btn_mode_bf.clicked.connect(lambda: self._on_mode_clicked("bf"))
        self.btn_mode_scanned.clicked.connect(lambda: self._on_mode_clicked("scanned"))
        self.btn_mode_diff.clicked.connect(lambda: self._on_mode_clicked("diff"))
        self.btn_equalize.toggled.connect(self._on_equalize_toggled)
        self.btn_dev_view.toggled.connect(self._on_dev_view_toggled)
        self.btn_view_all.clicked.connect(self._on_open_all_views)
        self.btn_prev.clicked.connect(self._on_prev_master)
        self.btn_next.clicked.connect(self._on_next_master)

        self.btn_sync_zoom.toggled.connect(self._on_sync_toggled)
        self.btn_advanced.clicked.connect(self._on_open_advanced)
        self.btn_defects.clicked.connect(self._on_open_defect_table)

        # Overlay checkboxes & Delta E toggle
        self.cb_show_rects.toggled.connect(lambda _: self._refresh_right_panel(preserve_view=True))
        self.cb_show_regions.toggled.connect(lambda _: self._refresh_right_panel(preserve_view=True))
        self.cb_delta_e.toggled.connect(self._on_delta_e_toggled)

        # Viewer synchronization, defect rectangle click-zoom, & Ctrl+Hover pixel info
        self.viewer_master.view_changed.connect(self._on_master_view_changed)
        self.viewer_sample.view_changed.connect(self._on_sample_view_changed)
        self.viewer_sample.defect_clicked.connect(self._on_defect_rect_clicked)
        self.viewer_master.pixel_hovered.connect(self._on_pixel_hovered)
        self.viewer_sample.pixel_hovered.connect(self._on_pixel_hovered)

        # 2 Inspection Mode Toggles & Contrast Sliders <-> Spinboxes
        self.cb_enable_normal.toggled.connect(self._on_enable_normal_toggled)
        self.cb_enable_low_contrast.toggled.connect(self._on_enable_low_contrast_toggled)
        self.slider_normal_contrast.valueChanged.connect(self._on_norm_slider_changed)
        self.spin_normal_contrast.valueChanged.connect(self._on_norm_spin_changed)
        self.slider_contrast.valueChanged.connect(self._on_contrast_slider_changed)
        self.spin_contrast.valueChanged.connect(self._on_contrast_spin_changed)
        self.slider_bf_contrast.valueChanged.connect(self._on_bf_contrast_slider_changed)
        self.spin_bf_contrast.valueChanged.connect(self._on_bf_contrast_spin_changed)
        self.sp_main_dev_min.valueChanged.connect(self._on_dev_scale_changed)
        self.sp_main_dev_max.valueChanged.connect(self._on_dev_scale_changed)

    def _sync_controls_from_params(self) -> None:
        p = self.engine.params
        show_dev = bool(p.show_scaled_deviation)
        en_norm = bool(getattr(p, "enable_normal_inspection", True))
        en_low = bool(getattr(p, "enable_low_contrast_inspection", True))
        for w in (
            self.cb_enable_normal,
            self.cb_enable_low_contrast,
            self.slider_normal_contrast,
            self.spin_normal_contrast,
            self.slider_contrast,
            self.spin_contrast,
            self.slider_bf_contrast,
            self.spin_bf_contrast,
            self.cb_delta_e,
            self.sp_main_dev_min,
            self.sp_main_dev_max,
            self.btn_dev_view,
        ):
            w.blockSignals(True)
        self.cb_enable_normal.setChecked(en_norm)
        self.cb_enable_low_contrast.setChecked(en_low)
        self.slider_normal_contrast.setEnabled(en_norm)
        self.spin_normal_contrast.setEnabled(en_norm)
        self.slider_contrast.setEnabled(en_low)
        self.spin_contrast.setEnabled(en_low)
        self.slider_bf_contrast.setEnabled(en_low)
        self.spin_bf_contrast.setEnabled(en_low)
        self.slider_normal_contrast.setValue(int(p.normal_print_contrast))
        self.spin_normal_contrast.setValue(int(p.normal_print_contrast))
        self.slider_contrast.setValue(int(p.defect_contrast))
        self.spin_contrast.setValue(int(p.defect_contrast))
        bf_c = int(getattr(p, "bf_defect_contrast", 70))
        self.slider_bf_contrast.setValue(bf_c)
        self.spin_bf_contrast.setValue(bf_c)
        self.cb_delta_e.setChecked(bool(p.enable_delta_e_diff))
        is_bf = (self._last_lighting if self._active_mode == "diff" else self._active_mode) == "bf"
        smin = float(p.bf_dev_scale_min if is_bf else p.dev_scale_min)
        smax = float(p.bf_dev_scale_max if is_bf else p.dev_scale_max)
        self.lbl_main_dev_mode.setText("BF Scale Range:" if is_bf else "Dome/Scan Scale Range:")
        self.sp_main_dev_min.setValue(smin)
        self.sp_main_dev_max.setValue(smax)
        self.btn_dev_view.setVisible(show_dev)
        self.dev_scale_widget.setVisible(show_dev)
        if not show_dev and self.btn_dev_view.isChecked():
            self.btn_dev_view.setChecked(False)
        for w in (
            self.cb_enable_normal,
            self.cb_enable_low_contrast,
            self.slider_normal_contrast,
            self.spin_normal_contrast,
            self.slider_contrast,
            self.spin_contrast,
            self.slider_bf_contrast,
            self.spin_bf_contrast,
            self.cb_delta_e,
            self.sp_main_dev_min,
            self.sp_main_dev_max,
            self.btn_dev_view,
        ):
            w.blockSignals(False)

    def _update_job_badge(self) -> None:
        name = self._current_job_name or "Unsaved Job"
        mode_tag = "Saved" if self._is_saved_job else "New"
        self.lbl_job_badge.setText(f"{mode_tag}: {name}")

    def _set_status(self, text: str, color: str = "#22c55e") -> None:
        self.lbl_status.setText(text)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 14px;")

    # --- Home Screen & Job Actions ---

    def _refresh_saved_jobs_table(self) -> None:
        jobs = self.job_manager.list_jobs()
        self.tbl_saved_jobs.setRowCount(0)
        for s in jobs:
            r = self.tbl_saved_jobs.rowCount()
            self.tbl_saved_jobs.insertRow(r)
            item_name = QTableWidgetItem(s.job_name)
            item_name.setData(Qt.ItemDataRole.UserRole, s.dir_name)
            self.tbl_saved_jobs.setItem(r, 0, item_name)
            self.tbl_saved_jobs.setItem(r, 1, QTableWidgetItem(s.updated_at))
            self.tbl_saved_jobs.setItem(r, 2, QTableWidgetItem(f"{s.master_count}"))
            self.tbl_saved_jobs.setItem(r, 3, QTableWidgetItem(f"{s.total_defects}"))

    def _on_create_new_job(self) -> None:
        jname = self.edit_new_job_name.text().strip()
        if not jname:
            jname = datetime.now().strftime("Job_%Y%m%d_%H%M")
        self._current_job_name = jname
        self._is_saved_job = False
        self._saved_job_baseline_params = None
        params, saved_paths = load_config()
        self.engine = InspectionEngine(params)
        self._saved_paths = saved_paths
        self._current_index = 0
        self._toggle_master_ref = False
        self._toggle_diff_sample = False
        self._manual_norm_override = False
        self._selected_defect_id = None
        self.btn_load_masters.setText("Load Master")
        self.btn_load_dome.setText("Load Dome")
        self.btn_load_bf.setText("Load Bright Field")
        self.btn_load_scanned.setText("Load Sample")
        self._sync_controls_from_params()
        self._update_job_badge()
        self._update_navigation_buttons()
        self._refresh_all_views(preserve_view=False)
        self._set_status(f"New job '{jname}' ready — load Master folder and Sample images to inspect.", "#3b82f6")
        self.stack.setCurrentIndex(1)

    def _selected_job_dir(self) -> Optional[str]:
        row = self.tbl_saved_jobs.currentRow()
        if row < 0:
            return None
        item = self.tbl_saved_jobs.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_open_selected_job(self) -> None:
        dir_name = self._selected_job_dir()
        if not dir_name:
            QMessageBox.information(self, "Select Job", "Please select a saved job from the list.")
            return
        self.open_saved_job(dir_name)

    def open_saved_job(self, dir_name: str) -> None:
        """Load saved job results from memory/disk cache cleanly without running inspection."""
        try:
            info = self.job_manager.load_job_into_engine(dir_name, self.engine)
        except Exception as exc:
            QMessageBox.critical(self, "Load Job Error", f"Failed to open saved job:\n{exc}")
            return

        self._current_job_name = info["job_name"]
        self._is_saved_job = True
        self._saved_job_baseline_params = info["params"].copy()
        if info.get("master_folder"):
            self._saved_paths["last_master_folder"] = info["master_folder"]
        self._saved_paths["last_dome_files"] = list(info.get("dome_paths", []))
        self._saved_paths["last_bf_files"] = list(info.get("bf_paths", []))
        self._saved_paths["last_scanned_files"] = list(info.get("scanned_paths", []))

        n_masters = len(self.engine.master_paths)
        n_dome = len(self.engine.dome_paths)
        n_bf = len(self.engine.bf_paths)
        n_scanned = len(self.engine.scanned_paths)
        self.btn_load_masters.setText(f"Masters Loaded ({n_masters})" if n_masters else "Load Master")
        self.btn_load_dome.setText(f"Dome Loaded ({n_dome})" if n_dome else "Load Dome")
        self.btn_load_bf.setText(f"BF Loaded ({n_bf})" if n_bf else "Load Bright Field")
        self.btn_load_scanned.setText(f"Sample Loaded ({n_scanned})" if n_scanned else "Load Sample")

        self._current_index = 0
        self._toggle_master_ref = False
        self._toggle_diff_sample = False
        self._manual_norm_override = False
        self._selected_defect_id = None
        self._sync_controls_from_params()
        self._sync_slider_to_active_auto_contrast()
        self._update_job_badge()
        self._update_navigation_buttons()
        self._refresh_all_views(preserve_view=False)
        self._set_status(
            f"Loaded saved job '{self._current_job_name}' from cached memory (no re-inspection run).",
            "#22c55e",
        )
        self.stack.setCurrentIndex(1)

    def _on_delete_selected_job(self) -> None:
        dir_name = self._selected_job_dir()
        if not dir_name:
            return
        ans = QMessageBox.question(self, "Delete Saved Job", f"Delete saved job '{dir_name}'?")
        if ans == QMessageBox.StandardButton.Yes:
            self.job_manager.delete_job(dir_name)
            self._refresh_saved_jobs_table()

    def _on_back_home(self) -> None:
        self._refresh_saved_jobs_table()
        self.edit_new_job_name.setText(datetime.now().strftime("Job_%Y%m%d_%H%M"))
        self.stack.setCurrentIndex(0)

    def _on_save_job_clicked(self) -> None:
        if not self.engine.master_paths:
            QMessageBox.information(self, "Nothing to Save", "Load and inspect a job before saving.")
            return
        jname = self._current_job_name
        if not jname:
            text, ok = QInputDialog.getText(
                self, "Save Job", "Enter Job Name:", text=datetime.now().strftime("Job_%Y%m%d_%H%M")
            )
            if not ok or not text.strip():
                return
            jname = text.strip()
        self._save_current_job(jname)

    def _save_current_job(self, job_name: str) -> None:
        self._current_job_name = job_name
        self._set_status(f"Saving job '{job_name}' cache...", "#eab308")
        QApplication.processEvents()
        self.job_manager.save_job(job_name, self.engine, self._saved_paths.get("last_master_folder", ""))
        self._is_saved_job = True
        self._saved_job_baseline_params = self.engine.params.copy()
        self._update_job_badge()
        self._refresh_saved_jobs_table()
        self._set_status(f"Saved job '{job_name}' to cache & memory.", "#22c55e")

    # --- File Loading ---

    def _apply_loaded_masters(self, files: List[str], folder_hint: str) -> None:
        self.engine.set_masters(files)
        self._saved_paths["last_master_folder"] = folder_hint
        save_config(self.engine.params, self._saved_paths)
        self._current_index = 0
        self._toggle_master_ref = False
        self._toggle_diff_sample = False
        self._selected_defect_id = None
        self.btn_load_masters.setText(f"Masters Loaded ({len(files)})")
        self._refresh_all_views(preserve_view=False)
        self._update_navigation_buttons()
        self._set_status(f"Loaded {len(files)} master(s).", "#3b82f6")

    def _on_load_masters_folder(self) -> None:
        start_dir = self._saved_paths.get("last_master_folder") or os.getcwd()
        folder = QFileDialog.getExistingDirectory(self, "Select Master Folder", start_dir)
        if not folder:
            return
        try:
            files = list_supported_master_files(folder)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to read master folder:\n{exc}")
            return
        if not files:
            QMessageBox.warning(
                self, "No Masters Found", f"No supported images or PDFs found in:\n{folder}"
            )
            return
        self._apply_loaded_masters(files, folder)

    def _on_load_masters_files(self) -> None:
        start_dir = self._saved_paths.get("last_master_folder") or os.getcwd()
        raw_files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Master Image(s) or PDF",
            start_dir,
            "Masters (*.bmp *.png *.tif *.tiff *.jpg *.jpeg *.pdf);;PDF Files (*.pdf);;Images (*.bmp *.png *.tif *.tiff *.jpg *.jpeg);;All Files (*)",
        )
        if not raw_files:
            return
        try:
            files = expand_master_paths(raw_files)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load master file(s):\n{exc}")
            return
        if not files:
            QMessageBox.warning(self, "No Masters Found", "No valid master images or PDF pages selected.")
            return
        self._apply_loaded_masters(files, os.path.dirname(raw_files[0]))

    def _sample_mode_meta(self, mode: str) -> tuple[str, str]:
        if mode == "dome":
            return "Dome Light", "last_dome_files"
        if mode == "bf":
            return "Bright Field", "last_bf_files"
        return "Scanned Sample", "last_scanned_files"

    def _apply_loaded_samples(self, mode: str, valid: List[str]) -> None:
        label, key = self._sample_mode_meta(mode)
        try:
            self._set_status(f"Loading {label} image(s)...", "#eab308")
            QApplication.processEvents()
            self.engine.set_sample_images(mode, valid)
            self._saved_paths[key] = valid
            save_config(self.engine.params, self._saved_paths)
            self._set_status(f"Loaded {len(valid)} {label} image(s).", "#3b82f6")
            if mode == "dome":
                self.btn_load_dome.setText(f"Dome Loaded ({len(valid)})")
            elif mode == "bf":
                self.btn_load_bf.setText(f"BF Loaded ({len(valid)})")
            else:
                self.btn_load_scanned.setText(f"Sample Loaded ({len(valid)})")
            self._refresh_right_panel(preserve_view=False)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load {label} image:\n{exc}")
            self._set_status(f"Failed to load {label} image.", "#ef4444")

    def _on_load_sample_folder(self, mode: str) -> None:
        label, key = self._sample_mode_meta(mode)
        prev = self._saved_paths.get(key) or []
        start_dir = os.path.dirname(prev[0]) if prev else os.getcwd()
        folder = QFileDialog.getExistingDirectory(self, f"Select {label} Folder", start_dir)
        if not folder:
            return
        valid = list_supported_images(folder)
        if not valid:
            QMessageBox.warning(
                self, "No Images Found", f"No supported images (BMP/PNG/TIFF/JPEG) found in:\n{folder}"
            )
            return
        self._apply_loaded_samples(mode, valid)

    def _on_load_sample_files(self, mode: str) -> None:
        label, key = self._sample_mode_meta(mode)
        prev = self._saved_paths.get(key) or []
        start_dir = os.path.dirname(prev[0]) if prev else os.getcwd()
        files, _ = QFileDialog.getOpenFileNames(
            self,
            f"Select {label} Captured Image(s)",
            start_dir,
            "Images (*.bmp *.png *.tif *.tiff *.jpg *.jpeg);;All Files (*)",
        )
        valid = validate_image_paths(files)
        if not valid:
            return
        self._apply_loaded_samples(mode, valid)

    # --- Inspection Execution ---

    def _on_start_inspection(self) -> None:
        if not self.engine.master_paths:
            QMessageBox.information(self, "Missing Masters", "Please load a Master Images folder first.")
            return
        if not self.engine.dome_paths and not self.engine.bf_paths and not self.engine.scanned_paths:
            if self._is_saved_job:
                # Re-load source images from saved paths if needed for full re-run
                try:
                    if self._saved_paths.get("last_dome_files"):
                        valid_d = validate_image_paths(self._saved_paths["last_dome_files"])
                        if valid_d:
                            self.engine.set_sample_images("dome", valid_d)
                    if self._saved_paths.get("last_bf_files"):
                        valid_b = validate_image_paths(self._saved_paths["last_bf_files"])
                        if valid_b:
                            self.engine.set_sample_images("bf", valid_b)
                    if self._saved_paths.get("last_scanned_files"):
                        valid_s = validate_image_paths(self._saved_paths["last_scanned_files"])
                        if valid_s:
                            self.engine.set_sample_images("scanned", valid_s)
                except Exception:
                    pass
            if not self.engine.dome_paths and not self.engine.bf_paths and not self.engine.scanned_paths:
                QMessageBox.information(
                    self, "Missing Samples", "Please load at least one Dome, Bright Field, or Scanned Sample image."
                )
                return
        if self._inspect_worker and self._inspect_worker.isRunning():
            return

        # Ask Job Name before starting new inspection (#3)
        if not self._current_job_name:
            default_name = datetime.now().strftime("Job_%Y%m%d_%H%M")
            jname, ok = QInputDialog.getText(self, "Job Name", "Enter Inspection Job Name:", text=default_name)
            if not ok or not jname.strip():
                return
            self._current_job_name = jname.strip()
            self._update_job_badge()

        # Ensure sample image objects loaded if came from a saved job metadata path
        try:
            if self.engine.dome_paths and not self.engine._dome_himages:
                self.engine.set_sample_images("dome", validate_image_paths(self.engine.dome_paths))
            if self.engine.bf_paths and not self.engine._bf_himages:
                self.engine.set_sample_images("bf", validate_image_paths(self.engine.bf_paths))
            if self.engine.scanned_paths and not self.engine._scanned_himages:
                self.engine.set_sample_images("scanned", validate_image_paths(self.engine.scanned_paths))
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Could not load sample images for full re-inspection:\n{exc}")
            return

        # If running from an existing Saved Job, prompt to save results when finished
        self._pending_ask_save_after_full = bool(self._is_saved_job)
        self._manual_norm_override = False
        self._selected_defect_id = None

        self.btn_start.setEnabled(False)
        self.btn_load_masters.setEnabled(False)
        self.btn_load_dome.setEnabled(False)
        self.btn_load_bf.setEnabled(False)
        self.btn_load_scanned.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_status("Starting inspection...", "#eab308")

        self._inspect_worker = InspectionWorker(self.engine, start_index=self._current_index, force=True)
        self._inspect_worker.progress.connect(self._on_inspect_progress)
        self._inspect_worker.step_completed.connect(self._on_inspect_step_done)
        self._inspect_worker.finished_all.connect(self._on_inspect_finished)
        self._inspect_worker.failed.connect(self._on_inspect_failed)
        self._inspect_worker.start()

    def _on_inspect_progress(self, done: int, total: int, msg: str) -> None:
        pct = int(round(100.0 * done / max(1, total)))
        self.progress_bar.setValue(pct)
        self._set_status(msg, "#eab308")

    def _sync_slider_to_active_auto_contrast(self) -> None:
        if self._manual_norm_override:
            return
        res = self._active_lighting_result()
        if res is not None and res.used_normal_contrast is not None:
            target = int(res.used_normal_contrast)
            if (
                int(self.engine.params.normal_print_contrast) != target
                or self.slider_normal_contrast.value() != target
                or self.spin_normal_contrast.value() != target
            ):
                self.engine.params.normal_print_contrast = target
                self._sync_controls_from_params()
                save_config(self.engine.params, self._saved_paths)

    def _on_inspect_step_done(self, master_idx: int, mode: str) -> None:
        if master_idx == self._current_index:
            self._sync_slider_to_active_auto_contrast()
            self._refresh_right_panel(preserve_view=False)

    def _on_inspect_finished(self, cancelled: bool) -> None:
        self.btn_start.setEnabled(True)
        self.btn_load_masters.setEnabled(True)
        self.btn_load_dome.setEnabled(True)
        self.btn_load_bf.setEnabled(True)
        self.btn_load_scanned.setEnabled(True)
        self.progress_bar.setVisible(False)
        self._sync_slider_to_active_auto_contrast()
        self._refresh_right_panel(preserve_view=True)

        if cancelled:
            self._set_status("Inspection Cancelled", "#eab308")
            self._pending_ask_save_after_full = False
            return

        if self._pending_ask_save_after_full and self._is_saved_job:
            self._pending_ask_save_after_full = False
            ans = QMessageBox.question(
                self,
                "Save Updated Job Results",
                f"Re-inspection finished for '{self._current_job_name}'.\n"
                "Do you want to save the updated results to job memory?",
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._save_current_job(self._current_job_name)
            else:
                self._set_status(
                    f"Showing updated preview (original saved memory for '{self._current_job_name}' kept unchanged).",
                    "#eab308",
                )
        elif self._is_saved_job:
            ans = QMessageBox.question(
                self,
                "Save Updated Job Results",
                f"Inspection finished for saved job '{self._current_job_name}'.\n"
                "Do you want to save the updated results to job memory?",
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._save_current_job(self._current_job_name)
            else:
                self._set_status(
                    f"Showing updated preview (original saved memory for '{self._current_job_name}' kept unchanged).",
                    "#eab308",
                )
        else:
            # Never auto-save new/unsaved runs; only persist when the user clicks Save Job
            self._set_status("Inspection Completed — click 'Save Job' to save results to job memory.", "#22c55e")

    def _on_inspect_failed(self, err: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_load_masters.setEnabled(True)
        self.btn_load_dome.setEnabled(True)
        self.btn_load_bf.setEnabled(True)
        self.btn_load_scanned.setEnabled(True)
        self.progress_bar.setVisible(False)
        self._pending_ask_save_after_full = False
        self._set_status(f"Inspection Error: {err}", "#ef4444")
        QMessageBox.critical(self, "Inspection Error", err)

    # --- Mode & Repeated Click Toggling ---

    def _on_mode_clicked(self, mode: str) -> None:
        if mode in ("dome", "bf", "scanned"):
            if self._active_mode == mode:
                self._toggle_master_ref = not self._toggle_master_ref
            else:
                self._active_mode = mode
                self._last_lighting = mode
                self._toggle_master_ref = False
                self._selected_defect_id = None
        elif mode == "diff":
            if self._active_mode == "diff":
                self._toggle_diff_sample = not self._toggle_diff_sample
            else:
                self._active_mode = "diff"
                self._toggle_diff_sample = False

        self.btn_mode_dome.setChecked(self._active_mode == "dome")
        self.btn_mode_bf.setChecked(self._active_mode == "bf")
        self.btn_mode_scanned.setChecked(self._active_mode == "scanned")
        self.btn_mode_diff.setChecked(self._active_mode == "diff")
        self._sync_controls_from_params()
        self._sync_slider_to_active_auto_contrast()
        self._refresh_left_panel(preserve_view=True)
        self._refresh_right_panel(preserve_view=True)

    def _on_delta_e_toggled(self, checked: bool) -> None:
        self.engine.params.enable_delta_e_diff = bool(checked)
        save_config(self.engine.params, self._saved_paths)
        self._refresh_right_panel(preserve_view=True)

    def _on_equalize_toggled(self, checked: bool) -> None:
        if checked:
            if self.btn_dev_view.isChecked():
                self.btn_dev_view.blockSignals(True)
                self.btn_dev_view.setChecked(False)
                self.btn_dev_view.blockSignals(False)
            if self._active_mode in ("dome", "bf", "scanned") and self._toggle_master_ref:
                self._toggle_master_ref = False
            elif self._active_mode == "diff" and not self._toggle_diff_sample:
                self._toggle_diff_sample = True
        self._refresh_right_panel(preserve_view=True)

    def _on_dev_view_toggled(self, checked: bool) -> None:
        if checked and self.btn_equalize.isChecked():
            self.btn_equalize.blockSignals(True)
            self.btn_equalize.setChecked(False)
            self.btn_equalize.blockSignals(False)
        self._refresh_right_panel(preserve_view=True)

    # --- Master Navigation (Cached!) ---

    def _on_prev_master(self) -> None:
        if self._current_index > 0:
            self._current_index -= 1
            self._on_master_switched()

    def _on_next_master(self) -> None:
        if self._current_index + 1 < len(self.engine.master_paths):
            self._current_index += 1
            self._on_master_switched()

    def _on_master_switched(self) -> None:
        self._toggle_master_ref = False
        self._toggle_diff_sample = False
        self._selected_defect_id = None
        self._manual_norm_override = False
        self._update_navigation_buttons()
        if not self._is_saved_job:
            mc = self.engine.cache.get(self._current_index)
            if mc is not None:
                for mode in ("dome", "bf", "scanned"):
                    res = self.engine._get_mode_result(mc, mode)
                    if res is not None and (res._cached_extras or res.sample_aligned_rgb is not None):
                        p_mode = self.engine.params.copy()
                        if res.used_normal_contrast is not None:
                            p_mode.normal_print_contrast = int(res.used_normal_contrast)
                        self.engine.reinspect_from_cache(self._current_index, mode, p_mode)
        self._sync_slider_to_active_auto_contrast()
        self._refresh_all_views(preserve_view=False)

    def _update_navigation_buttons(self) -> None:
        total = len(self.engine.master_paths)
        self.btn_prev.setEnabled(total > 0 and self._current_index > 0)
        self.btn_next.setEnabled(total > 0 and self._current_index < total - 1)

    # --- Rendering Left & Right Panels ---

    def _refresh_all_views(self, preserve_view: bool = False) -> None:
        self._refresh_left_panel(preserve_view=preserve_view)
        self._refresh_right_panel(preserve_view=preserve_view)

    def _refresh_left_panel(self, preserve_view: bool = False) -> None:
        total = len(self.engine.master_paths)
        if total == 0:
            self.lbl_left_header.setText("Master Image — No Folder Loaded")
            self.lbl_left_footer.setText("Master 0 of 0")
            self.viewer_master.clear_image()
            return

        mc = self.engine.cache[self._current_index]
        idx_str = f"{self._current_index + 1:02d}"
        self.lbl_left_header.setText(f"Master Image — {idx_str}  ({mc.master_name})")
        self.lbl_left_footer.setText(f"Master {self._current_index + 1} of {total}")
        res = self._active_lighting_result()
        if res is not None and (res.master_raw_aligned_rgb is not None or res.master_aligned_rgb is not None):
            arr = res.master_raw_aligned_rgb if res.master_raw_aligned_rgb is not None else res.master_aligned_rgb
        else:
            arr = self.engine.get_master_preview(self._current_index)
        self.viewer_master.set_image(arr, preserve_view=preserve_view)

    def _active_lighting_result(self) -> Optional[LightingInspectionResult]:
        mc = self.engine.cache.get(self._current_index)
        if mc is None:
            return None
        mode = self._last_lighting if self._active_mode == "diff" else self._active_mode
        return self.engine._get_mode_result(mc, mode)

    def _refresh_right_panel(self, preserve_view: bool = True) -> None:
        lighting_mode = self._last_lighting if self._active_mode == "diff" else self._active_mode
        lighting_name = (
            "Bright Field"
            if lighting_mode == "bf"
            else ("Scanned Sample" if lighting_mode == "scanned" else "Dome Light")
        )
        res = self._active_lighting_result()

        show_dev_view = bool(self.engine.params.show_scaled_deviation) and self.btn_dev_view.isChecked()
        self.heatmap_legend.setVisible(False)
        self.cb_delta_e.setVisible(self._active_mode == "diff" and not self._toggle_diff_sample and not show_dev_view)
        if res is None:
            self.lbl_right_header.setText(f"{lighting_name} — Not Inspected")
            self.lbl_match_badge.setText("")
            self.lbl_right_footer.setText("Click 'Start Inspection' to inspect loaded masters.")
            self.lbl_right_footer.setStyleSheet("color: #94a3b8; font-size: 12px;")
            self.viewer_sample.clear_image()
            self._update_defect_dialog([])
            return

        if res.status == "Inspection Failed":
            self.lbl_right_header.setText(f"{lighting_name} — Inspection Failed")
            conf_txt = f"Conf: {res.match_info.confidence:.3f}" if res.match_info else ""
            self.lbl_match_badge.setText(conf_txt)
            self.lbl_right_footer.setText(f"INSPECTION FAILED • {res.status_message}")
            self.lbl_right_footer.setStyleSheet("color: #f59e0b; font-size: 12px; font-weight: 600;")
            self.viewer_sample.clear_image()
            self._update_defect_dialog([])
            return

        if res.status == "Not Inspected" or res.sample_aligned_rgb is None:
            self.lbl_right_header.setText(f"{lighting_name} — Not Inspected")
            self.lbl_match_badge.setText("")
            self.lbl_right_footer.setText(res.status_message or "Image not loaded for this mode.")
            self.lbl_right_footer.setStyleSheet("color: #94a3b8; font-size: 12px;")
            self.viewer_sample.clear_image()
            self._update_defect_dialog([])
            return

        if res.match_info:
            self.lbl_match_badge.setText(
                f"Match: {res.match_info.confidence * 100:.1f}%  |  {res.processing_time_sec:.2f}s"
            )

        show_rects = self.cb_show_rects.isChecked()
        show_regions = self.cb_show_regions.isChecked()
        show_mask = bool(self.engine.params.show_edge_mask)
        use_eq = self.btn_equalize.isChecked()
        mw = max(3, int(self.engine.params.equalize_mask_width))
        mh = max(3, int(self.engine.params.equalize_mask_height))
        img_to_show: Optional[np.ndarray] = None
        contrast_map: Optional[np.ndarray] = None
        delta_e_map: Optional[np.ndarray] = None
        is_diff_view = False
        is_delta_e_view = False
        contrast_label = "Gray Diff (ΔI)"

        if show_dev_view:
            is_bf_view = lighting_mode == "bf"
            smin = float(self.engine.params.bf_dev_scale_min if is_bf_view else self.engine.params.dev_scale_min)
            smax = max(smin + 1.0, float(self.engine.params.bf_dev_scale_max if is_bf_view else self.engine.params.dev_scale_max))
            self.lbl_right_header.setText(
                f"{lighting_name} — Scaled Deviation [{smin:.1f}..{smax:.1f} → 0..255]"
            )
            img_to_show = self.engine.get_scaled_deviation_rgb(res, self.engine.params)
            contrast_map = res.scaled_deviation_map
            is_diff_view = True
            contrast_label = "Scaled Dev"
        elif self._active_mode in ("dome", "bf", "scanned"):
            if self._toggle_master_ref:
                self.lbl_right_header.setText(f"{lighting_name} — Colour Corrected Master Reference (Toggled)")
                img_to_show = res.master_aligned_rgb if res.master_aligned_rgb is not None else res.master_raw_aligned_rgb
            else:
                if use_eq:
                    self.lbl_right_header.setText(f"{lighting_name} — Inspected Sample [Equalized {mw}×{mh}]")
                    img_to_show = self.engine.get_equalized_sample_rgb(res, mw, mh)
                else:
                    self.lbl_right_header.setText(f"{lighting_name} — Inspected Sample")
                    img_to_show = res.sample_aligned_rgb
        else:  # Difference Image mode
            if self._toggle_diff_sample:
                if use_eq:
                    self.lbl_right_header.setText(f"{lighting_name} — Aligned Sample (Toggled) [Equalized {mw}×{mh}]")
                    img_to_show = self.engine.get_equalized_sample_rgb(res, mw, mh)
                else:
                    self.lbl_right_header.setText(f"{lighting_name} — Aligned Sample (Toggled)")
                    img_to_show = res.sample_aligned_rgb
            else:
                diff_src_lbl = (
                    "CC-Master vs BF"
                    if lighting_mode == "bf"
                    else ("CC-Master vs Scanned" if lighting_mode == "scanned" else "CC-Master vs Dome")
                )
                is_diff_view = True
                contrast_map = res.difference_contrast_map
                if contrast_map is None and res.sample_aligned_rgb is not None:
                    ref_rgb = res.master_aligned_rgb if res.master_aligned_rgb is not None else res.master_raw_aligned_rgb
                    if ref_rgb is not None and ref_rgb.shape == res.sample_aligned_rgb.shape:
                        sg = np.dot(res.sample_aligned_rgb[..., :3], [0.299, 0.587, 0.114])
                        mg = np.dot(ref_rgb[..., :3], [0.299, 0.587, 0.114])
                        contrast_map = np.clip(np.rint(np.abs(sg - mg)), 0, 255).astype(np.uint8)
                        res.difference_contrast_map = contrast_map

                if bool(self.engine.params.enable_delta_e_diff):
                    self.lbl_right_header.setText(f"Difference Image — Delta E ({diff_src_lbl})")
                    img_to_show = res.difference_heatmap_rgb
                    delta_e_map = res.difference_delta_e_map
                    is_delta_e_view = True
                    self.heatmap_legend.set_max_val(res.difference_max_val)
                    self.heatmap_legend.setVisible(True)
                else:
                    self.lbl_right_header.setText(f"Difference Image — Gray Diff ({diff_src_lbl})")
                    if contrast_map is not None:
                        img_to_show = np.stack([contrast_map, contrast_map, contrast_map], axis=-1)
                    else:
                        img_to_show = None

        self.viewer_sample.set_image(
            img_to_show,
            preserve_view=preserve_view,
            contrast_map=contrast_map,
            is_diff_mode=is_diff_view,
            delta_e_map=delta_e_map,
            is_delta_e_mode=is_delta_e_view,
            contrast_label=contrast_label,
        )
        rect_pad = float(getattr(self.engine.params, "defect_rect_dilation", 0))
        self.viewer_sample.set_defects(
            res.defects,
            visible=show_rects,
            rect_pad=rect_pad,
            selected_id=self._selected_defect_id,
        )
        self.viewer_sample.set_defect_region_overlay(res.defect_region_overlay_rgba, visible=show_regions)
        self.viewer_sample.set_edge_mask_overlay(res.edge_mask_overlay_rgba, visible=show_mask)

        if res.status == "PASS":
            self.lbl_right_footer.setText("PASS • 0 defects detected")
            self.lbl_right_footer.setStyleSheet("color: #22c55e; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_right_footer.setText(f"FAIL • {res.status_message}")
            self.lbl_right_footer.setStyleSheet("color: #ef4444; font-size: 12px; font-weight: 600;")

        self._update_defect_dialog(res.defects)

    # --- Synchronized Zoom & Pan ---

    def _on_sync_toggled(self, checked: bool) -> None:
        self._sync_zoom = checked

    def _on_pixel_hovered(self, text: str) -> None:
        if text:
            self.lbl_pixel_info.setText(text)
            self.lbl_pixel_info.setStyleSheet("color: #38bdf8; font-size: 12px; font-weight: 600;")
        else:
            self.lbl_pixel_info.setText("Ctrl + Hover on image: Gray / Contrast")
            self.lbl_pixel_info.setStyleSheet("color: #94a3b8; font-size: 12px;")

    def _on_master_view_changed(self, rel_zoom: float, ncx: float, ncy: float) -> None:
        if self._sync_zoom:
            self.viewer_sample.apply_normalized_view(rel_zoom, ncx, ncy, emit=False)

    def _on_sample_view_changed(self, rel_zoom: float, ncx: float, ncy: float) -> None:
        if self._sync_zoom:
            self.viewer_master.apply_normalized_view(rel_zoom, ncx, ncy, emit=False)

    # --- Sliders & Dynamic Re-Inspection ---

    def _on_enable_normal_toggled(self, checked: bool) -> None:
        self.engine.params.enable_normal_inspection = bool(checked)
        self.slider_normal_contrast.setEnabled(bool(checked))
        self.spin_normal_contrast.setEnabled(bool(checked))
        self._slider_debounce.start()

    def _on_enable_low_contrast_toggled(self, checked: bool) -> None:
        self.engine.params.enable_low_contrast_inspection = bool(checked)
        self.slider_contrast.setEnabled(bool(checked))
        self.spin_contrast.setEnabled(bool(checked))
        self.slider_bf_contrast.setEnabled(bool(checked))
        self.spin_bf_contrast.setEnabled(bool(checked))
        self._slider_debounce.start()

    def _on_norm_slider_changed(self, val: int) -> None:
        self._manual_norm_override = True
        self.spin_normal_contrast.blockSignals(True)
        self.spin_normal_contrast.setValue(val)
        self.spin_normal_contrast.blockSignals(False)
        self.engine.params.normal_print_contrast = val
        self._slider_debounce.start()

    def _on_norm_spin_changed(self, val: int) -> None:
        self._manual_norm_override = True
        self.slider_normal_contrast.blockSignals(True)
        self.slider_normal_contrast.setValue(val)
        self.slider_normal_contrast.blockSignals(False)
        self.engine.params.normal_print_contrast = val
        self._slider_debounce.start()

    def _on_contrast_slider_changed(self, val: int) -> None:
        self.spin_contrast.blockSignals(True)
        self.spin_contrast.setValue(val)
        self.spin_contrast.blockSignals(False)
        self.engine.params.defect_contrast = val
        self._slider_debounce.start()

    def _on_contrast_spin_changed(self, val: int) -> None:
        self.slider_contrast.blockSignals(True)
        self.slider_contrast.setValue(val)
        self.slider_contrast.blockSignals(False)
        self.engine.params.defect_contrast = val
        self._slider_debounce.start()

    def _on_bf_contrast_slider_changed(self, val: int) -> None:
        self.spin_bf_contrast.blockSignals(True)
        self.spin_bf_contrast.setValue(val)
        self.spin_bf_contrast.blockSignals(False)
        self.engine.params.bf_defect_contrast = val
        self._slider_debounce.start()

    def _on_bf_contrast_spin_changed(self, val: int) -> None:
        self.slider_bf_contrast.blockSignals(True)
        self.slider_bf_contrast.setValue(val)
        self.slider_bf_contrast.blockSignals(False)
        self.engine.params.bf_defect_contrast = val
        self._slider_debounce.start()

    def _on_dev_scale_changed(self, _val: float) -> None:
        smin = max(0.0, min(255.0, float(self.sp_main_dev_min.value())))
        smax = max(0.0, min(255.0, float(self.sp_main_dev_max.value())))
        if smax < smin:
            smax = smin
            self.sp_main_dev_max.blockSignals(True)
            self.sp_main_dev_max.setValue(smax)
            self.sp_main_dev_max.blockSignals(False)
        is_bf = (self._last_lighting if self._active_mode == "diff" else self._active_mode) == "bf"
        if is_bf:
            self.engine.params.bf_dev_scale_min = smin
            self.engine.params.bf_dev_scale_max = smax
        else:
            self.engine.params.dev_scale_min = smin
            self.engine.params.dev_scale_max = smax
        self._slider_debounce.start()

    def _apply_slider_reinspect(self) -> None:
        save_config(self.engine.params, self._saved_paths)
        mc = self.engine.cache.get(self._current_index)
        if mc is None or (mc.dome is None and mc.bf is None and mc.scanned is None):
            return

        ask_save = False
        all_masters = False
        if self._is_saved_job and self._saved_job_baseline_params is not None:
            if (
                self.engine.params.enable_normal_inspection != self._saved_job_baseline_params.enable_normal_inspection
                or self.engine.params.enable_low_contrast_inspection != self._saved_job_baseline_params.enable_low_contrast_inspection
                or self.engine.params.normal_print_contrast != self._saved_job_baseline_params.normal_print_contrast
                or self.engine.params.defect_contrast != self._saved_job_baseline_params.defect_contrast
                or self.engine.params.bf_defect_contrast != self._saved_job_baseline_params.bf_defect_contrast
                or self.engine.params.dev_scale_min != self._saved_job_baseline_params.dev_scale_min
                or self.engine.params.dev_scale_max != self._saved_job_baseline_params.dev_scale_max
                or self.engine.params.bf_dev_scale_min != self._saved_job_baseline_params.bf_dev_scale_min
                or self.engine.params.bf_dev_scale_max != self._saved_job_baseline_params.bf_dev_scale_max
            ):
                ans = QMessageBox.question(
                    self,
                    "Settings Changed on Saved Job",
                    f"Contrast settings changed for saved job '{self._current_job_name}'.\n"
                    "Do you want to re-run inspection with these settings?",
                )
                if ans != QMessageBox.StandardButton.Yes:
                    self.engine.params.enable_normal_inspection = self._saved_job_baseline_params.enable_normal_inspection
                    self.engine.params.enable_low_contrast_inspection = self._saved_job_baseline_params.enable_low_contrast_inspection
                    self.engine.params.normal_print_contrast = self._saved_job_baseline_params.normal_print_contrast
                    self.engine.params.defect_contrast = self._saved_job_baseline_params.defect_contrast
                    self.engine.params.bf_defect_contrast = self._saved_job_baseline_params.bf_defect_contrast
                    self.engine.params.dev_scale_min = self._saved_job_baseline_params.dev_scale_min
                    self.engine.params.dev_scale_max = self._saved_job_baseline_params.dev_scale_max
                    self.engine.params.bf_dev_scale_min = self._saved_job_baseline_params.bf_dev_scale_min
                    self.engine.params.bf_dev_scale_max = self._saved_job_baseline_params.bf_dev_scale_max
                    self._sync_controls_from_params()
                    save_config(self.engine.params, self._saved_paths)
                    return
                ask_save = True
                all_masters = True

        if self._reinspect_worker and self._reinspect_worker.isRunning():
            self._reinspect_pending = True
            return

        self._set_status("Updating inspection parameters...", "#eab308")
        self._reinspect_worker = ReinspectWorker(
            self.engine,
            self._current_index,
            self.engine.params,
            all_masters=all_masters,
            ask_save=ask_save,
        )
        self._reinspect_worker.done.connect(self._on_reinspect_done)
        self._reinspect_worker.failed.connect(lambda e: self._set_status(f"Update error: {e}", "#ef4444"))
        self._reinspect_worker.start()

    def _on_reinspect_done(self, idx: int) -> None:
        if idx == self._current_index:
            self._refresh_right_panel(preserve_view=True)
        self._set_status("Inspection Completed", "#22c55e")
        was_ask_save = bool(self._reinspect_worker and self._reinspect_worker.ask_save)
        if self._reinspect_pending:
            self._reinspect_pending = False
            self._apply_slider_reinspect()
            return
        if was_ask_save and self._is_saved_job:
            ans = QMessageBox.question(
                self,
                "Save Updated Job Results",
                f"Re-inspection finished for '{self._current_job_name}'.\n"
                "Do you want to save the updated results to job memory?",
            )
            if ans == QMessageBox.StandardButton.Yes:
                self._save_current_job(self._current_job_name)
            else:
                self._set_status(
                    f"Showing updated preview (saved memory for '{self._current_job_name}' unchanged).",
                    "#eab308",
                )

    # --- Dialogs ---

    def _on_open_advanced(self) -> None:
        dlg = AdvancedSettingsDialog(self.engine.params, self)
        dlg.setStyleSheet(DARK_STYLESHEET)
        if dlg.exec():
            new_p = dlg.get_parameters()
            old_p = self.engine.params
            need_realign = (
                new_p.enable_optical_flow != old_p.enable_optical_flow
                or abs(new_p.matching_confidence_threshold - old_p.matching_confidence_threshold) > 1e-4
            )
            need_det_rerun = asdict(new_p) != asdict(old_p)

            # Check if Saved Job has detection-affecting parameter changes (#5)
            view_only_diff = (
                new_p.show_edge_mask != old_p.show_edge_mask
                or new_p.enable_delta_e_diff != old_p.enable_delta_e_diff
                or new_p.show_scaled_deviation != old_p.show_scaled_deviation
                or new_p.equalize_mask_width != old_p.equalize_mask_width
                or new_p.equalize_mask_height != old_p.equalize_mask_height
                or new_p.defect_rect_dilation != old_p.defect_rect_dilation
                or abs(new_p.defect_zoom_level - old_p.defect_zoom_level) > 1e-4
            )
            det_keys_changed = False
            old_d, new_d = asdict(old_p), asdict(new_p)
            for k in old_d:
                if k not in (
                    "show_edge_mask",
                    "enable_delta_e_diff",
                    "show_scaled_deviation",
                    "equalize_mask_width",
                    "equalize_mask_height",
                    "defect_rect_dilation",
                    "defect_zoom_level",
                ) and old_d[k] != new_d[k]:
                    det_keys_changed = True
                    break

            if self._is_saved_job and det_keys_changed and self.engine.master_paths:
                ans = QMessageBox.question(
                    self,
                    "Settings Changed on Saved Job",
                    f"Inspection settings changed for saved job '{self._current_job_name}'.\n"
                    "Do you want to re-run inspection with these settings?",
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return

            self.engine.params = new_p
            self._sync_controls_from_params()
            if not old_p.show_scaled_deviation and new_p.show_scaled_deviation:
                self.btn_dev_view.setChecked(True)
            save_config(self.engine.params, self._saved_paths)

            if need_realign and self.engine.master_paths:
                self._pending_ask_save_after_full = self._is_saved_job
                self._on_start_inspection()
            elif det_keys_changed and self.engine.master_paths:
                self._set_status("Re-running detection with updated settings...", "#eab308")
                self._reinspect_worker = ReinspectWorker(
                    self.engine,
                    self._current_index,
                    self.engine.params,
                    all_masters=self._is_saved_job,
                    ask_save=self._is_saved_job,
                )
                self._reinspect_worker.done.connect(self._on_reinspect_done)
                self._reinspect_worker.failed.connect(lambda e: self._set_status(f"Update error: {e}", "#ef4444"))
                self._reinspect_worker.start()
            elif view_only_diff or not need_det_rerun:
                self._refresh_right_panel(preserve_view=True)

    def _on_open_defect_table(self) -> None:
        res = self._active_lighting_result()
        defects = res.defects if res else []
        if self._defect_dialog is None:
            self._defect_dialog = DefectTableDialog(defects, parent=self)
            self._defect_dialog.setStyleSheet(DARK_STYLESHEET)
            self._defect_dialog.zoom_to_defect.connect(self._on_zoom_to_defect)
        else:
            self._defect_dialog.update_defects(defects)
        self._defect_dialog.show()
        self._defect_dialog.raise_()

    def _update_defect_dialog(self, defects) -> None:
        if self._defect_dialog is not None and self._defect_dialog.isVisible():
            self._defect_dialog.update_defects(defects)

    def _on_defect_rect_clicked(self, defect_id: int) -> None:
        res = self._active_lighting_result()
        if res is None or not res.defects:
            return
        target = next((d for d in res.defects if d.defect_id == defect_id), None)
        if target is None:
            return
        self._selected_defect_id = defect_id
        rect_pad = float(getattr(self.engine.params, "defect_rect_dilation", 0))
        self.viewer_sample.set_defects(
            res.defects,
            visible=self.cb_show_rects.isChecked(),
            rect_pad=rect_pad,
            selected_id=self._selected_defect_id,
        )
        zoom = float(getattr(self.engine.params, "defect_zoom_level", 4.0))
        self.viewer_master.focus_on_bbox(target.bbox_rc, zoom=zoom)
        self.viewer_sample.focus_on_bbox(target.bbox_rc, zoom=zoom)
        self._set_status(
            f"Selected Defect #{defect_id} ({target.defect_type}) — zoomed Master & Sample ({zoom:.1f}×). Click 'All' for 5-view comparison.",
            "#38bdf8",
        )

    def _on_open_all_views(self) -> None:
        res = self._active_lighting_result()
        if res is None or res.sample_aligned_rgb is None or not res.defects:
            QMessageBox.information(
                self, "All Defect Views", "No inspected defects available in the current view."
            )
            return
        sel_id = self._selected_defect_id
        if sel_id is None or not any(d.defect_id == sel_id for d in res.defects):
            if len(res.defects) == 1:
                sel_id = res.defects[0].defect_id
                self._selected_defect_id = sel_id
            else:
                QMessageBox.information(
                    self,
                    "Select a Defect",
                    "Please click a defect rectangle first (or select one in Defect Details), then click 'All'.",
                )
                return
        mc = self.engine.cache.get(self._current_index)
        master_fb = mc.master_rgb if mc is not None else None
        dlg = AllDefectViewsDialog(
            res,
            defect_id=sel_id,
            zoom_level=float(getattr(self.engine.params, "defect_zoom_level", 4.0)),
            rect_pad=float(getattr(self.engine.params, "defect_rect_dilation", 0)),
            master_fallback_rgb=master_fb,
            parent=self,
        )
        dlg.setStyleSheet(DARK_STYLESHEET)
        dlg.exec()

    def _on_zoom_to_defect(self, bbox_rc) -> None:
        if self._active_mode == "diff" and not self._toggle_diff_sample:
            self._toggle_diff_sample = True
            self._refresh_right_panel(preserve_view=True)
        elif self._active_mode in ("dome", "bf", "scanned") and self._toggle_master_ref:
            self._toggle_master_ref = False
            self._refresh_right_panel(preserve_view=True)
        res = self._active_lighting_result()
        if res and res.defects:
            hit = next((d for d in res.defects if d.bbox_rc == bbox_rc), None)
            if hit is not None:
                self._selected_defect_id = hit.defect_id
                rect_pad = float(getattr(self.engine.params, "defect_rect_dilation", 0))
                self.viewer_sample.set_defects(
                    res.defects,
                    visible=self.cb_show_rects.isChecked(),
                    rect_pad=rect_pad,
                    selected_id=self._selected_defect_id,
                )
        zoom = float(getattr(self.engine.params, "defect_zoom_level", 4.0))
        self.viewer_master.focus_on_bbox(bbox_rc, zoom=zoom)
        self.viewer_sample.focus_on_bbox(bbox_rc, zoom=zoom)
