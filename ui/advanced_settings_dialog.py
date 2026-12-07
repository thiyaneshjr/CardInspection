"""Advanced inspection parameter configuration dialog."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.models import InspectionParameters
from ui.widgets import ScaleRangeLineEdit


class AdvancedSettingsDialog(QDialog):
    """Modal dialog exposing advanced matching, masking, and detector parameters."""

    def __init__(self, params: InspectionParameters, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Advanced Inspection Settings")
        self.setMinimumWidth(500)
        self._params = params.copy()
        self._build_ui()
        self._load_values(self._params)

        screen = parent.screen() if (parent is not None and parent.screen() is not None) else QApplication.primaryScreen()
        avail_h = screen.availableGeometry().height() if screen is not None else 760
        self.setMaximumHeight(max(420, int(avail_h * 0.90)))
        self.resize(540, min(680, max(420, int(avail_h * 0.80))))

    def _build_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 2, 8, 2)
        layout.setSpacing(12)

        # Edge Mask & ROI Group
        roi_group = QGroupBox("Edge Masking, Equalization & ROI (Tight Edge-Only Masking)")
        roi_form = QFormLayout(roi_group)
        self.cb_enable_edge_masking = QCheckBox(
            "Enable Artwork Edge Masking (turn OFF to inspect whole card including print edges)"
        )
        self.sp_base_kernel = QDoubleSpinBox()
        self.sp_base_kernel.setRange(3.5, 31.5)
        self.sp_base_kernel.setSingleStep(1.0)
        self.sp_edge_thresh = QDoubleSpinBox()
        self.sp_edge_thresh.setRange(5.0, 100.0)
        self.sp_edge_dilation = QSpinBox()
        self.sp_edge_dilation.setRange(0, 25)
        self.sp_edge_dilation.setSuffix(" px")
        self.sp_rect_merge = QSpinBox()
        self.sp_rect_merge.setRange(0, 151)
        self.sp_rect_merge.setSingleStep(2)
        self.sp_rect_merge.setSuffix(" px (N×N)")
        self.sp_rect_merge.setToolTip(
            "Merge nearby interior defect rectangles within N px into a single rectangle (default 21; border defects stay per side)."
        )
        self.sp_defect_rect_dil = QSpinBox()
        self.sp_defect_rect_dil.setRange(0, 50)
        self.sp_defect_rect_dil.setSuffix(" px")
        self.sp_defect_rect_dil.setToolTip(
            "Symmetric padding/dilation around each displayed defect rectangle (default 0 px; keeps defect centered)."
        )
        self.sp_defect_zoom = QDoubleSpinBox()
        self.sp_defect_zoom.setRange(1.0, 20.0)
        self.sp_defect_zoom.setSingleStep(0.5)
        self.sp_defect_zoom.setDecimals(1)
        self.sp_defect_zoom.setSuffix("×")
        self.sp_defect_zoom.setToolTip(
            "Zoom factor applied to both Master and Sample when clicking a defect rectangle."
        )
        self.sp_border_margin = QSpinBox()
        self.sp_border_margin.setRange(0, 150)
        self.sp_border_margin.setSuffix(" px")
        self.sp_edge_mask_border_margin = QSpinBox()
        self.sp_edge_mask_border_margin.setRange(0, 250)
        self.sp_edge_mask_border_margin.setSuffix(" px")
        self.sp_edge_mask_border_margin.setToolTip(
            "Inward border erosion (px) from the card edge where artwork edge masking is disabled so outer card-edge / unprint defects stay detectable."
        )
        self.cb_show_mask = QCheckBox("Show excluded Edge, Chip & Border Mask overlay on viewer")
        self.cb_chip_mask = QCheckBox("Mask EMV Chip / DataMatrix zone")
        self.cb_pers_mask = QCheckBox("Mask aligned personalization text (e.g. CARDHOLDER NAME)")

        eq_row = QHBoxLayout()
        self.sp_eq_w = QSpinBox()
        self.sp_eq_w.setRange(3, 501)
        self.sp_eq_w.setPrefix("W: ")
        self.sp_eq_h = QSpinBox()
        self.sp_eq_h.setRange(3, 501)
        self.sp_eq_h.setPrefix("H: ")
        eq_row.addWidget(self.sp_eq_w)
        eq_row.addWidget(self.sp_eq_h)

        roi_form.addRow("", self.cb_enable_edge_masking)
        roi_form.addRow("Base Edge Dilation Kernel:", self.sp_base_kernel)
        roi_form.addRow("Edge Deviation Threshold (0..50):", self.sp_edge_thresh)
        roi_form.addRow("Edge Mask Dilation:", self.sp_edge_dilation)
        roi_form.addRow("Defect Rect Merge Dilation:", self.sp_rect_merge)
        roi_form.addRow("Defect Rectangle Size (Dilation):", self.sp_defect_rect_dil)
        roi_form.addRow("Defect Click Zoom Level:", self.sp_defect_zoom)
        roi_form.addRow("Card Border Erosion Margin:", self.sp_border_margin)
        roi_form.addRow("Edge Mask Border Erosion:", self.sp_edge_mask_border_margin)
        roi_form.addRow("Equalize Image Mask (equ_histo_image_rect):", eq_row)
        roi_form.addRow("", self.cb_show_mask)
        roi_form.addRow("", self.cb_chip_mask)
        roi_form.addRow("", self.cb_pers_mask)
        layout.addWidget(roi_group)

        # Difference Image Display & Normal Print Parameters
        norm_group = QGroupBox("Difference Image Display & Print Parameters")
        norm_form = QFormLayout(norm_group)
        self.cb_delta_e_diff = QCheckBox(
            "Enable Delta E (CIELAB) Difference Image (color heatmap instead of gray difference)"
        )
        self.sp_norm_gauss = QSpinBox()
        self.sp_norm_gauss.setRange(1, 21)
        self.sp_norm_gauss.setSingleStep(2)
        self.sp_norm_morph = QDoubleSpinBox()
        self.sp_norm_morph.setRange(0.0, 15.0)
        self.sp_norm_morph.setSingleStep(0.2)
        self.sp_norm_morph.setDecimals(1)
        self.sp_norm_morph.setSuffix(" px")
        norm_form.addRow("", self.cb_delta_e_diff)
        norm_form.addRow("Gauss (Mean Filter Size):", self.sp_norm_gauss)
        norm_form.addRow("Morph (Movement Tolerance):", self.sp_norm_morph)
        layout.addWidget(norm_group)

        # Matching & Alignment Group
        align_group = QGroupBox("Matching & Alignment")
        align_form = QFormLayout(align_group)
        self.sp_match_conf = QDoubleSpinBox()
        self.sp_match_conf.setRange(0.10, 0.95)
        self.sp_match_conf.setSingleStep(0.05)
        self.cb_opt_flow = QCheckBox("Enable Optical Flow Fine Alignment (HALCON optical_flow_mg)")
        align_form.addRow("Matching Confidence Threshold:", self.sp_match_conf)
        align_form.addRow("", self.cb_opt_flow)
        layout.addWidget(align_group)

        # Detector Methods & Thresholds
        det_group = QGroupBox("Detection Methodologies & Thresholds")
        det_form = QFormLayout(det_group)
        self.cb_enable_norm = QCheckBox("Enable Normal Print Inspection (0–255 Gray Diff)")
        self.cb_enable_low = QCheckBox("Enable Low-Contrast Inspection (Deviation / V5 / Roller / Residue)")
        self.cb_dev = QCheckBox("Deviation-Based Detector (Scaled Deviation 0..255)")
        self.cb_circ = QCheckBox("Independent Circular Contrast Detector (V5)")
        self.cb_rol = QCheckBox("Directional Roller / Transport Streak Detector")
        self.cb_res = QCheckBox("Low-Contrast Ink Residue Patch Detector")
        self.cb_show_dev_scaled = QCheckBox(
            "Show Scaled Deviation Image & Scale Range (Min/Max) in Main Window"
        )

        scale_row = QHBoxLayout()
        self.sp_dev_scale_min = ScaleRangeLineEdit(0.0, 0.0, 255.0, decimals=1)
        self.sp_dev_scale_min.setFixedWidth(72)
        self.sp_dev_scale_max = ScaleRangeLineEdit(50.0, 0.0, 255.0, decimals=1)
        self.sp_dev_scale_max.setFixedWidth(72)
        scale_row.addWidget(QLabel("Min:"))
        scale_row.addWidget(self.sp_dev_scale_min)
        scale_row.addWidget(QLabel("Max:"))
        scale_row.addWidget(self.sp_dev_scale_max)
        scale_row.addStretch()

        bf_scale_row = QHBoxLayout()
        self.sp_bf_dev_scale_min = ScaleRangeLineEdit(12.0, 0.0, 255.0, decimals=1)
        self.sp_bf_dev_scale_min.setFixedWidth(72)
        self.sp_bf_dev_scale_max = ScaleRangeLineEdit(85.0, 0.0, 255.0, decimals=1)
        self.sp_bf_dev_scale_max.setFixedWidth(72)
        bf_scale_row.addWidget(QLabel("Min:"))
        bf_scale_row.addWidget(self.sp_bf_dev_scale_min)
        bf_scale_row.addWidget(QLabel("Max:"))
        bf_scale_row.addWidget(self.sp_bf_dev_scale_max)
        bf_scale_row.addStretch()

        self.sp_min_area = QSpinBox()
        self.sp_min_area.setRange(1, 500)
        self.sp_min_area.setSuffix(" px")
        self.sp_dev_k = QSpinBox()
        self.sp_dev_k.setRange(3, 15)
        self.sp_dev_k.setSingleStep(2)
        self.sp_light_th = QDoubleSpinBox()
        self.sp_light_th.setRange(1.0, 50.0)
        self.sp_dark_th = QDoubleSpinBox()
        self.sp_dark_th.setRange(1.0, 50.0)
        self.sp_v5_sharp = QDoubleSpinBox()
        self.sp_v5_sharp.setRange(4.0, 60.0)
        self.sp_v5_med = QDoubleSpinBox()
        self.sp_v5_med.setRange(2.0, 50.0)
        self.sp_v5_diff = QDoubleSpinBox()
        self.sp_v5_diff.setRange(2.0, 40.0)
        self.sp_cnr_dome = QDoubleSpinBox()
        self.sp_cnr_dome.setRange(1.0, 12.0)
        self.sp_cnr_dome.setSingleStep(0.2)
        self.sp_cnr_bf = QDoubleSpinBox()
        self.sp_cnr_bf.setRange(1.0, 15.0)
        self.sp_cnr_bf.setSingleStep(0.2)

        det_form.addRow(self.cb_enable_norm)
        det_form.addRow(self.cb_enable_low)
        det_form.addRow(self.cb_dev)
        det_form.addRow(self.cb_circ)
        det_form.addRow(self.cb_rol)
        det_form.addRow(self.cb_res)
        det_form.addRow(self.cb_show_dev_scaled)
        det_form.addRow("Dome/Scanned Scale Range (scale_image_range):", scale_row)
        det_form.addRow("Bright Field Scale Range (scale_image_range):", bf_scale_row)
        det_form.addRow("Minimum Defect Area:", self.sp_min_area)
        det_form.addRow("Deviation Filter Size:", self.sp_dev_k)
        det_form.addRow("Light Contrast Threshold:", self.sp_light_th)
        det_form.addRow("Dark Contrast Threshold:", self.sp_dark_th)
        det_form.addRow("V5 Sharp Threshold (R=3):", self.sp_v5_sharp)
        det_form.addRow("V5 Medium Threshold (R=5):", self.sp_v5_med)
        det_form.addRow("V5 Diffuse Threshold (R=5):", self.sp_v5_diff)
        det_form.addRow("Min CNR (Dome Light):", self.sp_cnr_dome)
        det_form.addRow("Min CNR (Bright Field):", self.sp_cnr_bf)
        layout.addWidget(det_group)
        layout.addStretch(1)

        scroll.setWidget(content)
        outer_layout.addWidget(scroll, stretch=1)

        # Action Buttons (pinned below scroll area so Save is always visible)
        btn_row = QHBoxLayout()
        self.btn_reset = QPushButton("Reset to Defaults")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_apply = QPushButton("Save Settings")
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_reset.clicked.connect(self._on_reset)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_apply.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_apply)
        outer_layout.addLayout(btn_row)

    def _load_values(self, p: InspectionParameters) -> None:
        self.cb_enable_edge_masking.setChecked(p.enable_edge_masking)
        self.sp_base_kernel.setValue(p.base_edge_kernel)
        self.sp_edge_thresh.setValue(p.edge_deviation_threshold)
        self.sp_edge_dilation.setValue(p.edge_mask_dilation)
        self.sp_rect_merge.setValue(p.rect_merge_dilation)
        self.sp_defect_rect_dil.setValue(p.defect_rect_dilation)
        self.sp_defect_zoom.setValue(p.defect_zoom_level)
        self.sp_border_margin.setValue(p.card_border_margin_px)
        self.sp_edge_mask_border_margin.setValue(p.edge_mask_border_margin_px)
        self.sp_eq_w.setValue(p.equalize_mask_width)
        self.sp_eq_h.setValue(p.equalize_mask_height)
        self.cb_show_mask.setChecked(p.show_edge_mask)
        self.cb_chip_mask.setChecked(p.auto_chip_mask)
        self.cb_pers_mask.setChecked(p.ignore_personalization_text)

        self.cb_delta_e_diff.setChecked(p.enable_delta_e_diff)
        self.sp_norm_gauss.setValue(p.normal_diff_gauss)
        self.sp_norm_morph.setValue(p.normal_diff_morph)

        self.sp_match_conf.setValue(p.matching_confidence_threshold)
        self.cb_opt_flow.setChecked(p.enable_optical_flow)

        self.cb_enable_norm.setChecked(p.enable_normal_inspection)
        self.cb_enable_low.setChecked(p.enable_low_contrast_inspection)
        self.cb_dev.setChecked(p.enable_deviation_detector)
        self.cb_circ.setChecked(p.enable_circular_contrast)
        self.cb_rol.setChecked(p.enable_roller_detector)
        self.cb_res.setChecked(p.enable_residue_detector)
        self.cb_show_dev_scaled.setChecked(p.show_scaled_deviation)
        self.sp_dev_scale_min.setValue(p.dev_scale_min)
        self.sp_dev_scale_max.setValue(p.dev_scale_max)
        self.sp_bf_dev_scale_min.setValue(p.bf_dev_scale_min)
        self.sp_bf_dev_scale_max.setValue(p.bf_dev_scale_max)

        self.sp_min_area.setValue(p.min_defect_area)
        self.sp_dev_k.setValue(p.deviation_filter_size)
        self.sp_light_th.setValue(p.light_contrast_threshold)
        self.sp_dark_th.setValue(p.dark_contrast_threshold)
        self.sp_v5_sharp.setValue(p.v5_sharp_threshold)
        self.sp_v5_med.setValue(p.v5_medium_threshold)
        self.sp_v5_diff.setValue(p.v5_diffuse_threshold)
        self.sp_cnr_dome.setValue(p.min_cnr_dome)
        self.sp_cnr_bf.setValue(p.min_cnr_bf)

    def _on_reset(self) -> None:
        defaults = InspectionParameters()
        defaults.normal_print_contrast = self._params.normal_print_contrast
        defaults.defect_contrast = self._params.defect_contrast
        defaults.bf_defect_contrast = self._params.bf_defect_contrast
        self._load_values(defaults)

    def get_parameters(self) -> InspectionParameters:
        p = self._params.copy()
        p.enable_edge_masking = self.cb_enable_edge_masking.isChecked()
        p.base_edge_kernel = self.sp_base_kernel.value()
        p.edge_deviation_threshold = self.sp_edge_thresh.value()
        p.edge_mask_dilation = self.sp_edge_dilation.value()
        p.rect_merge_dilation = self.sp_rect_merge.value()
        p.defect_rect_dilation = self.sp_defect_rect_dil.value()
        p.defect_zoom_level = self.sp_defect_zoom.value()
        p.card_border_margin_px = self.sp_border_margin.value()
        p.edge_mask_border_margin_px = self.sp_edge_mask_border_margin.value()
        p.equalize_mask_width = self.sp_eq_w.value()
        p.equalize_mask_height = self.sp_eq_h.value()
        p.show_edge_mask = self.cb_show_mask.isChecked()
        p.auto_chip_mask = self.cb_chip_mask.isChecked()
        p.ignore_personalization_text = self.cb_pers_mask.isChecked()

        p.enable_delta_e_diff = self.cb_delta_e_diff.isChecked()
        p.normal_diff_gauss = self.sp_norm_gauss.value()
        p.normal_diff_morph = self.sp_norm_morph.value()

        p.matching_confidence_threshold = self.sp_match_conf.value()
        p.enable_optical_flow = self.cb_opt_flow.isChecked()

        p.enable_normal_inspection = self.cb_enable_norm.isChecked()
        p.enable_low_contrast_inspection = self.cb_enable_low.isChecked()
        p.enable_deviation_detector = self.cb_dev.isChecked()
        p.enable_circular_contrast = self.cb_circ.isChecked()
        p.enable_roller_detector = self.cb_rol.isChecked()
        p.enable_residue_detector = self.cb_res.isChecked()
        p.show_scaled_deviation = self.cb_show_dev_scaled.isChecked()
        p.dev_scale_min = max(0.0, min(255.0, self.sp_dev_scale_min.value()))
        p.dev_scale_max = max(p.dev_scale_min, min(255.0, self.sp_dev_scale_max.value()))
        p.bf_dev_scale_min = max(0.0, min(255.0, self.sp_bf_dev_scale_min.value()))
        p.bf_dev_scale_max = max(p.bf_dev_scale_min, min(255.0, self.sp_bf_dev_scale_max.value()))

        p.min_defect_area = self.sp_min_area.value()
        p.deviation_filter_size = self.sp_dev_k.value()
        p.light_contrast_threshold = self.sp_light_th.value()
        p.dark_contrast_threshold = self.sp_dark_th.value()
        p.v5_sharp_threshold = self.sp_v5_sharp.value()
        p.v5_medium_threshold = self.sp_v5_med.value()
        p.v5_diffuse_threshold = self.sp_v5_diff.value()
        p.min_cnr_dome = self.sp_cnr_dome.value()
        p.min_cnr_bf = self.sp_cnr_bf.value()
        return p
