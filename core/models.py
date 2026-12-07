"""Data models for inspection parameters, cached alignments, and defect results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class InspectionParameters:
    """All user-adjustable and advanced inspection parameters."""

    # Primary UI sliders (ONLY these two defect contrast sliders appear on the main UI)
    normal_print_contrast: int = 60        # 0..255; threshold for whole-card direct gray difference
    defect_contrast: int = 30              # 0..255; Dome/Scanned threshold on edge-masked scaled deviation image
    bf_defect_contrast: int = 70           # 0..255; Bright Field threshold on edge-masked scaled deviation image

    # Advanced morphological difference & display parameters
    normal_diff_gauss: int = 3             # mean filter size for GenerateInspectionDifference
    normal_diff_morph: float = 1.8         # morphology movement tolerance (1+Morph) for GenerateInspectionDifference
    enable_delta_e_diff: bool = False      # show Delta E (CIELAB) heatmap in Difference Image instead of direct gray diff
    show_scaled_deviation: bool = False    # show Scaled Deviation view & Scale Min/Max controls in Main Window
    dev_scale_min: float = 0.0             # scale_image_range min for Dome / Scanned deviation image
    dev_scale_max: float = 50.0            # scale_image_range max for Dome / Scanned deviation image
    bf_dev_scale_min: float = 12.0         # scale_image_range min for Bright Field deviation image
    bf_dev_scale_max: float = 85.0         # scale_image_range max for Bright Field deviation image
    show_edge_mask: bool = False           # visualize excluded master edge/chip/pers mask overlay
    enable_edge_masking: bool = True       # mask out sharp Master artwork edges for low-contrast detectors
    edge_mask_dilation: int = 4            # 0..25; isotropic additional edge mask dilation radius

    # Edge masking & ROI parameters (from reference HALCON script)
    base_edge_kernel: float = 11.5         # gray_dilation_shape 11.5 x 11.5 octagon (masks artwork edge skirts)
    edge_deviation_threshold: float = 20.0 # threshold on 0..50 scaled MDeviation (masks sharp edges cleanly)
    card_border_margin_px: int = 2         # inward erosion from Master card canvas border (inspects card edges)
    edge_mask_border_margin_px: int = 35   # inward border inset (px) where artwork edge masking is disabled
    auto_chip_mask: bool = False
    ignore_personalization_text: bool = False

    # Matching & alignment
    matching_confidence_threshold: float = 0.42
    enable_optical_flow: bool = True

    # Top-level inspection mode toggles
    enable_normal_inspection: bool = True
    enable_low_contrast_inspection: bool = True

    # Detection method toggles
    enable_deviation_detector: bool = True
    enable_circular_contrast: bool = True
    enable_roller_detector: bool = True
    enable_residue_detector: bool = True

    # Advanced detector & validation thresholds
    min_defect_area: int = 4
    light_contrast_threshold: float = 6.5
    dark_contrast_threshold: float = 6.5
    deviation_filter_size: int = 5
    v5_sharp_threshold: float = 18.0
    v5_medium_threshold: float = 13.0
    v5_diffuse_threshold: float = 9.0
    min_cnr_dome: float = 2.8
    min_cnr_bf: float = 3.2

    # Interactive view enhancement (HALCON equ_histo_image_rect)
    equalize_mask_width: int = 5
    equalize_mask_height: int = 5

    # Defect rectangle dilation merging (interior defects only; border defects keep individual rectangles)
    rect_merge_dilation: int = 21
    defect_rect_dilation: int = 0          # visual symmetric padding/dilation around each defect rectangle (px)
    defect_zoom_level: float = 4.0         # zoom multiplier when clicking a defect rectangle

    def copy(self) -> "InspectionParameters":
        return InspectionParameters(**vars(self))


@dataclass
class DefectRecord:
    """Single validated defect entry per BRD Section 14."""

    defect_id: int
    master_name: str
    lighting_mode: str            # "Dome Light" or "Bright Field"
    defect_type: str              # White Ink Point, Black Ink Dot, Ink Residue, Ink Bubble, Roller Effect
    centroid_rc: Tuple[float, float]
    bbox_rc: Tuple[int, int, int, int]  # (r1, c1, r2, c2) in aligned sample coords
    area_px: int
    width_px: int
    height_px: int
    local_contrast: float
    cnr: float
    methodology: str
    polarity: str                 # "Light", "Dark", or "Mixed"


@dataclass
class MatchCandidateResult:
    """Coarse-to-fine sample match metadata in a tiled or single image."""

    matched: bool
    source_path: str
    confidence: float
    shape_score: float
    grad_zncc: float
    rotation_deg_cardinal: int
    fine_angle_deg: float
    scale_r: float
    scale_c: float
    center_rc: Tuple[float, float]
    error_message: str = ""


@dataclass
class LightingInspectionResult:
    """Cached alignment, visualization, and detection results for one lighting mode."""

    lighting_mode: str                    # "dome" or "bf"
    status: str = "Not Inspected"         # "PASS", "FAIL", "Inspection Failed"
    status_message: str = ""
    match_info: Optional[MatchCandidateResult] = None

    # Full-resolution cached RGB arrays (aligned to sample's native card grid)
    sample_aligned_rgb: Optional[np.ndarray] = None
    master_aligned_rgb: Optional[np.ndarray] = None        # color-corrected + optical-flow aligned master
    master_raw_aligned_rgb: Optional[np.ndarray] = None    # raw affined master (pre-color-correction)
    difference_heatmap_rgb: Optional[np.ndarray] = None
    difference_contrast_map: Optional[np.ndarray] = None   # HxW uint8 direct gray diff |Sample - Ref| map
    difference_delta_e_map: Optional[np.ndarray] = None    # HxW float32 CIELAB ΔE map for Delta E mode
    scaled_deviation_map: Optional[np.ndarray] = None      # HxW uint8 scale_image_range(dev, min, max) map
    difference_max_val: float = 255.0
    edge_mask_overlay_rgba: Optional[np.ndarray] = None
    defect_region_overlay_rgba: Optional[np.ndarray] = None

    # Cached intermediate HALCON/numpy data for fast slider updates
    _cached_extras: Dict[str, Any] = field(default_factory=dict, repr=False)

    # Validation results
    defects: List[DefectRecord] = field(default_factory=list)
    used_normal_contrast: Optional[int] = None
    processing_time_sec: float = 0.0
    alignment_time_sec: float = 0.0
    detection_time_sec: float = 0.0


@dataclass
class MasterInspectionCache:
    """Cached inspection bundle for one digital master across Dome, BF & Scanned."""

    master_index: int
    master_name: str
    master_path: str
    master_rgb: Optional[np.ndarray] = None
    dome: Optional[LightingInspectionResult] = None
    bf: Optional[LightingInspectionResult] = None
    scanned: Optional[LightingInspectionResult] = None
