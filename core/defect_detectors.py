"""HALCON-based multi-methodology defect detectors.

Implements:
1. Deviation-based detector (noise-adaptive local MAD excess above master deviation).
2. Independent V5 multi-scale circular contrast detector (light/dark dots & bubbles).
3. Directional 1D streak detector (roller effects, transport lines, nozzle stripes).
4. Low-contrast ink residue / smudge patch detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.halcon_env import get_size_wh, ha, scale_image_range, union_all_regions
from core.models import InspectionParameters


def low_contrast_sensitivity(defect_contrast: int) -> float:
    """Calibrated smooth multiplier for Low-Contrast Defect slider (0..255, baseline 80).

    Lower values (0..79) tighten sensitivity smoothly (~0.55x..1.00x);
    higher values (80..255) raise thresholds smoothly (1.00x..2.40x).
    """
    val = max(0.0, min(255.0, float(defect_contrast)))
    if val <= 80.0:
        return 0.55 + (val / 80.0) * 0.45
    return 1.0 + ((val - 80.0) / 175.0) * 1.40


def rescale_deviation_image(
    s_dev_real: ha.HObject,
    scale_min: float = 0.0,
    scale_max: float = 50.0,
) -> ha.HObject:
    """Apply HALCON `scale_image_range(s_dev_real, min, max)` and convert to 0..255 byte."""
    s_min = max(0.0, float(scale_min))
    s_max = max(s_min + 1.0, float(scale_max))
    scaled = scale_image_range(s_dev_real, s_min, s_max)
    return ha.convert_image_type(scaled, "byte")


@dataclass
class DetectorPrecomputed:
    """Cached expensive filter maps for instant slider re-thresholding."""

    samp_gray: ha.HObject
    mas_gray: ha.HObject
    s_real: ha.HObject
    m_real: ha.HObject
    s_dev_real: ha.HObject
    m_dev_real: ha.HObject
    dev_diff_real: ha.HObject
    s_dev_exc: ha.HObject
    s_dev_mad: ha.HObject
    v5_responses: List[ha.HObject]
    v5_bright: List[ha.HObject]
    v5_dark: List[ha.HObject]
    morph_anom: ha.HObject
    morph_mad: ha.HObject
    scratch_anom: Optional[ha.HObject]
    scratch_mad: Optional[ha.HObject]
    perp_diffs: Dict[str, Tuple[ha.HObject, int, int]]
    hp_diff: ha.HObject
    normal_diff_img: ha.HObject
    normal_diff_eval: ha.HObject
    shift_diff: ha.HObject
    dev_scaled_img: ha.HObject
    dev_scale_range: Tuple[float, float]


def compute_auto_normal_contrast(
    normal_diff_eval: ha.HObject,
    norm_roi: ha.HObject,
    is_bf: bool = False,
) -> int:
    """Estimate optimal 0..255 Normal Print Contrast threshold from robust background MAD."""
    if norm_roi is None or ha.count_obj(norm_roi) == 0:
        return 55 if is_bf else 45
    w, h = get_size_wh(normal_diff_eval)
    diff_arr = ha.himage_as_numpy_array(normal_diff_eval)
    roi_bin = ha.himage_as_numpy_array(ha.region_to_bin(norm_roi, 1, 0, w, h)) > 0
    vals = diff_arr[roi_bin]
    if vals.size < 64:
        return 55 if is_bf else 45
    if vals.size > 200000:
        step = max(1, vals.size // 200000)
        vals = vals[::step]
    vals_f = vals.astype(np.float32, copy=False)
    med = float(np.median(vals_f))
    mad = float(np.median(np.abs(vals_f - med)))
    sigma = 1.4826 * mad
    th = int(round(med + (6.5 if is_bf else 6.0) * sigma + 12.0))
    floor = 55 if is_bf else 45
    return max(floor, min(140, th))


def precompute_detector_maps(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    params: InspectionParameters,
    is_bf: bool = False,
    cached_m_dev_gray: Optional[ha.HObject] = None,
    diff_ref_h: Optional[ha.HObject] = None,
) -> DetectorPrecomputed:
    """Compute bilateral/deviation/V5/high-pass maps once per aligned pair."""
    w, h = get_size_wh(sample_affined)
    samp_gray = ha.rgb1_to_gray(sample_affined)
    mas_gray = ha.rgb1_to_gray(cc_aff_master)
    s_real = ha.convert_image_type(samp_gray, "real")
    m_real = ha.convert_image_type(mas_gray, "real")

    k_dev = max(3, int(params.deviation_filter_size))
    if k_dev % 2 == 0:
        k_dev += 1

    samp_bil = ha.bilateral_filter(sample_affined, sample_affined, 5, 18 if is_bf else 20, [], [])
    s_dev_real = ha.convert_image_type(
        ha.rgb1_to_gray(ha.deviation_image(samp_bil, k_dev, k_dev)), "real"
    )
    if cached_m_dev_gray is not None:
        m_dev_real = ha.convert_image_type(cached_m_dev_gray, "real")
    else:
        m_dev_real = ha.convert_image_type(
            ha.rgb1_to_gray(ha.deviation_image(cc_aff_master, k_dev, k_dev)), "real"
        )

    s_dev_bg = ha.mean_image(s_dev_real, 51, 51)
    s_dev_exc = ha.sub_image(s_dev_real, s_dev_bg, 1.0, 0.0)
    s_dev_mad = ha.mean_image(ha.abs_image(s_dev_exc), 51, 51)

    # Independent V5 multi-scale circular contrast (R = 3, 5, 8, 12)
    samp_v5 = ha.binomial_filter(samp_gray, 3, 3) if is_bf else samp_gray
    img_conv = ha.convert_image_type(samp_v5, "real")
    zero_v5 = ha.scale_image(img_conv, 0.0, 0.0)
    hom_id = ha.hom_mat2d_identity()
    v5_all: List[ha.HObject] = []
    v5_bright_mid: List[ha.HObject] = []
    v5_dark_mid: List[ha.HObject] = []

    for idx_r, rv5 in enumerate((3, 5, 8, 12)):
        sig = max(1.0, rv5 / 3.0)
        center = ha.derivate_gauss(img_conv, sig, "none")
        min_b = ha.scale_image(zero_v5, 0.0, 1.0e6)
        sec_b = ha.copy_image(min_b)
        min_d = ha.copy_image(min_b)
        sec_d = ha.copy_image(min_b)
        for dir_i in range(8):
            th = dir_i * math.radians(45)
            dr = round(rv5 * math.sin(th))
            dc = round(rv5 * math.cos(th))
            flank = ha.affine_trans_image_size(
                center, ha.hom_mat2d_translate(hom_id, dr, dc), "constant", w, h
            )
            bright = ha.sub_image(center, flank, 1.0, 0.0)
            dark = ha.scale_image(bright, -1.0, 0.0)
            sec_b = ha.min_image(sec_b, ha.max_image(min_b, bright))
            min_b = ha.min_image(min_b, bright)
            sec_d = ha.min_image(sec_d, ha.max_image(min_d, dark))
            min_d = ha.min_image(min_d, dark)
        sb = ha.max_image(sec_b, zero_v5)
        sd = ha.max_image(sec_d, zero_v5)
        if idx_r in (1, 2):
            v5_bright_mid.append(sb)
            v5_dark_mid.append(sd)
        v5_all.append(ha.max_image(sb, sd))

    # Perpendicular high-pass differences for horizontal/vertical roller streaks & wider bands
    perp_diffs: Dict[str, Tuple[ha.HObject, int, int]] = {}
    for key, bg_w, bg_h, k_w, k_h in [
        ("H", 1, 15, 45, 1),
        ("V", 15, 1, 1, 45),
        ("H_wide", 1, 41, 101, 5),
        ("V_wide", 41, 1, 5, 101),
    ]:
        s_perp = ha.sub_image(s_real, ha.mean_image(s_real, bg_w, bg_h), 1.0, 0.0)
        m_perp = ha.sub_image(m_real, ha.mean_image(m_real, bg_w, bg_h), 1.0, 0.0)
        perp_diffs[key] = (ha.sub_image(s_perp, m_perp, 1.0, 0.0), k_w, k_h)

    # Broad illumination-normalized difference for Ink Residue patches
    s_hp = ha.sub_image(s_real, ha.mean_image(s_real, 61, 61), 1.0, 0.0)
    m_hp = ha.sub_image(m_real, ha.mean_image(m_real, 61, 61), 1.0, 0.0)
    hp_diff = ha.abs_image(ha.sub_image(s_hp, m_hp, 1.0, 0.0))

    # Morphological Top-Hat / Black-Hat local anomaly (9.5 x 9.5 octagon on byte gray images)
    # In BF, operate on bilateral-filtered sample gray to reject metallic brushed grain spikes;
    # dilating master th/bh by 5x5 (BF) or 3x3 (Dome) rejects 1-2px edge/halftone shift jitter.
    k_dil_m = 5 if is_bf else 3
    s_morph_gray = ha.rgb1_to_gray(samp_bil) if is_bf else samp_gray
    s_morph_real = ha.convert_image_type(s_morph_gray, "real")
    s_open = ha.convert_image_type(ha.gray_opening_shape(s_morph_gray, 9.5, 9.5, "octagon"), "real")
    s_close = ha.convert_image_type(ha.gray_closing_shape(s_morph_gray, 9.5, 9.5, "octagon"), "real")
    m_open = ha.convert_image_type(ha.gray_opening_shape(mas_gray, 9.5, 9.5, "octagon"), "real")
    m_close = ha.convert_image_type(ha.gray_closing_shape(mas_gray, 9.5, 9.5, "octagon"), "real")
    th_s = ha.sub_image(s_morph_real, s_open, 1.0, 0.0)
    th_m = ha.gray_dilation_rect(ha.sub_image(m_real, m_open, 1.0, 0.0), k_dil_m, k_dil_m)
    bh_s = ha.sub_image(s_close, s_morph_real, 1.0, 0.0)
    bh_m = ha.gray_dilation_rect(ha.sub_image(m_close, m_real, 1.0, 0.0), k_dil_m, k_dil_m)
    scale_m = 1.35 if is_bf else 1.25
    th_net = ha.max_image(ha.sub_image(th_s, ha.scale_image(th_m, scale_m, 0.0), 1.0, 0.0), zero_v5)
    bh_net = ha.max_image(ha.sub_image(bh_s, ha.scale_image(bh_m, scale_m, 0.0), 1.0, 0.0), zero_v5)
    morph_anom = ha.max_image(th_net, bh_net)
    morph_bg = ha.mean_image(morph_anom, 51, 51)
    morph_mad = ha.mean_image(ha.abs_image(ha.sub_image(morph_anom, morph_bg, 1.0, 0.0)), 51, 51)

    # In BF, also compute thin-scratch morphology on 3x3 binomial-smoothed gray (preserves curved/diagonal scratches)
    scratch_anom: Optional[ha.HObject] = None
    scratch_mad: Optional[ha.HObject] = None
    if is_bf:
        so3 = ha.convert_image_type(ha.gray_opening_shape(samp_v5, 9.5, 9.5, "octagon"), "real")
        sc3 = ha.convert_image_type(ha.gray_closing_shape(samp_v5, 9.5, 9.5, "octagon"), "real")
        ths3 = ha.sub_image(img_conv, so3, 1.0, 0.0)
        bhs3 = ha.sub_image(sc3, img_conv, 1.0, 0.0)
        thn3 = ha.max_image(ha.sub_image(ths3, ha.scale_image(th_m, scale_m, 0.0), 1.0, 0.0), zero_v5)
        bhn3 = ha.max_image(ha.sub_image(bhs3, ha.scale_image(bh_m, scale_m, 0.0), 1.0, 0.0), zero_v5)
        scratch_anom = ha.max_image(thn3, bhn3)
        sc_bg = ha.mean_image(scratch_anom, 51, 51)
        scratch_mad = ha.mean_image(ha.abs_image(ha.sub_image(scratch_anom, sc_bg, 1.0, 0.0)), 51, 51)

    # Direct gray-value-based difference image |Gray(Sample) - Gray(CC-Master)|
    # Matches the Difference Image view directly; suppress 1px shift jitter on sharp Master edges only.
    if diff_ref_h is not None:
        ref_gray_real = ha.convert_image_type(ha.rgb1_to_gray(diff_ref_h), "real")
    else:
        ref_gray_real = m_real
    normal_diff_img = ha.abs_image(ha.sub_image(s_real, ref_gray_real, 1.0, 0.0))

    normal_diff_eval = ha.copy_image(normal_diff_img)
    m_edges = ha.threshold(m_dev_real, 22.0, 1.0e6)
    if ha.count_obj(m_edges) > 0 and sum(ha.area_center(m_edges)[0] or [0]) > 0:
        m_max3 = ha.gray_dilation_rect(ref_gray_real, 3, 3)
        m_min3 = ha.gray_erosion_rect(ref_gray_real, 3, 3)
        pos_exc = ha.sub_image(s_real, m_max3, 1.0, 0.0)
        neg_exc = ha.sub_image(m_min3, s_real, 1.0, 0.0)
        edge_tol_diff = ha.max_image(ha.max_image(pos_exc, neg_exc), zero_v5)
        ha.overpaint_gray(normal_diff_eval, ha.reduce_domain(edge_tol_diff, m_edges))

    # Local shift-tolerant difference against Master neighborhood (5x5 in BF, 3x3 in Dome)
    k_sh = 5 if is_bf else 3
    m_max_sh = ha.gray_dilation_rect(m_real, k_sh, k_sh)
    m_min_sh = ha.gray_erosion_rect(m_real, k_sh, k_sh)
    shift_diff = ha.max_image(
        ha.max_image(
            ha.sub_image(s_real, m_max_sh, 1.0, 0.0),
            ha.sub_image(m_min_sh, s_real, 1.0, 0.0),
        ),
        zero_v5,
    )

    # Pure Sample deviation (no Master difference subtraction) for Low-Contrast Scaled Deviation inspection
    dev_diff_real = s_dev_real
    if is_bf:
        scale_min = float(getattr(params, "bf_dev_scale_min", 12.0))
        scale_max = max(scale_min + 1.0, float(getattr(params, "bf_dev_scale_max", 85.0)))
    else:
        scale_min = float(getattr(params, "dev_scale_min", 0.0))
        scale_max = max(scale_min + 1.0, float(getattr(params, "dev_scale_max", 50.0)))
    dev_scaled_img = rescale_deviation_image(dev_diff_real, scale_min, scale_max)

    return DetectorPrecomputed(
        samp_gray=samp_gray,
        mas_gray=mas_gray,
        s_real=s_real,
        m_real=m_real,
        s_dev_real=s_dev_real,
        m_dev_real=m_dev_real,
        dev_diff_real=dev_diff_real,
        s_dev_exc=s_dev_exc,
        s_dev_mad=s_dev_mad,
        v5_responses=v5_all,
        v5_bright=v5_bright_mid,
        v5_dark=v5_dark_mid,
        morph_anom=morph_anom,
        morph_mad=morph_mad,
        scratch_anom=scratch_anom,
        scratch_mad=scratch_mad,
        perp_diffs=perp_diffs,
        hp_diff=hp_diff,
        normal_diff_img=normal_diff_img,
        normal_diff_eval=normal_diff_eval,
        shift_diff=shift_diff,
        dev_scaled_img=dev_scaled_img,
        dev_scale_range=(round(scale_min, 2), round(scale_max, 2)),
    )


def run_detectors(
    pre: DetectorPrecomputed,
    flat_clean: ha.HObject,
    params: InspectionParameters,
    is_bf: bool = False,
    card_interior: Optional[ha.HObject] = None,
    excl_protected: Optional[ha.HObject] = None,
) -> Dict[str, ha.HObject]:
    """Run Normal Print Diff (direct Master-vs-Sample diff) and Low-Contrast
    (edge-masked Scaled Deviation image only).
    """
    results: Dict[str, ha.HObject] = {
        "normal_print": ha.gen_empty_region(),
        "deviation": ha.gen_empty_region(),
        "circular": ha.gen_empty_region(),
        "roller": ha.gen_empty_region(),
        "residue": ha.gen_empty_region(),
        "bubble_halo": ha.gen_empty_region(),
    }
    min_area = max(1, int(params.min_defect_area))

    # 0. Normal Print Inspection: direct gray-value difference of Master and Sample (no edge masking)
    if getattr(params, "enable_normal_inspection", True):
        norm_roi = card_interior if (card_interior is not None and ha.count_obj(card_interior) > 0) else flat_clean
        if excl_protected is not None and ha.count_obj(excl_protected) > 0 and ha.count_obj(norm_roi) > 0:
            norm_roi = ha.difference(norm_roi, excl_protected)
        if ha.count_obj(norm_roi) > 0:
            th_norm = max(0.0, min(255.0, float(params.normal_print_contrast)))
            norm_raw = ha.intersection(ha.threshold(pre.normal_diff_eval, th_norm, 255.0), norm_roi)
            # Use 1.0px opening so thin 2-3px card-edge white-unprint strips are preserved while 1px noise drops
            norm_clean = ha.intersection(ha.closing_circle(ha.opening_circle(norm_raw, 1.0), 1.5), norm_roi)
            norm_regs = ha.select_shape(
                ha.connection(norm_clean),
                "area",
                "and",
                max(6, min_area),
                1.0e9,
            )
            results["normal_print"] = union_all_regions(norm_regs)

    if not getattr(params, "enable_low_contrast_inspection", True) or ha.count_obj(flat_clean) == 0:
        return results

    # 1. Low-Contrast Inspection: strictly threshold the edge-masked Scaled Deviation Image (0..255)
    # No direct Master-vs-Sample difference detectors are run in Low-Contrast mode.
    if params.enable_deviation_detector:
        raw_dev_th = (
            getattr(params, "bf_defect_contrast", params.defect_contrast)
            if is_bf
            else params.defect_contrast
        )
        th_dev = max(0.0, min(255.0, float(raw_dev_th)))
        dev_raw = ha.intersection(ha.threshold(pre.dev_scaled_img, th_dev, 255.0), flat_clean)
        # Suppress 1-2px edge-hugging pseudo slivers immediately adjacent to the excluded edge mask,
        # while keeping thicker (>=3px) defects and all flat-surface / border-rim defects intact.
        if card_interior is not None and ha.count_obj(card_interior) > 0:
            excl_zone = ha.difference(card_interior, flat_clean)
            if ha.count_obj(excl_zone) > 0 and sum(ha.area_center(excl_zone)[0] or [0]) > 0:
                edge_halo = ha.intersection(
                    ha.difference(ha.dilation_circle(excl_zone, 5.5), excl_zone),
                    flat_clean,
                )
                if ha.count_obj(edge_halo) > 0 and sum(ha.area_center(edge_halo)[0] or [0]) > 0:
                    dev_non_halo = ha.difference(dev_raw, edge_halo)
                    dev_halo_thick = ha.intersection(
                        ha.opening_circle(
                            ha.intersection(dev_raw, ha.dilation_circle(edge_halo, 2.0)),
                            1.5,
                        ),
                        edge_halo,
                    )
                    dev_raw = ha.union2(dev_non_halo, dev_halo_thick)
        dev_cl = ha.intersection(ha.closing_circle(dev_raw, 1.5), flat_clean)
        # Bridge small gaps along the outer card edge rim so white-unprint segments stay contiguous
        if card_interior is not None and ha.count_obj(card_interior) > 0:
            rim_depth = float(max(24, int(getattr(params, "edge_mask_border_margin_px", 28))) + 4)
            edge_core = ha.erosion_circle(card_interior, rim_depth + 0.5)
            if ha.count_obj(edge_core) > 0 and sum(ha.area_center(edge_core)[0] or [0]) > 0:
                edge_rim = ha.intersection(ha.difference(card_interior, edge_core), flat_clean)
                dev_rim = ha.intersection(ha.closing_circle(ha.intersection(dev_raw, edge_rim), 3.5), edge_rim)
                dev_cl = ha.union2(dev_cl, dev_rim)
        dev_regs = ha.select_shape(
            ha.connection(dev_cl),
            "area",
            "and",
            max(min_area, 4 if is_bf else 2),
            1.0e9,
        )
        results["deviation"] = union_all_regions(dev_regs)

    return results
