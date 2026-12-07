"""Master edge mask, card interior, auto EMV chip mask, and personalization text mask."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.halcon_env import get_size_wh, ha, scale_image_range
from core.models import InspectionParameters


def detect_chip_mask(master_affined: ha.HObject) -> ha.HObject:
    """Automatically locate the digital DataMatrix / EMV chip pad without hardcoded coords."""
    m_gray = ha.rgb1_to_gray(master_affined)
    m_dev = ha.deviation_image(m_gray, 11, 11)
    hi = ha.threshold(m_dev, 55, 255)
    closed = ha.closing_rectangle1(hi, 21, 21)
    opened = ha.opening_rectangle1(closed, 45, 45)
    conn = ha.connection(opened)
    cand = ha.select_shape(
        conn,
        ["area", "rectangularity", "width", "height"],
        "and",
        [7000, 0.55, 70, 70],
        [160000, 1.0, 500, 500],
    )
    if ha.count_obj(cand) > 0:
        areas, _, _ = ha.area_center(cand)
        sel = ha.select_obj(cand, int(np.argmax(areas)) + 1)
        box = ha.shape_trans(sel, "rectangle1")
        return ha.dilation_rectangle1(box, 145, 145)
    return ha.gen_empty_region()


def detect_personalization_mask(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    card_interior: ha.HObject,
    chip_mask: ha.HObject,
    m_dev_gray: ha.HObject,
) -> ha.HObject:
    """Seed crisp sample-only glyphs away from Master edges, then close along confirmed text baselines."""
    base_roi = ha.difference(card_interior, chip_mask) if ha.count_obj(chip_mask) > 0 else card_interior
    if ha.count_obj(base_roi) == 0:
        return ha.gen_empty_region()

    m_edges = ha.dilation_rectangle1(ha.threshold(m_dev_gray, 16, 255), 11, 11)
    seed_roi = ha.difference(base_roi, m_edges)

    max_hp_diff = None
    for ch in (1, 2, 3):
        sc = ha.convert_image_type(ha.access_channel(sample_affined, ch), "real")
        mc = ha.convert_image_type(ha.access_channel(cc_aff_master, ch), "real")
        shp = ha.sub_image(sc, ha.mean_image(sc, 17, 17), 1.0, 0.0)
        mhp = ha.sub_image(mc, ha.mean_image(mc, 17, 17), 1.0, 0.0)
        cd = ha.abs_image(ha.sub_image(shp, mhp, 1.0, 0.0))
        max_hp_diff = cd if max_hp_diff is None else ha.max_image(max_hp_diff, cd)

    seed_cand = ha.threshold(ha.reduce_domain(max_hp_diff, seed_roi), 20.0, 1.0e6)
    chars = ha.select_shape(
        ha.connection(seed_cand),
        ["area", "height", "width"],
        "and",
        [24, 14, 5],
        [4500, 110, 180],
    )
    nc = ha.count_obj(chars)
    if nc < 5:
        return ha.gen_empty_region()

    _, rows, cols = ha.area_center(chars)
    r_arr = np.array(rows, dtype=np.float64)
    c_arr = np.array(cols, dtype=np.float64)
    h_vals = np.array(ha.region_features(chars, "height"), dtype=np.float64)
    w_vals = np.array(ha.region_features(chars, "width"), dtype=np.float64)
    r1s = np.array(ha.region_features(chars, "row1"), dtype=np.float64)
    r2s = np.array(ha.region_features(chars, "row2"), dtype=np.float64)
    c1s = np.array(ha.region_features(chars, "column1"), dtype=np.float64)
    c2s = np.array(ha.region_features(chars, "column2"), dtype=np.float64)

    full_cand = ha.threshold(ha.reduce_domain(max_hp_diff, base_roi), 20.0, 1.0e6)
    keep_regions = []
    w_img, h_img = get_size_wh(sample_affined)

    def _collect_baseline_band(seed_mask: np.ndarray, horiz: bool) -> None:
        seed_objs = ha.select_obj(chars, [int(i) + 1 for i in np.where(seed_mask)[0]])
        seed_u = ha.union1(seed_objs)
        if horiz:
            top = float(max(0.0, r1s[seed_mask].min() - 16.0))
            bot = float(min(float(h_img - 1), r2s[seed_mask].max() + 16.0))
            lef = 0.0
            rig = float(w_img - 1)
            cw, ch_k = 110, 15
        else:
            top = 0.0
            bot = float(h_img - 1)
            lef = float(max(0.0, c1s[seed_mask].min() - 16.0))
            rig = float(min(float(w_img - 1), c2s[seed_mask].max() + 16.0))
            cw, ch_k = 15, 110

        strip = ha.intersection(full_cand, ha.gen_rectangle1(top, lef, bot, rig))
        if ha.count_obj(strip) == 0:
            return
        chars_line = ha.select_shape(ha.connection(strip), "area", "and", 20, 15000)
        if ha.count_obj(chars_line) == 0:
            return
        closed_line = ha.closing_rectangle1(ha.union1(chars_line), cw, ch_k)
        conn_bands = ha.connection(closed_line)
        # Keep only baseline clusters that touch the confirmed personalization seed glyphs
        for b_idx in range(1, ha.count_obj(conn_bands) + 1):
            b_obj = ha.select_obj(conn_bands, b_idx)
            ov = ha.intersection(b_obj, seed_u)
            if ha.count_obj(ov) > 0 and sum(ha.area_center(ov)[0] or [0]) > 0:
                keep_regions.append(ha.dilation_rectangle1(b_obj, 19, 19))

    used_h = np.zeros(nc, dtype=bool)
    for idx in range(nc):
        if used_h[idx]:
            continue
        hp = (np.abs(r_arr - r_arr[idx]) <= 18.0) & (np.abs(h_vals - h_vals[idx]) <= max(20.0, 0.70 * h_vals[idx]))
        if np.sum(hp) >= 5:
            span = c2s[hp].max() - c1s[hp].min()
            cs_s = np.sort(c_arr[hp])
            if span >= 180.0 and np.median(np.diff(cs_s)) <= 105.0 and np.max(np.diff(cs_s)) <= 240.0:
                used_h[hp] = True
                _collect_baseline_band(hp, horiz=True)

    used_v = np.zeros(nc, dtype=bool)
    for idx in range(nc):
        if used_v[idx]:
            continue
        vp = (np.abs(c_arr - c_arr[idx]) <= 18.0) & (np.abs(w_vals - w_vals[idx]) <= max(20.0, 0.70 * w_vals[idx]))
        if np.sum(vp) >= 5:
            span = r2s[vp].max() - r1s[vp].min()
            rs_s = np.sort(r_arr[vp])
            if span >= 180.0 and np.median(np.diff(rs_s)) <= 105.0 and np.max(np.diff(rs_s)) <= 240.0:
                used_v[vp] = True
                _collect_baseline_band(vp, horiz=False)

    if not keep_regions:
        return ha.gen_empty_region()
    out = keep_regions[0]
    for kr in keep_regions[1:]:
        out = ha.union2(out, kr)
    return out


def _adaptive_fg_threshold(gray_img: ha.HObject) -> float:
    """Compute foreground threshold above dark stage margins from image corners."""
    arr = ha.himage_as_numpy_array(gray_img)
    h, w = arr.shape[:2]
    cw = max(4, min(20, w // 30))
    ch = max(4, min(20, h // 30))
    corners = np.concatenate(
        [
            arr[:ch, :cw].ravel(),
            arr[:ch, -cw:].ravel(),
            arr[-ch:, :cw].ravel(),
            arr[-ch:, -cw:].ravel(),
        ]
    )
    bg_med = float(np.median(corners)) if corners.size > 0 else 0.0
    bg_p90 = float(np.percentile(corners, 90)) if corners.size > 0 else 0.0
    bg_std = float(np.std(corners)) if corners.size > 0 else 0.0
    return min(95.0, max(20.0, bg_p90 + max(8.0, 2.5 * bg_std))) if (bg_med < 80.0 and bg_std < 25.0) else 20.0


def build_edge_and_flat_masks(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    params: InspectionParameters,
    is_bf: bool = False,
    cached_m_dev_gray: ha.HObject | None = None,
    cached_chip_mask: ha.HObject | None = None,
    cached_card_interior: ha.HObject | None = None,
) -> Tuple[ha.HObject, ha.HObject, ha.HObject, ha.HObject, ha.HObject, ha.HObject]:
    """Generate edge mask from Master using 11.5x11.5 gray dilation + slider dilation.

    Returns:
        (flat_clean, edge_mask_display, m_dev_gray, chip_mask, card_interior, pers_mask)
    """
    samp_gray = ha.rgb1_to_gray(sample_affined)
    mas_gray = ha.rgb1_to_gray(cc_aff_master)

    if cached_card_interior is not None:
        card_interior = cached_card_interior
    else:
        dom_s = ha.get_domain(sample_affined)
        dom_m = ha.get_domain(cc_aff_master)
        dom_area = max(1, int(sum(ha.area_center(dom_s)[0] or [1])))
        th_s = _adaptive_fg_threshold(samp_gray)
        fg_s = ha.opening_circle(ha.threshold(samp_gray, th_s, 255), 3.5)
        fg_m = ha.threshold(mas_gray, 20, 255)
        fg_s_area = int(sum(ha.area_center(fg_s)[0] or [0]))
        fg_m_area = int(sum(ha.area_center(fg_m)[0] or [0]))
        # Prefer sample card foreground when Master canvas fills >95% of frame with no dark margin
        fg = fg_s if (fg_s_area >= 0.30 * dom_area and fg_m_area >= 0.95 * dom_area) else ha.union2(fg_s, fg_m)
        fg_fill = ha.fill_up(ha.connection(fg))
        areas, _, _ = ha.area_center(fg_fill)
        # On dark-background cards (where bright foreground blobs cover < 70% of frame),
        # keep the full aligned card domain instead of picking one bright interior ribbon.
        if len(areas) > 0 and max(areas) >= 0.70 * dom_area:
            card_reg = ha.closing_rectangle1(ha.select_obj(fg_fill, int(np.argmax(areas)) + 1), 35, 35)
        else:
            card_reg = dom_s
        valid_dom = ha.intersection(ha.intersection(dom_s, dom_m), card_reg)
        margin = max(0, int(params.card_border_margin_px))
        if margin > 0:
            erosion_k = 2 * margin + 1
            card_interior = ha.erosion_rectangle1(valid_dom, erosion_k, erosion_k)
        else:
            card_interior = valid_dom

    if cached_chip_mask is not None:
        chip_mask = cached_chip_mask
    elif params.auto_chip_mask:
        chip_mask = detect_chip_mask(cc_aff_master)
    else:
        chip_mask = ha.gen_empty_region()

    if cached_m_dev_gray is not None:
        m_dev_gray = cached_m_dev_gray
    else:
        k_dev = max(3, int(params.deviation_filter_size))
        if k_dev % 2 == 0:
            k_dev += 1
        m_dev_gray = ha.rgb1_to_gray(ha.deviation_image(cc_aff_master, k_dev, k_dev))

    if getattr(params, "enable_edge_masking", True):
        # Morphological edge expansion from Master deviation (tightened so textured cards don't over-mask)
        k_base = float(params.base_edge_kernel)
        img_max = ha.gray_dilation_shape(m_dev_gray, k_base, k_base, "octagon")
        img_scaled1 = scale_image_range(img_max, 0, 50)
        edge_reg = ha.threshold(img_scaled1, float(params.edge_deviation_threshold), 255)

        dil_val = max(0, int(params.edge_mask_dilation))
        if dil_val > 0:
            d = 2 * dil_val + 1
            edge_dil = ha.dilation_rectangle1(edge_reg, d, d)
        else:
            edge_dil = edge_reg

        if is_bf and dil_val > 0:
            edge_dil = ha.dilation_rectangle1(edge_dil, 3, 3)

        # Restrict artwork edge masking strictly inside the rounded card contour inset so the
        # outer card border / rounded corners / edge-cut non-print band stay unmasked.
        mask_inset = max(0, int(getattr(params, "edge_mask_border_margin_px", 28)))
        mask_base = card_interior
        if ha.count_obj(card_interior) > 0:
            th_s_mask = _adaptive_fg_threshold(samp_gray)
            fg_s_mask = ha.fill_up(
                ha.connection(ha.opening_circle(ha.threshold(samp_gray, th_s_mask, 255), 3.5))
            )
            s_areas, _, _ = ha.area_center(fg_s_mask)
            ci_area = max(1, int(sum(ha.area_center(card_interior)[0] or [1])))
            if len(s_areas) > 0 and max(s_areas) >= 0.75 * ci_area:
                s_body = ha.select_obj(fg_s_mask, int(np.argmax(s_areas)) + 1)
                mask_base = ha.intersection(card_interior, s_body)

        if mask_inset > 0 and ha.count_obj(mask_base) > 0:
            edge_mask_roi = ha.erosion_circle(mask_base, float(mask_inset) + 0.5)
        else:
            edge_mask_roi = mask_base

        if ha.count_obj(edge_mask_roi) > 0 and sum(ha.area_center(edge_mask_roi)[0] or [0]) > 0:
            edge_dil = ha.intersection(edge_dil, edge_mask_roi)
        else:
            edge_dil = ha.gen_empty_region()
    else:
        edge_dil = ha.gen_empty_region()

    excl_mask = ha.intersection(ha.union2(edge_dil, chip_mask), card_interior)
    flat_reg = ha.difference(card_interior, excl_mask)

    if params.ignore_personalization_text:
        pers_mask = detect_personalization_mask(
            sample_affined, cc_aff_master, card_interior, chip_mask, m_dev_gray
        )
        flat_clean = ha.difference(flat_reg, pers_mask)
    else:
        pers_mask = ha.gen_empty_region()
        flat_clean = flat_reg

    # Build display mask (artwork edges + chip + personalization excluded zone — strictly inside card_interior)
    edge_display = ha.intersection(ha.union2(excl_mask, pers_mask), card_interior)
    return flat_clean, edge_display, m_dev_gray, chip_mask, card_interior, pers_mask


def render_edge_mask_overlay(image_shape_hw: Tuple[int, int], edge_mask: ha.HObject) -> np.ndarray:
    """Render an RGBA overlay (cyan-amber semi-transparent) for the edge mask visualization."""
    h, w = image_shape_hw
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if ha.count_obj(edge_mask) == 0:
        return rgba
    bin_img = ha.region_to_bin(edge_mask, 255, 0, w, h)
    mask_arr = ha.himage_as_numpy_array(bin_img) > 0
    rgba[mask_arr] = [245, 158, 11, 105]  # Amber translucent mask overlay
    return rgba


def render_defect_region_overlay(image_shape_hw: Tuple[int, int], defect_region: ha.HObject) -> np.ndarray:
    """Render exact HALCON defect regions as a crisp green interior fill + bright outline RGBA overlay."""
    h, w = image_shape_hw
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if defect_region is None or ha.count_obj(defect_region) == 0:
        return rgba
    area_chk, _, _ = ha.area_center(defect_region)
    if len(area_chk) == 0 or int(sum(area_chk)) == 0:
        return rgba

    fill_bin = ha.region_to_bin(defect_region, 255, 0, w, h)
    fill_arr = ha.himage_as_numpy_array(fill_bin) > 0
    rgba[fill_arr] = [34, 255, 110, 95]  # Translucent lime-green exact region fill

    boundary_reg = ha.boundary(defect_region, "inner_filled")
    if ha.count_obj(boundary_reg) > 0:
        edge_bin = ha.region_to_bin(boundary_reg, 255, 0, w, h)
        edge_arr = ha.himage_as_numpy_array(edge_bin) > 0
        rgba[edge_arr] = [0, 255, 128, 240]  # Crisp solid emerald-lime boundary
    return rgba
