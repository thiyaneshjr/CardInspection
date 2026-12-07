"""Defect consolidation, CNR/master-difference validation, and catalogue classification."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from core.defect_detectors import DetectorPrecomputed, low_contrast_sensitivity
from core.halcon_env import ha, union_region_list
from core.models import DefectRecord, InspectionParameters


def validate_and_consolidate_defects(
    detector_regions: Dict[str, ha.HObject],
    pre: DetectorPrecomputed,
    flat_clean: ha.HObject,
    params: InspectionParameters,
    master_name: str,
    lighting_label: str,
    is_bf: bool = False,
    card_interior: Optional[ha.HObject] = None,
) -> Tuple[List[DefectRecord], ha.HObject]:
    """Merge Normal Print + Low-Contrast detections into a single union region, validate, and classify."""
    merged = union_region_list(
        [
            detector_regions.get("normal_print"),
            detector_regions.get("deviation"),
            detector_regions.get("circular"),
            detector_regions.get("roller"),
            detector_regions.get("residue"),
        ]
    )
    if ha.count_obj(merged) == 0:
        return [], ha.gen_empty_region()

    closed = ha.closing_circle(merged, 1.5)
    cands = ha.connection(closed)
    n_cands = ha.count_obj(cands)
    if n_cands == 0:
        return [], ha.gen_empty_region()

    raw_dev_th = (
        getattr(params, "bf_defect_contrast", params.defect_contrast)
        if is_bf
        else params.defect_contrast
    )
    sens = low_contrast_sensitivity(int(raw_dev_th))
    base_cnr = float(params.min_cnr_bf) if is_bf else float(params.min_cnr_dome)
    min_cnr = base_cnr * (0.85 + 0.15 * sens)
    all_def_excl = ha.dilation_circle(closed, 1.5)

    norm_reg = detector_regions.get("normal_print", ha.gen_empty_region())
    dev_reg = detector_regions.get("deviation", ha.gen_empty_region())
    circ_reg = detector_regions.get("circular", ha.gen_empty_region())
    rol_reg = detector_regions.get("roller", ha.gen_empty_region())
    res_reg = detector_regions.get("residue", ha.gen_empty_region())
    halo_reg = detector_regions.get("bubble_halo", ha.gen_empty_region())

    validated_items: List[Tuple[ha.HObject, DefectRecord]] = []
    validated_region = ha.gen_empty_region()
    defect_counter = 0

    def _split_halo_cluster(obj_reg: ha.HObject) -> List[ha.HObject]:
        """Decompose a bridged low-mean / high-peak halo cluster back into tight core defects."""
        area_chk, _, _ = ha.area_center(obj_reg)
        av = int(area_chk[0])
        r1t, c1t, r2t, c2t = ha.smallest_rectangle1(obj_reg)
        bwt = int(c2t[0]) - int(c1t[0]) + 1
        bht = int(r2t[0]) - int(r1t[0]) + 1
        if av < 40 or (max(bwt, bht) >= 45 and min(bwt, bht) <= 8 and max(bwt, bht) >= 6.0 * min(bwt, bht)):
            return [obj_reg]
        outer_t = ha.dilation_circle(obj_reg, 20.5)
        guard_t = ha.dilation_circle(obj_reg, 5.5)
        bg_t = ha.intersection(ha.difference(ha.difference(outer_t, guard_t), all_def_excl), flat_clean)
        if ha.area_center(bg_t)[0][0] < 20:
            return [obj_reg]
        s_dm_t, _ = ha.intensity(obj_reg, pre.s_real)
        s_bm_t, _ = ha.intensity(bg_t, pre.s_real)
        m_dm_t, _ = ha.intensity(obj_reg, pre.m_real)
        m_bm_t, _ = ha.intensity(bg_t, pre.m_real)
        net_t = abs((float(s_dm_t[0]) - float(s_bm_t[0])) - (float(m_dm_t[0]) - float(m_bm_t[0])))
        s_lo_t, s_hi_t, _ = ha.min_max_gray(obj_reg, pre.s_real, 1)
        m_lo_t, m_hi_t, _ = ha.min_max_gray(obj_reg, pre.m_real, 1)
        p_exc = max(0.0, (float(s_hi_t[0]) - float(s_bm_t[0])) - max(0.0, float(m_hi_t[0]) - float(m_bm_t[0])))
        n_exc = max(0.0, (float(s_bm_t[0]) - float(s_lo_t[0])) - max(0.0, float(m_bm_t[0]) - float(m_lo_t[0])))
        pk = max(p_exc, n_exc)
        if pk < 14.0 * sens or net_t >= 0.55 * pk:
            return [obj_reg]
        # Keep tight core pixels where morph_anom OR excess relative to background+master OR norm/dev is genuine
        s_rel = ha.sub_image(pre.s_real, ha.sub_image(pre.m_real, ha.scale_image(pre.m_real, 0.0, float(m_bm_t[0]) - float(s_bm_t[0])), 1.0, 0.0), 1.0, 0.0)
        core_th = max(8.5, 0.35 * pk)
        core_mask = ha.union2(
            ha.threshold(ha.abs_image(ha.reduce_domain(s_rel, obj_reg)), core_th, 1.0e6),
            ha.threshold(ha.reduce_domain(pre.morph_anom, obj_reg), max(9.0, 10.0 * sens), 1.0e6),
        )
        if ha.count_obj(norm_reg) > 0:
            core_mask = ha.union2(core_mask, ha.intersection(norm_reg, obj_reg))
        if ha.count_obj(dev_reg) > 0:
            core_mask = ha.union2(core_mask, ha.intersection(dev_reg, obj_reg))
        split_regs = ha.select_shape(
            ha.connection(core_mask),
            "area",
            "and",
            max(int(params.min_defect_area), 8 if is_bf else 3),
            1.0e9,
        )
        ns = ha.count_obj(split_regs)
        if ns == 0:
            return [obj_reg]
        return [ha.select_obj(split_regs, j) for j in range(1, ns + 1)]

    def _make_four_side_zones(
        r_a: float,
        c_a: float,
        r_b: float,
        c_b: float,
        band_mask: ha.HObject,
    ) -> List[ha.HObject]:
        mid_r = 0.5 * (r_a + r_b)
        mid_c = 0.5 * (c_a + c_b)
        if (c_b - c_a) >= (r_b - r_a):
            d = 0.5 * (r_b - r_a)
            top_poly = ha.gen_region_polygon_filled(
                [r_a - 2.0, r_a - 2.0, mid_r, mid_r],
                [c_a - 2.0, c_b + 2.0, c_b - d, c_a + d],
            )
            bot_poly = ha.gen_region_polygon_filled(
                [mid_r, mid_r, r_b + 2.0, r_b + 2.0],
                [c_a + d, c_b - d, c_b + 2.0, c_a - 2.0],
            )
            left_poly = ha.gen_region_polygon_filled(
                [r_a - 2.0, mid_r, r_b + 2.0],
                [c_a - 2.0, c_a + d, c_a - 2.0],
            )
        else:
            d = 0.5 * (c_b - c_a)
            top_poly = ha.gen_region_polygon_filled(
                [r_a - 2.0, r_a - 2.0, r_a + d],
                [c_a - 2.0, c_b + 2.0, mid_c],
            )
            bot_poly = ha.gen_region_polygon_filled(
                [r_b - d, r_b + 2.0, r_b + 2.0],
                [mid_c, c_b + 2.0, c_a - 2.0],
            )
            left_poly = ha.gen_region_polygon_filled(
                [r_a - 2.0, r_a + d, r_b - d, r_b + 2.0],
                [c_a - 2.0, mid_c, mid_c, c_a - 2.0],
            )
        zt = ha.intersection(band_mask, top_poly)
        zb = ha.difference(ha.intersection(band_mask, bot_poly), zt)
        zl = ha.difference(ha.intersection(band_mask, left_poly), ha.union2(zt, zb))
        zr = ha.difference(band_mask, ha.union2(ha.union2(zt, zb), zl))
        return [zt, zb, zl, zr]

    # Build outer card border strip matching the unmasked edge-cut rim and 4 disjoint side zones
    # so border defects never merge across sides or into interior card surface defects.
    border_band = ha.gen_empty_region()
    inner_safe = ha.gen_empty_region()
    border_side_zones: List[ha.HObject] = []
    card_w, card_h = 0, 0
    if card_interior is not None and ha.count_obj(card_interior) > 0:
        cr1_t, cc1_t, cr2_t, cc2_t = ha.smallest_rectangle1(card_interior)
        cr1, cc1, cr2, cc2 = float(cr1_t[0]), float(cc1_t[0]), float(cr2_t[0]), float(cc2_t[0])
        card_w = int(cc2 - cc1 + 1)
        card_h = int(cr2 - cr1 + 1)
        band_d = max(28, int(getattr(params, "edge_mask_border_margin_px", 35)))
        band_k = 2 * band_d + 1
        if card_w > band_k + 8 and card_h > band_k + 8:
            inner_safe = ha.erosion_rectangle1(card_interior, band_k, band_k)
            if ha.count_obj(inner_safe) > 0 and sum(ha.area_center(inner_safe)[0] or [0]) > 0:
                border_band = ha.difference(card_interior, inner_safe)
                border_side_zones = _make_four_side_zones(cr1, cc1, cr2, cc2, border_band)

    # Outer card-edge cut rim for consolidating white-ink-not-printed edge defects
    edge_cut_band = ha.gen_empty_region()
    if card_interior is not None and ha.count_obj(card_interior) > 0:
        rim_depth = float(max(24, int(getattr(params, "edge_mask_border_margin_px", 28))) + 4)
        ec_core = ha.erosion_circle(card_interior, rim_depth + 0.5)
        if ha.count_obj(ec_core) > 0 and sum(ha.area_center(ec_core)[0] or [0]) > 0:
            edge_cut_band = ha.difference(card_interior, ec_core)

    def _split_own_box_frame(reg: ha.HObject) -> List[ha.HObject]:
        a_r, _, _ = ha.area_center(reg)
        av_r = int(a_r[0]) if a_r else 0
        rt1, ct1, rt2, ct2 = ha.smallest_rectangle1(reg)
        r1f, c1f, r2f, c2f = float(rt1[0]), float(ct1[0]), float(rt2[0]), float(ct2[0])
        bw_r = int(c2f - c1f + 1)
        bh_r = int(r2f - r1f + 1)
        ref_w = card_w if card_w > 0 else bw_r
        ref_h = card_h if card_h > 0 else bh_r
        if bw_r < 0.35 * ref_w or bh_r < 0.35 * ref_h or av_r >= 0.35 * float(bw_r * bh_r):
            return [reg]
        band_d = max(24, min(bw_r // 4, bh_r // 4, int(0.08 * min(bw_r, bh_r))))
        if bw_r <= 2 * band_d + 4 or bh_r <= 2 * band_d + 4:
            return [reg]
        in_core = ha.gen_rectangle1(r1f + band_d, c1f + band_d, r2f - band_d, c2f - band_d)
        own_band = ha.difference(reg, in_core)
        own_zones = _make_four_side_zones(r1f, c1f, r2f, c2f, own_band)
        out_p: List[ha.HObject] = []
        for z in own_zones + [ha.intersection(reg, in_core)]:
            if ha.count_obj(z) > 0 and sum(ha.area_center(z)[0] or [0]) > 0:
                cz = ha.connection(z)
                for j in range(1, ha.count_obj(cz) + 1):
                    sub = ha.select_obj(cz, j)
                    sa, _, _ = ha.area_center(sub)
                    if sa and int(sa[0]) >= max(4, int(params.min_defect_area)):
                        out_p.append(sub)
        return out_p if out_p else [reg]

    def _split_border_frame(obj_reg: ha.HObject) -> List[ha.HObject]:
        """Split any multi-side border defect or border+surface bridge into individual components."""
        a_chk, _, _ = ha.area_center(obj_reg)
        av = int(a_chk[0]) if a_chk else 0
        r1t, c1t, r2t, c2t = ha.smallest_rectangle1(obj_reg)
        bwt = int(c2t[0]) - int(c1t[0]) + 1
        bht = int(r2t[0]) - int(r1t[0]) + 1
        ref_w = card_w if card_w > 0 else bwt
        ref_h = card_h if card_h > 0 else bht

        if border_side_zones and ha.count_obj(border_band) > 0:
            ov_b = ha.intersection(obj_reg, border_band)
            ov_b_area = int(sum(ha.area_center(ov_b)[0] or [0])) if ha.count_obj(ov_b) > 0 else 0
            ov_in = ha.intersection(obj_reg, inner_safe) if ha.count_obj(inner_safe) > 0 else ha.gen_empty_region()
            ov_in_area = int(sum(ha.area_center(ov_in)[0] or [0])) if ha.count_obj(ov_in) > 0 else 0
            spans_multi = bwt >= 0.20 * ref_w and bht >= 0.20 * ref_h and av < 0.40 * float(bwt * bht)
            touches_both = ov_b_area >= max(4, int(params.min_defect_area)) and ov_in_area >= max(4, int(params.min_defect_area))
            if spans_multi or touches_both or ov_b_area > 0:
                pieces: List[ha.HObject] = []
                for zone in border_side_zones + [inner_safe]:
                    part = ha.intersection(obj_reg, zone)
                    if ha.count_obj(part) > 0 and sum(ha.area_center(part)[0] or [0]) > 0:
                        conn_p = ha.connection(part)
                        for j in range(1, ha.count_obj(conn_p) + 1):
                            sub = ha.select_obj(conn_p, j)
                            sa, _, _ = ha.area_center(sub)
                            if sa and int(sa[0]) >= max(4, int(params.min_defect_area)):
                                pieces.extend(_split_own_box_frame(sub))
                if pieces:
                    return pieces

        if bwt < 0.25 * ref_w or bht < 0.25 * ref_h or av >= 0.35 * float(bwt * bht):
            return [obj_reg]
        return _split_own_box_frame(obj_reg)

    has_norm = ha.count_obj(norm_reg) > 0
    m_dev_near = ha.gray_dilation_rect(pre.m_dev_real, 11, 11)
    eval_objs: List[ha.HObject] = []
    for idx in range(1, n_cands + 1):
        for b_obj in _split_border_frame(ha.select_obj(cands, idx)):
            is_edge_piece = False
            if ha.count_obj(edge_cut_band) > 0:
                ba_t, _, _ = ha.area_center(b_obj)
                ba_v = int(ba_t[0]) if ba_t else 0
                ov_ec = ha.intersection(b_obj, edge_cut_band)
                if ha.count_obj(ov_ec) > 0 and sum(ha.area_center(ov_ec)[0] or [0]) >= 0.75 * max(1, ba_v):
                    is_edge_piece = True
            if has_norm and not is_edge_piece:
                eval_objs.extend(_split_halo_cluster(b_obj))
            else:
                eval_objs.append(b_obj)

    for obj in eval_objs:
        area_t, cr_t, cc_t = ha.area_center(obj)
        area_v = int(area_t[0])
        r1, c1, r2, c2 = ha.smallest_rectangle1(obj)
        r1_i, c1_i, r2_i, c2_i = int(r1[0]), int(c1[0]), int(r2[0]), int(c2[0])
        bw = c2_i - c1_i + 1
        bh = r2_i - r1_i + 1

        # Surrounding local background annulus excluding ALL other candidate defects (cluster-safe)
        outer = ha.dilation_circle(obj, 20.5)
        guard = ha.dilation_circle(obj, 5.5)
        ring_raw = ha.difference(outer, guard)
        bg_ring = ha.intersection(ha.difference(ring_raw, all_def_excl), flat_clean)
        bg_areas, _, _ = ha.area_center(bg_ring)
        if len(bg_areas) == 0 or int(bg_areas[0]) < 20:
            bg_ring = ha.intersection(ring_raw, flat_clean)
            bg_areas2, _, _ = ha.area_center(bg_ring)
            if len(bg_areas2) == 0 or int(bg_areas2[0]) < 20:
                if card_interior is not None and ha.count_obj(card_interior) > 0:
                    bg_ring = ha.intersection(ring_raw, card_interior)
                    bg_areas3, _, _ = ha.area_center(bg_ring)
                    if len(bg_areas3) == 0 or int(bg_areas3[0]) < 20:
                        bg_ring = ring_raw
                else:
                    bg_ring = ring_raw

        s_dm, _ = ha.intensity(obj, pre.s_real)
        s_bm, s_bs = ha.intensity(bg_ring, pre.s_real)
        m_dm, _ = ha.intensity(obj, pre.m_real)
        m_bm, _ = ha.intensity(bg_ring, pre.m_real)

        s_signed = float(s_dm[0]) - float(s_bm[0])
        m_signed = float(m_dm[0]) - float(m_bm[0])
        signed_excess = s_signed - m_signed
        net_contrast = abs(signed_excess)

        # Robust 5%-trimmed extrema inside obj to catch bipolar (bright-rim + dark-crater) Ink Bubbles
        pct = 0 if area_v < 20 else 5
        s_lo, s_hi, _ = ha.min_max_gray(obj, pre.s_real, pct)
        m_lo, m_hi, _ = ha.min_max_gray(obj, pre.m_real, pct)
        pos_exc = max(0.0, (float(s_hi[0]) - float(s_bm[0])) - max(0.0, float(m_hi[0]) - float(m_bm[0])))
        neg_exc = max(0.0, (float(s_bm[0]) - float(s_lo[0])) - max(0.0, float(m_bm[0]) - float(m_lo[0])))

        # Overlap with directional roller/scratch mask to identify linear or curved streaks cleanly
        rol_ov = (
            int(ha.area_center(ha.intersection(obj, rol_reg))[0][0])
            if ha.count_obj(rol_reg) > 0
            else 0
        )
        min_line_len = 45 if is_bf else 30
        max_line_short = 12 if is_bf else 16
        is_line = (
            (max(bw, bh) >= max(min_line_len, 40) and min(bw, bh) <= 32 and max(bw, bh) >= 4.0 * min(bw, bh))
            or (rol_ov >= 10 and max(bw, bh) >= min_line_len and min(bw, bh) <= max_line_short and max(bw, bh) >= 3.8 * min(bw, bh))
            or ((not is_bf) and rol_ov > 0 and rol_ov >= 0.45 * area_v and area_v >= 15 and max(bw, bh) >= 18)
        )
        bf_boost = 1.12 if is_bf else 1.0
        peak_exc = max(pos_exc, neg_exc)
        peak_cnr = peak_exc / (float(s_bs[0]) + 1.5)
        is_bipolar_bubble = (
            not is_line
            and area_v >= (6 if is_bf else 6)
            and float(s_bs[0]) <= (9.5 if is_bf else 4.5)
            and pos_exc >= (10.5 * bf_boost * sens)
            and neg_exc >= (10.5 * bf_boost * sens)
            and peak_cnr >= (2.6 if is_bf else 5.0)
        )

        # For tight dot cores (< 35px), allow core contrast so residual perimeter pixels don't wash out pinpoints
        if is_bipolar_bubble:
            eff_contrast = max(net_contrast, max(pos_exc, neg_exc))
            polarity = "Mixed"
            pol_thresh = float(params.dark_contrast_threshold)
        elif area_v < 35 and not is_line:
            core_peak = max(pos_exc, neg_exc) if net_contrast >= 0.35 * max(pos_exc, neg_exc) else net_contrast
            eff_contrast = max(net_contrast, 0.75 * core_peak)
            polarity = "Light" if (pos_exc >= neg_exc and signed_excess >= -2.0) or signed_excess >= 0 else "Dark"
            pol_thresh = (
                float(params.light_contrast_threshold)
                if polarity == "Light"
                else float(params.dark_contrast_threshold)
            )
        else:
            eff_contrast = net_contrast
            polarity = "Light" if signed_excess >= 0 else "Dark"
            pol_thresh = (
                float(params.light_contrast_threshold)
                if polarity == "Light"
                else float(params.dark_contrast_threshold)
            )

        cnr = eff_contrast / (float(s_bs[0]) + 1.5)

        norm_ov = (
            int(ha.area_center(ha.intersection(obj, norm_reg))[0][0])
            if ha.count_obj(norm_reg) > 0
            else 0
        )
        is_normal_diff = norm_ov >= max(6, int(params.min_defect_area))
        dev_ov = (
            int(ha.area_center(ha.intersection(obj, dev_reg))[0][0])
            if ha.count_obj(dev_reg) > 0
            else 0
        )
        is_dev_thresh = dev_ov >= max(1, int(params.min_defect_area))

        ok = False
        if is_normal_diff:
            nd_mean, _ = ha.intensity(obj, pre.normal_diff_eval)
            _, nd_max, _ = ha.min_max_gray(obj, pre.normal_diff_eval, 0)
            nd_val = float(nd_mean[0])
            nd_pk = float(nd_max[0])
            eff_contrast = max(eff_contrast, nd_val)
            cnr = max(cnr, eff_contrast / (float(s_bs[0]) + 1.5))
            ok = (
                area_v >= max(6, int(params.min_defect_area))
                and nd_pk >= float(params.normal_print_contrast)
                and (
                    cnr >= 1.2
                    or nd_val >= max(15.0, 0.75 * float(params.normal_print_contrast))
                    or area_v >= 25
                )
            )
        if not ok and is_dev_thresh:
            # Low-Contrast Inspection evaluates strictly on the edge-masked Scaled Deviation image
            # (no direct Master-vs-Sample difference check).
            dv_mean, _ = ha.intensity(obj, pre.dev_scaled_img)
            _, dv_max, _ = ha.min_max_gray(obj, pre.dev_scaled_img, 0)
            dv_bm, dv_bs = ha.intensity(bg_ring, pre.dev_scaled_img)
            dv_val = float(dv_mean[0])
            dv_pk = float(dv_max[0])
            dv_bg = float(dv_bm[0])
            dv_std = float(dv_bs[0])
            eff_contrast = round(max(dv_val, dv_pk - dv_bg), 2)
            cnr = max(0.0, (dv_val - dv_bg) / (dv_std + 1.5))
            in_edge_rim = False
            if ha.count_obj(edge_cut_band) > 0:
                ov_ec_d = ha.intersection(obj, edge_cut_band)
                if ha.count_obj(ov_ec_d) > 0:
                    in_edge_rim = sum(ha.area_center(ov_ec_d)[0] or [0]) >= 0.60 * max(1, area_v)

            if in_edge_rim:
                ok = (
                    area_v >= max(int(params.min_defect_area), 4 if is_bf else 2)
                    and dv_pk >= float(raw_dev_th)
                )
            else:
                obj_thick = ha.opening_circle(obj, 1.5)
                thick_area = int(sum(ha.area_center(obj_thick)[0] or [0])) if ha.count_obj(obj_thick) > 0 else 0
                if thick_area == 0:
                    near_m_dev = float(ha.intensity(obj, m_dev_near)[0][0])
                    if near_m_dev >= 4.5 or (max(bw, bh) >= 24 and area_v < 0.14 * float(bw * bh)):
                        ok = False
                    elif area_v >= 12:
                        ok = (
                            area_v >= max(int(params.min_defect_area), 4 if is_bf else 2)
                            and dv_pk >= float(raw_dev_th)
                        )
                    else:
                        ok = (
                            area_v >= max(int(params.min_defect_area), 6)
                            and dv_pk >= float(raw_dev_th)
                            and dv_val >= 0.55 * float(raw_dev_th)
                            and cnr >= 1.8
                        )
                elif area_v >= 12:
                    ok = (
                        area_v >= max(int(params.min_defect_area), 4 if is_bf else 2)
                        and dv_pk >= float(raw_dev_th)
                    )
                else:
                    ok = (
                        area_v >= max(int(params.min_defect_area), 6)
                        and dv_pk >= float(raw_dev_th)
                        and dv_val >= 0.55 * float(raw_dev_th)
                        and cnr >= 1.8
                    )
        elif not is_normal_diff and not is_dev_thresh and is_line:
            if rol_ov >= 10:
                ok = (
                    cnr >= (1.8 if is_bf else 0.65)
                    and eff_contrast >= ((4.0 if is_bf else 1.4) * sens)
                    and area_v >= max(20 if is_bf else 12, int(params.min_defect_area))
                )
            else:
                ok = (
                    cnr >= (2.0 if is_bf else 1.1)
                    and eff_contrast >= ((5.0 if is_bf else 2.0) * sens)
                    and area_v >= max(24 if is_bf else 15, int(params.min_defect_area))
                )
        elif area_v >= (90 if is_bf else 140):
            ok = cnr >= (2.8 if is_bf else 2.0) and eff_contrast >= ((12.0 if is_bf else 9.0) * sens)
        else:
            req_cnr = max(min_cnr, 4.0 if (is_bf and area_v < 10) else min_cnr)
            ok = (
                cnr >= req_cnr
                and eff_contrast >= (pol_thresh * bf_boost * sens)
                and area_v >= max(int(params.min_defect_area), 5 if is_bf else 3)
            )

        if ok and not is_normal_diff and not is_dev_thresh:
            sh_mean_v = float(ha.intensity(obj, pre.shift_diff)[0][0])
            sh_pk_v = float(ha.min_max_gray(obj, pre.shift_diff, 0)[1][0])
            dv_raw_pk_v = float(ha.min_max_gray(obj, pre.dev_diff_real, 0)[1][0])
            dv_sc_pk_v = float(ha.min_max_gray(obj, pre.dev_scaled_img, 0)[1][0])
            if is_line:
                if dv_raw_pk_v < 4.0 and sh_pk_v < 6.0:
                    ok = False
            elif dv_sc_pk_v == 0.0 and dv_raw_pk_v < 5.0 and sh_mean_v < 12.0:
                ok = False
            elif sh_pk_v < 6.0:
                ok = False

        if not ok:
            continue

        # Trace contributing detectors
        methods = []
        if is_normal_diff:
            methods.append("Normal Print Diff")
        if is_dev_thresh:
            methods.append("Scaled Deviation")
        if ha.count_obj(circ_reg) > 0 and ha.area_center(ha.intersection(obj, circ_reg))[0][0] > 0:
            methods.append("Circular Contrast")
        if ha.count_obj(rol_reg) > 0 and ha.area_center(ha.intersection(obj, rol_reg))[0][0] > 0:
            methods.append("Directional Streak")
        if ha.count_obj(res_reg) > 0 and ha.area_center(ha.intersection(obj, res_reg))[0][0] > 0:
            methods.append("Patch Residue")
        has_halo = ha.count_obj(halo_reg) > 0 and ha.area_center(ha.intersection(obj, halo_reg))[0][0] > 0

        # Catalogue classification
        if is_line:
            defect_type = "Roller Effect"
        elif is_bipolar_bubble or (has_halo and 14 <= area_v < 220):
            defect_type = "Ink Bubble"
            polarity = "Mixed"
        elif area_v >= 140 or ("Patch Residue" in methods and area_v >= 70):
            defect_type = "Ink Residue"
        elif polarity == "Light":
            defect_type = "White Ink Point" if area_v < 70 else "Ink Bubble"
        else:
            defect_type = "Black Ink Dot" if area_v < 70 else "Ink Residue"

        net_contrast = eff_contrast

        defect_counter += 1
        rec = DefectRecord(
            defect_id=defect_counter,
            master_name=master_name,
            lighting_mode=lighting_label,
            defect_type=defect_type,
            centroid_rc=(round(float(cr_t[0]), 1), round(float(cc_t[0]), 1)),
            bbox_rc=(r1_i, c1_i, r2_i, c2_i),
            area_px=area_v,
            width_px=bw,
            height_px=bh,
            local_contrast=round(net_contrast, 2),
            cnr=round(cnr, 2),
            methodology=" + ".join(methods) if methods else "Consolidated",
            polarity=polarity,
        )
        validated_items.append((obj, rec))
        validated_region = ha.union2(validated_region, obj)

    if not validated_items:
        return [], validated_region

    k_merge = int(getattr(params, "rect_merge_dilation", 21))
    if k_merge <= 1:
        return [rec for _, rec in validated_items], validated_region

    def _merge_box_items(
        items: List[Tuple[Tuple[int, int, int, int], DefectRecord]],
        gap: int,
    ) -> List[DefectRecord]:
        """Transitively merge overlapping or within-gap bounding boxes into tight single defects."""
        if not items:
            return []
        clusters = [{"bbox": bbox, "members": [rec]} for bbox, rec in items]
        changed = True
        while changed:
            changed = False
            next_clusters = []
            used = [False] * len(clusters)
            for i in range(len(clusters)):
                if used[i]:
                    continue
                r1, c1, r2, c2 = clusters[i]["bbox"]
                members = list(clusters[i]["members"])
                used[i] = True
                merged_in_pass = True
                while merged_in_pass:
                    merged_in_pass = False
                    for j in range(i + 1, len(clusters)):
                        if used[j]:
                            continue
                        jr1, jc1, jr2, jc2 = clusters[j]["bbox"]
                        if (
                            r1 - gap <= jr2
                            and jr1 - gap <= r2
                            and c1 - gap <= jc2
                            and jc1 - gap <= c2
                        ):
                            ur1, uc1 = min(r1, jr1), min(c1, jc1)
                            ur2, uc2 = max(r2, jr2), max(c2, jc2)
                            uw = uc2 - uc1 + 1
                            uh = ur2 - ur1 + 1
                            uarea = sum(m.area_px for m in members) + sum(
                                m.area_px for m in clusters[j]["members"]
                            )
                            if (
                                card_w > 0
                                and card_h > 0
                                and uw >= 0.45 * card_w
                                and uh >= 0.45 * card_h
                                and uarea < 0.30 * float(uw * uh)
                            ):
                                continue
                            r1, c1, r2, c2 = ur1, uc1, ur2, uc2
                            members.extend(clusters[j]["members"])
                            used[j] = True
                            merged_in_pass = True
                            changed = True
                next_clusters.append({"bbox": (r1, c1, r2, c2), "members": members})
            clusters = next_clusters

        out_records: List[DefectRecord] = []
        for cl in clusters:
            r1_m, c1_m, r2_m, c2_m = cl["bbox"]
            members = cl["members"]
            if len(members) == 1:
                out_records.append(members[0])
                continue
            tot_area = sum(m.area_px for m in members)
            w_sum = max(1, tot_area)
            cent_r = sum(m.centroid_rc[0] * m.area_px for m in members) / w_sum
            cent_c = sum(m.centroid_rc[1] * m.area_px for m in members) / w_sum

            roller_m = [m for m in members if m.defect_type == "Roller Effect"]
            m_bw = c2_m - c1_m + 1
            m_bh = r2_m - r1_m + 1
            is_merged_elongated = max(m_bw, m_bh) >= 3.0 * max(1, min(m_bw, m_bh))
            use_roller = roller_m and (
                is_merged_elongated or sum(m.area_px for m in roller_m) >= 0.5 * w_sum
            )
            primary = max(roller_m if use_roller else members, key=lambda m: m.area_px)

            uniq_methods: List[str] = []
            for m in members:
                for part in m.methodology.split(" + "):
                    if part and not part.startswith("Merged×") and part not in uniq_methods:
                        uniq_methods.append(part)
            uniq_methods.append(f"Merged×{len(members)}")

            pols = {m.polarity for m in members}
            comb_pol = members[0].polarity if len(pols) == 1 else "Mixed"

            out_records.append(
                DefectRecord(
                    defect_id=0,
                    master_name=master_name,
                    lighting_mode=lighting_label,
                    defect_type=primary.defect_type,
                    centroid_rc=(round(float(cent_r), 1), round(float(cent_c), 1)),
                    bbox_rc=(r1_m, c1_m, r2_m, c2_m),
                    area_px=tot_area,
                    width_px=c2_m - c1_m + 1,
                    height_px=r2_m - r1_m + 1,
                    local_contrast=max(m.local_contrast for m in members),
                    cnr=max(m.cnr for m in members),
                    methodology=" + ".join(uniq_methods) if uniq_methods else "Consolidated",
                    polarity=comb_pol,
                )
            )
        return out_records

    border_buckets: Dict[int, List[Tuple[Tuple[int, int, int, int], DefectRecord]]] = {
        0: [],
        1: [],
        2: [],
        3: [],
    }
    border_fallback: List[DefectRecord] = []
    interior_items: List[Tuple[Tuple[int, int, int, int], DefectRecord]] = []

    for obj, rec in validated_items:
        ov_ec = 0
        if ha.count_obj(edge_cut_band) > 0:
            ov_ec_r = ha.intersection(obj, edge_cut_band)
            if ha.count_obj(ov_ec_r) > 0:
                ov_ec = int(sum(ha.area_center(ov_ec_r)[0] or [0]))
        s_edge_mean = float(ha.intensity(obj, pre.s_real)[0][0]) if ov_ec > 0 else 0.0
        is_white_edge = ov_ec >= 0.60 * max(1, rec.area_px) and (
            rec.polarity in ("Light", "Mixed") or s_edge_mean >= 135.0
        )
        if is_white_edge:
            rec.defect_type = "Card Edge Unprint"

        is_border = is_white_edge
        if not is_border and ha.count_obj(border_band) > 0:
            ov_b = ha.intersection(obj, border_band)
            if ha.count_obj(ov_b) > 0 and sum(ha.area_center(ov_b)[0] or [0]) > 0:
                is_border = True
        is_side_strip = card_w > 0 and card_h > 0 and (
            (rec.width_px >= 0.35 * card_w and rec.height_px <= 40)
            or (rec.height_px >= 0.35 * card_h and rec.width_px <= 40)
        )
        if is_border or is_side_strip:
            best_zone = -1
            best_ov = 0
            for z_idx, zone in enumerate(border_side_zones):
                ov_z = ha.intersection(obj, zone)
                if ha.count_obj(ov_z) > 0:
                    za = int(sum(ha.area_center(ov_z)[0] or [0]))
                    if za > best_ov:
                        best_ov = za
                        best_zone = z_idx
            if best_zone < 0 and is_side_strip:
                if rec.width_px >= rec.height_px:
                    best_zone = 0 if rec.centroid_rc[0] <= 0.5 * (cr1 + cr2) else 1
                else:
                    best_zone = 2 if rec.centroid_rc[1] <= 0.5 * (cc1 + cc2) else 3
            if best_zone >= 0:
                border_buckets[best_zone].append((rec.bbox_rc, rec))
            else:
                border_fallback.append(rec)
        else:
            interior_items.append((rec.bbox_rc, rec))

    border_records: List[DefectRecord] = list(border_fallback)
    border_gap = min(k_merge, 6)
    for z_idx in range(4):
        border_records.extend(_merge_box_items(border_buckets[z_idx], border_gap))
    merged_records = _merge_box_items(interior_items, k_merge)

    all_records = border_records + merged_records
    all_records.sort(key=lambda r: (r.bbox_rc[0], r.bbox_rc[1]))
    for idx_rec, r in enumerate(all_records, start=1):
        r.defect_id = idx_rec

    return all_records, validated_region
