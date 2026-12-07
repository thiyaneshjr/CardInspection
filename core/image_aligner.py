"""Fine pose refinement, card extraction, color correction, and optical flow alignment."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from core.halcon_env import color_correction_linear, ensure_rgb_himage, get_size_wh, ha
from core.models import MatchCandidateResult


def _find_safe_stage_crop_bbox(
    sample_rgb: ha.HObject,
    max_trim_frac: float = 0.08,
) -> Optional[Tuple[int, int, int, int]]:
    """Trim only pure uniform dark-stage strips at the outer 4 borders of `sample_rgb`.

    Never cuts into dark-background card artwork (e.g. black cards with logos near edges):
    a row/column is trimmed only if >= 99% of pixels along its central 80% span match the
    dark stage floor.
    """
    arr = ha.himage_as_numpy_array(ha.rgb1_to_gray(sample_rgb))
    h, w = arr.shape[:2]
    if h < 64 or w < 64:
        return None

    outer = np.concatenate(
        [arr[:2, :].ravel(), arr[-2:, :].ravel(), arr[:, :2].ravel(), arr[:, -2:].ravel()]
    )
    dark = outer[outer < 75]
    if dark.size < max(16, int(0.05 * outer.size)):
        return None
    bg_med = float(np.median(dark))
    bg_p90 = float(np.percentile(dark, 90))
    bg_mad = 1.4826 * float(np.median(np.abs(dark.astype(np.float32) - bg_med)))
    if bg_med >= 75.0:
        return None
    stage_max = min(85.0, max(20.0, bg_p90 + max(8.0, 3.0 * bg_mad)))

    max_r_trim = max(1, int(h * max_trim_frac))
    max_c_trim = max(1, int(w * max_trim_frac))
    c_lo, c_hi = max(0, int(0.10 * w)), min(w, int(0.90 * w))
    r_lo, r_hi = max(0, int(0.10 * h)), min(h, int(0.90 * h))

    def _is_stage_line(line_vals: np.ndarray) -> bool:
        return line_vals.size > 0 and float(np.mean(line_vals <= stage_max)) >= 0.99

    r1 = 0
    while r1 < max_r_trim and _is_stage_line(arr[r1, c_lo:c_hi]):
        r1 += 1
    r2 = h - 1
    while (h - 1 - r2) < max_r_trim and r2 > r1 + 32 and _is_stage_line(arr[r2, c_lo:c_hi]):
        r2 -= 1
    c1 = 0
    while c1 < max_c_trim and _is_stage_line(arr[r_lo:r_hi, c1]):
        c1 += 1
    c2 = w - 1
    while (w - 1 - c2) < max_c_trim and c2 > c1 + 32 and _is_stage_line(arr[r_lo:r_hi, c2]):
        c2 -= 1

    if r1 == 0 and c1 == 0 and r2 == h - 1 and c2 == w - 1:
        return None
    cw = c2 - c1 + 1
    ch = r2 - r1 + 1
    if cw < 32 or ch < 32:
        return None
    return r1, c1, cw, ch


def _fit_projective_from_grid_ncc(
    mr_gray: ha.HObject,
    su_gray: ha.HObject,
    mrw: int,
    mrh: int,
    valid_sample_region: Optional[ha.HObject] = None,
) -> Optional[Tuple[List[float], int, float]]:
    """Compute an 8-DOF projective homography from `su_gray` -> `mr_gray` via stratified
    local NCC subpixel patch matches + RANSAC `hom_vector_to_proj_hom_mat2d`.
    """
    if mrw < 180 or mrh < 180:
        return None

    mg_r = ha.convert_image_type(mr_gray, "real")
    sg_r = ha.convert_image_type(su_gray, "real")
    m_hp = ha.convert_image_type(
        ha.scale_image(ha.sub_image(mg_r, ha.mean_image(mg_r, 51, 51), 1.0, 0.0), 1.0, 128.0),
        "byte",
    )
    s_hp = ha.convert_image_type(
        ha.scale_image(ha.sub_image(sg_r, ha.mean_image(sg_r, 51, 51), 1.0, 0.0), 1.0, 128.0),
        "byte",
    )

    gx = np.abs(ha.himage_as_numpy_array(ha.sobel_amp(mr_gray, "x", 3)).astype(np.float32))
    gy = np.abs(ha.himage_as_numpy_array(ha.sobel_amp(mr_gray, "y", 3)).astype(np.float32))
    grad_2d = np.minimum(gx, gy)
    grad_tot = gx + gy
    valid_mask: Optional[np.ndarray] = None
    if valid_sample_region is not None and ha.count_obj(valid_sample_region) > 0:
        valid_mask = ha.himage_as_numpy_array(ha.region_to_bin(valid_sample_region, 1, 0, mrw, mrh)) > 0

    pw = ph = min(76, max(48, min(mrw, mrh) // 7))
    search_pad = 32
    grid_r, grid_c = 4, 5
    pts_m: List[Tuple[float, float]] = []
    pts_s: List[Tuple[float, float]] = []

    margin_r = max(12, min(20, mrh // 25))
    margin_c = max(12, min(20, mrw // 25))
    cell_h = max(ph, (mrh - 2 * margin_r) // grid_r)
    cell_w = max(pw, (mrw - 2 * margin_c) // grid_c)

    for gr in range(grid_r):
        for gc in range(grid_c):
            cy0 = margin_r + int((mrh - 2 * margin_r - ph) * gr / max(1, grid_r - 1))
            cx0 = margin_c + int((mrw - 2 * margin_c - pw) * gc / max(1, grid_c - 1))
            # Search slightly within the cell neighborhood to lock onto high 2D corner energy
            best_score = -1.0
            best_yx = (cy0, cx0)
            step_y = max(8, ph // 4)
            step_x = max(8, pw // 4)
            y_lo = max(8, cy0 - cell_h // 4)
            y_hi = min(mrh - 8 - ph, cy0 + cell_h // 4)
            x_lo = max(8, cx0 - cell_w // 4)
            x_hi = min(mrw - 8 - pw, cx0 + cell_w // 4)
            for yy in range(y_lo, max(y_lo + 1, y_hi + 1), step_y):
                for xx in range(x_lo, max(x_lo + 1, x_hi + 1), step_x):
                    if valid_mask is not None:
                        if float(np.mean(valid_mask[yy : yy + ph, xx : xx + pw])) < 0.92:
                            continue
                    sc2d = float(np.mean(grad_2d[yy : yy + ph, xx : xx + pw]))
                    sctot = float(np.mean(grad_tot[yy : yy + ph, xx : xx + pw]))
                    comb = 2.5 * sc2d + 0.3 * sctot
                    if comb > best_score:
                        best_score = comb
                        best_yx = (yy, xx)

            if best_score < 0.0:
                continue
            y_a, x_a = best_yx
            g_tot_p = float(np.percentile(grad_tot[y_a : y_a + ph, x_a : x_a + pw], 95))
            if g_tot_p < 22.0:
                continue

            tpl = ha.crop_part(m_hp, y_a, x_a, pw, ph)
            sy0 = max(0, y_a - search_pad)
            sx0 = max(0, x_a - search_pad)
            sy1 = min(mrh - 1, y_a + ph - 1 + search_pad)
            sx1 = min(mrw - 1, x_a + pw - 1 + search_pad)
            rw = sx1 - sx0 + 1
            rh = sy1 - sy0 + 1
            if rw < pw + 4 or rh < ph + 4:
                continue
            roi = ha.crop_part(s_hp, sy0, sx0, rw, rh)
            try:
                nid = ha.create_ncc_model(tpl, "auto", -0.04, 0.08, "auto", "use_polarity")
                try:
                    rr, cc, _, scs = ha.find_ncc_model(
                        roi, nid, -0.04, 0.08, 0.50, 1, 0.5, "true", 0
                    )
                finally:
                    ha.clear_ncc_model(nid)
                if len(rr) > 0:
                    pts_m.append((y_a + (ph - 1) * 0.5, x_a + (pw - 1) * 0.5))
                    pts_s.append((sy0 + float(rr[0]), sx0 + float(cc[0])))
            except ha.HOperatorError:
                continue

    if len(pts_m) < 6:
        return None

    pm = np.array(pts_m, dtype=np.float64)
    ps = np.array(pts_s, dtype=np.float64)
    rng = np.random.default_rng(42)
    n_pts = len(pm)
    best_inl = np.zeros(n_pts, dtype=bool)
    best_err = 1e9

    for _ in range(min(200, max(60, n_pts * 10))):
        idx = rng.choice(n_pts, 4, replace=False)
        try:
            hm = ha.hom_vector_to_proj_hom_mat2d(
                ps[idx, 0].tolist(),
                ps[idx, 1].tolist(),
                [1.0] * 4,
                pm[idx, 0].tolist(),
                pm[idx, 1].tolist(),
                [1.0] * 4,
                "normalized_dlt",
            )
            rq, cq = ha.projective_trans_pixel(hm, ps[:, 0].tolist(), ps[:, 1].tolist())
            err = np.hypot(np.array(rq) - pm[:, 0], np.array(cq) - pm[:, 1])
            inl = err < 2.2
            cnt = int(inl.sum())
            if cnt >= 6:
                m_err = float(err[inl].mean())
                if cnt > int(best_inl.sum()) or (cnt == int(best_inl.sum()) and m_err < best_err):
                    best_inl = inl
                    best_err = m_err
        except Exception:
            continue

    n_inl = int(best_inl.sum())
    if n_inl < 6 or best_err > 2.4:
        return None

    try:
        hm_final = ha.hom_vector_to_proj_hom_mat2d(
            ps[best_inl, 0].tolist(),
            ps[best_inl, 1].tolist(),
            [1.0] * n_inl,
            pm[best_inl, 0].tolist(),
            pm[best_inl, 1].tolist(),
            [1.0] * n_inl,
            "normalized_dlt",
        )
        # Validate corner warps to guarantee no extreme projective distortion
        cr_chk = [16.0, 16.0, float(mrh - 17), float(mrh - 17)]
        cc_chk = [16.0, float(mrw - 17), 16.0, float(mrw - 17)]
        tr_c, tc_c = ha.projective_trans_pixel(hm_final, cr_chk, cc_chk)
        shifts = np.hypot(np.array(tr_c) - np.array(cr_chk), np.array(tc_c) - np.array(cc_chk))
        if float(np.max(shifts)) > 55.0:
            return None
        return list(hm_final), n_inl, best_err
    except Exception:
        return None


def _extract_pseudo_reduction_card_border(
    sample_upright_pad: ha.HObject,
    pad_u: int,
    sw_card: int,
    sh_card: int,
    is_bf: bool = False,
) -> Tuple[int, int, int, int, ha.HObject]:
    """Extract SmartCardRegion per `Main - Pseudo Reduction V 3.hdev` (rank_n + MaxThresh + closing 150x150).

    Falls back safely to the shape-model Master footprint on dark-background cards
    so dark printed borders/logos are never clipped.
    Returns (row_start, col_start, width, height, smart_card_origin).
    """
    uw, uh = get_size_wh(sample_upright_pad)
    r_lo = max(0, pad_u - 40)
    c_lo = max(0, pad_u - 40)
    r_hi = min(uh - 1, pad_u + sh_card + 39)
    c_hi = min(uw - 1, pad_u + sw_card + 39)
    roi_0 = ha.gen_rectangle1(r_lo, c_lo, r_hi, c_hi)

    img_red = ha.reduce_domain(sample_upright_pad, roi_0)
    rank_img = ha.rank_n(img_red, 3)
    max_thresh = 70 if is_bf else 40
    dark_reg = ha.threshold(rank_img, 0, max_thresh)
    fg_diff = ha.difference(ha.get_domain(rank_img), dark_reg)
    reg_fill = ha.fill_up(ha.connection(fg_diff))
    areas, _, _ = ha.area_center(reg_fill)

    expected_area = max(1, sw_card * sh_card)
    if len(areas) > 0:
        obj_sel = ha.select_obj(reg_fill, int(np.argmax(areas)) + 1)
        k_close = min(150, max(15, min(sw_card, sh_card) // 3))
        smart_card_reg = ha.intersection(ha.closing_rectangle1(obj_sel, k_close, k_close), roi_0)
        sc_area_list, _, _ = ha.area_center(smart_card_reg)
        sc_area = int(sc_area_list[0]) if sc_area_list else 0
        feats = ha.region_features(smart_card_reg, ["row1", "column1", "width", "height"])
        r_s = max(0, int(round(float(feats[0]))))
        c_s = max(0, int(round(float(feats[1]))))
        w_s = max(1, min(uw - c_s, int(round(float(feats[2])))))
        h_s = max(1, min(uh - r_s, int(round(float(feats[3])))))
        if (
            sc_area >= int(0.72 * expected_area)
            and w_s >= int(0.82 * sw_card)
            and h_s >= int(0.82 * sh_card)
        ):
            sc_origin = ha.intersection(
                ha.move_region(smart_card_reg, -r_s, -c_s),
                ha.gen_rectangle1(0, 0, h_s - 1, w_s - 1),
            )
            return r_s, c_s, w_s, h_s, sc_origin

    # Dark-background card fallback: keep full expected card footprint, trimming only
    # uniform outer dark-stage strips if present.
    r_fb = max(0, min(uh - 32, pad_u))
    c_fb = max(0, min(uw - 32, pad_u))
    w_fb = max(32, min(uw - c_fb, sw_card))
    h_fb = max(32, min(uh - r_fb, sh_card))
    fb_crop = ha.crop_part(sample_upright_pad, r_fb, c_fb, w_fb, h_fb)
    safe_box = _find_safe_stage_crop_bbox(fb_crop)
    if safe_box is not None:
        dr, dc, dw, dh = safe_box
        r_fb += dr
        c_fb += dc
        w_fb = dw
        h_fb = dh
    return r_fb, c_fb, w_fb, h_fb, ha.gen_rectangle1(0, 0, h_fb - 1, w_fb - 1)


def align_sample_and_master(
    master_full: ha.HObject,
    sample_full: ha.HObject,
    match: MatchCandidateResult,
    enable_optical_flow: bool = True,
    is_bf: bool = False,
) -> Tuple[ha.HObject, ha.HObject, ha.HObject]:
    """Align the matched captured sample card and digital master at full resolution.

    Mirrors `Main - Pseudo Reduction V 3.hdev`:
    1. Crops a padded ROI around the matched candidate in `sample_full` and refines pose at 0.5x.
    2. Deskews Sample at native Sample scale into a padded upright frame and extracts
       `SmartCardRegion` (`rank_n(3)` + `MaxThresh=40/70` + `closing_rectangle1`) so
       Sample's cut boundary sets `(width, height)` and `SmartCardRegionOrigin`.
    3. Crops Sample to `(width, height)` and warps Master directly into Sample's cut-card
       frame (affine + 8-DOF projective NCC), removing extra bleed at the cut edges.
    4. Applies `color_correction_linear` + `optical_flow_mg` ('fdrig', 1, 0.8, 30, 15, multigrid)
       on `ImageReduced1 = reduce_domain(SampleGray, SmartCardRegionOrigin)` vs `MasGrayImage`,
       and unwarps Master via `unwarp_image_vector_field`.

    Returns (sample_affined, cc_affined_master, raw_master_affined).
    """
    master_rgb = ensure_rgb_himage(master_full)
    sample_rgb = ensure_rgb_himage(sample_full)

    deg = match.rotation_deg_cardinal
    r_f, c_f = match.center_rc
    ang = math.radians(match.fine_angle_deg)
    sr, sc = match.scale_r, match.scale_c

    mr = master_rgb if deg == 0 else ha.rotate_image(master_rgb, deg, "constant")
    mrw, mrh = get_size_wh(mr)

    sw_est = int(round(mrw * sc))
    sh_est = int(round(mrh * sr))
    pad = 140
    sf_w, sf_h = get_size_wh(sample_rgb)
    r0 = max(0, int(r_f - sh_est / 2.0 - pad))
    c0 = max(0, int(c_f - sw_est / 2.0 - pad))
    r1 = min(sf_h - 1, int(r_f + sh_est / 2.0 + pad))
    c1 = min(sf_w - 1, int(c_f + sw_est / 2.0 + pad))
    scrop = ha.crop_part(sample_rgb, r0, c0, max(1, c1 - c0 + 1), max(1, r1 - r0 + 1))

    # 0.5x fine shape-model pose refinement
    scrop_h = ha.zoom_image_factor(ha.rgb1_to_gray(scrop), 0.5, 0.5, "constant")
    mr_h = ha.zoom_image_factor(ha.rgb1_to_gray(mr), 0.5, 0.5, "constant")
    mod = ha.create_aniso_shape_model(
        mr_h,
        4,
        ang - math.radians(4),
        math.radians(8),
        "auto",
        max(0.75, sr - 0.06),
        sr + 0.06,
        "auto",
        max(0.75, sc - 0.06),
        sc + 0.06,
        "auto",
        "auto",
        "use_polarity",
        [15, 35, 10],
        6,
    )
    try:
        rr, cc, aa, srr, scc, _ = ha.find_aniso_shape_model(
            scrop_h,
            mod,
            ang - math.radians(4),
            math.radians(8),
            max(0.75, sr - 0.06),
            sr + 0.06,
            max(0.75, sc - 0.06),
            sc + 0.06,
            0.15,
            1,
            0.5,
            "least_squares",
            0,
            0.8,
        )
    finally:
        ha.clear_shape_model(mod)

    if len(rr) > 0:
        r_ref = float(rr[0]) * 2.0 + r0
        c_ref = float(cc[0]) * 2.0 + c0
        ang_ref = float(aa[0])
        sr_ref = float(srr[0])
        sc_ref = float(scc[0])
    else:
        r_ref, c_ref, ang_ref, sr_ref, sc_ref = r_f, c_f, ang, sr, sc

    # Deskew Sample at native Sample pixel scale into a padded upright ROI, extract SmartCardRegion
    # (`Main - Pseudo Reduction V 3.hdev`), then warp Master into that cut-card (width, height) frame.
    sw_card = max(32, int(round(mrw * sc_ref)))
    sh_card = max(32, int(round(mrh * sr_ref)))
    pad_u = max(48, min(120, min(sw_card, sh_card) // 6))
    uw = sw_card + 2 * pad_u
    uh = sh_card + 2 * pad_u

    hom_s_to_upright = ha.vector_angle_to_rigid(r_ref, c_ref, ang_ref, uh / 2.0, uw / 2.0, 0.0)
    sample_upright_pad = ha.affine_trans_image_size(sample_rgb, hom_s_to_upright, "bilinear", uw, uh)

    hom_m_to_upright = ha.vector_angle_to_rigid(mrh / 2.0, mrw / 2.0, 0.0, uh / 2.0, uw / 2.0, 0.0)
    hom_m_to_upright = ha.hom_mat2d_scale(hom_m_to_upright, sr_ref, sc_ref, uh / 2.0, uw / 2.0)

    row_start, col_start, width, height, smart_card_origin = _extract_pseudo_reduction_card_border(
        sample_upright_pad, pad_u, sw_card, sh_card, is_bf=is_bf
    )

    sample_upright = ha.crop_part(sample_upright_pad, row_start, col_start, width, height)
    hom_m_to_crop = ha.hom_mat2d_translate(hom_m_to_upright, -float(row_start), -float(col_start))
    master_upright_init = ha.affine_trans_image_size(mr, hom_m_to_crop, "bilinear", width, height)

    # Full 8-DOF projective refinement (keystone, tilt, shear) warping Master -> Sample cut frame
    su_crop_gray = ha.rgb1_to_gray(sample_upright)
    m_init_gray = ha.rgb1_to_gray(master_upright_init)
    su_proj_roi = ha.erosion_circle(smart_card_origin, 6.5) if ha.count_obj(smart_card_origin) > 0 else None
    if su_proj_roi is not None and sum(ha.area_center(su_proj_roi)[0] or [0]) == 0:
        su_proj_roi = None
    su_gray_red = ha.reduce_domain(su_crop_gray, su_proj_roi) if su_proj_roi is not None else su_crop_gray
    proj_fit = _fit_projective_from_grid_ncc(
        su_gray_red, m_init_gray, width, height, valid_sample_region=su_proj_roi
    )
    if proj_fit is not None:
        hm_proj_corr, _, _ = proj_fit
        hom_m_total = ha.hom_mat2d_compose(hm_proj_corr, hom_m_to_crop)
        master_upright = ha.projective_trans_image_size(mr, hom_m_total, "bilinear", width, height, "false")
    else:
        master_upright = master_upright_init

    if deg == 0:
        sample_affined = sample_upright
        master_affined = master_upright
        smart_card_final = smart_card_origin
    else:
        sample_affined = ha.rotate_image(sample_upright, -deg, "constant")
        master_affined = ha.rotate_image(master_upright, -deg, "constant")
        w_rot, h_rot = get_size_wh(sample_affined)
        hom_rot = ha.vector_angle_to_rigid(
            height / 2.0, width / 2.0, 0.0, h_rot / 2.0, w_rot / 2.0, math.radians(-deg)
        )
        smart_card_final = ha.intersection(
            ha.affine_trans_region(smart_card_origin, hom_rot, "nearest_neighbor"),
            ha.get_domain(sample_affined),
        )

    cc_master = color_correction_linear(sample_affined, master_affined)

    if enable_optical_flow:
        mas_gray = ha.rgb1_to_gray(cc_master)
        samp_gray = ha.rgb1_to_gray(sample_affined)
        if ha.count_obj(smart_card_final) > 0 and sum(ha.area_center(smart_card_final)[0] or [0]) > 0:
            image_reduced1 = ha.reduce_domain(samp_gray, smart_card_final)
        else:
            image_reduced1 = samp_gray

        vfield = ha.optical_flow_mg(
            image_reduced1,
            mas_gray,
            "fdrig",
            1,
            0.8,
            30,
            15,
            [
                "warp_zoom_factor",
                "warp_levels",
                "warp_last_level",
                "mg_solver",
                "mg_cycle_type",
                "mg_levels",
                "mg_cycles",
                "mg_pre_relax",
                "mg_post_relax",
                "mg_inner_iter",
            ],
            [0.5, 0, 1, "multigrid", "v", 0, 1, 1, 1, 1],
        )

        def _unwarp_rgb(img_rgb: ha.HObject) -> ha.HObject:
            c1, c2, c3 = ha.decompose3(img_rgb)
            chs = []
            for ch in (c1, c2, c3):
                uw = ha.unwarp_image_vector_field(ch, vfield)
                out_ch = ha.copy_image(ch)
                ha.overpaint_gray(out_ch, uw)
                chs.append(out_ch)
            return ha.compose3(chs[0], chs[1], chs[2])

        cc_aff_master = _unwarp_rgb(cc_master)
        raw_master_aligned = _unwarp_rgb(master_affined)
    else:
        cc_aff_master = cc_master
        raw_master_aligned = master_affined

    return sample_affined, cc_aff_master, raw_master_aligned
