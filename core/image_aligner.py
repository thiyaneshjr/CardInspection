"""Fine pose refinement, card extraction, color correction, and optical flow alignment."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from core.halcon_env import color_correction_linear, ensure_rgb_himage, get_size_wh, ha
from core.models import MatchCandidateResult


def _fit_projective_from_grid_ncc(
    mr_gray: ha.HObject,
    su_gray: ha.HObject,
    mrw: int,
    mrh: int,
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

    pw = ph = min(76, max(48, min(mrw, mrh) // 7))
    search_pad = 22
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
                    sc2d = float(np.mean(grad_2d[yy : yy + ph, xx : xx + pw]))
                    sctot = float(np.mean(grad_tot[yy : yy + ph, xx : xx + pw]))
                    comb = 2.5 * sc2d + 0.3 * sctot
                    if comb > best_score:
                        best_score = comb
                        best_yx = (yy, xx)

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
            inl = err < 2.0
            cnt = int(inl.sum())
            if cnt >= 6:
                m_err = float(err[inl].mean())
                if cnt > int(best_inl.sum()) or (cnt == int(best_inl.sum()) and m_err < best_err):
                    best_inl = inl
                    best_err = m_err
        except Exception:
            continue

    n_inl = int(best_inl.sum())
    if n_inl < 6 or best_err > 1.8:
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
        if float(np.max(shifts)) > 36.0:
            return None
        return list(hm_final), n_inl, best_err
    except Exception:
        return None


def align_sample_and_master(
    master_full: ha.HObject,
    sample_full: ha.HObject,
    match: MatchCandidateResult,
    enable_optical_flow: bool = True,
) -> Tuple[ha.HObject, ha.HObject, ha.HObject]:
    """Align the matched captured sample card and digital master at full resolution.

    1. Crops a padded ROI around the matched candidate in `sample_full`.
    2. Refines pose at 0.5x using HALCON `create_aniso_shape_model` + `find_aniso_shape_model`.
    3. Estimates a full 8-DOF projective homography via stratified local NCC subpixel matching
       + RANSAC `hom_vector_to_proj_hom_mat2d` and warps `sample_rgb` in a single pass with
       `projective_trans_image_size`.
    4. Applies `color_correction_linear` to match the Master's luminance & chroma to Sample.
    5. Applies structure-normalized `optical_flow_mg` with a low-pass smoothed vector field
       (`mean_image 29x29`, magnitude clamped <= 5 px) to handle lens bow without distorting text.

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

    hom_m2s = ha.vector_angle_to_rigid(mrh / 2.0, mrw / 2.0, 0.0, r_ref, c_ref, ang_ref)
    hom_m2s = ha.hom_mat2d_scale(hom_m2s, sr_ref, sc_ref, r_ref, c_ref)

    hom_s_to_master = ha.hom_mat2d_invert(hom_m2s)
    sample_upright_init = ha.affine_trans_image_size(sample_rgb, hom_s_to_master, "bilinear", mrw, mrh)

    # Full 8-DOF projective refinement (keystone, tilt, shear) with single-pass native warp
    mr_gray = ha.rgb1_to_gray(mr)
    su_gray = ha.rgb1_to_gray(sample_upright_init)
    proj_fit = _fit_projective_from_grid_ncc(mr_gray, su_gray, mrw, mrh)
    if proj_fit is not None:
        hm_proj_corr, _, _ = proj_fit
        hom_total_proj = ha.hom_mat2d_compose(hm_proj_corr, hom_s_to_master)
        sample_upright_mr = ha.projective_trans_image_size(
            sample_rgb, hom_total_proj, "bilinear", mrw, mrh, "false"
        )
    else:
        sample_upright_mr = sample_upright_init

    sample_affined = (
        sample_upright_mr if deg == 0 else ha.rotate_image(sample_upright_mr, -deg, "constant")
    )
    master_affined = master_rgb

    cc_master = color_correction_linear(sample_affined, master_affined)

    if enable_optical_flow:
        mas_gray = ha.convert_image_type(ha.rgb1_to_gray(cc_master), "real")
        samp_gray = ha.convert_image_type(ha.rgb1_to_gray(sample_affined), "real")
        # Illumination-normalized hybrid structure map prevents glare from warping sharp text (VISA)
        s_flow = ha.scale_image(
            ha.add_image(
                ha.sub_image(samp_gray, ha.mean_image(samp_gray, 51, 51), 1.0, 0.0),
                ha.scale_image(samp_gray, 0.25, 0.0),
                1.0,
                0.0,
            ),
            1.0,
            100.0,
        )
        m_flow = ha.scale_image(
            ha.add_image(
                ha.sub_image(mas_gray, ha.mean_image(mas_gray, 51, 51), 1.0, 0.0),
                ha.scale_image(mas_gray, 0.25, 0.0),
                1.0,
                0.0,
            ),
            1.0,
            100.0,
        )
        vfield = ha.optical_flow_mg(
            s_flow,
            m_flow,
            "fdrig",
            1.0,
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
        # Smooth and cap the optical flow vector field so lens bow aligns smoothly without local waves
        vr, vc = ha.vector_field_to_real(vfield)
        vr_sm = ha.mean_image(vr, 29, 29)
        vc_sm = ha.mean_image(vc, 29, 29)
        zero_r = ha.scale_image(vr_sm, 0.0, 0.0)
        cap_pos = ha.scale_image(zero_r, 0.0, 5.0)
        cap_neg = ha.scale_image(zero_r, 0.0, -5.0)
        vr_cap = ha.max_image(ha.min_image(vr_sm, cap_pos), cap_neg)
        vc_cap = ha.max_image(ha.min_image(vc_sm, cap_pos), cap_neg)
        vfield_smooth = ha.real_to_vector_field(vr_cap, vc_cap, "vector_field_relative")

        i1, i2, i3 = ha.decompose3(cc_master)
        u1 = ha.unwarp_image_vector_field(i1, vfield_smooth)
        u2 = ha.unwarp_image_vector_field(i2, vfield_smooth)
        u3 = ha.unwarp_image_vector_field(i3, vfield_smooth)
        cc_aff_master = ha.compose3(u1, u2, u3)

        r1, r2, r3 = ha.decompose3(master_affined)
        rw1 = ha.unwarp_image_vector_field(r1, vfield_smooth)
        rw2 = ha.unwarp_image_vector_field(r2, vfield_smooth)
        rw3 = ha.unwarp_image_vector_field(r3, vfield_smooth)
        raw_master_aligned = ha.compose3(rw1, rw2, rw3)
    else:
        cc_aff_master = cc_master
        raw_master_aligned = master_affined

    return sample_affined, cc_aff_master, raw_master_aligned
