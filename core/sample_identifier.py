"""Automatic sample identification in tiled or single captured images using HALCON."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.halcon_env import ha, get_size_wh
from core.models import MatchCandidateResult


def _zncc_np(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.ravel().astype(np.float64)
    b_f = b.ravel().astype(np.float64)
    a_f -= a_f.mean()
    b_f -= b_f.mean()
    da = float(np.linalg.norm(a_f))
    db = float(np.linalg.norm(b_f))
    if da < 1e-6 or db < 1e-6:
        return 0.0
    return float(np.dot(a_f, b_f) / (da * db))


def _max_shift_zncc(a: np.ndarray, b: np.ndarray, max_shift: int = 4) -> float:
    h, w = a.shape
    if h <= 2 * max_shift + 4 or w <= 2 * max_shift + 4:
        return _zncc_np(a, b)
    a_sub = a[max_shift : h - max_shift, max_shift : w - max_shift]
    best = -1.0
    for dr in range(-max_shift, max_shift + 1):
        for dc in range(-max_shift, max_shift + 1):
            b_sub = b[
                max_shift + dr : h - max_shift + dr,
                max_shift + dc : w - max_shift + dc,
            ]
            val = _zncc_np(a_sub, b_sub)
            if val > best:
                best = val
    return best


def _halcon_grad_and_hp(gray_img: ha.HObject) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smoothed gradient magnitude and high-pass response via HALCON."""
    grad_h = ha.sobel_amp(gray_img, "sum_abs", 3)
    grad_sm = ha.mean_image(grad_h, 3, 3)
    real_img = ha.convert_image_type(gray_img, "real")
    mean_bg = ha.mean_image(real_img, 21, 21)
    hp_h = ha.mean_image(ha.sub_image(real_img, mean_bg, 1.0, 0.0), 3, 3)
    g_arr = ha.himage_as_numpy_array(grad_sm).astype(np.float64)
    hp_arr = ha.himage_as_numpy_array(hp_h).astype(np.float64)
    return g_arr, hp_arr


def identify_sample_in_images(
    master_full: ha.HObject,
    sample_images: List[Tuple[str, ha.HObject, Optional[ha.HObject]]],
    confidence_threshold: float = 0.35,
    q_scale: float = 0.2,
    scale_min: float = 0.90,
    scale_max: float = 1.35,
) -> Tuple[Optional[MatchCandidateResult], Optional[ha.HObject]]:
    """Locate and verify the best matching sample card for a digital master.

    Stage 1: HALCON `create_aniso_shape_model` + `find_aniso_shape_model`
             across 4 cardinal orientations (0, 90, 180, 270 deg, +/-12 deg tilt)
             at `q_scale` downsampling for fast candidate generation.
    Stage 2: Warp each candidate into the downsampled Master frame via HALCON
             `affine_trans_image_size` and verify with polarity-invariant
             gradient-magnitude + high-pass ZNCC globally and across 4 corner zones.

    Returns (MatchCandidateResult, matched_sample_full_HObject).
    """
    if not sample_images:
        return (
            MatchCandidateResult(
                matched=False,
                source_path="",
                confidence=0.0,
                shape_score=0.0,
                grad_zncc=0.0,
                rotation_deg_cardinal=0,
                fine_angle_deg=0.0,
                scale_r=1.0,
                scale_c=1.0,
                center_rc=(0.0, 0.0),
                error_message="No captured sample images loaded.",
            ),
            None,
        )

    m_q = ha.zoom_image_factor(master_full, q_scale, q_scale, "constant")
    mg_q = ha.rgb1_to_gray(m_q)
    mw, mh = get_size_wh(m_q)
    m_g, m_hp = _halcon_grad_and_hp(mg_q)

    ch, cw = mh // 3, mw // 3
    zones = [
        (8, ch, 8, cw),
        (8, ch, mw - cw, mw - 8),
        (mh - ch, mh - 8, 8, cw),
        (mh - ch, mh - 8, mw - cw, mw - 8),
    ]
    z_energies = [float(np.std(m_g[r0:r1, c0:c1])) for r0, r1, c0, c1 in zones]
    w_sum = sum(z_energies) + 1e-6

    all_candidates = []
    inv_q = 1.0 / q_scale

    for deg in (0, 90, 180, 270):
        mr = mg_q if deg == 0 else ha.rotate_image(mg_q, deg, "constant")
        mrw, mrh = get_size_wh(mr)
        model_id = None
        for n_lvl, contr, min_c in [(4, [20, 40, 10], 8), (3, [12, 25, 10], 10)]:
            try:
                model_id = ha.create_aniso_shape_model(
                    mr,
                    n_lvl,
                    math.radians(-12),
                    math.radians(24),
                    "auto",
                    scale_min,
                    scale_max,
                    "auto",
                    scale_min,
                    scale_max,
                    "auto",
                    "auto",
                    "use_polarity",
                    contr,
                    min_c,
                )
                break
            except ha.HOperatorError:
                model_id = None
        if model_id is None:
            continue
        try:
            for src_path, s_full, s_q in sample_images:
                if s_q is None:
                    s_q = ha.zoom_image_factor(ha.rgb1_to_gray(s_full), q_scale, q_scale, "constant")
                rows, cols, angles, srs, scs, scores = ha.find_aniso_shape_model(
                    s_q,
                    model_id,
                    math.radians(-12),
                    math.radians(24),
                    scale_min,
                    scale_max,
                    scale_min,
                    scale_max,
                    0.20,
                    10,
                    0.5,
                    "least_squares",
                    0,
                    0.85,
                )
                for ri, ci, ai, sri, sci, si in zip(rows, cols, angles, srs, scs, scores):
                    hom = ha.vector_angle_to_rigid(mrh / 2.0, mrw / 2.0, 0.0, ri, ci, ai)
                    hom = ha.hom_mat2d_scale(hom, sri, sci, ri, ci)
                    hom_full = ha.hom_mat2d_scale(hom, inv_q, inv_q, 0.0, 0.0)
                    warped_mr = ha.affine_trans_image_size(
                        s_full, ha.hom_mat2d_invert(hom_full), "bilinear", mrw, mrh
                    )
                    warped = warped_mr if deg == 0 else ha.rotate_image(warped_mr, -deg, "constant")
                    warped = ha.crop_part(warped, 0, 0, mw, mh)
                    w_gray = ha.rgb1_to_gray(warped)
                    w_g, w_hp = _halcon_grad_and_hp(w_gray)

                    gm_scores = [
                        _max_shift_zncc(m_g[r0:r1, c0:c1], w_g[r0:r1, c0:c1], 4)
                        for r0, r1, c0, c1 in zones
                    ]
                    gm_w = sum(s * e for s, e in zip(gm_scores, z_energies)) / w_sum
                    hp_scores = [
                        _max_shift_zncc(m_hp[r0:r1, c0:c1], w_hp[r0:r1, c0:c1], 4)
                        for r0, r1, c0, c1 in zones
                    ]
                    hp_w = sum(max(0.0, s) * e for s, e in zip(hp_scores, z_energies)) / w_sum
                    g_gm = _max_shift_zncc(m_g[10:-10, 10:-10], w_g[10:-10, 10:-10], 4)
                    g_hp = _max_shift_zncc(m_hp[10:-10, 10:-10], w_hp[10:-10, 10:-10], 4)

                    combined = (
                        0.20 * float(si)
                        + 0.25 * g_gm
                        + 0.30 * gm_w
                        + 0.15 * max(0.0, g_hp)
                        + 0.10 * hp_w
                    )
                    all_candidates.append(
                        (
                            combined,
                            float(si),
                            g_gm,
                            deg,
                            float(ri) * inv_q,
                            float(ci) * inv_q,
                            float(ai),
                            float(sri),
                            float(scs[0] if False else sci),
                            src_path,
                            s_full,
                        )
                    )
        finally:
            ha.clear_shape_model(model_id)

    if not all_candidates:
        return (
            MatchCandidateResult(
                matched=False,
                source_path="",
                confidence=0.0,
                shape_score=0.0,
                grad_zncc=0.0,
                rotation_deg_cardinal=0,
                fine_angle_deg=0.0,
                scale_r=1.0,
                scale_c=1.0,
                center_rc=(0.0, 0.0),
                error_message="No matching sample found above minimum shape threshold.",
            ),
            None,
        )

    all_candidates.sort(reverse=True, key=lambda x: x[0])
    best = all_candidates[0]
    comb, shp, ggm, deg, r_f, c_f, ang, sr, sc, src_path, s_full = best

    if comb < confidence_threshold or ggm < 0.20:
        return (
            MatchCandidateResult(
                matched=False,
                source_path=src_path,
                confidence=round(comb, 4),
                shape_score=round(shp, 4),
                grad_zncc=round(ggm, 4),
                rotation_deg_cardinal=deg,
                fine_angle_deg=round(math.degrees(ang), 3),
                scale_r=round(sr, 4),
                scale_c=round(sc, 4),
                center_rc=(round(r_f, 1), round(c_f, 1)),
                error_message=(
                    f"Best candidate confidence {comb:.3f} (grad ZNCC {ggm:.3f}) is below threshold "
                    f"({confidence_threshold:.2f} / 0.20); rejecting ambiguous/invalid match."
                ),
            ),
            None,
        )

    return (
        MatchCandidateResult(
            matched=True,
            source_path=src_path,
            confidence=round(comb, 4),
            shape_score=round(shp, 4),
            grad_zncc=round(ggm, 4),
            rotation_deg_cardinal=deg,
            fine_angle_deg=round(math.degrees(ang), 3),
            scale_r=round(sr, 4),
            scale_c=round(sc, 4),
            center_rc=(round(r_f, 1), round(c_f, 1)),
        ),
        s_full,
    )
