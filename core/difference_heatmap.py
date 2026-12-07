"""Difference image computation and Jet color-coded heat map rendering."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.halcon_env import ensure_rgb_himage, ha


def generate_inspection_difference(
    image1: ha.HObject,
    image2: ha.HObject,
    gauss: int = 3,
    morph: float = 1.8,
    off: float = 0.0,
    mul: float = 1.0,
) -> ha.HObject:
    """Port of HALCON `GenerateInspectionDifference.hdvp` (tolerance-envelope difference).

    Computes `mean_image(gauss)` + `gray_dilation_shape` / `gray_erosion_shape` `(1 + morph)`
    envelopes on both `image1` and `image2`, takes the 4 signed margin differences
    (I1-D2, E2-A1, I2-D1, E1-A2) across channels, and returns `rank_n(..., Channels)`.
    """
    g = max(1, int(round(gauss)))
    if g % 2 == 0:
        g += 1
    k_morph = max(1.0, 1.0 + float(morph))

    smooth1 = ha.mean_image(image1, g, g)
    max_a1 = ha.max_image(image1, smooth1)
    max_d1 = ha.gray_dilation_shape(max_a1, k_morph, k_morph, "rectangle")
    min_i1 = ha.min_image(image1, smooth1)
    min_e1 = ha.gray_erosion_shape(min_i1, k_morph, k_morph, "rectangle")

    smooth2 = ha.mean_image(image2, g, g)
    max_a2 = ha.max_image(image2, smooth2)
    max_d2 = ha.gray_dilation_shape(max_a2, k_morph, k_morph, "rectangle")
    min_i2 = ha.min_image(image2, smooth2)
    min_e2 = ha.gray_erosion_shape(min_i2, k_morph, k_morph, "rectangle")

    sub_f1 = ha.sub_image(min_i1, max_d2, float(mul), float(off))
    sub_f2 = ha.sub_image(min_e2, max_a1, float(mul), float(off))
    sub_f3 = ha.sub_image(min_i2, max_d1, float(mul), float(off))
    sub_f4 = ha.sub_image(min_e1, max_a2, float(mul), float(off))

    ext1 = ha.append_channel(sub_f1, sub_f2)
    ext2 = ha.append_channel(sub_f3, sub_f4)
    multi = ha.append_channel(ext1, ext2)
    channels = ha.count_channels(multi)[0]
    return ha.rank_n(multi, channels)


def _jet_colormap_lut() -> np.ndarray:
    """256x3 uint8 Jet-style colormap LUT (blue -> cyan -> green -> yellow -> red)."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    lut = np.stack([r, g, b], axis=1)
    return (lut * 255.0).astype(np.uint8)


_JET_LUT = _jet_colormap_lut()


def generate_delta_e_heatmap_with_map(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    clip_max: float = 90.0,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Compute direct uint8 gray difference map + CIELAB Delta E map & color-coded heat map via HALCON."""
    s_gray = ha.convert_image_type(ha.rgb1_to_gray(sample_affined), "real")
    m_gray = ha.convert_image_type(ha.rgb1_to_gray(cc_aff_master), "real")
    gray_diff_h = ha.abs_image(ha.sub_image(s_gray, m_gray, 1.0, 0.0))
    gray_diff_arr = ha.himage_as_numpy_array(gray_diff_h).astype(np.float32)

    # Mask outside sample domain to pure black so card border contrasts cleanly
    s_arr = ha.himage_as_numpy_array(sample_affined)
    if s_arr.ndim == 3:
        fg_mask = s_arr.max(axis=2) > 5
    else:
        fg_mask = s_arr > 5

    contrast_u8 = np.clip(np.rint(gray_diff_arr), 0, 255).astype(np.uint8)
    contrast_u8[~fg_mask] = 0

    # CIELAB Delta E*ab between sample and reference
    s_rgb = ensure_rgb_himage(sample_affined)
    m_rgb = ensure_rgb_himage(cc_aff_master)
    s_real = ha.scale_image(ha.convert_image_type(s_rgb, "real"), 1.0 / 255.0, 0.0)
    m_real = ha.scale_image(ha.convert_image_type(m_rgb, "real"), 1.0 / 255.0, 0.0)
    sr, sg, sb = ha.decompose3(s_real)
    mr, mg, mb = ha.decompose3(m_real)
    sl, sa, sb_c = ha.trans_from_rgb(sr, sg, sb, "cielab")
    ml, ma, mb_c = ha.trans_from_rgb(mr, mg, mb, "cielab")
    dl = ha.sub_image(sl, ml, 1.0, 0.0)
    da = ha.sub_image(sa, ma, 1.0, 0.0)
    db = ha.sub_image(sb_c, mb_c, 1.0, 0.0)
    de_sq = ha.add_image(
        ha.add_image(ha.mult_image(dl, dl, 1.0, 0.0), ha.mult_image(da, da, 1.0, 0.0), 1.0, 0.0),
        ha.mult_image(db, db, 1.0, 0.0),
        1.0,
        0.0,
    )
    de_h = ha.sqrt_image(de_sq)
    de_arr = ha.himage_as_numpy_array(de_h).astype(np.float32)
    de_arr[~fg_mask] = 0.0

    norm = np.clip(de_arr / max(1.0, float(clip_max)), 0.0, 1.0)
    indices = (norm * 255.0).astype(np.uint8)
    heatmap = _JET_LUT[indices]
    heatmap[~fg_mask] = 0
    return (
        np.ascontiguousarray(heatmap, dtype=np.uint8),
        float(clip_max),
        np.ascontiguousarray(contrast_u8, dtype=np.uint8),
        np.ascontiguousarray(de_arr, dtype=np.float32),
    )


def generate_difference_heatmap_with_contrast(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    clip_max: float = 90.0,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute color-coded Delta E heat map + direct uint8 gray difference contrast map via HALCON."""
    heatmap, mx, contrast_u8, _ = generate_delta_e_heatmap_with_map(
        sample_affined, cc_aff_master, clip_max=clip_max
    )
    return heatmap, mx, contrast_u8


def generate_difference_heatmap(
    sample_affined: ha.HObject,
    cc_aff_master: ha.HObject,
    clip_max: float = 90.0,
) -> Tuple[np.ndarray, float]:
    """Compute color-coded intensity difference heat map using HALCON `abs_diff_image`.

    Returns (HxWx3 uint8 RGB heat map, max_diff_scale_used).
    """
    heatmap, mx, _ = generate_difference_heatmap_with_contrast(
        sample_affined, cc_aff_master, clip_max=clip_max
    )
    return heatmap, mx
