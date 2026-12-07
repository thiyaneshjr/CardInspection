"""HALCON 26.11 runtime bootstrap and shared HALCON helper procedures."""

from __future__ import annotations

import os
from typing import Iterable, Sequence, Tuple, Union


def ensure_halcon_dll_path() -> str:
    """Register MVTec HALCON DLL directory for Python ctypes/FFI loading on Windows."""
    candidates = []
    env_root = os.environ.get("HALCONROOT")
    if env_root:
        candidates.append(os.path.join(env_root, "bin", "x64-win64"))
    candidates.extend([
        r"C:\Program Files\MVTec\HALCON-26.11-Progress-Steady\bin\x64-win64",
        r"C:\Program Files\MVTec\HALCON-26.11-Progress\bin\x64-win64",
    ])
    for bin_dir in candidates:
        if os.path.isfile(os.path.join(bin_dir, "halcon.dll")):
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(bin_dir)
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
            return bin_dir
    return ""


ensure_halcon_dll_path()

import halcon as ha  # noqa: E402
import numpy as np  # noqa: E402


def scale_image_range(
    image: ha.HObject,
    min_val: Union[float, Sequence[float]],
    max_val: Union[float, Sequence[float]],
) -> ha.HObject:
    """Port of MVTec standard procedure `scale_image_range.hdvp`.

    Linearly scales gray values from [min_val, max_val] to [0, 255] (or
    [From, To] pairs) and clips outside values per channel.
    """
    if isinstance(min_val, (list, tuple)) and len(min_val) == 2:
        lower_limit, min_v = float(min_val[1]), float(min_val[0])
    else:
        lower_limit, min_v = 0.0, float(min_val)

    if isinstance(max_val, (list, tuple)) and len(max_val) == 2:
        upper_limit, max_v = float(max_val[1]), float(max_val[0])
    else:
        upper_limit, max_v = 255.0, float(max_val)

    img = image
    if abs(max_v - min_v) >= 1.0e-6:
        mult = (upper_limit - lower_limit) / (max_v - min_v)
        add = -mult * min_v + lower_limit
        img = ha.scale_image(img, mult, add)

    out_imgs = []
    num_imgs = ha.count_obj(img)
    for img_idx in range(1, num_imgs + 1):
        sel = ha.select_obj(img, img_idx)
        ch_count = ha.count_channels(sel)[0]
        scaled_ch = None
        for c in range(1, ch_count + 1):
            ch = ha.access_channel(sel, c)
            mn, mx, _ = ha.min_max_gray(ch, ch, 0)
            mn_v, mx_v = float(mn[0]), float(mx[0])
            low_reg = ha.threshold(ch, min(mn_v, lower_limit), lower_limit)
            up_reg = ha.threshold(ch, upper_limit, max(upper_limit, mx_v))
            ch = ha.paint_region(low_reg, ch, lower_limit, "fill")
            ch = ha.paint_region(up_reg, ch, upper_limit, "fill")
            if scaled_ch is None:
                scaled_ch = ha.copy_obj(ch, 1, 1)
            else:
                scaled_ch = ha.append_channel(scaled_ch, ch)
        out_imgs.append(scaled_ch)

    result = out_imgs[0]
    for obj in out_imgs[1:]:
        result = ha.concat_obj(result, obj)
    return result


def color_correction_linear(
    reference_image: ha.HObject,
    target_image: ha.HObject,
    brightness_pct: float = 100.0,
    chroma_pct: float = 100.0,
) -> ha.HObject:
    """Port of `Color_correction_Linear.hdvp` (YUV Reinhard statistical color transfer)."""
    master = ha.scale_image(ha.convert_image_type(reference_image, "real"), 1.0 / 255.0, 0.0)
    sample = ha.scale_image(ha.convert_image_type(target_image, "real"), 1.0 / 255.0, 0.0)

    m_r, m_g, m_b = ha.decompose3(master)
    s_r, s_g, s_b = ha.decompose3(sample)
    m_y, m_u, m_v = ha.trans_from_rgb(m_r, m_g, m_b, "yuv")
    s_y, s_u, s_v = ha.trans_from_rgb(s_r, s_g, s_b, "yuv")

    def _remap_and_blend(m_ch: ha.HObject, s_ch: ha.HObject, weight: float) -> ha.HObject:
        m_mean, m_dev = ha.intensity(m_ch, m_ch)
        s_mean, s_dev = ha.intensity(s_ch, s_ch)
        sd = float(s_dev[0]) if float(s_dev[0]) > 1e-6 else 1.0
        scale = float(m_dev[0]) / sd
        offset = float(m_mean[0]) - float(s_mean[0]) * scale
        t_ch = ha.scale_image(s_ch, scale, offset)
        if weight >= 0.999:
            return t_ch
        if weight <= 0.001:
            return s_ch
        return ha.add_image(ha.scale_image(t_ch, weight, 0.0), ha.scale_image(s_ch, 1.0 - weight, 0.0), 1.0, 0.0)

    ky = max(0.0, min(1.0, brightness_pct / 100.0))
    kc = max(0.0, min(1.0, chroma_pct / 100.0))
    res_y = _remap_and_blend(m_y, s_y, ky)
    res_u = _remap_and_blend(m_u, s_u, kc)
    res_v = _remap_and_blend(m_v, s_v, kc)

    r, g, b = ha.trans_to_rgb(res_y, res_u, res_v, "yuv")
    rgb = ha.compose3(r, g, b)
    return ha.convert_image_type(ha.scale_image(rgb, 255.0, 0.0), "byte")


def ensure_rgb_himage(image: ha.HObject) -> ha.HObject:
    """Ensure a HALCON HObject image has 3 byte channels (RGB)."""
    ch = ha.count_channels(image)[0]
    if ch == 1:
        image = ha.compose3(image, image, image)
    elif ch > 3:
        r = ha.access_channel(image, 1)
        g = ha.access_channel(image, 2)
        b = ha.access_channel(image, 3)
        image = ha.compose3(r, g, b)
    if ha.get_image_type(image)[0] != "byte":
        image = ha.convert_image_type(image, "byte")
    return image


def himage_to_rgb_array(image: ha.HObject) -> np.ndarray:
    """Convert a HALCON byte HObject to contiguous HxWx3 uint8 numpy array."""
    rgb = ensure_rgb_himage(image)
    arr = ha.himage_as_numpy_array(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def union_all_regions(regions: ha.HObject) -> ha.HObject:
    """Safely collapse a HALCON multi-element region tuple to a single region."""
    count = ha.count_obj(regions)
    if count <= 0:
        return ha.gen_empty_region()
    if count == 1:
        return regions
    return ha.union1(regions)


def union_region_list(region_list: Iterable[ha.HObject]) -> ha.HObject:
    """Safely union multiple HALCON region objects (handling multi-object tuples)."""
    acc = ha.gen_empty_region()
    for reg in region_list:
        if reg is None:
            continue
        cnt = ha.count_obj(reg)
        if cnt <= 0:
            continue
        collapsed = reg if cnt == 1 else ha.union1(reg)
        acc = ha.union2(acc, collapsed)
    return acc


def get_size_wh(image: ha.HObject) -> Tuple[int, int]:
    """Return (width, height) integers for a HALCON image."""
    w, h = ha.get_image_size(image)
    return int(w[0]), int(h[0])


def rgb_array_to_himage(rgb: np.ndarray) -> ha.HObject:
    """Convert an HxWx3 uint8 numpy RGB array into a 3-channel HALCON byte HImage."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        return ha.himage_from_numpy_array(arr)
    r = ha.himage_from_numpy_array(np.ascontiguousarray(arr[:, :, 0]))
    g = ha.himage_from_numpy_array(np.ascontiguousarray(arr[:, :, 1]))
    b = ha.himage_from_numpy_array(np.ascontiguousarray(arr[:, :, 2]))
    return ha.compose3(r, g, b)


def apply_equ_histo_image_rect(
    image_or_rgb: Union[ha.HObject, np.ndarray],
    mask_width: int = 5,
    mask_height: int = 5,
    max_contrast: float = 0.01,
) -> np.ndarray:
    """Apply HALCON `equ_histo_image_rect` with clamped MaskWidth x MaskHeight."""
    if isinstance(image_or_rgb, np.ndarray):
        himg = rgb_array_to_himage(image_or_rgb)
    else:
        himg = ensure_rgb_himage(image_or_rgb)
    w, h = get_size_wh(himg)
    mw = max(3, min(w, int(mask_width)))
    mh = max(3, min(h, int(mask_height)))
    eq = ha.equ_histo_image_rect(himg, "accurate", mw, mh, float(max_contrast))
    return himage_to_rgb_array(eq)
