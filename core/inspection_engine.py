"""End-to-end inspection orchestrator with per-master/lighting result & alignment caching."""

from __future__ import annotations

from dataclasses import asdict
import gc
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from core.defect_detectors import (
    DetectorPrecomputed,
    compute_auto_normal_contrast,
    precompute_detector_maps,
    rescale_deviation_image,
    run_detectors,
)
from core.defect_validator import validate_and_consolidate_defects
from core.difference_heatmap import generate_delta_e_heatmap_with_map
from core.edge_mask_generator import (
    build_edge_and_flat_masks,
    render_defect_region_overlay,
    render_edge_mask_overlay,
)
from core.halcon_env import apply_equ_histo_image_rect, get_size_wh, ha, himage_to_rgb_array, rgb_array_to_himage
from core.image_aligner import align_sample_and_master
from core.image_loader import load_himage, master_display_name
from core.models import (
    InspectionParameters,
    LightingInspectionResult,
    MasterInspectionCache,
)
from core.sample_identifier import identify_sample_in_images


class InspectionEngine:
    """Manages loaded masters, Dome/BF/Scanned tiled images, cached alignments, and re-detection."""

    def __init__(self, params: Optional[InspectionParameters] = None) -> None:
        self.params: InspectionParameters = params.copy() if params else InspectionParameters()
        self.master_paths: List[str] = []
        self.dome_paths: List[str] = []
        self.bf_paths: List[str] = []
        self.scanned_paths: List[str] = []

        # Cached loaded HALCON images (full + 0.2x gray) for tiled sample sets
        self._dome_himages: List[Tuple[str, ha.HObject, ha.HObject]] = []
        self._bf_himages: List[Tuple[str, ha.HObject, ha.HObject]] = []
        self._scanned_himages: List[Tuple[str, ha.HObject, ha.HObject]] = []

        # Cached inspection results keyed by master_index
        self.cache: Dict[int, MasterInspectionCache] = {}
        self._precomputed_lru: List[Tuple[int, str]] = []

    @staticmethod
    def _get_mode_result(mc: MasterInspectionCache, mode: str) -> Optional[LightingInspectionResult]:
        if mode == "dome":
            return mc.dome
        if mode == "bf":
            return mc.bf
        return mc.scanned

    @staticmethod
    def _set_mode_result(mc: MasterInspectionCache, mode: str, res: LightingInspectionResult) -> None:
        if mode == "dome":
            mc.dome = res
        elif mode == "bf":
            mc.bf = res
        else:
            mc.scanned = res

    def _register_precomputed(self, master_index: int, mode: str) -> None:
        key = (master_index, mode)
        if key in self._precomputed_lru:
            self._precomputed_lru.remove(key)
        self._precomputed_lru.append(key)
        while len(self._precomputed_lru) > 2:
            old_idx, old_mode = self._precomputed_lru.pop(0)
            mc = self.cache.get(old_idx)
            if mc is not None:
                res = self._get_mode_result(mc, old_mode)
                if res is not None and res._cached_extras:
                    res._cached_extras.pop("precomputed", None)
        gc.collect()

    def set_masters(self, master_paths: List[str]) -> None:
        self.master_paths = list(master_paths)
        self.cache.clear()
        for idx, path in enumerate(self.master_paths):
            self.cache[idx] = MasterInspectionCache(
                master_index=idx,
                master_name=master_display_name(path),
                master_path=path,
            )

    def set_sample_images(self, mode: str, paths: List[str]) -> None:
        """Load and cache tiled/single sample images for 'dome', 'bf', or 'scanned'."""
        loaded: List[Tuple[str, ha.HObject, ha.HObject]] = []
        for p in paths:
            img = load_himage(p)
            img_q = ha.zoom_image_factor(ha.rgb1_to_gray(img), 0.2, 0.2, "constant")
            loaded.append((p, img, img_q))

        if mode == "dome":
            self.dome_paths = list(paths)
            self._dome_himages = loaded
            for mc in self.cache.values():
                mc.dome = None
        elif mode == "bf":
            self.bf_paths = list(paths)
            self._bf_himages = loaded
            for mc in self.cache.values():
                mc.bf = None
        elif mode == "scanned":
            self.scanned_paths = list(paths)
            self._scanned_himages = loaded
            for mc in self.cache.values():
                mc.scanned = None
        else:
            raise ValueError(f"Unknown lighting mode: {mode}")

    def get_master_preview(self, master_index: int) -> Optional[np.ndarray]:
        mc = self.cache.get(master_index)
        if mc is None:
            return None
        if mc.master_rgb is None:
            himg = load_himage(mc.master_path)
            mc.master_rgb = himage_to_rgb_array(himg)
        return mc.master_rgb

    def get_equalized_sample_rgb(
        self,
        res: LightingInspectionResult,
        mask_width: int,
        mask_height: int,
    ) -> Optional[np.ndarray]:
        """Return HALCON `equ_histo_image_rect` equalized RGB array for a sample result (cached)."""
        if res is None or res.sample_aligned_rgb is None:
            return None
        mw = max(3, int(mask_width))
        mh = max(3, int(mask_height))
        key = (mw, mh)
        extras = res._cached_extras
        eq_cache = extras.get("eq_cache")
        if isinstance(eq_cache, tuple) and eq_cache[0] == key:
            return eq_cache[1]
        src = extras.get("sample_affined")
        eq_rgb = apply_equ_histo_image_rect(
            src if src is not None else res.sample_aligned_rgb,
            mask_width=mw,
            mask_height=mh,
        )
        extras["eq_cache"] = (key, eq_rgb)
        return eq_rgb

    def get_scaled_deviation_rgb(
        self,
        res: LightingInspectionResult,
        params: Optional[InspectionParameters] = None,
    ) -> Optional[np.ndarray]:
        """Return HxWx3 uint8 RGB view of the scaled deviation image (from cache or sample fallback)."""
        if res is None:
            return None
        dev_u8 = res.scaled_deviation_map
        if dev_u8 is None and res.sample_aligned_rgb is not None:
            p = params or self.params
            src = res._cached_extras.get("sample_affined")
            if src is None:
                src = rgb_array_to_himage(res.sample_aligned_rgb)
            is_bf = res.lighting_mode == "bf"
            k_dev = max(3, int(p.deviation_filter_size))
            if k_dev % 2 == 0:
                k_dev += 1
            samp_bil = ha.bilateral_filter(src, src, 5, 18 if is_bf else 20, [], [])
            s_dev_real = ha.convert_image_type(
                ha.rgb1_to_gray(ha.deviation_image(samp_bil, k_dev, k_dev)), "real"
            )
            m_src = res._cached_extras.get("cc_aff_master")
            if m_src is None and res.master_aligned_rgb is not None:
                m_src = rgb_array_to_himage(res.master_aligned_rgb)
            if m_src is not None:
                m_dev_real = ha.convert_image_type(
                    ha.rgb1_to_gray(ha.deviation_image(m_src, k_dev, k_dev)), "real"
                )
                zero_img = ha.scale_image(s_dev_real, 0.0, 0.0)
                dev_net = ha.max_image(ha.sub_image(s_dev_real, m_dev_real, 1.0, 0.0), zero_img)
            else:
                dev_net = s_dev_real
            smin = p.bf_dev_scale_min if is_bf else p.dev_scale_min
            smax = p.bf_dev_scale_max if is_bf else p.dev_scale_max
            dev_b = rescale_deviation_image(dev_net, smin, smax)
            dev_u8 = np.ascontiguousarray(ha.himage_as_numpy_array(dev_b), dtype=np.uint8)
            res.scaled_deviation_map = dev_u8
        if dev_u8 is None:
            return None
        return np.stack([dev_u8, dev_u8, dev_u8], axis=-1)

    def _run_detection_on_aligned(
        self,
        master_name: str,
        mode: str,
        sample_affined: ha.HObject,
        cc_aff_master: ha.HObject,
        extras: Dict,
        params: InspectionParameters,
        auto_contrast: bool = False,
    ) -> LightingInspectionResult:
        """Run (or re-run) edge masking, detection, and validation on cached aligned images."""
        t0 = time.perf_counter()
        is_bf = mode == "bf"
        lighting_label = (
            "Bright Field" if is_bf else ("Scanned Sample" if mode == "scanned" else "Dome Light")
        )

        flat_clean, edge_disp, m_dev_gray, chip_mask, card_interior, pers_mask = build_edge_and_flat_masks(
            sample_affined,
            cc_aff_master,
            params,
            is_bf=is_bf,
            cached_m_dev_gray=extras.get("m_dev_gray") if extras.get("dev_filter_size") == params.deviation_filter_size else None,
            cached_chip_mask=extras.get("chip_mask") if extras.get("auto_chip_mask") == params.auto_chip_mask else None,
            cached_card_interior=extras.get("card_interior") if extras.get("border_margin") == params.card_border_margin_px else None,
        )

        diff_ref_h = cc_aff_master
        pre: Optional[DetectorPrecomputed] = extras.get("precomputed")
        pre_sig = (params.deviation_filter_size, params.normal_diff_gauss, round(float(params.normal_diff_morph), 3))
        raw_smin = float(params.bf_dev_scale_min) if is_bf else float(params.dev_scale_min)
        raw_smax = float(params.bf_dev_scale_max) if is_bf else float(params.dev_scale_max)
        scale_pair = (round(raw_smin, 2), round(max(raw_smin + 1.0, raw_smax), 2))
        if pre is None or extras.get("precompute_sig") != pre_sig:
            pre = precompute_detector_maps(
                sample_affined,
                cc_aff_master,
                params,
                is_bf=is_bf,
                cached_m_dev_gray=m_dev_gray,
                diff_ref_h=diff_ref_h,
            )
            extras["precomputed"] = pre
            extras["dev_filter_size"] = params.deviation_filter_size
            extras["precompute_sig"] = pre_sig
        elif pre.dev_scale_range != scale_pair:
            pre.dev_scaled_img = rescale_deviation_image(pre.dev_diff_real, scale_pair[0], scale_pair[1])
            pre.dev_scale_range = scale_pair

        prot_excl = ha.union2(chip_mask, pers_mask)
        eff_params = params.copy()
        if auto_contrast and getattr(params, "enable_normal_inspection", True):
            norm_roi = card_interior if (card_interior is not None and ha.count_obj(card_interior) > 0) else flat_clean
            if ha.count_obj(prot_excl) > 0 and ha.count_obj(norm_roi) > 0:
                norm_roi = ha.difference(norm_roi, prot_excl)
            eff_params.normal_print_contrast = compute_auto_normal_contrast(
                pre.normal_diff_eval, norm_roi, is_bf=is_bf
            )

        sig = asdict(eff_params)
        for view_key in (
            "show_edge_mask",
            "enable_delta_e_diff",
            "show_scaled_deviation",
            "equalize_mask_width",
            "equalize_mask_height",
            "defect_rect_dilation",
            "defect_zoom_level",
        ):
            sig.pop(view_key, None)
        extras["m_dev_gray"] = m_dev_gray
        extras["chip_mask"] = chip_mask
        extras["card_interior"] = card_interior
        extras["auto_chip_mask"] = eff_params.auto_chip_mask
        extras["border_margin"] = eff_params.card_border_margin_px
        extras["params_sig"] = sig

        det_regions = run_detectors(
            pre,
            flat_clean,
            eff_params,
            is_bf=is_bf,
            card_interior=card_interior,
            excl_protected=prot_excl,
        )
        defects, validated_region = validate_and_consolidate_defects(
            det_regions,
            pre,
            flat_clean,
            eff_params,
            master_name=master_name,
            lighting_label=lighting_label,
            is_bf=is_bf,
            card_interior=card_interior,
        )

        w, h = get_size_wh(sample_affined)
        edge_overlay = render_edge_mask_overlay((h, w), edge_disp)
        region_overlay = render_defect_region_overlay((h, w), validated_region)
        scaled_dev_u8 = np.ascontiguousarray(ha.himage_as_numpy_array(pre.dev_scaled_img), dtype=np.uint8)
        det_time = time.perf_counter() - t0

        status = "FAIL" if len(defects) > 0 else "PASS"
        msg = f"{len(defects)} defect{'s' if len(defects) != 1 else ''} detected" if defects else "No defects detected"

        return LightingInspectionResult(
            lighting_mode=mode,
            status=status,
            status_message=msg,
            scaled_deviation_map=scaled_dev_u8,
            edge_mask_overlay_rgba=edge_overlay,
            defect_region_overlay_rgba=region_overlay,
            defects=defects,
            used_normal_contrast=int(eff_params.normal_print_contrast),
            detection_time_sec=round(det_time, 3),
        )

    def inspect_master_lighting(
        self,
        master_index: int,
        mode: str,
        force: bool = False,
        auto_contrast: bool = True,
    ) -> LightingInspectionResult:
        """Inspect one master under one lighting mode ('dome' or 'bf'), using cache if valid."""
        mc = self.cache[master_index]
        existing = self._get_mode_result(mc, mode)
        if existing is not None and not force:
            return existing

        sample_list = (
            self._dome_himages
            if mode == "dome"
            else (self._bf_himages if mode == "bf" else self._scanned_himages)
        )
        if not sample_list:
            mode_lbl = "Bright Field" if mode == "bf" else ("Scanned Sample" if mode == "scanned" else "Dome Light")
            res = LightingInspectionResult(
                lighting_mode=mode,
                status="Not Inspected",
                status_message=f"No {mode_lbl} image loaded.",
            )
            self._set_mode_result(mc, mode, res)
            return res

        t_total = time.perf_counter()
        try:
            master_h = load_himage(mc.master_path)
            if mc.master_rgb is None:
                mc.master_rgb = himage_to_rgb_array(master_h)

            t_align0 = time.perf_counter()
            match_res, matched_sample_full = identify_sample_in_images(
                master_h,
                sample_list,
                confidence_threshold=float(self.params.matching_confidence_threshold),
            )
            if match_res is None or not match_res.matched or matched_sample_full is None:
                err = match_res.error_message if match_res else "Sample matching failed."
                res = LightingInspectionResult(
                    lighting_mode=mode,
                    status="Inspection Failed",
                    status_message=err,
                    match_info=match_res,
                    processing_time_sec=round(time.perf_counter() - t_total, 3),
                )
                self._set_mode_result(mc, mode, res)
                return res

            sample_affined, cc_aff_master, raw_master_aff = align_sample_and_master(
                master_h,
                matched_sample_full,
                match_res,
                enable_optical_flow=self.params.enable_optical_flow,
                is_bf=(mode == "bf"),
            )
            align_time = time.perf_counter() - t_align0

            sample_rgb = himage_to_rgb_array(sample_affined)
            master_cc_rgb = himage_to_rgb_array(cc_aff_master)
            master_raw_rgb = himage_to_rgb_array(raw_master_aff)
            # Compare Color-Corrected Master vs Sample for both Dome Light and Bright Field
            diff_ref_h = cc_aff_master
            heatmap_rgb, heat_max, diff_contrast, de_map = generate_delta_e_heatmap_with_map(
                sample_affined, diff_ref_h
            )

            extras = {
                "sample_affined": sample_affined,
                "cc_aff_master": cc_aff_master,
                "raw_master_aff": raw_master_aff,
            }
            det_res = self._run_detection_on_aligned(
                mc.master_name,
                mode,
                sample_affined,
                cc_aff_master,
                extras,
                self.params,
                auto_contrast=auto_contrast,
            )

            det_res.match_info = match_res
            det_res.sample_aligned_rgb = sample_rgb
            det_res.master_aligned_rgb = master_cc_rgb
            det_res.master_raw_aligned_rgb = master_raw_rgb
            det_res.difference_heatmap_rgb = heatmap_rgb
            det_res.difference_contrast_map = diff_contrast
            det_res.difference_delta_e_map = de_map
            det_res.difference_max_val = heat_max
            det_res._cached_extras = extras
            self._register_precomputed(master_index, mode)
            det_res.alignment_time_sec = round(align_time, 3)
            det_res.processing_time_sec = round(time.perf_counter() - t_total, 3)

        except Exception as exc:
            det_res = LightingInspectionResult(
                lighting_mode=mode,
                status="Inspection Failed",
                status_message=f"Processing error: {exc}",
                processing_time_sec=round(time.perf_counter() - t_total, 3),
            )

        self._set_mode_result(mc, mode, det_res)
        return det_res

    def reinspect_from_cache(
        self,
        master_index: int,
        mode: str,
        params: Optional[InspectionParameters] = None,
    ) -> Optional[LightingInspectionResult]:
        """Re-run edge masking, thresholding, and validation on cached aligned images only."""
        if params is not None:
            self.params = params.copy()
        mc = self.cache.get(master_index)
        if mc is None:
            return None
        existing = self._get_mode_result(mc, mode)
        if existing is None or existing.status in ("Inspection Failed", "Not Inspected"):
            return existing

        extras = existing._cached_extras
        cur_sig = asdict(self.params)
        for view_key in (
            "show_edge_mask",
            "enable_delta_e_diff",
            "show_scaled_deviation",
            "equalize_mask_width",
            "equalize_mask_height",
            "defect_rect_dilation",
            "defect_zoom_level",
        ):
            cur_sig.pop(view_key, None)
        if extras.get("params_sig") == cur_sig:
            return existing
        sample_affined = extras.get("sample_affined")
        cc_aff_master = extras.get("cc_aff_master")
        if sample_affined is None and existing.sample_aligned_rgb is not None:
            sample_affined = rgb_array_to_himage(existing.sample_aligned_rgb)
            extras["sample_affined"] = sample_affined
        if cc_aff_master is None and existing.master_aligned_rgb is not None:
            cc_aff_master = rgb_array_to_himage(existing.master_aligned_rgb)
            extras["cc_aff_master"] = cc_aff_master
        if extras.get("raw_master_aff") is None and existing.master_raw_aligned_rgb is not None:
            extras["raw_master_aff"] = rgb_array_to_himage(existing.master_raw_aligned_rgb)
        if sample_affined is None or cc_aff_master is None:
            return existing

        updated = self._run_detection_on_aligned(
            mc.master_name, mode, sample_affined, cc_aff_master, extras, self.params
        )
        existing.status = updated.status
        existing.status_message = updated.status_message
        existing.defects = updated.defects
        existing.used_normal_contrast = updated.used_normal_contrast
        existing.scaled_deviation_map = updated.scaled_deviation_map
        existing.edge_mask_overlay_rgba = updated.edge_mask_overlay_rgba
        existing.defect_region_overlay_rgba = updated.defect_region_overlay_rgba
        existing.detection_time_sec = updated.detection_time_sec
        self._register_precomputed(master_index, mode)
        return existing

    def inspect_all(
        self,
        start_index: int = 0,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        force: bool = False,
        auto_contrast: bool = True,
    ) -> None:
        """Inspect all masters across loaded Dome & BF images, starting from `start_index`."""
        n = len(self.master_paths)
        if n == 0:
            return
        order = [(start_index + k) % n for k in range(n)]
        modes = []
        if self._dome_himages:
            modes.append("dome")
        if self._bf_himages:
            modes.append("bf")
        if self._scanned_himages:
            modes.append("scanned")
        total_steps = max(1, len(order) * len(modes))
        done_steps = 0

        for idx in order:
            if is_cancelled and is_cancelled():
                return
            name = self.cache[idx].master_name
            for mode in modes:
                if is_cancelled and is_cancelled():
                    return
                if progress_cb:
                    label = "Dome Light" if mode == "dome" else ("Bright Field" if mode == "bf" else "Scanned Sample")
                    progress_cb(done_steps, total_steps, f"Inspecting {name} ({label})...")
                self.inspect_master_lighting(idx, mode, force=force, auto_contrast=auto_contrast)
                done_steps += 1
        if progress_cb:
            progress_cb(total_steps, total_steps, "Inspection Completed")
