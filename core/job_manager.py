"""Job persistence, compressed cache serialization, and in-memory job replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional

import numpy as np

from core.inspection_engine import InspectionEngine
from core.models import (
    DefectRecord,
    InspectionParameters,
    LightingInspectionResult,
    MasterInspectionCache,
    MatchCandidateResult,
)


DEFAULT_JOBS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "jobs",
)


def _sanitize_job_dir(job_name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", job_name.strip())
    return cleaned or "Untitled_Job"


@dataclass
class JobSummary:
    """Lightweight summary row for displaying saved jobs on the Home screen."""

    job_name: str
    dir_name: str
    created_at: str
    updated_at: str
    master_folder: str
    master_count: int
    inspected_count: int
    total_defects: int


def _serialize_lighting(res: Optional[LightingInspectionResult], cache_dir: str, prefix: str) -> Optional[Dict[str, Any]]:
    if res is None:
        return None
    npz_name = None
    arrays: Dict[str, np.ndarray] = {}
    for key in (
        "sample_aligned_rgb",
        "master_aligned_rgb",
        "master_raw_aligned_rgb",
        "difference_heatmap_rgb",
        "difference_contrast_map",
        "difference_delta_e_map",
        "scaled_deviation_map",
        "edge_mask_overlay_rgba",
        "defect_region_overlay_rgba",
    ):
        arr = getattr(res, key)
        if arr is not None:
            arrays[key] = arr
    if arrays:
        npz_name = f"{prefix}.npz"
        np.savez_compressed(os.path.join(cache_dir, npz_name), **arrays)

    return {
        "lighting_mode": res.lighting_mode,
        "status": res.status,
        "status_message": res.status_message,
        "match_info": asdict(res.match_info) if res.match_info else None,
        "difference_max_val": float(res.difference_max_val),
        "used_normal_contrast": int(res.used_normal_contrast) if res.used_normal_contrast is not None else None,
        "defects": [asdict(d) for d in res.defects],
        "processing_time_sec": float(res.processing_time_sec),
        "alignment_time_sec": float(res.alignment_time_sec),
        "detection_time_sec": float(res.detection_time_sec),
        "npz_file": npz_name,
    }


def _deserialize_lighting(payload: Optional[Dict[str, Any]], cache_dir: str) -> Optional[LightingInspectionResult]:
    if not payload:
        return None
    mi = payload.get("match_info")
    match_obj = MatchCandidateResult(**mi) if mi else None
    defects = [
        DefectRecord(
            defect_id=int(d["defect_id"]),
            master_name=str(d["master_name"]),
            lighting_mode=str(d["lighting_mode"]),
            defect_type=str(d["defect_type"]),
            centroid_rc=(float(d["centroid_rc"][0]), float(d["centroid_rc"][1])),
            bbox_rc=(int(d["bbox_rc"][0]), int(d["bbox_rc"][1]), int(d["bbox_rc"][2]), int(d["bbox_rc"][3])),
            area_px=int(d["area_px"]),
            width_px=int(d["width_px"]),
            height_px=int(d["height_px"]),
            local_contrast=float(d["local_contrast"]),
            cnr=float(d["cnr"]),
            methodology=str(d["methodology"]),
            polarity=str(d["polarity"]),
        )
        for d in payload.get("defects", [])
    ]
    res = LightingInspectionResult(
        lighting_mode=str(payload["lighting_mode"]),
        status=str(payload.get("status", "Not Inspected")),
        status_message=str(payload.get("status_message", "")),
        match_info=match_obj,
        difference_max_val=float(payload.get("difference_max_val", 255.0)),
        used_normal_contrast=(int(payload["used_normal_contrast"]) if payload.get("used_normal_contrast") is not None else None),
        defects=defects,
        processing_time_sec=float(payload.get("processing_time_sec", 0.0)),
        alignment_time_sec=float(payload.get("alignment_time_sec", 0.0)),
        detection_time_sec=float(payload.get("detection_time_sec", 0.0)),
    )
    npz_name = payload.get("npz_file")
    if npz_name:
        npz_path = os.path.join(cache_dir, npz_name)
        if os.path.isfile(npz_path):
            with np.load(npz_path) as data:
                for key in (
                    "sample_aligned_rgb",
                    "master_aligned_rgb",
                    "master_raw_aligned_rgb",
                    "difference_heatmap_rgb",
                    "difference_contrast_map",
                    "difference_delta_e_map",
                    "scaled_deviation_map",
                    "edge_mask_overlay_rgba",
                    "defect_region_overlay_rgba",
                ):
                    if key in data:
                        setattr(res, key, np.ascontiguousarray(data[key]))
    return res


def _clone_lighting_result(src: Optional[LightingInspectionResult]) -> Optional[LightingInspectionResult]:
    if src is None:
        return None
    return LightingInspectionResult(
        lighting_mode=src.lighting_mode,
        status=src.status,
        status_message=src.status_message,
        match_info=MatchCandidateResult(**asdict(src.match_info)) if src.match_info else None,
        sample_aligned_rgb=src.sample_aligned_rgb.copy() if src.sample_aligned_rgb is not None else None,
        master_aligned_rgb=src.master_aligned_rgb.copy() if src.master_aligned_rgb is not None else None,
        master_raw_aligned_rgb=src.master_raw_aligned_rgb.copy() if src.master_raw_aligned_rgb is not None else None,
        difference_heatmap_rgb=src.difference_heatmap_rgb.copy() if src.difference_heatmap_rgb is not None else None,
        difference_contrast_map=src.difference_contrast_map.copy() if src.difference_contrast_map is not None else None,
        difference_delta_e_map=src.difference_delta_e_map.copy() if src.difference_delta_e_map is not None else None,
        scaled_deviation_map=src.scaled_deviation_map.copy() if src.scaled_deviation_map is not None else None,
        difference_max_val=src.difference_max_val,
        edge_mask_overlay_rgba=src.edge_mask_overlay_rgba.copy() if src.edge_mask_overlay_rgba is not None else None,
        defect_region_overlay_rgba=src.defect_region_overlay_rgba.copy() if src.defect_region_overlay_rgba is not None else None,
        defects=[DefectRecord(**asdict(d)) for d in src.defects],
        used_normal_contrast=src.used_normal_contrast,
        processing_time_sec=src.processing_time_sec,
        alignment_time_sec=src.alignment_time_sec,
        detection_time_sec=src.detection_time_sec,
    )


class JobManager:
    """Manages saved inspection jobs on disk and fast in-memory session replay."""

    def __init__(self, jobs_dir: str = DEFAULT_JOBS_DIR) -> None:
        self.jobs_dir = jobs_dir
        os.makedirs(self.jobs_dir, exist_ok=True)
        # In-memory cache keyed by sanitized dir_name -> snapshot dict
        self._memory_cache: Dict[str, Dict[str, Any]] = {}

    def job_exists(self, job_name: str) -> bool:
        d = os.path.join(self.jobs_dir, _sanitize_job_dir(job_name))
        return os.path.isfile(os.path.join(d, "job_meta.json"))

    def list_jobs(self) -> List[JobSummary]:
        if not os.path.isdir(self.jobs_dir):
            return []
        items: List[JobSummary] = []
        for entry in sorted(os.listdir(self.jobs_dir)):
            meta_path = os.path.join(self.jobs_dir, entry, "job_meta.json")
            if not os.path.isfile(meta_path):
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                items.append(
                    JobSummary(
                        job_name=str(meta.get("job_name", entry)),
                        dir_name=entry,
                        created_at=str(meta.get("created_at", "")),
                        updated_at=str(meta.get("updated_at", "")),
                        master_folder=str(meta.get("master_folder", "")),
                        master_count=int(meta.get("master_count", 0)),
                        inspected_count=int(meta.get("inspected_count", 0)),
                        total_defects=int(meta.get("total_defects", 0)),
                    )
                )
            except Exception:
                continue
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items

    def save_job(self, job_name: str, engine: InspectionEngine, master_folder: str) -> JobSummary:
        """Persist job metadata, parameters, defect details, and aligned image caches."""
        dir_name = _sanitize_job_dir(job_name)
        job_dir = os.path.join(self.jobs_dir, dir_name)
        cache_dir = os.path.join(job_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        created_at = now_str
        meta_path = os.path.join(job_dir, "job_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    created_at = str(json.load(fh).get("created_at") or now_str)
            except Exception:
                pass

        masters_payload = []
        inspected_count = 0
        total_defects = 0
        mem_cache_objs: Dict[int, MasterInspectionCache] = {}

        for idx, path in enumerate(engine.master_paths):
            mc = engine.cache.get(idx)
            if mc is None:
                continue
            dome_p = _serialize_lighting(mc.dome, cache_dir, f"m{idx:03d}_dome")
            bf_p = _serialize_lighting(mc.bf, cache_dir, f"m{idx:03d}_bf")
            scanned_p = _serialize_lighting(mc.scanned, cache_dir, f"m{idx:03d}_scanned")
            if mc.dome and mc.dome.status in ("PASS", "FAIL"):
                inspected_count += 1
                total_defects += len(mc.dome.defects)
            if mc.bf and mc.bf.status in ("PASS", "FAIL"):
                inspected_count += 1
                total_defects += len(mc.bf.defects)
            if mc.scanned and mc.scanned.status in ("PASS", "FAIL"):
                inspected_count += 1
                total_defects += len(mc.scanned.defects)
            masters_payload.append({
                "master_index": idx,
                "master_name": mc.master_name,
                "master_path": path,
                "dome": dome_p,
                "bf": bf_p,
                "scanned": scanned_p,
            })
            mem_cache_objs[idx] = MasterInspectionCache(
                master_index=idx,
                master_name=mc.master_name,
                master_path=path,
                master_rgb=mc.master_rgb.copy() if mc.master_rgb is not None else None,
                dome=_clone_lighting_result(mc.dome),
                bf=_clone_lighting_result(mc.bf),
                scanned=_clone_lighting_result(mc.scanned),
            )

        meta = {
            "job_name": job_name.strip() or dir_name,
            "created_at": created_at,
            "updated_at": now_str,
            "master_folder": master_folder,
            "master_paths": list(engine.master_paths),
            "dome_paths": list(engine.dome_paths),
            "bf_paths": list(engine.bf_paths),
            "scanned_paths": list(engine.scanned_paths),
            "master_count": len(engine.master_paths),
            "inspected_count": inspected_count,
            "total_defects": total_defects,
            "parameters": asdict(engine.params),
            "masters": masters_payload,
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        self._memory_cache[dir_name] = {
            "job_name": meta["job_name"],
            "master_folder": master_folder,
            "master_paths": list(engine.master_paths),
            "dome_paths": list(engine.dome_paths),
            "bf_paths": list(engine.bf_paths),
            "scanned_paths": list(engine.scanned_paths),
            "params": engine.params.copy(),
            "cache": mem_cache_objs,
        }
        return JobSummary(
            job_name=meta["job_name"],
            dir_name=dir_name,
            created_at=created_at,
            updated_at=now_str,
            master_folder=master_folder,
            master_count=len(engine.master_paths),
            inspected_count=inspected_count,
            total_defects=total_defects,
        )

    def load_job_into_engine(
        self,
        job_name_or_dir: str,
        engine: InspectionEngine,
        force_disk: bool = False,
    ) -> Dict[str, Any]:
        """Populate `engine` from in-memory snapshot or disk cache without re-running inspection."""
        dir_name = _sanitize_job_dir(job_name_or_dir)
        if dir_name not in self._memory_cache or force_disk:
            job_dir = os.path.join(self.jobs_dir, dir_name)
            cache_dir = os.path.join(job_dir, "cache")
            meta_path = os.path.join(job_dir, "job_meta.json")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)

            defaults = asdict(InspectionParameters())
            p_raw = meta.get("parameters", {})
            valid_p = {k: v for k, v in p_raw.items() if k in defaults}
            params = InspectionParameters(**{**defaults, **valid_p})

            cache_objs: Dict[int, MasterInspectionCache] = {}
            for entry in meta.get("masters", []):
                idx = int(entry["master_index"])
                cache_objs[idx] = MasterInspectionCache(
                    master_index=idx,
                    master_name=str(entry["master_name"]),
                    master_path=str(entry["master_path"]),
                    dome=_deserialize_lighting(entry.get("dome"), cache_dir),
                    bf=_deserialize_lighting(entry.get("bf"), cache_dir),
                    scanned=_deserialize_lighting(entry.get("scanned"), cache_dir),
                )
            self._memory_cache[dir_name] = {
                "job_name": str(meta.get("job_name", dir_name)),
                "master_folder": str(meta.get("master_folder", "")),
                "master_paths": list(meta.get("master_paths", [])),
                "dome_paths": list(meta.get("dome_paths", [])),
                "bf_paths": list(meta.get("bf_paths", [])),
                "scanned_paths": list(meta.get("scanned_paths", [])),
                "params": params,
                "cache": cache_objs,
            }

        snap = self._memory_cache[dir_name]
        engine.params = snap["params"].copy()
        engine.master_paths = list(snap["master_paths"])
        engine.dome_paths = list(snap["dome_paths"])
        engine.bf_paths = list(snap["bf_paths"])
        engine.scanned_paths = list(snap.get("scanned_paths", []))
        engine._dome_himages = []
        engine._bf_himages = []
        engine._scanned_himages = []
        engine.cache.clear()
        for idx, mc in snap["cache"].items():
            engine.cache[idx] = MasterInspectionCache(
                master_index=mc.master_index,
                master_name=mc.master_name,
                master_path=mc.master_path,
                master_rgb=mc.master_rgb.copy() if mc.master_rgb is not None else None,
                dome=_clone_lighting_result(mc.dome),
                bf=_clone_lighting_result(mc.bf),
                scanned=_clone_lighting_result(mc.scanned),
            )
        return {
            "job_name": snap["job_name"],
            "master_folder": snap["master_folder"],
            "dome_paths": list(snap["dome_paths"]),
            "bf_paths": list(snap["bf_paths"]),
            "scanned_paths": list(snap.get("scanned_paths", [])),
            "params": snap["params"].copy(),
        }

    def delete_job(self, job_name_or_dir: str) -> None:
        dir_name = _sanitize_job_dir(job_name_or_dir)
        self._memory_cache.pop(dir_name, None)
        job_dir = os.path.join(self.jobs_dir, dir_name)
        if os.path.isdir(job_dir):
            shutil.rmtree(job_dir, ignore_errors=True)
