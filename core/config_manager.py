"""Configuration persistence for InspectionParameters and workspace paths."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Dict, Tuple

from core.models import InspectionParameters


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config.json",
)


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> Tuple[InspectionParameters, Dict[str, Any]]:
    """Load InspectionParameters and optional last-used paths from config.json."""
    params = InspectionParameters()
    paths: Dict[str, Any] = {
        "last_master_folder": "",
        "last_dome_files": [],
        "last_bf_files": [],
        "last_scanned_files": [],
    }
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            p_data = data.get("parameters", {})
            valid_fields = {k: v for k, v in p_data.items() if hasattr(params, k)}
            params = InspectionParameters(**{**asdict(params), **valid_fields})
            for k in paths:
                if k in data:
                    paths[k] = data[k]
        except Exception:
            pass
    return params, paths


def save_config(
    params: InspectionParameters,
    paths: Dict[str, Any] | None = None,
    config_path: str = DEFAULT_CONFIG_PATH,
) -> None:
    """Persist InspectionParameters and optional paths to config.json."""
    payload: Dict[str, Any] = {"parameters": asdict(params)}
    if paths:
        payload.update(paths)
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
