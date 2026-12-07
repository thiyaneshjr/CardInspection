"""Image and PDF master loading and validation utilities using MVTec HALCON and PyMuPDF."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

from core.halcon_env import ha, himage_to_rgb_array, rgb_array_to_himage

SUPPORTED_EXTENSIONS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}
PDF_EXTENSIONS = {".pdf"}
MASTER_EXTENSIONS = SUPPORTED_EXTENSIONS | PDF_EXTENSIONS


def _split_pdf_page_path(path: str) -> Tuple[str, int]:
    """Parse optional `file.pdf::page=N` (1-based) suffix into (file_path, 0-based page_index)."""
    if "::page=" in path:
        base, _, pg_str = path.rpartition("::page=")
        try:
            pg_idx = max(0, int(pg_str) - 1)
            return base, pg_idx
        except ValueError:
            pass
    return path, 0


def master_display_name(master_path: str) -> str:
    """Return a clean human-readable display name for image or PDF master paths."""
    base, pg_idx = _split_pdf_page_path(master_path)
    name = os.path.basename(base)
    if "::page=" in master_path:
        return f"{name} [Page {pg_idx + 1}]"
    return name


def list_supported_images(folder_path: str) -> List[str]:
    """Return sorted full paths of all supported image files in a folder."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    files = []
    for entry in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(entry)[1].lower()
        full = os.path.join(folder_path, entry)
        if ext in SUPPORTED_EXTENSIONS and os.path.isfile(full):
            files.append(full)
    return files


def expand_master_paths(paths: List[str]) -> List[str]:
    """Validate master image/PDF paths, expanding multi-page PDFs into per-page entries."""
    expanded: List[str] = []
    for raw in paths:
        if not raw:
            continue
        base, _ = _split_pdf_page_path(raw)
        if not os.path.isfile(base):
            continue
        ext = os.path.splitext(base)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            expanded.append(base)
        elif ext in PDF_EXTENSIONS:
            if "::page=" in raw:
                expanded.append(raw)
            else:
                import pymupdf

                with pymupdf.open(base) as doc:
                    n_pages = doc.page_count
                if n_pages > 1:
                    for i in range(n_pages):
                        expanded.append(f"{base}::page={i + 1}")
                elif n_pages == 1:
                    expanded.append(base)
    return expanded


def list_supported_master_files(folder_path: str) -> List[str]:
    """Return sorted full paths of all supported image and PDF master files in a folder."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    raw_files = []
    for entry in sorted(os.listdir(folder_path)):
        ext = os.path.splitext(entry)[1].lower()
        full = os.path.join(folder_path, entry)
        if ext in MASTER_EXTENSIONS and os.path.isfile(full):
            raw_files.append(full)
    return expand_master_paths(raw_files)


def validate_image_paths(paths: List[str]) -> List[str]:
    """Filter valid existing image paths with supported extensions."""
    valid = []
    for p in paths:
        if p and os.path.isfile(p) and os.path.splitext(p)[1].lower() in SUPPORTED_EXTENSIONS:
            valid.append(p)
    return valid


def load_pdf_page_rgb(pdf_path: str, page_index: int = 0, dpi: int = 300) -> np.ndarray:
    """Render a PDF page to an HxWx3 uint8 RGB numpy array via PyMuPDF."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        if doc.page_count <= 0:
            raise ValueError(f"PDF has no pages: {pdf_path}")
        idx = max(0, min(doc.page_count - 1, int(page_index)))
        page = doc[idx]
        zoom = float(dpi) / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return np.ascontiguousarray(arr, dtype=np.uint8)


def load_himage(image_path: str) -> ha.HObject:
    """Read an image or PDF page into a HALCON HObject, raising a clear error on failure."""
    base, pg_idx = _split_pdf_page_path(image_path)
    if not os.path.isfile(base):
        raise FileNotFoundError(f"File not found: {base}")
    if os.path.splitext(base)[1].lower() in PDF_EXTENSIONS:
        rgb = load_pdf_page_rgb(base, page_index=pg_idx, dpi=300)
        return rgb_array_to_himage(rgb)
    return ha.read_image(base)


def load_rgb_preview(image_path: str) -> Tuple[ha.HObject, np.ndarray]:
    """Load an image or PDF page via HALCON and also return a contiguous uint8 RGB numpy array."""
    himg = load_himage(image_path)
    return himg, himage_to_rgb_array(himg)
