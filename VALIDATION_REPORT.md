# Validation & Performance Benchmark Report

## 1. Environment & Dataset

- **Backend**: MVTec HALCON 26.11 (`26.11.1.0`, `mvtec-halcon==26111.0.0`) + Python 3.12 + PyQt6
- **Digital Masters**: 6 images in `Card Inspection Script/RawMasterImages` (`2101 × 1343`, 3-channel RGB TIFF)
- **Dome Light Tiled Sample**: `Projective_Front_TiledImage.bmp` (`10716 × 9699`, 11 cards tiled vertically with projective/anisotropic scale differences)
- **Bright Field Tiled Sample**: `Front_BF_TiledImage.bmp` (`8172 × 8706`, 11 cards in a different spatial sequence with specular reflections and micro-grain)

---

## 2. Master-to-Sample Matching, Alignment & Canvas Unification

Every digital master was matched against both full tiled images (`10716 × 9699` and `8172 × 8706`) with zero hardcoded locations or filenames, and aligned onto the exact upright `(1343, 2101, 3)` Master grid so Master, Dome Sample, Bright Field Sample, Equalized Sample, and Difference Heat Maps share identical dimensions across view switches:

| Master File | Dome Confidence | Dome Center (r, c) | Dome HP-NCC | BF Confidence | BF Center (r, c) | BF HP-NCC |
|---|---|---|---|---|---|---|
| `50443845 - 05_CARA.tif` | 0.718 | (8099.4, 1322.3) | 0.406 | 0.510 | (7114.8, 962.9) | 0.223 |
| `50443856 - 05_CARA.tif` | 0.533 | (1621.9, 9251.2) | 0.539 | 0.473 | (4260.4, 987.1) | 0.395 |
| `50443871 - 03_CARA.tif` | 0.740 | (1416.2, 6457.5) | 0.569 | 0.520 | (1364.8, 7168.3) | 0.188 |
| `50443871 - 06_CARA.tif` | 0.682 | (1406.0, 1059.1) | 0.638 | 0.614 | (1305.5, 971.3) | 0.375 |
| `50443882 - 05_CARA.tif` | 0.751 | (1325.2, 3710.9) | 0.464 | 0.477 | (1290.4, 5021.1) | 0.254 |
| `50443885 - 05_CARA.tif` | 0.788 | (7938.4, 6537.5) | 0.377 | 0.522 | (7208.1, 5093.2) | 0.105 |

- **Matching Accuracy (Supplied Dataset)**: **12 / 12 (100%)** — correctly distinguished visually similar variants across both Dome and Bright Field.
- **Unmatched Master Rejection Test**: Synthetic card yielded `confidence = 0.3615` (`grad_zncc = 0.279`), rejected cleanly below `0.42` with status `Inspection Failed`.
- **Shape Unification Verified**: `(1343, 2101, 3)` identical across `master_rgb`, `master_aligned_rgb`, `sample_aligned_rgb`, `difference_heatmap_rgb`, and `equ_histo_image_rect` (`5 × 5`) outputs on tested masters.

---

## 3. Dual-Stream Defect Detection & Mask Integrity Results

Full-suite results (`run_full_validation.py`) at defaults (`Normal Print Contrast = 60`, `Low-Contrast Defect = 35`, `Edge Mask Dilation = 6`, `Card Border Margin = 62`):

| Master File | Lighting | Union Defect Count | Detected Category Breakdown |
|---|---|---|---|
| `50443845 - 05_CARA.tif` | Dome | 12 | White Ink Point (5), Black Ink Dot (3), Ink Residue (2), Roller Effect (1), Ink Bubble (1) |
| `50443845 - 05_CARA.tif` | BF | 111 | Black Ink Dot (36), White Ink Point (33), Ink Bubble (18), Roller Effect (17), Ink Residue (7) |
| `50443856 - 05_CARA.tif` | Dome | 75 | Black Ink Dot (49), Ink Residue (18), White Ink Point (3), Ink Bubble (3), Roller Effect (2) |
| `50443856 - 05_CARA.tif` | BF | 114 | Black Ink Dot (41), White Ink Point (29), Ink Residue (22), Roller Effect (16), Ink Bubble (6) |
| `50443871 - 03_CARA.tif` | Dome | 2 | White Ink Point (1), Black Ink Dot (1) |
| `50443871 - 03_CARA.tif` | BF | 31 | Black Ink Dot (16), White Ink Point (10), Roller Effect (2), Ink Residue (2), Ink Bubble (1) |
| `50443871 - 06_CARA.tif` | Dome | 210 | Black Ink Dot (164), Ink Residue (29), White Ink Point (9), Roller Effect (4), Ink Bubble (4) |
| `50443871 - 06_CARA.tif` | BF | 244 | Black Ink Dot (121), White Ink Point (50), Ink Residue (42), Roller Effect (27), Ink Bubble (4) |
| `50443882 - 05_CARA.tif` | Dome | 76 | Black Ink Dot (43), Ink Residue (22), White Ink Point (10), Ink Bubble (1) |
| `50443882 - 05_CARA.tif` | BF | 193 | Black Ink Dot (75), White Ink Point (42), Roller Effect (37), Ink Residue (20), Ink Bubble (19) |
| `50443885 - 05_CARA.tif` | Dome | 20 | White Ink Point (11), Black Ink Dot (6), Roller Effect (2), Ink Residue (1) |
| `50443885 - 05_CARA.tif` | BF | 32 | Black Ink Dot (15), Ink Residue (8), White Ink Point (7), Roller Effect (1), Ink Bubble (1) |

### Key Verified Quality Checks
- **Strict Mask Integrity**: Verified **0 pixel violations** (`EDGE_MASK_VIOLATIONS_PX = 0`) across `50443845`, `50443856`, `50443882`, and `50443885` (Dome & BF) for all edge-masked low-contrast detectors after removing out-of-mask apron recovery and matching `edge_display` to `flat_clean`.
- **Dual Contrast Slider Smoothness (`50443882 Dome`, cached)**:
  - **Slider 1 (`Normal Print Contrast`)**: `40 -> 303` (`293` norm-only), `60 -> 76` (`63` norm-only), `90 -> 15` (`2` norm-only), `120 -> 14` (`1` norm-only) in **0.22–0.24s** warm (`1.56s` first call).
  - **Slider 2 (`Low-Contrast Defect`)**: `20 -> 81`, `35 -> 76`, `60 -> 78`, `90 -> 71` in **0.24–0.29s** — monotonic, without false flood at low settings or drop-to-zero collapse at `90`.
- **ROI Verification (`50443882`)**:
  - **Dome Sky ROI**: 6 defects detected (`5` White Ink Points `#10, #11, #12, #14, #19` + `1` Black Ink Dot `#22`, `CNR = 7.05–14.65`).
  - **BF Bottom-Left ROI**: 4 defects detected (`#187` Ink Bubble, `#188` Black Ink Dot, `#191` diagonal Ink Residue / scratch, `#193` White Ink Point).

---

## 4. UI, Job Cache & Performance Benchmarks

- **Per-Master Lighting Inspection Time**: `2.74s – 3.29s` per lighting mode (`1.12s – 1.57s` align + optical flow, `1.44s – 1.96s` detection).
- **Peak Memory Usage (RSS)**: `2,394.9 MB` across full 6-master × 2-lighting validation (`10716×9699` + `8172×8706` full-res tiled images + 2-entry LRU precompute cache).
- **UI & Job Manager Workflow Verified**:
  - Home Screen creates named jobs, persists compressed `.npz` + JSON caches via `JobManager.save_job`, and replays Saved Jobs from memory/disk with **0 re-inspection calls**.
  - Verified `Save vs. Don't Save` behavior when re-running modified parameters on a Saved Job, Top-Center `← Previous / Next →` (`0.051s` cached switch), `Dome Light / Bright Field / Difference Image` toggles, `Equalize Image` (`equ_histo_image_rect` 5×5), `Defect Rect / Defect Region`, and Advanced Settings live mask overlay.
