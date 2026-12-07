# Automated Card Inspection System (HALCON 26.11 + PyQt6)

A Windows desktop optical inspection application that matches digital master card designs against Dome Light and Bright Field captured images (single or tiled), aligns them onto a unified full-resolution Master canvas, and detects both gross printing errors and subtle surface defects while suppressing pseudo defects.

## System Requirements

- **OS**: Windows 10 / 11 (64-bit)
- **HALCON**: MVTec HALCON 26.11 (`26.11.1.0`) installed (e.g. `C:\Program Files\MVTec\HALCON-26.11-Progress-Steady`) with valid license
- **Python**: Python 3.10–3.12 (64-bit)

## Installation

1. Install Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Ensure `mvtec-halcon==26111.0.0` matches the installed HALCON 26.11 native library.)*

2. Ensure `HALCONROOT` points to your HALCON 26.11 installation (the app also auto-discovers `C:\Program Files\MVTec\HALCON-26.11-Progress-Steady\bin\x64-win64` via `os.add_dll_directory`).

## Execution

```powershell
python main.py
```

## User Guide & Workflow

1. **Home Screen (New Inspection Job / Saved Jobs)**:
   - **New Inspection Job**: Enter a Job Name and click **Start New Inspection** to open the workspace. Load Master Folder, Dome Image, and Bright Field Image, click **Start Inspection**, and save via **Save Job** (`jobs/<job_name>/`).
   - **Saved Inspection Jobs**: Double-click any saved job (or select and click **Open Saved Job**) to replay aligned images, difference heat maps, and defect overlays directly from cached memory without re-running inspection.
   - **Saved Job Settings Change Workflow**: When modifying parameters on a loaded Saved Job, the app asks whether to re-run detection with the new parameters and then prompts **Save vs. Don't Save** so original cached job memory can either be updated cleanly or preserved untouched.
2. **Top-Center Controls, View Modes & Histogram Equalization**:
   - **← Previous / Next →**: Navigate smoothly between cached masters without re-running inspection.
   - **Dome Light**: Displays the aligned Dome Light sample (click repeatedly to toggle with the aligned Master reference at exact matching dimensions).
   - **Bright Field**: Displays the aligned Bright Field sample (click repeatedly to toggle with its Color-Corrected Master reference).
   - **Difference Image**: Displays the Jet heat map (`Master vs Dome Sample` when coming from Dome Light; `Colour Corrected Master vs BF Sample` when coming from Bright Field). Click repeatedly to toggle with the corresponding aligned sample.
   - **Equalize Image**: Applies HALCON `equ_histo_image_rect` (`'accurate'`, adjustable Mask Width & Mask Height, default `5 × 5`) on the displayed sample image to highlight subtle roller marks and surface scratches.
3. **Overlay Checkboxes (All Views incl. Difference Image)**:
   - **Defect Rect** and **Defect Region** toggle bounding boxes and exact pixel-level HALCON defect boundaries across Dome, Bright Field, Equalized, and Difference Heat Map views (merging Normal Print Diff and Low-Contrast detections into one union display region).
4. **Dual Defect Contrast Sliders (Main Bottom Bar)**:
   - **Normal Print Contrast (`0–255`, default `60`)**: Thresholds unmasked whole-card morphological tolerance difference (`GenerateInspectionDifference`, `Gauss = 3`, `Morph = 1.8`, `Off = 0`, `Mul = 1`) for missing/extra printed objects and high-contrast ink anomalies.
   - **Low-Contrast Defect (`10–100`, default `35`)**: Smoothly adjusts sensitivity for edge-masked surface detectors (Deviation, V5 Circular Contrast, Top-Hat/Black-Hat Morphology, Directional Roller Streaks, and Ink Residue) inside clean flat zones (`flat_clean`).
5. **Advanced Settings**:
   - Configures **Edge Mask Dilation (`6 px`)**, **Show Excluded Mask Overlay**, **Equalize Image Mask W / H (`5 × 5`)**, **Normal Diff Gauss (`3`) & Morph (`1.8 px`)**, **Card Border Erosion Margin (`62 px`)**, auto EMV Chip & Personalization Text masking, and individual detector parameters.
6. **Image Viewer Mouse Controls**:
   - **Scroll**: Cursor-centered zoom (synchronized between left Master and right Sample via **Sync Zoom**).
   - **Middle Drag**: Pan view.
   - **Right Click**: Reset zoom to fit window.

## Architecture Overview

- `core/halcon_env.py`: HALCON 26.11 DLL bootstrap, `scale_image_range`, `color_correction_linear`, and `apply_equ_histo_image_rect` (`equ_histo_image_rect`).
- `core/sample_identifier.py`: Anisotropic shape-model search across 4 cardinal orientations verified by multi-zone gradient/high-pass ZNCC.
- `core/image_aligner.py`: 0.5× fine pose refinement, direct warping of Sample onto the exact Master pixel grid, YUV linear color correction, and smooth `optical_flow_mg` + `unwarp_image_vector_field` of both Color-Corrected and Raw Master images so every view shares identical `(W × H)` dimensions.
- `core/edge_mask_generator.py`: Card interior segmentation, DataMatrix/EMV chip detection (`[7000, 0.55, 70, 70]`), Seed-and-Band sample-only personalization text masking (`CARDHOLDER NAME`), `11.5×11.5` octagon `gray_dilation_shape` + isotropic dilation, and unified `edge_display` matching `flat_clean` exclusion strictly.
- `core/difference_heatmap.py`: Full HALCON port of `GenerateInspectionDifference.hdvp` and Jet heat map renderer.
- `core/defect_detectors.py`: Dual-stream detectors — whole-card unmasked `Normal Print Diff` (with `161×161` local mean/std illumination normalization under Bright Field glare) plus strictly edge-masked Low-Contrast Deviation, V5 Circular Contrast, Top-Hat/Black-Hat Morphology + BF Scratch detector, Directional Roller/Transport Streaks (`H/V` + wide interior bands), and Ink Residue patches.
- `core/defect_validator.py`: Union merging across Normal Print and Low-Contrast regions, cluster splitting, local annulus Contrast-to-Noise Ratio (CNR) validation, bipolar bubble checks, and DoD E2E defect catalogue classification.
- `core/job_manager.py`: Job persistence (`jobs/<job>/job_meta.json` + compressed `.npz` array caches) and RAM snapshot cache for zero-reinspection Saved Job replay.
- `ui/`: Dark-themed PyQt6 Home Screen + Dual-Screen Workspace (`ui/main_window.py`, `ui/image_viewer.py`, `ui/advanced_settings_dialog.py`, `ui/defect_table_dialog.py`).
