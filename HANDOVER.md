# Card Inspection App — Task Handover (Minimal Context)

## Runtime & Rules
- **Dir**: `d:\Thiyanesh\Design Proofing\Card Inspection Application` | **Run UI**: `python main.py`
- **Stack**: MVTec HALCON 26.11 (`halcon` only — no OpenCV) + Python 3.12 + PyQt6 (Windows PowerShell 5.1)
- **Commands**: Always set `BypassSandbox: true` for `python`; call `ensure_halcon_dll_path()` (`core/halcon_env.py`) before `import halcon`.
- **HALCON Script Paused**: Do **NOT** read, edit, or test `Card_Inspection_Pipeline.hdev` unless explicitly asked.

## Anti-Bloat Rules (Mandatory)
1. **No blind file reads**: Do **not** read `Card_Inspection_Pipeline.hdev`, `jobs/`, `.md`/`.docx` docs, or whole UI files (`ui/main_window.py` is ~1,970 lines). Use `Select-String` first, then `read_file` on `<= 80` lines only.
2. **1–2 Test Images Max**: Test ONLY the 1–2 images the user specifies. Do **not** batch-run paths in `config.json` (`last_master_folder` / `last_dome_files` / `last_bf_files`).
3. **Never load disk images into context**: Do **not** call `read_file` on `.bmp`/`.tif`/`.png`/`.jpg` files unless the user explicitly asks to inspect a specific image. Prefer numeric verification in Python (`status`, `defect_id`, `defect_type`, `bbox_rc`, `cnr`, alignment residual).
4. **Short stdout (`<= 12` lines)**: Summarize counts/bboxes; clean up any temp dirs; never write test artifacts into `jobs/`.

## Current Pipeline & Recent State
- `core/models.py` / `config.json`: `InspectionParameters` includes `enable_normal_inspection` (`True`), `enable_low_contrast_inspection` (`True`), `enable_edge_masking` (`True`, tight defaults: `base_edge_kernel=5.5`, `edge_deviation_threshold=35.0`, `edge_mask_dilation=2`), `card_border_margin_px=4`, `defect_contrast=40`, `normal_print_contrast=255`, `bf_dev_scale_min=22.0`, `bf_dev_scale_max=51.0`.
- `core/sample_identifier.py`: `identify_sample_in_images` (0.2x `find_aniso_shape_model` rejecting aspect distortion `>4.5%` + 4-zone grad/HP ZNCC).
- `core/image_aligner.py`: `align_sample_and_master` runs constrained `0.5x` shape pose → 3-path verified global alignment (`5x5` Grid NCC 8-DOF projective if `>=10` pts across `>=3` quadrants, else 6-DOF affine / Foerstner RANSAC, gated by gradient-ZNCC) → illumination-matched `optical_flow_mg` (`warp_last_level=1`, `mean_image 13x13`, `±4.5 px`).
- `core/edge_mask_generator.py`: `build_edge_and_flat_masks` cleans sample stage speckle (`opening_circle 3.5`), prefers sample foreground when Master covers full canvas, gates artwork masking on `enable_edge_masking`.
- `core/defect_detectors.py`: `run_detectors` runs Normal Inspection (`normal_print` = unmasked direct Master-vs-Sample gray diff) and Low-Contrast Inspection (`deviation` = edge-masked `dev_scaled_img >= defect_contrast` ONLY, no direct diff). `compute_auto_bf_scale_and_contrast` adapts BF `bf_dev_scale_min/max` & `defect_contrast` per image.
- `core/defect_validator.py`: `validate_and_consolidate_defects` validates Normal Diff against direct gray diff, evaluates Low-Contrast Scaled Deviation strictly on `dev_scaled_img`, and splits multi-side border `O`-frames per side (`_split_border_frame`, `_split_own_box_frame`, sparse full-card merge guard).
- `core/inspection_engine.py`: Cached alignment & live re-inspection (`reinspect_from_cache`); skips `compute_auto_normal_contrast` when `enable_normal_inspection=False`.
- `ui/widgets.py` / `ui/main_window.py` / `ui/advanced_settings_dialog.py`: `Normal Inspection` & `Low-Contrast Inspection` toggle checkboxes, `ScaleRangeLineEdit` (free erase/type, `>255` mapped to `255.0`), `Enable Artwork Edge Masking` in Advanced Settings.

## Next Focus in New Chat
- Verify alignment, BF/Dome detection quality, and border rectangle behavior on the user's 1–2 supplied test images and tune any remaining edge/alignment/threshold details reported.
