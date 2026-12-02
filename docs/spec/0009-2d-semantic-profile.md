# 0009 — 2d-semantic profile

A profile for semantic segmentation with the MONAI UNet family, run through
scikit-ops. It should load the old easy-augment-batch-dl vessel projects, as a
series and as a full 3D volume labelled and predicted in 2D.

Later: 3d-semantic, 3d-instance. 2D-in-3D and true 3D will both be supported for
volumes. This spec is 2d-semantic only.

**Status:** planned 2026-12-01. Nothing built. Found by reading code and
project folders; nothing run.

## Why 2D in 3D

- Less labelling than true 3D, and less memory for training and prediction.
- Label a few slices, predict every slice, then look at the stack in 3D.

## What exists

- **MONAI in ai-lab:** `MonaiUNetSegmenter`, `MonaiUNetSegmenter3D`, both
  in-process. Adapted copies of the ancestor's `MonaiUNetFramework`.
  - Sparse labels: 0 unlabelled, label−1 with `CrossEntropyLoss(ignore_index=-1)`.
  - Output: argmax class + 1, uint16. Models are pickled whole modules (`torch.save(model)`).
- **scikit-ops:** no semantic, MONAI or UNet op. The `pytorch` env has no monai.
- **Per-slice segmentation:** Segment Range (`nd_easy_segment.py`) runs a YX
  segmenter over every Z via `SliceProcessor`.
- **Old projects** (`D:\images\tnia-python-images\imagesc\`):

| Project | Images | Annotations | Models |
|---|---|---|---|
| `2025_03_19_vessel_3D_lightsheet` | 16 YX slices, `image_000…375.tif`, 3080×2868 uint16, every 25th Z | `annotations/class_0/`, sparse, values 1–3 (+ one stray 4) | 27 pickled MONAI `.pth` |
| `2025_03_28_vessel_3D_lightsheet` | same | values 1–4 on 6 slices | pickled `.pth` |
| `2025_03_28_vessels_only` | same, no `data/` | | |
| `2025_07_08_new_vessels` | 13 RGB PNGs | sparse, 590_N only | `monai_*.pth` |
| `2025_04_17_wood_stave_vessels` | one RGB scan, 8639×19391 | instance labels | StarDist — not this case |

- Full volume: `data/Test lightsheet_8bit.tif`, (395, 3080, 2868) uint8 ZYX,
  in the two `3D_lightsheet` projects only. Also `data/Test lightsheet.czi`.
- Notebooks: `tnia-python/notebooks/imagesc/2025_03_19_vessel_3D_lightsheet/`.

## Plan

### 1. Ops in scikit-ops

- Add monai to the `pytorch` env.
- `segment/monai_unet`: image, model, tile size, normalize, use_gpu → uint16 class map (class + 1).
- `train/monai_unet`: image and label path lists, sparse, class weights, epochs, depth, features, dropout, progress → model path. Same shape as `train_cellpose4`.
- Model format: state_dict + `.json` sidecar (in/out channels, depth, features, axes, sparse, downsize).
- A flavor check like `cellpose_flavor`, and a loader for old pickled `.pth`.

### 2. Segmenter in ai-lab

- `MonaiUNetSkopSegmenter(SkopSegmenter, TrainingBase)`, like `CellposeSkopSegmenterBase`.
- No built-in models: guard the `next(iter(BUILTIN_MODELS))` default.
- `_patch_pairs` for several `ground_truth{i}` and validation folders.
- **Done 2026-12-01:** `MonaiUNetSkopSegmenter.py`, registered as "MONAI UNet (scikit-ops)". Lists `*.pth` in the save dir and `models/`, old pickled ones included. Only `ground_truth0`: the augmenter writes no other folders.
- The model combo is now created after the first training when a project had no models (`refresh_model_combo`).

### 3. Profile

- `2d-semantic` in `apps/profiles.py`.
- Undecided: interactive segmenters (Otsu2D? brush only?), augmenters, features.
- `launch_project.py --profile 2d-semantic` needs no change.

### 4. Old projects as a series

- Images, `annotations/class_0/` and `models/*.pth` load as they are.
- Patch sets sit directly in `patches/` with `ground truth0` (space): not listed by ai-lab.
- One-off converter, copying into `patches_axis_yx/`. No legacy code paths.
- `labels/` is rebuilt; ignore it.

### 5. Volume mode

- Load ZYX with viewer type "none". The profile forces YX for segmenter and augmenter.
- Per-slice annotations and predictions: `tiff_slice` IO.
- A **3D view** button.

## Complications

1. **Predictions lost in "none" mode** (read, not tested): each slice overwrites
   `predictions/<seg>/<stem>.tif`, so Segment Range leaves only the last slice.
   Fix before volume mode.
2. **`show_3d` is taken:** it means the 3D box layer, and is off in 2D profiles.
   The 3D view button needs its own flag.
3. **Size:** volume 3.5 GB uint8; a uint16 prediction layer 7 GB. Use uint8 for semantic.
4. **3D view:** 3080×2868 exceeds common 3D texture limits (~2048). Probably show a downsampled copy.
5. **Intensity:** slices are uint16 from the CZI, the volume TIFF is 8-bit.
   Read the volume from the CZI, or rely on normalization.
6. **Carry old annotations into the volume:** `image_100.tif` is z = 100.
7. **Label conventions:** 0 unlabelled, 1 background. The notebook merged class 3 into 2.
8. **Pickled models** depend on the MONAI version. Load once, resave as state_dict + json.
9. **Second test case:** `2025_07_08_new_vessels` is an RGB semantic series (YXC).
10. **Patch count:** `num_patches` is per labelled slice.
11. **Typo:** `MonaiUNetSegmenter` validation folder is `"ground truth_validation"`.

## Order

1. Ops and segmenter.
2. Profile, tested on the 03_19 series.
3. "none"-mode prediction fix, per-slice storage.
4. 3D view button.
5. Converter for old patches and models.

## Needs more explanation

- Why 2D in 3D instead of 3D: the user to write.
- Which classes the vessel projects use, and what each means.
