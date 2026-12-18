# 0011 — 3d-semantic profile

True 3D semantic segmentation: draw 3D boxes, label inside them, train a 3D
MONAI UNet on the crops, predict the volume. Follows 0009 (2d-semantic).

**Status:** planned 2026-12-18, second pass after review. Nothing built.
Found by reading code and project folders; nothing run.

## What was done before

- **`tests/test_images/vessels_ds2`**: `Test lightsheet ds2.czi` (the vessel
  volume downsampled ×2). 7 3D boxes in `labels3d/boxes.csv`, crops in
  `labels3d/input0`, `truth0`. One 3D model, `sparse_3D_test.pth` (June 1).
- **`tests/test_images/vessels_ds2_fresh`**: same image, 1 3D box. 4 models of
  ~77 MB, July 17–18: `my_model`, `second_try`, `sparse_sparse`, `kj`.
- Code from May–June 2026, all still in the repo:
  - 3D box layer, saved to `labels3d/boxes.csv`, crops to `labels3d/input0`, `truth0`.
  - Augment patch mode `from_label_boxes` with source "3D Bounding Boxes".
  - `MonaiUNetSegmenter3D`: in-process, ZYX/ZYXC, tiled 3D inference, sparse
    labels, pickled whole model.
  - Segment ROI, with ROI source "3D Bounding Box".
  - Copy predictions to labels, for a 3D box.
  - Working labels layer with Commit/Erase.
  - Interactive 3D Boxes layer, and Label preview cropped to the active 3D box.

## What the profile turns on

| Part | 3d-semantic | Notes |
|---|---|---|
| `axes` | `("ZYX", "ZYXC", "TZYX", "TZYXC")` | T in the file or as a series; both paths |
| `show_3d` (3D box layer + button) | on | the core of this profile |
| `show_shapes` | off | 2D box prompts; the 3D box is the ROI |
| `show_labels` | on | |
| Global segmenter | MONAI UNet op, 3D | see *Ops* |
| Interactive | `RegionGrow`, `FeatureRegionGrow`, `SAM3D`, `Otsu3D` | all take ZYX |
| Not offered | `Otsu2D`, `Square2D`, `AnisotropicSphereFit3D`, `HoughSphereFit3D` | 2D only, or fit spheres, not vessels |
| Augmenters | `AlbumentationsAugmenter`, `SimpleAugmenter` | see *Augmenters* |
| Patch source | "3D Bounding Boxes" | |
| Segment ROI, source "3D Bounding Box" | on | first prediction: one box |
| `copy-predictions` | on | the 3D-box path |
| `interactive-layer` | on | click in 2D, see it grow in 3D |
| `label-preview` | on | 2nd viewer cropped to the active 3D box |
| `auto-increment` | off | semantic: classes, not objects |
| `edit-masks` | off | instance tool |
| `local-ml` | off | 3D-specific, not tested enough; later |
| Segment Range | only when there is T | hidden for plain ZYX, to keep the GUI clear |
| 3D view | on, with care | 24 GB GPU ran out on the full volume |

## Ops

- Training and prediction go through scikit-ops ops, not `MonaiUNetSegmenter3D`.
- `segment/monai_unet` and `train/monai_unet` are 2D only. Both already write
  `spatial_dims` to the model `.json`, and the docstrings plan for 3D.
- Proposal: make the same two ops ND, with `spatial_dims` from the `.json`
  (segment) or from the patch axes (train). One op each, not separate 3D ops.
  - Port from `MonaiUNetSegmenter3D`: 3D UNet, `PyTorchSemantic3DDataset`,
    tiled inference with `tile_size_z`.
- `MonaiUNetSegmenter3D` stays as the reference until the ops match it.

## Augmenters

- Both take 2D and 3D; no 3D-specific augmenter needed to start.
- `AlbumentationsAugmenter` on ZYX: picks a run of `patch_size[0]` slices and
  applies the same 2D transform to each (`ReplayCompose`). No flips or
  rotations in Z.
- `SimpleAugmenter` lists ZYX; its 3D path is not checked.
- Later, if Z augmentation matters: flips in Z, and Z/YX swaps on isotropic data.

## Model files without `.pth`

- An oversight. Legacy segmenters save to the Model name box text as typed:
  `torch.save(model, model_save_dir / training_model_name)`.
- `sparse_3D_test.pth` has `.pth` only because it was typed.
- The model combo lists `*.pth`, so the July models do not show.
- The ND op saves state_dict + `.json`; load or convert the old pickled ones once.

## Complications

1. Profile `axes` filters segmenters only. Augmenter axes come from the image;
   check that ZYX is picked, not YX.
2. T in the file (TZYX) vs T as a series: `SliceProcessor` loops over T in the
   first; Process Sequence handles the second. Neither tested with a 3D model.
3. `MonaiUNetSegmenter3D` validation folder is `"ground truth_validation"` (same typo as 2D).
4. Tiled 3D inference on the full volume: time and memory not measured.
5. `vessels_ds2_fresh` also has 2D annotations (slices 147–246) in
   `annotations/Labels (Persistent)`. Not used by 3D training.

## Order

1. Profile entry, using `MonaiUNetSegmenter3D` for now. Open `vessels_ds2`:
   boxes and crops load, interactive layer and label preview work.
2. Augment from 3D boxes, train, Segment ROI on one box.
3. ND MONAI ops in scikit-ops; switch the profile to them.
4. Predict the volume; 3D view.
5. TZYX, in the file and as a series.

## Needs more explanation

- What each class means in the 3D labels.
- When to pick 3D over 2D in 3D (0009 has the 2D side).
- How the interactive layer is used in 3D: which layer, which clicks.
