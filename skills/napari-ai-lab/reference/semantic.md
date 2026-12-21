# Semantic segmentation

## Mistakes in obvious background after the first training

- **Seen:** 2026-12-16, `2026_11_29_cell_bleb_color/blebs_semantic`: RGB brightfield, 1922×1922, uint8. AI Lab after 0.1.0a22 (with the crop-normalization change).
- Classes: 1 background, 2 edge, 3 cell. Scribbles in 2 label boxes on 1 image. MONAI UNet, 128-pixel patches, 400 patches, 60 epochs.
- **Normalization checked, consistent:**
  - Whole image, normalized as at prediction: p1 −0.02, median 0.29, p99 1.00.
  - Patches: median of p1 0.03, of median 0.28, of p99 0.93.
  - Crops use the whole image's percentiles (156–230), saved in `labels/normalization.json`.
- **Model fits the scribbles:** prediction on scribbled pixels: background 94% right, edge 98%, cell 86%.
- **Patch pixels:** 59% unlabelled, 39% background, 1% edge, 1.3% cell.
- **Cause:** too little data, not a technical fault: one image and two boxes, and edge and cell are only 2% of the labelled pixels.
- **Fix:** scribble background where the prediction is wrong, and add label boxes on other images.

## 3D boxes: patches normalized with the box's range, prediction with the image's

- **Seen:** 2026-12-21, `tests/test_images/vessels_ds2_fresh`: lightsheet vessels, ZYX (395, 1540, 1434), uint16. AI Lab v0.1.0a22-17 (before the fix below).
- Classes: 1 background, 2 and 3 for shell and vessel (mean intensity 993 and 678). Sparse scribbles in 1 3D box (78×329×456). MONAI UNet, depth 4, 32×128×128 patches, 200 patches, 250 epochs.
- **Symptom:** full-image prediction calls too much shell and vessel.
- **Measured:**
  - Box p1–p99 202–1332; whole image 202–810.
  - Patch class means 0.066 / 0.707 / 0.411: the box's range (0.069 / 0.70 / 0.42), not the image's (0.128 / 1.30 / 0.78).
  - Model on the box, image's range: background 89% right, predicted vessel 1.92M voxels. Box's range: 98% right, 0.83M.
- **Cause:** the 3D crop step wrote no `labels3d/normalization.json`, so patches fell back to the crop's percentiles. Segment ROI used each ROI's own percentiles.
- **Fix:** 3D crops record the whole volume's percentiles; Segment ROI uses the whole image's. Re-save, remake patches, retrain.
- **Also seen:** labelled voxels 780k / 81k / 8.7k (90:9:1); class 3 found 82% of the time on its own training patches.
