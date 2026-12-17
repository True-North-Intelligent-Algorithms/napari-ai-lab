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
