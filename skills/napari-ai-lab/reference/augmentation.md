# Augmentation

## Brightfield: patches all white or all black

- **Seen:** 2026-11-27, on mammalian cells: an RGB brightfield image, 1616×1096, uint8.
  - Its 1st–98th percentile is 188–237 of 255: a narrow range on a bright background.
- **Symptom:** in Show Patches, 48 of 200 patches were mostly white and 49 mostly black.
- **Cause, in AI Lab 0.1.0a17 and earlier:**
  - **Normalization Jitter 5** multiplied the low and high cut-offs by 0.2–5×. Raising 188 by 10%, to 207, puts the cut-off above the background (206), so most of the patch goes black.
  - **Brightness Limit 0.9** shifts brightness by up to 90% of the patch mean, which turns a bright background white.
- **Measured:** 200 patches per row, counting patches that are more than 25% pure white or pure black.

| Settings | White | Black |
|---|---|---|
| 0.1.0a17 defaults: jitter 5, brightness 0.9 | 45 | 50 |
| jitter 5 only | 49 | 49 |
| brightness 0.9 only | 16 | 20 |
| no jitter, brightness 0.2 | 0 | 0 |
| new defaults: jitter 0.1 (fraction of the range), brightness 0.3 | 4 | 0 |
| new, jitter 0, brightness 0.3 | 1 | 0 |

- **Settings for brightfield:**
  - 0.1.0a17 and earlier: Normalization Jitter **1** (off) and Brightness Limit **0.2**.
  - Later versions: Normalization Jitter is a fraction of the intensity range, and the defaults (0.1, brightness 0.3) are fine. Use jitter 0 for no white patches at all.
- **Why small swings are enough:** models normalize each image to its own percentiles when they run, so large intensity swings in training match nothing they will see.

## Fluorescence: black patches are normal

- The background sits at the low cut-off, so many patches being mostly black is expected. Only white patches count.
- New defaults, on a synthetic image (offset 100, nuclei +200–900): 0 white patches out of 200.

## Trained model finds nothing: patches paired with the wrong masks

- **Seen:** 2026-11-29, Cellpose-SAM trained on HT1080 brightfield patches. It found nothing, even on the image the patches came from. val_loss stayed flat at about 0.10 for all 80 epochs.
- **Cause, in AI Lab 0.1.0a19 and earlier:**
  - `input0` was emptied between two augment runs, but `ground_truth0` kept the first run's 400 masks.
  - Each folder numbered its own files, so the second run's patches were named `…_00000`–`…_00169` and their masks `…_00200`–`…_00369`.
  - Training pairs files by name, so every patch was trained against an unrelated mask from the earlier run.
- **Check:** in `patches/<set>/`, `input0` and `ground_truth0` should hold the same number of files with the same names. Also look at Show Patches: the outlines should sit on the cells.
- **Measured:** label outlines on image edges, median edge strength relative to the whole patch, where 1 means no better than chance. Same-name masks: 0.96. Masks from the same run (name + 200): 2.92.
- **Fixed after 0.1.0a19:** a patch and its mask get one index that is free in both folders.
- **Recovery:** Delete augmentations, augment again, retrain.

## Normalization changed in 0.1.0a22: redo patches

- From 0.1.0a22, patches are normalized like Cellpose: 1st–99th percentile of the gray image (colour mean), no clipping. Cellpose's own normalization is off in training.
  - A model trained in AI Lab then works with Cellpose's default settings elsewhere.
- Before, patches were clipped to 0–1 while Cellpose at prediction does not clip.
- Colour jitter no longer clips values outside 0–1.
- Objects under 5 pixels are dropped from patch labels. Before, a 1-pixel object crashed Cellpose 3 training (`AxisError: axis -2 is out of bounds`).
- **After updating:** Delete augmentations, augment again, retrain.

## Semantic model calls background other classes: patches normalized differently

- **Seen:** 2026-12-04, AI Lab 0.1.0a22 (dev), MONAI UNet through scikit-ops, 2d-semantic task on mammalian cells (`S01_cropped.tif`, RGB brightfield). One label box, sparse labels: background, interior, edge, bleb.
- **Symptom:** background predicted as the other classes in patterns, though it looks uniform.
- **Cause, in 0.1.0a22 and earlier:**
  - Patches were normalized with the 1–99 percentiles of the label box: 166–226, mostly cells.
  - Prediction used the whole image's: 197–220, mostly background. The narrower range stretched the background's noise 2.6×.
  - Prediction also clipped to 0–1; patches did not.
- **Measured:** the same model, normalized at prediction as in training: pixels called background 822k → 1,448k of 1.77M; agreement with background labels 0.80 → 0.95.
- **Normalization Jitter does not cover it:** at 0.1 it moves each end by at most 10% of the range; the low end was off by 52%.
- **Fixed after 0.1.0a22:** Save records each image's percentiles in `labels/normalization.json`; patches use them. MONAI prediction normalizes with the same function, no clip. Delete augmentations, augment again, retrain.
