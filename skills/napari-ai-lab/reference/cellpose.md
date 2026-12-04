# Cellpose

## Lowering Cell Probability Threshold adds few cells

- **Seen:** 2026-11-30, AI Lab 0.1.0a20 (dev), Cellpose-SAM (`cpsam_v2`) through scikit-ops.
  - Image: `HT1080_Q1_fov4.tif`, CountAnywhere HT1080 hemocytometer phone photo, RGB uint8, 1858×1858.
- **Symptom:** lowering `cellprob_threshold` gave few extra detections, in Cellpose-SAM and Cellpose 3.
- **Cause:** not the GUI. `flow_threshold` rejects the extra candidates. Lowering `cellprob_threshold` grows the masks it keeps.
- **Measured:** Cellpose op called directly, diameter 30, niter 200, min_size 15.

| flow_threshold | cellprob 0 | -2 | -4 | -6 |
|---|---|---|---|---|
| 0.4 (default) | 51 cells | 51 | 50 | 49 |
| 1.0 | 231 | 560 | 828 | 839 |

- **Settings:** to find more cells, raise `flow_threshold` together with lowering `cellprob_threshold`.
  - The 1.0 counts were not checked by eye. Expect debris and the hemocytometer grid among them.

## Which Cellpose: 3, DINO or SAM

- **Seen:** 2026-12-03, user's measurements, RTX 3090.

| Model | Model file | Training, 10,000 images seen (100 epochs × 100) |
|---|---|---|
| Cellpose-SAM (`cpsam`) | about 1 GB | 1–2 hours |
| Cellpose DINO (`cellpose_dinovitb`) | about 300 MB | about 20 minutes |
| Cellpose 3 (`cyto3`) | about 25 MB | a few minutes |

- Model size and speed come from the starting architecture, not from the training data.
- **Cellpose 3:** try first on a single kind of cell with one look, such as the mammalian brightfield blebs. Faster, so it can train for more epochs.
- **DINO or SAM:** try when Cellpose 3 is not good enough: varied images, varied cell types, hard boundaries.
- **Training Cellpose 3:** uncheck **rescale**.

## Thin protrusions (blebs) missed

- **Seen:** 2026-12-03, AI Lab 0.1.0a22, Cellpose 3, mammalian cells (RGB brightfield, 1616×1096, `S01_cropped.tif`). Also an image.sc thread, 2024: "Challenging segmentation with Cellpose".
- **Symptom:** the model does not reproduce small sharp blebs, even on the image it was trained on.
- **Settings that help at prediction:** Cellprob Threshold **-1** and Flow Threshold **1.0**; or -2 and 2.0 for more bleb outline. Try the defaults first.
- **Causes measured** (rightmost cell with blebs, IoU against its label):
  - **Distortion during training.** Our scale 0.5–1.5, Cellpose 3's own hidden random zoom (also 0.5–1.5, `scale_range`), and elastic deformation all blur thin structure.
  - **Cells at the edge of a label box are rarely in a patch.** That cell was in 3% of patches, against 28–35% for cells in the middle.
  - **Too few steps, too low a learning rate.** Blebs are learned last.

| Training | All cells IoU | Missed pieces | Edge cell IoU |
|---|---|---|---|
| AI Lab patches as made then | 0.921 | 40 | 0.894 |
| Balanced patches, no distortion, no hidden zoom, lr 0.02, 300 epochs | 0.966 | 1 | 0.960 |

- Cellpose's flow representation itself is not the limit: masks rebuilt from true flows match the label exactly.
- **What to do in AI Lab:**
  - Several smaller label boxes, at least 256×256, around the cells, so isolated and edge cells get into patches.
  - Two augment rounds: one with Color Jitter and Elastic on, one with them off. The model sees cells as they are and heavily augmented.
  - Train a few hundred epochs.
  - Find cells that come out badly, label them carefully, add them, augment again, retrain.
- Cellpose 3's hidden zoom (`scale_range`) cannot be set from AI Lab yet. See `docs/spec/OPEN.md`.

## A second model, trained on more labels, is worse

- Adding labels should not make a model worse unless the labels conflict, such as blebs labeled on some cells and not others.
- A training set skewed toward one shape may be a minor factor.
- Check:
  - Inspect the labels closely.
  - **Show Patches**: labels should be correct and sit on the cells. Patches look contrast-stretched; that is fine.
