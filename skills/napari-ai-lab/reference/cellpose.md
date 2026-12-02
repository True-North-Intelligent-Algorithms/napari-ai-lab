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
