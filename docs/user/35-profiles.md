# Profiles

- Profiles are used to show tools for a specific task, for example instance
  segmentation, semantic segmentation, or bounding box detection (YOLO).
- You choose a profile when you start AI Lab, from the menu or with
  `--profile`. See [Launch](30-launch.md).
- A project remembers its profile. Open it from another profile's menu entry
  and AI Lab asks to switch to the project's own.
- The **AI Lab** menu entry has no profile of its own: it uses the project's,
  and asks for one for a new project.

## 2D Instance

- Profile `2d-instance`. Menu: **2D Instance AI Lab**.
- Each object gets its own label: 1, 2, 3, ...
- Segmenters: Cellpose 4 (Cellpose-SAM), Cellpose 3, StarDist, micro-sam,
  CellCast
- Interactive: Otsu2D, SAM3D
- See [2D Instance](instance/10-segment.md).

## 2D Semantic

- Profile `2d-semantic`. Menu: **2D Semantic AI Lab**.
- Each pixel gets a class: 1 background, 2 and up your classes, 0 not labelled.
- Segmenter: MONAI UNet
- Interactive: Otsu2D

## 2D Detect

- Profile `2d-detect`. Menu: **2D Detect AI Lab**.
- Boxes, not labels. The boxes you draw are the annotations.
- Detectors: FastSAM, YOLO, object-aware YOLO, micro-sam + YOLO
- Augmenter: random-zoom crops around the boxes
- See [2D Detect](detect/index.md).
