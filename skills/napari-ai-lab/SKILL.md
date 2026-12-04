---
name: napari-ai-lab
description: Help someone use napari AI Lab (napari-ai-lab) to annotate, augment, train and segment microscopy images in napari with Cellpose, StarDist, SAM and YOLO. Use when the user mentions AI Lab or napari-ai-lab, points at an AI Lab project folder (annotations/, patches/, models/, settings.json), or asks why patches, training or predictions look wrong.
---

# napari AI Lab

## A project folder

- Images at the top level, plus:
  - `annotations/`: labels and boxes drawn by hand
  - `patches/patches_axis_<axes>/input0/` (images), `ground_truth0/` (labels), `info.json`
  - `models/`: trained models
  - `predictions/`, `box_predictions/<source>/`
  - `settings.json`: the settings the project remembers

## Settings the project remembers

- `settings.json`: one section per augmenter or segmenter class, such as `AlbumentationsAugmenter`, plus `Augment` for patch size, Z patch size and number of patches.
- Only values someone changed are written. Delete a key to go back to the default.
- An edit made while AI Lab is open shows up after switching augmenter or segmenter, or after reopening the project.

## Check the patches

- Run `python scripts/patch_stats.py <project>/patches/patches_axis_<axes>/input0`.
- It counts patches that are more than 25% pure white or pure black.
- 1 or 2 out of 200 is fine. If there are more, see [augmentation](reference/augmentation.md).

## Observations

- [Workflow](reference/workflow.md): label, box, save, augment, train; pitfalls: no label boxes, boxes smaller than patches, new labels with old patches.
- [Augmentation](reference/augmentation.md): brightfield patches all white or black; patches paired with wrong masks; normalization changed in 0.1.0a22.
- [Cellpose](reference/cellpose.md): which Cellpose (3, DINO, SAM), sizes and training times; thin protrusions missed; thresholds; a worse second model.
- [Updating](reference/updating.md): update from the napari GUI, by version.

## Adding to this skill

- One heading per observation, in the reference file for its topic.
- Include the numbers, the image they were measured on, and the AI Lab version.
