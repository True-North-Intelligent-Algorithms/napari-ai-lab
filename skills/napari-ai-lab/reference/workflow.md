# Workflow: label, augment, train, predict

Checked against AI Lab 0.1.0a22, 2D Instance profile.

## Steps

1. **Label:** draw labels on the image.
2. **Draw label boxes** (the `Label box` layer) around the labelled cells.
3. **Save** the project. This writes each label box as a crop to `labels/input0/` (image) and `labels/truth0/` (labels).
4. **Augment:** makes patches from the saved crops only, Number of Patches per crop.
5. **Show Patches:** check labels sit on the cells.
6. **Train**, then **predict** on the image and look at what comes out badly.
7. Fix or add labels, then repeat from 2: **save, augment again, train again.**

## Pitfall: no label boxes

- Patches come only from label boxes. Labels outside every box are not used.
- No label boxes: no crops, nothing to augment.
- Check: `labels/input0/` has one file per label box.

## Pitfall: label box smaller than the patch size

- A crop cannot be bigger than its box, so a 128-pixel box with 256 patches is cut at 128 at most and resized up to 256: cells come out at least 2× larger than in the image, whatever Min/Max Scale say.
- A long thin box is limited by its short side.
- Only a log line says so ("scale: this image is only …px").
- Make boxes at least the patch size, 256×256 by default.

## Pitfall: each box gets the same number of patches

- Number of Patches is per box, not per image. One big box and one small box get the same number.
- Use this: several smaller boxes around isolated cells and cells at the edge get them into enough patches. A cell at the edge of one large box was in 3% of its patches, against 28–35% for cells in the middle (mammalian cells, 2026-12-03).

## Pitfall: new labels, old patches

- Training reads `patches/`, not the labels. New or corrected labels change nothing until you save and augment again.
- Augment asks to save first if there are unsaved changes.
- From the release after 0.1.0a22, Train asks before training if labels are unsaved or changed since the patches were made. Patch sets made earlier are not checked.
- After updating AI Lab, also delete and redo augmentations if patch making changed, as in 0.1.0a22 (see [augmentation](augmentation.md)).
- Check: the newest file in `labels/truth0/` should be older than the patches in `patches/<set>/ground_truth0/`.

## Pitfall: patches from several augment runs

- Augmenting again adds patches to the set; earlier ones stay until **Delete augmentations**.
- Wanted for two rounds (jitter and elastic on, then off). Not wanted when the labels changed: old patches still hold the old labels.
