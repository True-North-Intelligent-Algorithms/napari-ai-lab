"""Train warns when the label crops changed after the patches were made."""

import json

import numpy as np
from tifffile import imwrite

from napari_ai_lab.models.image_data_model import ImageDataModel


def _crops(labels_dir, value):
    for sub in ("input0", "truth0"):
        (labels_dir / sub).mkdir(parents=True, exist_ok=True)
        imwrite(
            labels_dir / sub / "a_00000.tif", np.full((8, 8), value, np.uint16)
        )


def test_patches_out_of_date(tmp_path):
    model = ImageDataModel(str(tmp_path))
    labels = tmp_path / "labels"
    patches = tmp_path / "patches" / "patches_axis_yx"
    patches.mkdir(parents=True)
    (patches / "info.json").write_text(json.dumps({"axes": "YX"}))

    # No fingerprint recorded: unknown, not out of date.
    assert model.patches_out_of_date(patches) is None

    _crops(labels, 1)
    model._record_collection(patches, labels)
    assert model.patches_out_of_date(patches) is False

    # Save rewrites the same pixels: still current.
    _crops(labels, 1)
    assert model.patches_out_of_date(patches) is False

    _crops(labels, 2)
    assert model.patches_out_of_date(patches) is True
