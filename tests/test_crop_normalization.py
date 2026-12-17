"""Patches are normalized with the whole image's percentiles, as at prediction."""

import numpy as np
from tifffile import imwrite

from napari_ai_lab.models.image_data_model import (
    ImageDataModel,
    read_crop_normalization,
)
from napari_ai_lab.utilities.dl_util import gray_percentiles


def test_crop_records_whole_image_percentiles(tmp_path):
    rng = np.random.default_rng(0)
    # Bright background, dark cells in one corner only: the box's percentiles
    # differ from the whole image's.
    image = rng.normal(210, 3, (200, 200, 3)).clip(0, 255).astype(np.uint8)
    image[:60, :60] = 120
    imwrite(tmp_path / "a.tif", image)
    model = ImageDataModel(str(tmp_path))
    model.axis_types = "YXC"
    box = np.array([[0, 0], [0, 80], [80, 80], [80, 0]], float)
    labels = model.crop_and_save_label_patches(
        [box], image, np.ones((200, 200), np.uint16), 0
    )
    norm = read_crop_normalization(labels)
    ((low, high),) = norm.values()
    whole = gray_percentiles(image)
    box_only = gray_percentiles(image[:80, :80])
    assert np.allclose((low, high), whole)
    assert not np.allclose(whole, box_only)
