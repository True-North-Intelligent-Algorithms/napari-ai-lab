"""AlbumentationsAugmenter: elastic deformation, and a form that shows
each setting under the checkbox it belongs to."""

import numpy as np
import pytest

pytest.importorskip("albumentations")

from napari_ai_lab.Augmenters import AlbumentationsAugmenter  # noqa: E402

SIZE = 128


def _only_elastic(**kw):
    return AlbumentationsAugmenter(
        do_vertical_flip=False,
        do_horizontal_flip=False,
        do_random_rotate90=False,
        do_random_sized_crop=False,
        do_random_brightness_contrast=False,
        do_elastic=True,
        **kw,
    )


@pytest.fixture
def always(monkeypatch):
    """Elastic on every patch rather than half of them."""

    def force(augmenter):
        made = augmenter._elastic

        def every_time():
            t = made()
            t.p = 1.0
            return t

        monkeypatch.setattr(augmenter, "_elastic", every_time)
        return augmenter

    return force


def test_elastic_moves_pixels_about_the_distance_asked():
    # An x ramp is its own x coordinate, so out - in is how far it moved.
    ramp = np.tile(np.arange(SIZE, dtype=np.float32), (SIZE, 1))
    for distance, smoothness in ((3.0, 10.0), (6.0, 5.0)):
        t = _only_elastic(
            elastic_distance=distance, elastic_smoothness=smoothness
        )._elastic()
        t.p = 1.0
        moved = []
        for _ in range(10):
            out = t(image=ramp)["image"]
            inner = np.s_[20:-20, 20:-20]  # mirrored edges fold the ramp
            moved.append(np.sqrt(np.mean((out - ramp)[inner] ** 2)))
        assert np.mean(moved) == pytest.approx(distance, rel=0.25)


def test_elastic_keeps_labels_labels_and_3d_slices_together(always):
    augmenter = always(_only_elastic(elastic_distance=4.0))
    mask = np.zeros((SIZE, SIZE), np.uint16)
    mask[30:60, 30:60], mask[70:100, 50:90] = 3, 7
    image = (mask * 20).astype(np.float32)

    out_im, out_mask = augmenter.augment(image, mask, (SIZE, SIZE))
    assert set(np.unique(out_mask)) <= {0, 3, 7}  # no blended label ids
    assert not np.array_equal(out_mask, mask)  # it did move

    # A stack of identical slices stays identical: one warp for all.
    stack_im, stack_mask = np.stack([image] * 4), np.stack([mask] * 4)
    out_im, out_mask = augmenter.augment(stack_im, stack_mask, (4, SIZE, SIZE))
    assert all(np.array_equal(out_mask[0], m) for m in out_mask)
    assert all(np.allclose(out_im[0], s) for s in out_im)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float64])
def test_elastic_takes_any_image_type(always, dtype):
    augmenter = always(_only_elastic())
    image = np.random.default_rng(0).integers(0, 200, (SIZE, SIZE))
    mask = np.zeros((SIZE, SIZE), np.uint16)
    mask[40:80, 40:80] = 1
    out_im, _ = augmenter.augment(image.astype(dtype), mask, (SIZE, SIZE))
    assert out_im.shape == (SIZE, SIZE)


def test_elastic_moves_boxes_with_the_image(always):
    augmenter = always(_only_elastic(elastic_distance=4.0))
    image = np.zeros((SIZE, SIZE), np.float32)
    image[40:80, 40:80] = 1
    boxes = np.array([[0.47, 0.47, 0.31, 0.31]])  # centre x, y, w, h
    _, out_boxes, out_classes = augmenter.augment_boxes(
        image, boxes, [0], (SIZE, SIZE)
    )
    assert list(out_classes) == [0]
    assert np.all((out_boxes >= 0) & (out_boxes <= 1))
    assert np.allclose(out_boxes, boxes, atol=0.1)


def test_normalization_jitter_moves_the_ends_by_a_fraction_of_the_range(
    monkeypatch,
):
    import napari_ai_lab.Augmenters.augmenter_base as base

    augmenter = AlbumentationsAugmenter(normalization_jitter=0.1, seed=0)
    assert augmenter.normalization_jitter == 0.1  # not reset by the base
    # A brightfield range: 188-237 of 255. Times 0.2-5, as it was, it
    # turned half the patches white or black.
    augmenter.global_norm_low, augmenter.global_norm_high = 188.0, 237.0
    ends = []
    monkeypatch.setattr(
        base,
        "normalize_intensity",
        lambda im, lo, hi, clip=True: ends.append((lo, hi)),
    )
    for _ in range(500):
        augmenter.normalize_image(np.zeros((4, 4)), use_global_stats=True)
    lows, highs = np.array(ends).T
    assert np.all(np.abs(lows - 188) <= 4.9 + 1e-9)
    assert np.all(np.abs(highs - 237) <= 4.9 + 1e-9)
    assert np.ptp(lows) > 4 and np.ptp(highs) > 4  # it does jitter


def test_settings_sit_under_their_checkbox_greyed_out_while_it_is_off(qtbot):
    from napari_ai_lab.widgets.nd_operation_widget import NDOperationWidget

    form = NDOperationWidget(
        AlbumentationsAugmenter(), param_type_to_parse="augmentation"
    )
    qtbot.addWidget(form)
    names = list(form.parameter_widgets)
    for box, settings in (
        ("do_color_jitter", ["hue_limit", "saturation_limit"]),
        ("do_elastic", ["elastic_distance", "elastic_smoothness"]),
        ("do_random_sized_crop", ["min_scale", "max_scale"]),
    ):
        at = names.index(box)
        assert names[at + 1 : at + 1 + len(settings)] == settings

    widgets = form.parameter_widgets
    hue = widgets["hue_limit"]
    assert not hue.isEnabled()  # colour jitter is off by default
    assert not form.form_layout.labelForField(hue).isEnabled()
    widgets["do_color_jitter"].setChecked(True)
    assert hue.isEnabled()
    assert form.form_layout.labelForField(hue).isEnabled()

    # Normalize off greys out what is under it, all the way down.
    assert widgets["normalization_jitter"].isEnabled()
    widgets["normalize"].setChecked(False)
    assert not widgets["use_global_stats"].isEnabled()
    assert not widgets["normalization_jitter"].isEnabled()
