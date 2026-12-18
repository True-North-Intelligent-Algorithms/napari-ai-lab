"""A project remembers its settings in settings.json -- design 0007."""

import json

import pytest

from napari_ai_lab.utilities.project_settings import ProjectSettings


def test_settings_round_trip_by_section(tmp_path):
    settings = ProjectSettings(tmp_path)
    assert settings.read() == {}  # no file yet
    settings.set("AlbumentationsAugmenter", "brightness_limit", 0.2)
    settings.set("Augment", "patch_size_xy", 256)
    assert json.loads((tmp_path / "settings.json").read_text()) == {
        "AlbumentationsAugmenter": {"brightness_limit": 0.2},
        "Augment": {"patch_size_xy": 256},
    }
    assert settings.section("Augment") == {"patch_size_xy": 256}


def test_a_broken_file_or_a_gone_field_is_ignored(tmp_path):
    pytest.importorskip("albumentations")
    from napari_ai_lab.Augmenters import AlbumentationsAugmenter

    (tmp_path / "settings.json").write_text("{not json")
    settings = ProjectSettings(tmp_path)
    assert settings.read() == {}

    settings.set(
        "AlbumentationsAugmenter", "size_factor", 2.0
    )  # renamed long ago
    settings.set("AlbumentationsAugmenter", "do_elastic", True)
    augmenter = AlbumentationsAugmenter()
    settings.apply(augmenter)
    assert augmenter.do_elastic is True
    assert not hasattr(augmenter, "size_factor")


def test_a_form_saves_changes_and_a_new_session_gets_them_back(
    tmp_path, qtbot
):
    pytest.importorskip("albumentations")
    from napari_ai_lab.Augmenters import AlbumentationsAugmenter
    from napari_ai_lab.widgets.nd_operation_widget import NDOperationWidget

    settings = ProjectSettings(tmp_path)

    def session():
        form = NDOperationWidget(param_type_to_parse="augmentation")
        qtbot.addWidget(form)
        form.settings = lambda: settings
        form.set_nd_operation(AlbumentationsAugmenter())
        return form

    form = session()
    assert not (tmp_path / "settings.json").exists()  # building writes nothing
    form.parameter_widgets["do_color_jitter"].setChecked(True)
    form.set_parameter("brightness_limit", 0.15)
    assert settings.section("AlbumentationsAugmenter") == {
        "do_color_jitter": True,
        "brightness_limit": 0.15,
    }

    form = session()  # a restart: fresh augmenter, fresh form
    assert form.nd_operation.do_color_jitter is True
    assert form.parameter_widgets["do_color_jitter"].isChecked()
    box = form.parameter_widgets["brightness_limit"]
    assert (
        getattr(box, "spinbox", box).value() == 0.15
    )  # with a slider, a container
    assert form.parameter_widgets["hue_limit"].isEnabled()


def test_the_augment_tab_remembers_its_patch_size(tmp_path, qtbot):
    pytest.importorskip("albumentations")
    import napari

    from napari_ai_lab.apps.nd_easy_augment import NDEasyAugment
    from napari_ai_lab.Augmenters import AlbumentationsAugmenter
    from napari_ai_lab.models.image_data_model import ImageDataModel

    AlbumentationsAugmenter.register()
    viewer = napari.Viewer(show=False)
    try:
        app = NDEasyAugment(viewer, ImageDataModel(str(tmp_path)))
        app.patch_size_xy_spinbox.setValue(256)
        app.augmenter_combo.setCurrentText("AlbumentationsAugmenter")
        app.augmentation_form.set_parameter("normalization_jitter", 0.0)

        # A restart, with the project given after construction this time.
        again = NDEasyAugment(viewer)
        again.set_image_data_model(ImageDataModel(str(tmp_path)))
        again.augmenter_combo.setCurrentText("AlbumentationsAugmenter")
        assert again.patch_size_xy_spinbox.value() == 256
        assert again.augmenter.normalization_jitter == 0.0
        form = again.augmentation_form.parameter_widgets
        box = form["normalization_jitter"]
        assert getattr(box, "spinbox", box).value() == 0.0  # may have a slider
    finally:
        viewer.close()
