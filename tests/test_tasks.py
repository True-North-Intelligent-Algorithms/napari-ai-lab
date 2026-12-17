"""Tasks (spec 0010): a task folder reads images from its project, writes to itself."""

import json

import numpy as np
from tifffile import imwrite

from napari_ai_lab.models.image_data_model import ImageDataModel


def _project(tmp_path):
    imwrite(tmp_path / "a.tif", np.zeros((16, 16), np.uint8))
    imwrite(tmp_path / "b.tif", np.zeros((16, 16), np.uint8))
    task = tmp_path / "blebs_semantic"
    task.mkdir()
    (task / "settings.json").write_text(
        json.dumps({"task": {"project": "..", "profile": "2d-semantic"}})
    )
    return task


def test_task_reads_project_images(tmp_path):
    task = _project(tmp_path)
    model = ImageDataModel(str(task))
    assert model.parent_directory == task.resolve()
    assert model.image_directory == tmp_path.resolve()
    assert [p.name for p in model.get_image_paths()] == ["a.tif", "b.tif"]
    assert model.get_predictions_directory().parent == task.resolve()


def test_root_unchanged(tmp_path):
    _project(tmp_path)
    # A root may record its own task section (its profile), with no project.
    (tmp_path / "settings.json").write_text(
        json.dumps({"task": {"profile": "2d-instance"}})
    )
    model = ImageDataModel(str(tmp_path))
    assert (
        model.parent_directory == model.image_directory == tmp_path.resolve()
    )
    assert len(model.get_image_paths()) == 2


def test_create_task(tmp_path):
    import pytest

    from napari_ai_lab.apps.new_task import create_task

    imwrite(tmp_path / "a.tif", np.zeros((16, 16), np.uint8))
    task = create_task(tmp_path, "blebs_semantic", "2d-semantic")
    settings = json.loads((task / "settings.json").read_text())
    assert settings["task"] == {"project": "..", "profile": "2d-semantic"}
    assert [p.name for p in ImageDataModel(str(task)).get_image_paths()] == [
        "a.tif"
    ]
    for bad in ("blebs_semantic", "models", "a b", "../x", ""):
        with pytest.raises(ValueError):
            create_task(tmp_path, bad, "2d-semantic")


def test_task_images(tmp_path):
    task = _project(tmp_path)
    settings = json.loads((task / "settings.json").read_text())
    settings["task"]["images"] = ["b.tif"]
    (task / "settings.json").write_text(json.dumps(settings))
    names = [p.name for p in ImageDataModel(str(task)).get_image_paths()]
    assert names == ["b.tif"]


def test_folder_profile(tmp_path):
    from napari_ai_lab.utilities.project_settings import (
        folder_profile,
        record_profile,
        recorded_profile,
    )

    task = _project(tmp_path)
    assert folder_profile(task) == "2d-semantic"
    # Images only: nothing to go on.
    assert folder_profile(tmp_path) is None
    # Legacy root with labels: instance, whatever the task under it is.
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "a.tif").write_bytes(b"x")
    assert folder_profile(tmp_path) == "2d-instance"
    # Boxes win: a detect project may also hold an empty annotations folder.
    (tmp_path / "box_annotations").mkdir()
    (tmp_path / "box_annotations" / "a.txt").write_text("0 0.5 0.5 0.1 0.1")
    assert folder_profile(tmp_path) == "2d-detect"
    # Recorded once, never changed; "all" never recorded.
    record_profile(tmp_path, "all")
    assert recorded_profile(tmp_path) is None
    record_profile(tmp_path, "2d-instance")
    record_profile(tmp_path, "2d-semantic")
    assert recorded_profile(tmp_path) == "2d-instance"
    assert folder_profile(tmp_path) == "2d-instance"


def test_task_choices(tmp_path):
    from napari_ai_lab.utilities.project_settings import (
        find_tasks,
        remember_task,
        task_choices,
    )

    # No tasks: no choices, so the project opens as before.
    imwrite(tmp_path / "a.tif", np.zeros((16, 16), np.uint8))
    (tmp_path / "annotations").mkdir()
    assert task_choices(tmp_path) == []

    task = _project(tmp_path)
    assert find_tasks(tmp_path) == [task]
    # A task has no tasks of its own.
    assert task_choices(task) == []
    choices = task_choices(tmp_path)
    assert [f for _, f in choices] == [tmp_path, task]
    assert "2d-semantic" in choices[1][0]
    # Last used first.
    remember_task(task)
    assert [f for _, f in task_choices(tmp_path)] == [task, tmp_path]
    remember_task(tmp_path)
    assert [f for _, f in task_choices(tmp_path)] == [tmp_path, task]


def test_open_dialog_task_row(qtbot, tmp_path):
    from napari_ai_lab.apps.project_open_setup import ProjectOpenDialog

    imwrite(tmp_path / "a.tif", np.zeros((16, 16), np.uint8))
    plain = ProjectOpenDialog(directory=str(tmp_path))
    qtbot.addWidget(plain)
    assert plain.task_combo.count() == 0
    assert plain.get_values()["directory"] == str(tmp_path)

    task = _project(tmp_path)
    dialog = ProjectOpenDialog(directory=str(tmp_path))
    qtbot.addWidget(dialog)
    assert dialog.task_combo.count() == 2
    dialog.task_combo.setCurrentIndex(1)
    assert dialog.get_values()["directory"] == str(task)


def test_convert_easy_augment(tmp_path):
    from napari_ai_lab.utilities.legacy_project import (
        convert_easy_augment,
        guess_profile,
        is_easy_augment_project,
    )
    from napari_ai_lab.utilities.project_settings import (
        record_profile,
        remember_task,
        task_choices,
    )

    imwrite(tmp_path / "image_000.tif", np.zeros((16, 16), np.uint16))
    (tmp_path / "annotations" / "class_0").mkdir(parents=True)
    labels = np.zeros((16, 16), np.uint16)
    labels[2:5, 2:5] = 3
    imwrite(tmp_path / "annotations" / "class_0" / "image_000.tif", labels)
    (tmp_path / "labels").mkdir()
    csv = "file_name,xstart,ystart,xend,yend\nimage_000.tif,0,0,16,16\n"
    (tmp_path / "labels" / "training_labels.csv").write_text(csv)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

    assert is_easy_augment_project(tmp_path)
    assert guess_profile(tmp_path) == "2d-semantic"
    task = convert_easy_augment(tmp_path, "ai_lab", "2d-semantic")
    boxes = (task / "labels" / "boxes.csv").read_text().splitlines()
    assert boxes == [
        "file_name,xstart,ystart,xend,yend,split",
        "image_000.tif,0,0,16,16,train",
    ]
    assert (task / "annotations" / "class_0" / "image_000.tif").is_file()
    # The old root is offered no more; the task is the only choice.
    assert [f for _, f in task_choices(tmp_path)] == [task]
    # Nothing is written in the old root.
    record_profile(tmp_path, "2d-semantic")
    remember_task(task)
    after = sorted(
        p.relative_to(tmp_path)
        for p in tmp_path.rglob("*")
        if task not in p.parents and p != task
    )
    assert after == before
