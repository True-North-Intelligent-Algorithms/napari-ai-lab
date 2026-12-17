"""New task inside AI Lab (spec 0010): a sub-folder of the project with its own
annotations, patches and models. Images stay in the project."""

import json
import re
from pathlib import Path

from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
)

from ..utilities.project_settings import FILENAME
from .profiles import list_profiles

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
# Folders AI Lab writes in a project: a task cannot take their names.
RESERVED = {
    "annotations",
    "box_predictions",
    "embeddings",
    "labels",
    "labels3d",
    "masks",
    "models",
    "patches",
    "predictions",
    "results",
}


def task_profiles() -> list[str]:
    """Profiles a task can have: all but the developer's "all"."""
    return [p for p in list_profiles() if p != "all"]


def create_task(project, name: str, profile: str) -> Path:
    """Make ``<project>/<name>/settings.json``; ValueError says what is wrong."""
    name = name.strip()
    if not _NAME.match(name):
        raise ValueError("Use letters, digits, _ and - only.")
    if name.lower() in RESERVED:
        raise ValueError(f"'{name}' is a folder AI Lab already uses.")
    task = Path(project) / name
    if task.exists():
        raise ValueError(f"{task} already exists.")
    task.mkdir()
    settings = {"task": {"project": "..", "profile": profile}}
    (task / FILENAME).write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    return task


class NewTaskDialog(QDialog):
    """Name and profile; OK creates the task folder (``self.task``)."""

    def __init__(self, parent, project, profile: str):
        super().__init__(parent)
        self.setWindowTitle("New task")
        self.project = Path(project)
        self.task = None

        form = QFormLayout(self)
        form.addRow("Project:", QLabel(str(self.project)))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. blebs_semantic")
        form.addRow("Name:", self.name_edit)
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(task_profiles())
        if profile in task_profiles():
            self.profile_combo.setCurrentText(profile)
        form.addRow("Profile:", self.profile_combo)
        form.addRow(
            QLabel(
                "A sub-folder of the project with its own labels, patches "
                "and models.\nImages stay in the project."
            )
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @property
    def profile(self) -> str:
        return self.profile_combo.currentText()

    def _on_ok(self):
        try:
            self.task = create_task(
                self.project, self.name_edit.text(), self.profile
            )
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "New task", str(e))
            return
        self.accept()


def _remove_docks(viewer, ai_lab=None):
    """Remove the Sequence Viewer docks, and the dock holding *ai_lab*."""
    docks = getattr(viewer.window, "_dock_widgets", {})
    for name, dock in list(docks.items()):
        if name.startswith("Sequence Viewer") or (
            ai_lab is not None and dock.isAncestorOf(ai_lab)
        ):
            viewer.window.remove_dock_widget(dock)


def open_task(ai_lab, task, profile: str):
    """Open *task* with the settings the current project was opened with."""
    model = ai_lab.image_data_model
    values = {
        "directory": str(task),
        "viewer_type": getattr(model, "viewer_type", None) or "sequence",
        "axes_to_collapse": ai_lab.axes_to_collapse,
        "axis_types": getattr(model, "axis_types", None),
    }
    from ..utilities.project_settings import remember_task

    remember_task(task)
    return open_folder(ai_lab, values, profile)


def open_folder(ai_lab, values: dict, profile: str):
    """Open a project or task (*values* as ProjectOpenDialog gives them): in
    place for the same profile, else AI Lab is built again with *profile*."""
    from .project_open_setup import apply_project_setup

    if ai_lab.unsaved:
        ai_lab.label_widget._on_save_project()
        ai_lab.unsaved = False
    viewer = ai_lab.viewer

    if profile == ai_lab.profile.name:
        _remove_docks(viewer)
        apply_project_setup(ai_lab, values)
        return ai_lab

    from .nd_ai_lab_launcher import launch_nd_ai_lab

    _remove_docks(viewer, ai_lab)
    viewer.layers.clear()
    widget, _, _ = launch_nd_ai_lab(
        viewer,
        values["directory"],
        viewer_type=values["viewer_type"],
        axes_to_collapse=values["axes_to_collapse"],
        axis_types=values["axis_types"],
        profile=profile,
    )
    widget.follow_folder_profile = ai_lab.follow_folder_profile
    return widget


class ConvertLegacyDialog(NewTaskDialog):
    """New task, made from an old Easy Augment project (its labels copied)."""

    def __init__(self, parent, project, profile: str):
        super().__init__(parent, project, profile)
        self.setWindowTitle("Old Easy Augment project")
        self.name_edit.setText("ai_lab")
        self.layout().insertRow(
            0,
            QLabel(
                "AI Lab detected an old Easy Augment project.\n"
                "Its labels are copied into a task (a sub-folder). "
                "The old files are not changed."
            ),
        )

    def _on_ok(self):
        from ..utilities.legacy_project import convert_easy_augment

        try:
            self.task = convert_easy_augment(
                self.project, self.name_edit.text(), self.profile
            )
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Old Easy Augment project", str(e))
            return
        self.accept()


def resolve_legacy(parent, folder) -> str | None:
    """The folder to open: *folder*, or for an old Easy Augment project with
    no task yet, the task made from it. None when cancelled."""
    from ..utilities.legacy_project import (
        guess_profile,
        is_easy_augment_project,
    )
    from ..utilities.project_settings import find_tasks, image_directory_of

    folder = Path(folder)
    if image_directory_of(folder) != folder.resolve():
        return str(folder)  # already a task
    if not is_easy_augment_project(folder) or find_tasks(folder):
        return str(folder)
    dialog = ConvertLegacyDialog(parent, folder, guess_profile(folder))
    if dialog.exec_() != ConvertLegacyDialog.Accepted:
        return None
    return str(dialog.task)
