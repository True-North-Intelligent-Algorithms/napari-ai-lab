"""
Project open dialog + setup logic for ND AI Lab.

The dialog collects:
- Project directory
- Viewer type ("none", "stacked", "sequence")
- axes_to_collapse (e.g. "C" or empty)
- axis_types (e.g. "NYXC" or empty for auto-detect)

``apply_project_setup`` then wires everything onto an already-shown NDAILab.

Keep this module separate from nd_easy_label so the open flow can be swapped
out (different dialog, headless config, etc.) without touching the label UI.
"""

from pathlib import Path

from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
)

from ..models import ImageDataModel
from ..nd_sequence_viewer import NDSequenceViewer
from ..nd_stacked_sequence_viewer import NDStackedSequenceViewer
from ..utilities.project_settings import remember_task, task_choices


class ProjectOpenDialog(QDialog):
    """Dialog asking for project directory, viewer type, axes_to_collapse, axis_types."""

    VIEWER_TYPES = ["none", "stacked", "sequence"]

    def __init__(self, parent=None, directory: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Open Project")
        # Wide enough to read the hints in the fields and, within reason,
        # the whole project path.
        path_width = self.fontMetrics().horizontalAdvance(directory)
        self.setMinimumWidth(min(max(560, path_width + 260), 1000))

        form = QFormLayout(self)
        # Fields fill the width on every style (macOS keeps them narrow).
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        # Directory + Browse. Usually already picked; Browse changes it.
        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(directory)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(browse_btn)
        form.addRow("Project directory:", dir_row)

        # Task: only for a project with task sub-folders (spec 0010), so a
        # project without them opens exactly as before.
        self.task_label = QLabel("Task:")
        self.task_combo = QComboBox()
        self.task_combo.setToolTip(
            "The project itself, or one of its tasks: a sub-folder with its\n"
            "own labels, models and profile. Images stay in the project."
        )
        form.addRow(self.task_label, self.task_combo)
        self.dir_edit.textChanged.connect(self._refresh_tasks)
        self._refresh_tasks()

        # Viewer type
        self.viewer_combo = QComboBox()
        self.viewer_combo.addItems(self.VIEWER_TYPES)
        # A folder of images is the usual project.
        self.viewer_combo.setCurrentText("sequence")
        self.viewer_combo.setToolTip(
            "sequence: one image at a time; images may differ in size.\n"
            "stacked: all images as one stack; they must be the same size.\n"
            "none: only the first image, no Sequence Viewer."
        )
        form.addRow("Viewer type:", self.viewer_combo)

        # axes_to_collapse
        self.axes_to_collapse_edit = QLineEdit()
        self.axes_to_collapse_edit.setPlaceholderText(
            'e.g. "C" (leave blank for none)'
        )
        self.axes_to_collapse_edit.setToolTip(
            "Axes you don't label along. C for colour images, so labels\n"
            "are 2D per image. Blank for greyscale."
        )
        form.addRow("Axes to collapse:", self.axes_to_collapse_edit)

        # axis_types
        self.axis_types_edit = QLineEdit()
        self.axis_types_edit.setPlaceholderText(
            'e.g. "NYXC" (leave blank for auto)'
        )
        self.axis_types_edit.setToolTip(
            "The image's axes in order, e.g. NYXC: N images, each Y by X,\n"
            "with colour. Blank to detect them automatically."
        )
        form.addRow("Axis types:", self.axis_types_edit)

        # OK / Cancel
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _refresh_tasks(self):
        directory = self.dir_edit.text().strip()
        choices = task_choices(directory) if directory else []
        self.task_combo.clear()
        for label, folder in choices:
            self.task_combo.addItem(label, str(folder))
        self.task_label.setVisible(bool(choices))
        self.task_combo.setVisible(bool(choices))

    def _on_browse(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select Project Directory"
        )
        if directory:
            self.dir_edit.setText(directory)
        # Back on top: the folder picker can leave this behind napari.
        self.raise_()
        self.activateWindow()

    def get_values(self) -> dict:
        """Return the dialog selections as a dict."""
        directory = self.dir_edit.text().strip()
        # Not isVisible(): get_values runs after the dialog has closed.
        if self.task_combo.count() and self.task_combo.currentData():
            directory = self.task_combo.currentData()
            remember_task(directory)
        return {
            "directory": directory,
            "viewer_type": self.viewer_combo.currentText(),
            "axes_to_collapse": self.axes_to_collapse_edit.text().strip()
            or None,
            "axis_types": self.axis_types_edit.text().strip() or None,
        }


def apply_project_setup(nd_ai_lab, values: dict):
    """
    Apply the dialog values to an already-shown NDAILab widget.

    Mirrors the setup steps performed by launch_nd_ai_lab.py:
    - Create ImageDataModel for the chosen directory
    - Configure annotation / prediction IO if a stacked viewer is used
    - Attach sequence viewer (if requested)
    - Otherwise load first image and run _set_image_layer

    Args:
        nd_ai_lab: The NDAILab widget to configure.
        values: Dict from ProjectOpenDialog.get_values().
    """
    directory = values["directory"]
    if not directory:
        return

    viewer_type = values["viewer_type"]
    axes_to_collapse = values["axes_to_collapse"]
    axis_types = values["axis_types"]

    # Create model
    model = ImageDataModel(Path(directory))
    model.axis_types = axis_types

    # Stacked-viewer mode needs stacked IO + YX save granularity
    if viewer_type == "stacked":
        model.set_annotation_io_type(
            "stacked_sequence", axes_to_collapse=axes_to_collapse
        )
        model.set_prediction_io_type(
            "stacked_sequence", axes_to_collapse=axes_to_collapse
        )
        model.set_annotation_save_granularity("YX")
        model.set_prediction_save_granularity("YX")

    # Push model + axes_to_collapse into the widget
    nd_ai_lab.axes_to_collapse = axes_to_collapse
    nd_ai_lab.label_widget.axes_to_collapse = axes_to_collapse
    nd_ai_lab.augment_widget.axes_to_collapse = axes_to_collapse
    nd_ai_lab.segment_widget.axes_to_collapse = axes_to_collapse
    nd_ai_lab.set_image_data_model(model)

    # Attach sequence viewer or load first image directly
    viewer = nd_ai_lab.viewer
    if viewer_type in ("stacked", "sequence"):
        seq = (
            NDStackedSequenceViewer(viewer)
            if viewer_type == "stacked"
            else NDSequenceViewer(viewer)
        )
        viewer.window.add_dock_widget(
            seq, name="Sequence Viewer", area="bottom"
        )
        nd_ai_lab.connect_sequence_viewer(seq)
        seq.set_image_data_model(model)
    else:
        image_data = model.load_image(0)
        image_layer = viewer.add_image(
            image_data, name="Image", scale=model.get_scale()
        )
        nd_ai_lab._set_image_layer(image_layer)

    model.viewer_type = viewer_type
    nd_ai_lab.apply_mode()

    print(f"✅ Project loaded: {directory} (viewer={viewer_type})")
