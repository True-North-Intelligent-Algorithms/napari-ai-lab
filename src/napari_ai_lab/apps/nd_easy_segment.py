"""
Unified ND Easy Segmentation Widget.

This module provides a unified interface for both interactive (point/shape-based)
and automatic (full plane/volume) segmentation workflows.
"""

import contextlib
import os
import re

import napari
import numpy as np
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..models import ImageDataModel
from ..utilities import QtProgressLogger
from ..utilities.processor_thread import BuildRelay, CallThread
from ..utilities.slice_processor import (
    SliceProcessor,
)
from ..utilities.training_thread import TrainingThread
from ..utility import get_current_slice_indices
from ..widgets import NDOperationWidget
from ..widgets.train_dialog import TrainDialog
from .base_nd_app import BaseNDApp
from .profiles import box_predictions_name


def _show_error(parent, title, summary, details):
    """An error box whose text can be copied: selected with the mouse, or
    all of it with the Copy button.

    Shows *summary* and the error's last line -- a traceback's own summary,
    e.g. "ZeroDivisionError: float division by zero" -- with the whole of
    *details* under Show Details.
    """
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    details = str(details).strip()
    last = details.splitlines()[-1] if details else ""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Critical)
    box.setWindowTitle(title)
    box.setText(f"{summary}:\n\n{last}" if last else summary)
    box.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if details and details != last:
        box.setDetailedText(details)
    copy = box.addButton("Copy", QMessageBox.ActionRole)
    # Copies and leaves the box open: a box button would close it.
    copy.clicked.disconnect()
    copy.clicked.connect(
        lambda: QApplication.clipboard().setText(f"{summary}\n\n{details}")
    )
    box.addButton(QMessageBox.Ok)
    box.exec_()


def _can_train(segmenter_class) -> bool:
    """Whether a segmenter class trains: what the Train tab lists."""
    return callable(getattr(segmenter_class, "train", None))


class _TrainingTab(QWidget):
    """The Train tab's page: tells *on_show* each time it is shown."""

    def __init__(self, on_show):
        super().__init__()
        self._on_show = on_show

    def showEvent(self, event):
        super().showEvent(event)
        self._on_show()


class NDEasySegment(BaseNDApp):
    """
    Unified segmentation widget supporting both interactive and automatic modes.

    Modes:
    - Interactive Mode: Point/shape-based segmentation (like nd_easy_label)
    - Automatic Mode: Full plane/volume segmentation (like nd_easy_segment)
    """

    def __init__(
        self,
        viewer: "napari.viewer.Viewer",
        image_data_model: ImageDataModel = None,
        embedded: bool = False,
        training_widget_mode: str = "embedded",
        axes_to_collapse: str | list[str] | None = None,
    ):
        """
        Initialize NDEasySegment widget.

        Args:
            viewer: The napari viewer instance
            image_data_model: Optional ImageDataModel instance
            embedded: Whether running in embedded mode (no directory button)
            training_widget_mode: How to handle training UI
                - "dialog": Show popup dialog for training parameters (classic)
                - "embedded": Use training parameters from embedded training form (default)
            axes_to_collapse: Axis names to collapse when loading/saving annotations/predictions
        """
        super().__init__(viewer, image_data_model)
        self.embedded = embedded
        self.training_widget_mode = training_widget_mode
        # Asked before training, with the patch folder; NDAILab checks it is current.
        self.before_train = lambda patch_path: True
        self.axes_to_collapse = axes_to_collapse
        # Shapes layers of detected boxes, keyed by layer name. Not saved yet.
        self.box_predictions_layers = {}

        # Models this session has trained. Training into one of them again is
        # the tuning loop -- label a bit more, train a bit more -- and needs
        # neither a warning nor another archived copy. Training over one the
        # session did not make is what destroys work nothing can rebuild.
        self._models_trained_this_session = set()

        # Create Qt progress logger for training tab
        self.progress_logger = QtProgressLogger()

        # Setup UI
        self._setup_ui()

    def _setup_ui(self):
        """Setup the unified user interface."""
        main_layout = QVBoxLayout(self)

        # === Mode Selection Group ===
        self.mode_group = QGroupBox("Segmentation Mode")
        mode_layout = QHBoxLayout(self.mode_group)

        self.interactive_mode_btn = QRadioButton("Interactive (Points/Shapes)")
        self.automatic_mode_btn = QRadioButton("Automatic (Full Image)")
        # Embedded, the label panel owns interactive segmentation, so two
        # interactive segmenter UIs would sit in the same dock.  This panel is
        # automatic-only there and the choice is not offered.
        if self.embedded:
            self.automatic_mode_btn.setChecked(True)
        else:
            self.interactive_mode_btn.setChecked(True)

        self.interactive_mode_btn.toggled.connect(self._on_mode_changed)
        self.automatic_mode_btn.toggled.connect(self._on_mode_changed)

        mode_layout.addWidget(self.interactive_mode_btn)
        mode_layout.addWidget(self.automatic_mode_btn)
        self.mode_group.setVisible(not self.embedded)
        main_layout.addWidget(self.mode_group)

        # === Common Controls ===
        # Directory selection (only in standalone mode)
        if not self.embedded:
            self.dir_btn = QPushButton("Open Image Directory")
            self.dir_btn.clicked.connect(self._on_open_directory)
            main_layout.addWidget(self.dir_btn)

        # Segmenter selection
        self.segmenter_label = QLabel("Segmenter:")
        main_layout.addWidget(self.segmenter_label)

        self.segmenter_combo = QComboBox()
        self.segmenter_combo.currentTextChanged.connect(
            self._on_segmenter_changed
        )
        main_layout.addWidget(self.segmenter_combo)

        self.save_slice_wise_cb = QCheckBox("Save slice-wise predictions")
        self.save_slice_wise_cb.setChecked(True)
        main_layout.addWidget(self.save_slice_wise_cb)

        # Parameter form widget (from base)
        main_layout.addWidget(self._create_segmenter_parameter_form())

        # === Mode-Specific Controls ===
        # Automatic mode controls
        self.auto_controls_group = QGroupBox("Automatic Segmentation")
        auto_layout = QVBoxLayout(self.auto_controls_group)

        self.segment_current_btn = QPushButton("Segment Current Image")
        self.segment_current_btn.clicked.connect(self._on_segment_current)
        auto_layout.addWidget(self.segment_current_btn)

        self.segment_all_btn = QPushButton("Segment Range")
        self.segment_all_btn.clicked.connect(self._on_segment_range)
        auto_layout.addWidget(self.segment_all_btn)

        self.segment_sequence_btn = QPushButton("Process Sequence")
        self.segment_sequence_btn.clicked.connect(self._on_segment_sequence)
        auto_layout.addWidget(self.segment_sequence_btn)

        # Start/end slice spinboxes for the range
        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("Segment Range, first slice:"))
        self.start_slice_spin = QSpinBox()
        self.start_slice_spin.setMinimum(0)
        self.start_slice_spin.setMaximum(0)
        self.start_slice_spin.setValue(0)
        range_row.addWidget(self.start_slice_spin)
        range_row.addWidget(QLabel("last:"))
        self.end_slice_spin = QSpinBox()
        self.end_slice_spin.setMinimum(0)
        self.end_slice_spin.setMaximum(0)
        self.end_slice_spin.setValue(0)
        range_row.addWidget(self.end_slice_spin)
        self.range_widget = QWidget()
        self.range_widget.setLayout(range_row)
        range_row.setContentsMargins(0, 0, 0, 0)
        auto_layout.addWidget(self.range_widget)

        # === ROI segmentation ===
        # The ROI comes from one of the box layers shared with the rest of
        # the app (Label box / 3D Bounding Box) — created elsewhere
        # (NDEasyLabel or the parent NDAILab wires them in).
        self._segment_roi_viewer = None

        roi_source_row = QHBoxLayout()
        self.roi_source_label = QLabel("ROI source:")
        roi_source_row.addWidget(self.roi_source_label)
        self.roi_source_combo = QComboBox()
        self.roi_source_combo.addItems(["Label Box", "3D Bounding Box"])
        roi_source_row.addWidget(self.roi_source_combo)
        auto_layout.addLayout(roi_source_row)

        self.show_roi_in_new_viewer_cb = QCheckBox(
            "Show ROI segmentation in new napari viewer"
        )
        auto_layout.addWidget(self.show_roi_in_new_viewer_cb)

        self.segment_roi_btn = QPushButton("Segment ROI")
        self.segment_roi_btn.clicked.connect(self._on_segment_roi)
        auto_layout.addWidget(self.segment_roi_btn)

        # Add progress logger widget for segmentation
        self.segment_progress_logger = QtProgressLogger()
        auto_layout.addWidget(self.segment_progress_logger.get_widget())
        # From the start, not the first segmentation: a build started from
        # the Environments panel belongs in this log too.
        self._listen_for_builds()

        main_layout.addWidget(self.auto_controls_group)

        main_layout.addWidget(self.save_annotations_btn)

        # Interactive mode info (no additional controls needed - uses napari layers)
        self.interactive_info_group = QGroupBox("Interactive Segmentation")
        interactive_layout = QVBoxLayout(self.interactive_info_group)

        info_label = QLabel(
            "Click points or draw shapes on the image to segment."
        )

        interactive_layout.addWidget(info_label)

        main_layout.addWidget(self.interactive_info_group)

        # Initialize
        self._populate_segmenter_combo()
        self._update_mode_ui()

        # Add stretch to push everything to the top (prevents button stretching)
        main_layout.addStretch()

    def _on_mode_changed(self):
        """Handle mode change between Interactive and Automatic."""
        self._update_mode_ui()
        print(
            f"Mode changed to: {'Interactive' if self.is_interactive_mode() else 'Automatic'}"
        )

    def _update_mode_ui(self):
        """Update UI visibility based on current mode."""
        is_interactive = self.is_interactive_mode()

        # Show/hide mode-specific controls
        self.auto_controls_group.setVisible(not is_interactive)
        self.interactive_info_group.setVisible(is_interactive)

        # Update segmenter filtering if needed
        self._filter_segmenters_for_mode()

    def is_interactive_mode(self):
        """Check if currently in interactive mode."""
        return self.interactive_mode_btn.isChecked()

    def _filter_segmenters_for_mode(self):
        """Filter available segmenters based on current mode."""
        # For now, show all segmenters in both modes
        # Could be extended to filter segmenters by capabilities

    def _populate_segmenter_combo(self):
        """Populate the segmenter combo box(es) with registered frameworks."""
        from ..Segmenters.GlobalSegmenters import GlobalSegmenterBase

        self.segmenter_combo.clear()

        frameworks = GlobalSegmenterBase.get_registered_frameworks()

        if frameworks:
            framework_names = list(frameworks.keys())
            for name in framework_names:
                self.segmenter_combo.addItem(name)

            if self.segmenter_combo.count() > 0:
                self.segmenter_combo.setCurrentIndex(0)
                # Don't trigger change yet - will sync after populating training combo
        else:
            self.segmenter_combo.addItem("No segmenters available")
            self.segmenter_combo.setEnabled(False)

        # Also populate training combo if it exists: the segmenters that
        # train, only. A detector that only finds (FastSAM) is not one; its
        # boxes, corrected, are what a YOLO trains on.
        if hasattr(self, "training_segmenter_combo"):
            combo = self.training_segmenter_combo
            # Quietly: filling it must not change the segmenter, now that
            # its first item need not be the Segment tab's.
            combo.blockSignals(True)
            combo.clear()
            trainable = [
                name
                for name in (framework_names if frameworks else [])
                if _can_train(frameworks[name])
            ]
            for name in trainable:
                combo.addItem(name)
            if trainable:
                combo.setEnabled(True)
                first = self.segmenter_combo.currentText()
                combo.setCurrentText(
                    first if first in trainable else trainable[0]
                )
            else:
                combo.addItem("No segmenters that train")
                combo.setEnabled(False)
            combo.blockSignals(False)

        # Now trigger the change handler if we have items
        if frameworks and self.segmenter_combo.count() > 0:
            self._on_segmenter_changed(self.segmenter_combo.currentText())

    def _on_segmenter_changed(self, segmenter_name):
        """
        Handle segmenter selection changes.

        Overrides base class to keep both combo boxes in sync.
        """
        # Sync both combo boxes to the same selection (block signals to avoid recursion)
        sender = self.sender()

        # Only sync if training combo exists and sender is one of our combos
        if hasattr(self, "training_segmenter_combo"):
            if sender == self.segmenter_combo:
                # Only to one that trains; for one that only finds, the
                # Train tab keeps its pick, and switches to it when shown.
                combo = self.training_segmenter_combo
                if combo.findText(segmenter_name) >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentText(segmenter_name)
                    combo.blockSignals(False)
            elif sender == self.training_segmenter_combo:
                self.segmenter_combo.blockSignals(True)
                self.segmenter_combo.setCurrentText(segmenter_name)
                self.segmenter_combo.blockSignals(False)

        # Call base class implementation to actually change the segmenter
        super()._on_segmenter_changed(segmenter_name)

    def _pick_a_trainer(self):
        """On showing the Train tab: if the segmenter in use only finds --
        FastSAM, say -- switch to the Train tab's, a YOLO in the detect
        profile. That is the usual next step: find with FastSAM, correct the
        boxes, train a YOLO on them (which can start from FastSAM). The
        Segment tab follows, so the trained model is what Segment runs next.
        """
        combo = getattr(self, "training_segmenter_combo", None)
        segmenter = getattr(self, "segmenter", None)
        if combo is None or not combo.isEnabled() or combo.count() == 0:
            return
        if segmenter is not None and _can_train(type(segmenter)):
            return
        was = self.segmenter_combo.currentText()
        self.segmenter_combo.setCurrentText(combo.currentText())
        print(f"Train: {was} does not train; training {combo.currentText()}")

    def _create_training_parameter_form(self):
        """Create the training parameter form widget."""
        # The training form replaces the per-segmenter "Axis to Process"
        # combo with a "Patches to Process" combo populated from the
        # project directory (see _refresh_patches_combo).  Pass
        # show_axis_combo=False so the auto-generated axis combo is
        # suppressed.
        self.training_parameter_form = NDOperationWidget(
            param_type_to_parse="training",
            show_axis_combo=False,
            model_role="initial",
        )
        self.training_parameter_form.settings = self._project_settings
        # Connect to the same handler as segmenter params (updates will sync)
        self.training_parameter_form.parameters_changed.connect(
            self._on_segmenter_parameters_changed
        )
        return self.training_parameter_form

    def _on_initial_model_changed(self, model_name):
        """Propose a "Save as" name for the model chosen to start from.

        Numbered with the same helper the patch files use, so a project has
        one numbering convention rather than two. Empty means from scratch,
        which goes back to the default name.
        """
        from ..utilities.io_util import generate_next_name

        # Architecture comes from the model being continued, so the fields
        # that describe it are shown but not editable -- greyed rather than
        # hidden, so it is visible what was inherited.
        self.training_parameter_form.set_parameters_enabled(
            getattr(self.segmenter, "INHERITED_WHEN_CONTINUING", ()),
            not model_name,
        )

        if not model_name:
            self.model_name_edit.setText("my_model")
            return

        models_dir = str(self.image_data_model.get_models_directory())
        # A YOLO model is a file, listed as e.g. "bibs.pt" or
        # "yolo11s.pt (shared)": the name to number is "bibs", and the
        # numbered names to skip are files.
        ext = ""
        name = model_name.removesuffix(" (shared)")
        if name.endswith(".pt"):
            name, ext = os.path.basename(name)[:-3], ".pt"
        # Strip a trailing _NNNNN so continuing from my_model_00001 proposes
        # my_model_00002, not my_model_00001_00000.
        base = re.sub(r"_\d{5}$", "", name)
        self.model_name_edit.setText(
            generate_next_name(models_dir, base, ext=ext)
        )

    def _on_show_history(self):
        """Plot the loss curve of the model named in "Save as".

        That name is where training last wrote and where it will write next,
        so it is the model this tab is about. Its history carries its
        ancestors' epochs too, since continuing copies the parent directory.
        """
        from ..utilities.training_history import plot_history

        name = self.model_name_edit.text().strip()
        models_dir = str(self.image_data_model.get_models_directory())
        model_dir = os.path.join(models_dir, name)

        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
        except ImportError:
            QMessageBox.information(
                self,
                "Training History",
                "Plotting needs matplotlib, which is not installed here.",
            )
            return

        # A Figure and a Qt canvas rather than pyplot: pyplot starts an event
        # loop of its own, and napari is already running one -- the symptom is
        # "QCoreApplication::exec: The event loop is already running" and no
        # window.
        figure = Figure(figsize=(8, 4.5))
        if plot_history(model_dir, ax=figure.add_subplot(111)) is None:
            QMessageBox.information(
                self,
                "Training History",
                f"No history for '{name}'. It has not been trained here, or "
                f"was trained before history was recorded.",
            )
            return

        figure.tight_layout()
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Training history — {name}")
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.addWidget(FigureCanvasQTAgg(figure))
        dialog.resize(900, 520)
        dialog.show()
        # Kept alive: a QDialog with no reference is garbage collected and
        # the window vanishes as soon as this method returns.
        self._history_dialog = dialog

    def _archive_if_overwriting(self) -> bool:
        """Move an existing model aside before training over it.

        Returns False when the user backs out.

        Asked once per model per session: after the first training the model
        is this session's own, and the tuning loop that follows would only
        collect identical warnings and near-identical archives. The copy goes
        under ``archive/``, which has no config.json and so never appears in
        the model combos.
        """
        import shutil

        from ..utilities.io_util import generate_next_name

        name = self.segmenter.training_model_name
        models_dir = str(self.image_data_model.get_models_directory())
        existing = os.path.join(models_dir, name)
        # A YOLO model is one file, <name>.pt, with its history beside it.
        model_file = existing + ".pt"
        if os.path.isfile(model_file) and not os.path.isdir(existing):
            return self._archive_model_file(name, models_dir, model_file)
        if not os.path.isdir(existing):
            return True

        if name in self._models_trained_this_session:
            return True

        answer = QMessageBox.question(
            self,
            "Overwrite model?",
            f"'{name}' already exists and was not trained in this session."
            f"\n\nIt will be copied to archive/ and then replaced.",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if answer != QMessageBox.Ok:
            return False

        archive_dir = os.path.join(models_dir, "archive")
        os.makedirs(archive_dir, exist_ok=True)
        archived = generate_next_name(archive_dir, name, ext="")
        shutil.copytree(existing, os.path.join(archive_dir, archived))
        print(f"archived {name} to archive/{archived}")
        if hasattr(self, "progress_logger"):
            self.progress_logger.log_info(
                f"Archived existing '{name}' to archive/{archived}"
            )
        return True

    def _archive_model_file(self, name, models_dir, model_file) -> bool:
        """_archive_if_overwriting for a model that is one file (YOLO's).

        Training on from the same file continues it, history and all, so
        that needs no archive -- only training something else over it does.
        """
        import shutil

        from ..utilities.io_util import generate_next_name

        if name in self._models_trained_this_session:
            return True
        continuing = os.path.normcase(
            os.path.abspath(
                getattr(self.segmenter, "_initial_weights", lambda: "")()
            )
        ) == os.path.normcase(os.path.abspath(model_file))
        if continuing:
            return True
        answer = QMessageBox.question(
            self,
            "Overwrite model?",
            f"'{name}.pt' already exists and was not trained in this session."
            f"\n\nIt will be copied to archive/ and then replaced.",
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if answer != QMessageBox.Ok:
            return False
        archive_dir = os.path.join(models_dir, "archive")
        os.makedirs(archive_dir, exist_ok=True)
        archived = generate_next_name(archive_dir, name, ext=".pt")
        shutil.copy2(model_file, os.path.join(archive_dir, archived + ".pt"))
        history = model_file + "_history.csv"
        if os.path.isfile(history):
            shutil.copy2(
                history,
                os.path.join(archive_dir, archived + ".pt_history.csv"),
            )
        # Its history would be continued by the new model, which is not its
        # descendant.
        with contextlib.suppress(OSError):
            os.remove(history)
        if hasattr(self, "progress_logger"):
            self.progress_logger.log_info(
                f"Archived existing '{name}.pt' to archive/{archived}.pt"
            )
        return True

    def _refresh_patches_combo(self):
        """Refresh the training form's "Patches to Process" combo.

        Lists existing ``patches_axis_*`` subdirectories under the
        project's ``patches/`` folder via the image data model and
        feeds them to the training parameter form.  The previously
        selected entry is preserved when possible.
        """
        if not hasattr(self, "training_parameter_form"):
            return
        if self.image_data_model is None:
            self.training_parameter_form.set_patches_options([])
            return
        try:
            names = self.image_data_model.list_patches_directories()
        except (OSError, AttributeError) as e:
            print(f"Could not list patches directories: {e}")
            names = []
        current = self.training_parameter_form.get_selected_patches()
        self.training_parameter_form.set_patches_options(
            names, current=current
        )

    def get_training_widget(self):
        """
        Get a widget showing training-specific controls.

        Returns a widget with:
        - Segmenter combo (separate instance, synced with main segment view)
        - Training parameters form
        - Train button

        This allows the same NDEasySegment instance to show different views
        in different tabs without duplication.
        """
        from qtpy.QtWidgets import QLabel, QLineEdit, QVBoxLayout

        training_widget = _TrainingTab(self._pick_a_trainer)
        layout = QVBoxLayout(training_widget)

        # Segmenter selection (create separate combo that stays in sync)
        layout.addWidget(QLabel("Segmenter:"))

        # Create a second combo box for the training tab
        self.training_segmenter_combo = QComboBox()
        self.training_segmenter_combo.currentTextChanged.connect(
            self._on_segmenter_changed
        )
        layout.addWidget(self.training_segmenter_combo)

        # Training parameters form (create BEFORE populating combos so it exists when _on_segmenter_changed fires)
        layout.addWidget(self._create_training_parameter_form())

        # Populate it with the same items as the main combo (triggers _on_segmenter_changed)
        self._populate_segmenter_combo()

        # Where the trained model is written. Named "Save as" rather than
        # "Model name" because there are now two model names on this tab, and
        # the other one says where training starts.
        layout.addWidget(QLabel("Save as:"))
        self.model_name_edit = QLineEdit("my_model")
        layout.addWidget(self.model_name_edit)

        # Choosing something to start from proposes a name derived from it,
        # so the usual case -- keep training this, keep the lineage visible --
        # needs no typing.
        self.training_parameter_form.initial_model_changed.connect(
            self._on_initial_model_changed
        )

        # Train button (same as in automatic mode controls)
        # Kept: _run_training disables it while a training runs, so a second
        # click cannot start another on the same model.
        self.train_btn = QPushButton("Train Model")
        self.train_btn.clicked.connect(self._on_train)
        layout.addWidget(self.train_btn)

        history_btn = QPushButton("Show Training History")
        history_btn.clicked.connect(self._on_show_history)
        layout.addWidget(history_btn)

        # Add stretch before progress widget to push it to bottom
        layout.addStretch()

        # Add progress logger widget at bottom (stretch factor 1 to fill available space)
        layout.addWidget(self.progress_logger.get_widget(), 1)

        return training_widget

    def _update_segmenter_parameter_form(self, segmenter):
        """Update both segmenter and training parameter forms, cross-wire combos."""
        self.segmenter_parameter_form.set_nd_operation(segmenter)

        if hasattr(self, "training_parameter_form"):
            self.training_parameter_form.set_nd_operation(segmenter)
            self._cross_connect_combos()
            # Repopulate the "Patches to Process" combo whenever the
            # training form is rebuilt (set_nd_operation clears it).
            self._refresh_patches_combo()

        # Update range bounds and connect axis-change signal (idempotent)
        with contextlib.suppress(TypeError, RuntimeError):
            self.segmenter_parameter_form.axis_changed.disconnect(
                self._update_range_bounds
            )
        with contextlib.suppress(AttributeError, RuntimeError):
            self.segmenter_parameter_form.axis_changed.connect(
                self._update_range_bounds
            )
        self._update_range_bounds()

    def _update_range_bounds(self, *_):
        """Recompute Segment-Range spinbox bounds from current image+axis."""
        if not (
            hasattr(self, "start_slice_spin")
            and hasattr(self, "end_slice_spin")
        ):
            return
        if self.image_layer is None:
            return
        try:
            selected_axis = self.segmenter_parameter_form.get_selected_axis()
        except AttributeError:
            selected_axis = None
        if not selected_axis:
            return
        try:
            processor = SliceProcessor(
                self.image_layer.data.shape,
                selected_axis,
                self.axes_to_collapse,
                self.image_data_model.axis_types,
            )
        except (ValueError, AttributeError):
            return
        max_idx = max(0, processor.total_slices - 1)
        # Preserve current selection where possible.
        old_start = self.start_slice_spin.value()
        old_end = self.end_slice_spin.value()
        self.start_slice_spin.setMaximum(max_idx)
        self.end_slice_spin.setMaximum(max_idx)
        # If bounds previously degenerate (0..0), reset to full range.
        if old_end == 0 and old_start == 0:
            self.end_slice_spin.setValue(max_idx)
        else:
            self.start_slice_spin.setValue(min(old_start, max_idx))
            self.end_slice_spin.setValue(min(old_end, max_idx))
        # A range only means something if the open image has slices.
        self.segment_all_btn.setVisible(max_idx > 0)
        self.range_widget.setVisible(max_idx > 0)

    def _cross_connect_combos(self):
        """Cross-wire model and axis combos so changing one updates the other."""
        seg = self.segmenter_parameter_form
        trn = self.training_parameter_form

        # Model combo sync
        if (
            hasattr(seg, "_model_combo")
            and seg._model_combo
            and hasattr(trn, "_model_combo")
            and trn._model_combo
        ):
            seg._model_combo.currentTextChanged.connect(trn.set_model_combo)
            trn._model_combo.currentTextChanged.connect(seg.set_model_combo)

        # Axis combo sync
        if (
            hasattr(seg, "_axis_combo")
            and seg._axis_combo
            and hasattr(trn, "_axis_combo")
            and trn._axis_combo
        ):
            seg._axis_combo.currentTextChanged.connect(trn.set_axis_combo)
            trn._axis_combo.currentTextChanged.connect(seg.set_axis_combo)

    # === Interactive Mode Methods ===
    def _on_3D_boxes_changed(self, event):
        """Handle changes to the 3D bounding boxes layer."""
        print(f"3D boxes event action: {event.action}")
        print(f"3D boxes event source: {event.source}")
        print()

    def _on_points_changed(self, event):
        """Handle points layer data changes - interactive segmentation."""
        if not self.is_interactive_mode():
            return

        points_layer = event.source
        if event.action == "added" and len(points_layer.data) > 0:
            latest_point = points_layer.data[-1]
            print(f"Point added at location: {latest_point}")

            if self.image_layer is None:
                print("No image layer available")
                return

            image_data = self.image_layer.data

            # Ensure segmenter is synced with current parameters
            if hasattr(self, "segmenter") and self.segmenter is not None:
                self.segmenter = (
                    self.segmenter_parameter_form.sync_nd_operation_instance(
                        self.segmenter
                    )
                )

            try:
                mask = self.image_data_model.segment(
                    self.segmenter,
                    image_data,
                    points=[latest_point],
                    shapes=None,
                )

                self.annotation_layer.data[mask] = self.current_label_num
                print(
                    f"Added segmentation with label {self.current_label_num}"
                )
                self.current_label_num += 1
                self.annotation_layer.refresh()

            except (
                AttributeError,
                ValueError,
                TypeError,
                RuntimeError,
                IndexError,
            ) as e:
                print(f"Error during segmentation: {e}")

    # === Automatic Mode Methods ===
    def _on_segment_current(self):
        """Segment the current image automatically."""
        if self.image_layer is None:
            QMessageBox.warning(self, "Warning", "No image loaded")
            return

        # Clear and update progress logger
        self.segment_progress_logger.clear()
        self.segment_progress_logger.log_info("Segmenting current image...")

        print("Segmenting current image...")

        # Ensure segmenter is synced with current parameters
        self.segmenter = (
            self.segmenter_parameter_form.sync_nd_operation_instance(
                self.segmenter
            )
        )

        selected_axis = self.segmenter_parameter_form.get_selected_axis()
        self._setup_segment_context()

        self.segment_progress_logger.update_progress(1, 2, "Processing...")
        self._listen_for_builds()

        # Off the GUI thread: a segmenter that runs in another environment
        # may build it first, for minutes, and the log should show that as it
        # happens. The result comes back to this thread, in done, to draw.
        segmenter = self.segmenter
        current_step = self.viewer.dims.current_step
        finished = {}

        def work():
            self.image_data_model.process_slice(
                segmenter,
                current_step,
                selected_axis,
                self.axes_to_collapse,
                lambda step, mask: finished.update(step=step, mask=mask),
            )
            return finished

        thread = CallThread(work)
        thread.done.connect(
            lambda out: self._on_segment_current_done(segmenter, out)
        )
        thread.error.connect(self._on_segment_current_error)
        self.segment_current_btn.setEnabled(False)
        self._segment_current_thread = thread
        thread.start()

    def _on_segment_current_done(self, segmenter, out):
        """Draw and save the current image's result (GUI thread)."""
        self.segment_current_btn.setEnabled(True)
        self._segment_current_thread = None
        self.segment_progress_logger.log_info("Saving and drawing the result")
        self._on_segment_slice_done(out["step"], out["mask"])

        # If the segmenter produced a 3D "stacked labels" preview (e.g.
        # MicroSamYoloSegmenter), show it as a separate labels layer.
        # Only done in single-slice mode (not during _on_segment_range).
        stacked = getattr(segmenter, "last_stacked_labels", None)
        if stacked is not None and self._shows_labels():
            self._show_stacked_labels_layer(stacked)

        self.segment_progress_logger.update_progress(2, 2, "\u2705 Complete")
        self.segment_progress_logger.log_info("\u2705 Segmentation complete")

    def _on_segment_current_error(self, error_msg):
        """Report a failed Segment current in the log, not only the terminal."""
        self.segment_current_btn.setEnabled(True)
        self._segment_current_thread = None
        self.segment_progress_logger.update_progress(2, 2, "\u274c Failed")
        self.segment_progress_logger.log_error(error_msg)
        QMessageBox.critical(
            self, "Error", f"Segmentation failed: {error_msg}"
        )

    def _listen_for_builds(self):
        """Show environment-build news in the segment log, once per widget.

        scikit-ops and tnia-ops segmenters build their environment on first
        use. The news arrives on the build's thread; BuildRelay's signal
        carries it to this one.
        """
        if getattr(self, "_build_relay", None) is not None:
            return
        try:
            from ..Segmenters.GlobalSegmenters.SkopSegmenter import (
                add_build_listener,
            )
        except ImportError:
            return
        self._build_relay = BuildRelay()
        self._build_relay.message.connect(self._on_build_news)
        add_build_listener(self._build_relay.message.emit)

    def _on_build_news(self, line):
        """One line of build news; a failure is logged as one. "Tile 3 of 16"
        moves the bar too: tile n of N is n of N + 1, the last step drawing."""
        if line.startswith("❌"):
            self.segment_progress_logger.log_error(line[1:].strip())
            return
        tile = re.fullmatch(r"Tile (\d+) of (\d+)", line)
        if tile:  # update_progress logs the line as well
            n, total = int(tile[1]), int(tile[2])
            self.segment_progress_logger.update_progress(n, total + 1, line)
        else:
            self.segment_progress_logger.log_info(line)

    def _on_segment_range(self):
        """Segment a range of slices in the ND data (threaded)."""
        if self.image_layer is None:
            QMessageBox.warning(self, "Warning", "No images loaded")
            return

        if not hasattr(self, "segmenter") or self.segmenter is None:
            QMessageBox.warning(self, "Warning", "No segmenter selected")
            return

        # Clear progress logger
        self.segment_progress_logger.clear()
        self.segment_progress_logger.log_info(
            "Starting segmentation of slice range..."
        )

        print("Segmenting slice range...")

        # Ensure segmenter is synced with current parameters
        self.segmenter = (
            self.segmenter_parameter_form.sync_nd_operation_instance(
                self.segmenter
            )
        )

        selected_axis = self.segmenter_parameter_form.get_selected_axis()
        image_shape = self.image_layer.data.shape

        print(f"Selected axis: {selected_axis}")
        print(f"Image shape: {image_shape}")

        self.segment_progress_logger.log_info(
            f"Selected axis: {selected_axis}"
        )
        self.segment_progress_logger.log_info(f"Image shape: {image_shape}")

        # Setup shared context for the operation and callback
        self._setup_segment_context()

        # Use the new segment_range method with threading
        processor, thread = self.image_data_model.segment_range(
            segmenter=self.segmenter,
            selected_axis=selected_axis,
            start_index=self.start_slice_spin.value(),
            end_index=self.end_slice_spin.value(),
            axes_to_collapse=self.axes_to_collapse,
            use_threading=True,
        )

        # Clamp spinbox bounds to the processor's slice count
        max_idx = max(0, processor.total_slices - 1)
        self.start_slice_spin.setMaximum(max_idx)
        self.end_slice_spin.setMaximum(max_idx)
        start_idx = min(self.start_slice_spin.value(), max_idx)
        end_idx = min(self.end_slice_spin.value(), max_idx)
        if end_idx < start_idx:
            end_idx = start_idx
            self.end_slice_spin.setValue(end_idx)
        num_to_run = end_idx - start_idx + 1

        print(
            f"Total slices: {processor.total_slices}, "
            f"running {num_to_run} ({start_idx}..{end_idx})"
        )
        self.segment_progress_logger.log_info(
            f"Total slices: {processor.total_slices}, "
            f"running {num_to_run} ({start_idx}..{end_idx})"
        )

        # Disable button while running
        self.segment_all_btn.setEnabled(False)

        # Connect thread signals and start
        self._listen_for_builds()
        self._segment_thread = thread
        thread.progress.connect(self._on_segment_all_progress)
        thread.slice_done.connect(self._on_segment_slice_done)
        thread.finished.connect(self._on_segment_all_finished)
        thread.error.connect(self._on_segment_all_error)
        thread.start()

    def _on_segment_sequence(self):
        """Segment every image in the sequence (threaded).

        Whole folder, whole image each -- the slice spinboxes are the range
        within one image and do not apply here.  Predictions are saved by the
        batcher as they are produced, so slice_done is deliberately not
        connected: results for other images appear when the user scrolls to
        them, and the view stays where it is.
        """
        if self.image_layer is None:
            QMessageBox.warning(self, "Warning", "No images loaded")
            return

        if not hasattr(self, "segmenter") or self.segmenter is None:
            QMessageBox.warning(self, "Warning", "No segmenter selected")
            return

        self.segmenter = (
            self.segmenter_parameter_form.sync_nd_operation_instance(
                self.segmenter
            )
        )
        selected_axis = self.segmenter_parameter_form.get_selected_axis()

        # The image on screen is a mistake in the request, not a
        # heterogeneous folder: fail before starting rather than at image 73.
        from ..utilities.sequence_processor import why_not

        reason = why_not(
            self.segmenter,
            self.image_data_model.axis_types,
            selected_axis,
            self.axes_to_collapse,
        )
        if reason:
            QMessageBox.warning(
                self, "Cannot segment", f"This image: {reason}"
            )
            return

        self.segment_progress_logger.clear()
        self.segment_progress_logger.log_info(
            f"Processing sequence, axis {selected_axis}..."
        )

        self._setup_segment_context()

        processor, thread = self.image_data_model.segment_sequence(
            segmenter=self.segmenter,
            selected_axis=selected_axis,
            axes_to_collapse=self.axes_to_collapse,
            current_index=self.current_image_index,
            use_threading=True,
        )

        self.segment_sequence_btn.setEnabled(False)
        self.segment_all_btn.setEnabled(False)

        self._listen_for_builds()
        self._segment_thread = thread
        self._sequence_processor = processor
        thread.progress.connect(self._on_segment_sequence_progress)
        thread.slice_progress.connect(self._on_segment_sequence_slice)
        # Only the image on screen reaches this -- SequenceProcessor reports
        # slices for current_index and no other -- so results appear as they
        # are made while the batch carries on behind them.
        thread.slice_done.connect(self._show_slice_prediction)
        thread.finished.connect(self._on_segment_sequence_finished)
        thread.error.connect(self._on_segment_all_error)
        thread.start()

    def _on_segment_sequence_progress(self, current, total):
        """Progress across the batch, counted in images."""
        self.segment_progress_logger.update_progress(
            current, total, f"Image {current}/{total}"
        )
        print(f"Image {current}/{total}")

    def _on_segment_sequence_slice(self, image, images, current, total):
        """Progress inside one image, counted in slices."""
        self.segment_progress_logger.update_progress(
            current, total, f"Image {image}/{images}, slice {current}/{total}"
        )

    def _on_segment_sequence_finished(self):
        """Report what ran and what did not."""
        self.segment_sequence_btn.setEnabled(True)
        self.segment_all_btn.setEnabled(True)
        summary = self._sequence_processor.summary()
        print(summary)
        for line in summary.splitlines():
            self.segment_progress_logger.log_info(line)
        self._segment_thread = None

    def _on_segment_all_progress(self, current, total):
        """Handle progress updates from the worker thread (runs on main thread)."""
        self.segment_progress_logger.update_progress(
            current, total, f"Processing slice {current}/{total}"
        )
        print(f"Processing slice {current}/{total}")

    def _on_segment_all_finished(self):
        """Handle completion of threaded segment-all (runs on main thread)."""
        self.segment_all_btn.setEnabled(True)
        total = getattr(self, "_segment_thread", None)
        total_str = str(total.processor.total_slices) if total else "all"
        print(f"✅ Completed segmentation of {total_str} slices")
        self.segment_progress_logger.log_info(
            f"✅ Completed segmentation of {total_str} slices"
        )
        self._segment_thread = None

    def _on_segment_all_error(self, error_msg):
        """Handle errors from the worker thread (runs on main thread)."""
        self.segment_all_btn.setEnabled(True)
        self.segment_sequence_btn.setEnabled(True)
        print(f"Error during segment all: {error_msg}")
        QMessageBox.critical(
            self, "Error", f"Segmentation failed: {error_msg}"
        )
        self._segment_thread = None

    def _setup_segment_context(self):
        """Store shared context needed by _do_segment_slice and _on_segment_slice_done."""
        self._seg_selected_axis = (
            self.segmenter_parameter_form.get_selected_axis()
        )
        self._seg_segmenter_name = self.segmenter.__class__.__name__
        self.image_data_model.set_current_segmenter_name(
            self._seg_segmenter_name
        )
        self._seg_segmentation_axis = self.segmenter.get_segmentation_axis(
            self._seg_selected_axis
        )

    def _do_segment_slice(self, current_step):
        """Extract a slice and run segmentation via the model.

        Args:
            current_step: Tuple of indices identifying the slice position.

        Returns:
            numpy.ndarray: The segmentation mask for this slice.
        """
        return self.image_data_model.segment_slice(
            self.segmenter, current_step, self._seg_selected_axis
        )

    def _on_segment_slice_done(self, current_step, mask):
        """Save predictions and update the viewer layer after segmenting a slice.

        Args:
            current_step: Tuple of indices identifying the slice position.
            mask: The segmentation mask returned by _do_segment_slice.
        """
        if self.save_slice_wise_cb.isChecked():
            self.image_data_model.save_predictions(
                mask,
                self.current_image_index,
                current_step=current_step,
                selected_axis=self._seg_segmentation_axis,
                axes_to_collapse=self.axes_to_collapse,
            )
        # A detector's boxes are always saved: they are small, and a box
        # project has no other record of what the detector found.
        self.image_data_model.save_box_predictions(
            self.segmenter, self.current_image_index
        )
        self._show_slice_prediction(current_step, mask)

    def _show_slice_prediction(self, current_step, mask):
        """Draw one slice's mask into the predictions layer.

        The update half of _on_segment_slice_done, on its own so that a
        sequence run can use it: there the batcher has already saved the
        mask, and only the image on screen reaches this at all.

        Args:
            current_step: Tuple of indices identifying the slice position.
            mask: The segmentation mask to draw.
        """
        try:
            segmentation_axis = self._seg_segmentation_axis
            segmenter_name = self._seg_segmenter_name

            segmentation_indices = get_current_slice_indices(
                current_step,
                segmentation_axis,
                ignore_channel=True,
                shape=mask.shape,
            )
            # Get or create the predictions layer for this segmenter.
            # Without labels the mask is dropped and only boxes are kept.
            if self._shows_labels():
                predictions_layer = self._get_or_create_predictions_layer(
                    segmenter_name, self.annotation_layer.data.shape
                )

                # Update the layer with new predictions
                predictions_layer.data[segmentation_indices] = mask

                predictions_layer.refresh()
                print(
                    f"Automatic segmentation completed - updated layer: {segmenter_name}"
                )

            # If the segmenter produced predicted object boxes, add them to a
            # dedicated shapes layer at the correct slice position.
            boxes = getattr(self.segmenter, "last_napari_boxes", None)
            if boxes is not None:
                self._add_predicted_boxes(
                    boxes,
                    current_step,
                    segmentation_axis,
                    segmenter_name,
                    getattr(self.segmenter, "last_box_scores", None),
                    getattr(self.segmenter, "last_box_classes", None),
                    getattr(self.segmenter, "last_box_class_names", None),
                )

        except (
            AttributeError,
            ValueError,
            TypeError,
            RuntimeError,
            IndexError,
        ) as e:
            print(f"Error during automatic segmentation: {e}")
            QMessageBox.critical(
                self, "Error", f"Segmentation failed: {str(e)}"
            )

    # === ROI segmentation ===
    #: The app's box layer names, as this combo spells them.
    ROI_SOURCE_NAMES = {
        "Label box": "Label Box",
        "3D Bounding Boxes": "3D Bounding Box",
    }

    def set_roi_sources(self, sources):
        """Offer only the box layers shown; the combo only with two or more."""
        current = self.roi_source_combo.currentText()
        self.roi_source_combo.clear()
        self.roi_source_combo.addItems(
            [self.ROI_SOURCE_NAMES[name] for name in sources]
        )
        index = self.roi_source_combo.findText(current)
        self.roi_source_combo.setCurrentIndex(max(index, 0))
        many = len(sources) > 1
        self.roi_source_label.setVisible(many)
        self.roi_source_combo.setVisible(many)

    def _get_roi_box_layer(self, roi_source):
        """Return the shared box layer matching the ``roi_source`` combo entry."""
        if roi_source == "3D Bounding Box":
            return getattr(self, "boxes_3D_layer", None)
        if roi_source == "Label Box":
            return getattr(self, "boxes_layer", None)
        return None

    def _on_segment_roi(self):
        """Segment a single ROI selected via the ROI-source combo.

        The combo picks between the shared ``Label Box`` (2D Shapes) and
        ``3D Bounding Box`` layers.  After segmentation, the resulting mask
        is pasted into the corresponding predictions layer at the same
        crop; optionally a second napari viewer is opened with the cropped
        image and prediction for inspection.
        """
        if self.image_layer is None:
            QMessageBox.warning(self, "Warning", "No image loaded")
            return
        if not hasattr(self, "segmenter") or self.segmenter is None:
            QMessageBox.warning(self, "Warning", "No segmenter selected")
            return

        roi_source = self.roi_source_combo.currentText()
        box_layer = self._get_roi_box_layer(roi_source)
        if box_layer is None or len(getattr(box_layer, "data", [])) == 0:
            QMessageBox.warning(
                self,
                "Warning",
                f"No '{roi_source}' layer with boxes found. "
                "Draw a box in the corresponding layer first.",
            )
            return

        image_slice = self._compute_crop_slice(box_layer, self.image_layer)
        if image_slice is None:
            QMessageBox.warning(
                self,
                "Warning",
                f"Could not compute ROI crop from {roi_source}.",
            )
            return

        sub = self.image_layer.data[image_slice]
        print(
            f"Segment ROI ({roi_source}): "
            f"slice={image_slice}, sub.shape={sub.shape}"
        )

        # Sync params from the form to the segmenter
        self.segmenter = (
            self.segmenter_parameter_form.sync_nd_operation_instance(
                self.segmenter
            )
        )

        self.segment_progress_logger.clear()
        self.segment_progress_logger.log_info(
            f"Segmenting ROI from {roi_source}..."
        )

        # Normalize the crop with the whole image's range, as the patches were.
        if hasattr(self.segmenter, "image_range"):
            self.segmenter.image_range = self._whole_image_range()
        try:
            mask = self.image_data_model.segment(self.segmenter, sub)
        except (
            AttributeError,
            ValueError,
            TypeError,
            RuntimeError,
            IndexError,
        ) as e:
            print(f"ROI segmentation failed: {e}")
            QMessageBox.critical(
                self, "Error", f"ROI segmentation failed: {e}"
            )
            return
        finally:
            if hasattr(self.segmenter, "image_range"):
                self.segmenter.image_range = None

        if mask is None:
            self.segment_progress_logger.log_info("Segmenter returned no mask")
            return

        # Paste mask into the predictions layer using its own aligned crop.
        segmenter_name = self.segmenter.__class__.__name__
        predictions_layer = self._get_or_create_predictions_layer(
            segmenter_name, self.annotation_layer.data.shape
        )
        preds_slice = self._compute_crop_slice(box_layer, predictions_layer)
        if preds_slice is None:
            QMessageBox.critical(
                self,
                "Error",
                "Could not align mask to predictions layer.",
            )
            return

        try:
            mask_to_paste = np.asarray(mask)
            target_region = predictions_layer.data[preds_slice]
            if mask_to_paste.shape != target_region.shape:
                mask_to_paste = np.squeeze(mask_to_paste)
            if mask_to_paste.shape != target_region.shape:
                mask_to_paste = mask_to_paste.reshape(target_region.shape)
            predictions_layer.data[preds_slice] = mask_to_paste
            predictions_layer.refresh()
            self.segment_progress_logger.log_info(
                f"\u2705 ROI segmentation written to '{segmenter_name}'"
            )
        except (ValueError, TypeError, IndexError) as e:
            print(
                f"Failed to paste ROI mask (shape {np.asarray(mask).shape} "
                f"vs target {predictions_layer.data[preds_slice].shape}): {e}"
            )
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to write ROI mask into predictions layer: {e}",
            )
            return

        # Optional preview viewer with cropped image + cropped prediction.
        if self.show_roi_in_new_viewer_cb.isChecked():
            self._show_roi_in_new_viewer(
                box_layer, predictions_layer, image_slice, preds_slice
            )

    def _whole_image_range(self):
        """Gray percentiles of the open image, with the segmenter's
        percentile settings; cached per image."""
        from ..utilities.dl_util import gray_percentiles

        lo = self.segmenter.norm_low_percentile
        hi = self.segmenter.norm_high_percentile
        key = (id(self.image_layer.data), lo, hi)
        cached = getattr(self, "_image_range_cache", None)
        if cached is None or cached[0] != key:
            value = gray_percentiles(self.image_layer.data, lo, hi)
            self._image_range_cache = (key, value)
        return self._image_range_cache[1]

    def _show_roi_in_new_viewer(
        self, box_layer, predictions_layer, image_slice, preds_slice
    ):
        """Open (or refresh) a second napari viewer with the cropped ROI."""
        if image_slice is None or preds_slice is None:
            return

        # Drop a stale viewer reference if it has been closed.
        if not self._viewer_open(self._segment_roi_viewer):
            self._segment_roi_viewer = None

        if self._segment_roi_viewer is None:
            self._segment_roi_viewer = napari.Viewer(
                title="Segment ROI Preview"
            )
        else:
            try:
                self._segment_roi_viewer.layers.clear()
            except (RuntimeError, AttributeError):
                self._segment_roi_viewer = napari.Viewer(
                    title="Segment ROI Preview"
                )

        scale = None
        if self.image_data_model is not None:
            with contextlib.suppress(Exception):
                scale = (
                    self.image_data_model.get_scale(
                        axes_to_collapse=self.axes_to_collapse
                    )
                    or None
                )

        self._segment_roi_viewer.add_image(
            self.image_layer.data[image_slice],
            name=f"{self.image_layer.name} (ROI)",
            scale=scale,
        )
        self._segment_roi_viewer.add_labels(
            predictions_layer.data[preds_slice],
            name=f"{predictions_layer.name} (ROI)",
            scale=scale,
        )

    def _on_train(self):
        """Handle training - either via dialog or embedded form based on training_widget_mode."""
        if not hasattr(self, "segmenter") or self.segmenter is None:
            QMessageBox.warning(self, "Warning", "No segmenter selected")
            return

        # Check if segmenter supports training
        if not hasattr(self.segmenter, "train") or not callable(
            getattr(self.segmenter, "train", None)
        ):
            QMessageBox.warning(
                self,
                "Warning",
                "Selected segmenter does not support training",
            )
            return

        # Route to appropriate training method based on mode
        if self.training_widget_mode == "dialog":
            self._train_with_dialog()
        else:  # embedded mode (default)
            self._train_with_embedded_form()

    def _train_with_dialog(self):
        """Train using popup dialog (classic mode)."""
        # Create and show training dialog
        dialog = TrainDialog(self.segmenter, parent=self)
        result = dialog.exec_()

        if result == TrainDialog.Accepted:
            # Get training parameters from dialog
            training_params = dialog.get_training_parameters()
            print(f"Training parameters accepted: {training_params}")

            # Run training with dialog parameters (no progress updater in dialog mode)
            self._run_training(training_params, use_progress_logger=False)
        else:
            print("Training cancelled")

    def _train_with_embedded_form(self):
        """Train using embedded training parameter form (no dialog)."""
        # Get training parameters directly from the training_parameter_form
        if not hasattr(self, "training_parameter_form"):
            QMessageBox.warning(
                self,
                "Warning",
                "Training parameter form not available",
            )
            return

        # Sync current form values to segmenter
        self.segmenter = (
            self.training_parameter_form.sync_nd_operation_instance(
                self.segmenter
            )
        )

        # Get training parameters from segmenter (already synced from form)
        training_params = self.training_parameter_form.parameter_values

        print(f"Training with embedded parameters: {training_params}")

        # Clear progress logger before training
        self.progress_logger.clear()

        # Run training with embedded parameters (WITH progress updater)
        self._run_training(training_params, use_progress_logger=True)

    def _run_training(
        self, training_params: dict, use_progress_logger: bool = False
    ):
        """
        Execute training with given parameters.

        Args:
            training_params: Dictionary of training parameter names and values
            use_progress_logger: If True, pass progress_logger to train method (embedded mode)
        """
        # Get the selected "Patches to Process" subdirectory name and
        # combine it with the base patches directory. Re-read the folders
        # first: patches made since the form was built were not listed, and
        # an empty selection sent training to patches/ itself, which holds
        # no info.json. The current choice is kept when it still exists.
        self._refresh_patches_combo()
        selected_patches = self.training_parameter_form.get_selected_patches()
        patches_base = self.image_data_model.get_patches_directory()
        if selected_patches:
            patch_path = patches_base / selected_patches
            print(f"Using patches: {selected_patches}")
        else:
            patch_path = patches_base
            print("No patches selected, using base patches directory")

        # Set patch path, model save dir, and model name directly on segmenter
        self.segmenter.patch_path = str(patch_path)
        self.segmenter.model_save_dir = str(
            self.image_data_model.get_models_directory()
        )
        self.segmenter.training_model_name = (
            self.model_name_edit.text().strip() or "model"
        )
        if not self.before_train(patch_path):
            return
        if not self._archive_if_overwriting():
            return
        print(f"patch_path:    {self.segmenter.patch_path}")
        print(f"model_save_dir:{self.segmenter.model_save_dir}")
        print(f"training_model_name:    {self.segmenter.training_model_name}")

        # Sync hyper-parameters from the training form to segmenter
        for param_name, param_value in training_params.items():
            setattr(self.segmenter, param_name, param_value)

        # Stash flag so the finished handler knows whether to talk to the logger
        self._training_use_progress_logger = use_progress_logger

        print("Starting training...")
        if use_progress_logger:
            self.progress_logger.log_info("Starting training...")
            self.progress_logger.log_info(
                f"Model: {self.segmenter.training_model_name}"
            )
            self.progress_logger.log_info(
                f"Patches: {self.segmenter.patch_path}"
            )

        # Disable train button while training runs (if present)
        if hasattr(self, "train_btn"):
            self.train_btn.setEnabled(False)

        # Set to False to run training synchronously on the GUI thread
        # (useful when stepping through the training code in a debugger).
        use_threading = True

        if not use_threading:
            # Synchronous path — blocks the GUI but is debugger-friendly.
            updater = (
                self.progress_logger.update_progress
                if use_progress_logger
                else None
            )
            result = None
            try:
                result = self.segmenter.train(updater=updater)
            except (
                RuntimeError,
                ValueError,
                TypeError,
                OSError,
                IndexError,
                AttributeError,
            ) as e:
                self._on_training_error(str(e))
            self._on_training_finished(result)
            return

        # Run training in a worker thread so the GUI stays responsive.
        # We must keep a reference to the thread wrapper until it finishes.
        self._training_thread = TrainingThread(self.segmenter.train)

        if use_progress_logger:
            self._training_thread.progress.connect(
                self.progress_logger.update_progress
            )
        self._training_thread.error.connect(self._on_training_error)
        self._training_thread.finished.connect(self._on_training_finished)

        self._training_thread.start()

    def _on_training_error(self, error_msg: str):
        """Handle an exception raised inside the training worker thread."""
        full_msg = f"Training failed with error:\n{error_msg}"
        if getattr(self, "_training_use_progress_logger", False):
            self.progress_logger.log_error(full_msg)
        _show_error(self, "Training Error", "Training failed", error_msg)

    def _on_training_finished(self, result):
        """Handle training completion (called on the main/GUI thread)."""
        # Re-enable the train button
        if hasattr(self, "train_btn"):
            self.train_btn.setEnabled(True)

        use_progress_logger = getattr(
            self, "_training_use_progress_logger", False
        )

        # If the worker emitted error(), result will be None and the error
        # handler already informed the user; nothing more to do here.
        if result is None:
            return

        if result.get("success"):
            if use_progress_logger:
                self.progress_logger.log_info(
                    f"✅ {result.get('message', 'Training complete!')}"
                )
            QMessageBox.information(
                self,
                "Training Complete",
                f"Training completed successfully!\n\n{result.get('message', '')}",
            )
        else:
            if use_progress_logger:
                self.progress_logger.log_warning(
                    f"Training status: {result.get('message', 'Unknown')}"
                )
            QMessageBox.warning(
                self,
                "Training Status",
                f"Training status:\n{result.get('message', 'Unknown status')}\n{result.get('error', '')}",
            )

        # Refresh model combos in both forms to include the newly trained model
        trained_name = self.segmenter.inference_model_name
        if trained_name:
            # The next training continues this one rather than starting over,
            # which is what pressing Train twice in a row means. "Save as" is
            # left alone -- refresh_model_combo blocks signals, so choosing
            # the model here does not propose a new name.
            self.segmenter.initial_model_name = trained_name
            self._models_trained_this_session.add(trained_name)
            self.segmenter_parameter_form.refresh_model_combo(
                select_name=trained_name
            )
        if (
            hasattr(self.segmenter, "model_file_path")
            and self.segmenter.model_file_path
        ):
            self.segmenter_parameter_form.set_parameter(
                "model_file_path", self.segmenter.model_file_path
            )
        if hasattr(self, "training_parameter_form") and trained_name:
            self.training_parameter_form.refresh_model_combo(
                select_name=trained_name
            )

    # === Common Methods (from original nd_easy_label) ===
    # _on_open_directory and load_image_directory inherited from BaseNDApp

    def _set_image_layer(self, image_layer):
        """Set up annotation layers based on the provided image layer."""
        self.image_layer = image_layer
        image_data = image_layer.data

        # Refresh the Segment-Range spinbox bounds based on the new image.
        self._update_range_bounds()

        # Load existing labels or create empty ones
        labels_data = self.image_data_model.load_existing_annotations(
            self.current_image_index,
            image_data.shape,
            axes_to_collapse=self.axes_to_collapse,
        )

        annotation_scale = self.image_data_model.get_scale(
            axes_to_collapse=self.axes_to_collapse
        )
        self.annotation_layer = self.viewer.add_labels(
            labels_data,
            name="Labels (Persistent)",
            scale=annotation_scale or None,
        )

        # Dictionary to hold prediction layers for different segmenters
        # Key: segmenter name, Value: napari labels layer
        self.predictions_layers = {}

        # Load any existing predictions from subdirectories (different segmenter methods)
        self._load_existing_prediction_layers(image_data.shape)

        # Only create interactive layers if in interactive mode
        if self.is_interactive_mode():
            self._setup_interactive_layers(image_data)

        print(f"Successfully set up layers for image: {image_layer.name}")

        # move image layer to bottom
        # self.viewer.layers.move(self.image_layer, len(self.viewer.layers)-1)

    def _load_existing_prediction_layers(self, image_shape):
        """Load predictions from all segmenter subdirectories as separate layers."""

        subdirs = self.image_data_model.get_prediction_subdirectories()

        if not subdirs:
            print(
                "No prediction subdirectories found - no prediction layers created"
            )
            return

        print(f"Found {len(subdirs)} prediction subdirectories")

        for method_dir in subdirs:
            method_name = method_dir.name
            print(f"Checking predictions for: {method_name}")

            # Set current segmenter name for loading
            self.image_data_model.set_current_segmenter_name(method_name)

            try:
                # Load predictions for this method
                predictions = self.image_data_model.load_existing_predictions(
                    image_index=self.current_image_index,
                    image_shape=image_shape,
                    axes_to_collapse=self.axes_to_collapse,
                )

                # Only create layer if there's actual prediction data (not just empty array)
                if (
                    predictions is not None
                    and predictions.size > 0
                    and predictions.max() > 0
                ):
                    # Add as labels layer with method name
                    layer = self.viewer.add_labels(
                        predictions,
                        name=method_name,
                        scale=self.image_data_model.get_scale(
                            axes_to_collapse=self.axes_to_collapse
                        )
                        or None,
                    )
                    self.predictions_layers[method_name] = layer
                    print(
                        f"  ✓ Created layer '{method_name}' with predictions"
                    )
                else:
                    print(
                        f"  ✗ Skipped '{method_name}' - no prediction data found"
                    )
            except (ValueError, OSError, RuntimeError, AttributeError) as e:
                print(f"  ✗ Error loading {method_name}: {e}")

    def _get_or_create_predictions_layer(
        self, segmenter_name, predictions_shape
    ):
        """Get existing prediction layer for segmenter or create new one."""
        # Check if we already have a layer for this segmenter in the dictionary
        if segmenter_name in self.predictions_layers:
            layer = self.predictions_layers[segmenter_name]
            # Verify the layer still exists in the viewer
            if layer in self.viewer.layers:
                return layer
            else:
                # Layer was removed, delete from dictionary
                del self.predictions_layers[segmenter_name]

        # Create new empty predictions layer for this segmenter

        from ..utility import create_empty_instance_image

        empty_predictions = create_empty_instance_image(
            predictions_shape, dtype=np.uint16
        )
        new_layer = self.viewer.add_labels(
            empty_predictions,
            name=segmenter_name,
            scale=self.image_data_model.get_scale(
                axes_to_collapse=self.axes_to_collapse
            )
            or None,
        )
        self.predictions_layers[segmenter_name] = new_layer
        print(f"Created new predictions layer: {segmenter_name}")
        return new_layer

    # === Optional extra outputs from segmenters (e.g. MicroSamYoloSegmenter) ===
    def _show_stacked_labels_layer(self, stacked_labels):
        """Replace/create a 3D 'Stacked Labels (preview)' labels layer.

        Used for segmenters that produce a 3D stack representing overlapping
        2D labels. Not saved — purely a visualization aid.
        """
        layer_name = "Stacked Labels (preview)"
        # Remove existing layer if present so we always show the latest preview
        if layer_name in self.viewer.layers:
            self.viewer.layers.remove(layer_name)
        self.viewer.add_labels(stacked_labels, name=layer_name)

    def _shows_labels(self):
        """Whether this session has labels layers. See Profile.show_labels.

        Standalone, with no NDAILab and so no profile, it always does.
        """
        ai_lab = getattr(self, "ai_lab", None)
        return ai_lab is None or ai_lab.profile.show_labels

    #: Edge colours for "Box predictions" layers, one per source in turn.
    #: Unlike the box annotation layers' (NDAILab.BOX_LAYER_COLORS), the
    #: label box's blue and the 3D boxes' magenta, so a prediction is not
    #: mistaken for a checked box.
    BOX_PREDICTION_COLORS = ("cyan", "red", "white", "hotpink")

    def box_predictions_layer(self, source):
        """The "Box predictions (<source>)" layer, made if it is missing.

        *source* is the segmenter's class name, or whatever else saved boxes
        under box_predictions/ -- e.g. photo-enhance-bibs. Each box shows its
        confidence, where the source gave one, after its class name, where
        the source names its classes.
        """
        name = box_predictions_name(source)
        layer = self.box_predictions_layers.get(name)
        if layer is not None and layer in self.viewer.layers:
            return layer
        # One colour per source, so two detectors' boxes can be told apart;
        # a source made again keeps its colour (its place in the dict).
        names = list(self.box_predictions_layers)
        index = names.index(name) if name in names else len(names)
        colour = self.BOX_PREDICTION_COLORS[
            index % len(self.BOX_PREDICTION_COLORS)
        ]
        layer = self.viewer.add_shapes(
            name=name,
            shape_type="rectangle",
            edge_color=colour,
            face_color="transparent",
            edge_width=4,
            # The layer's ndim, not len(data.shape): an RGB image's colour
            # axis is not a dimension. Counting it made a 3-D shapes layer,
            # whose slider then sliced the next image down to one row.
            ndim=self.image_layer.ndim,
            features={
                "score": np.zeros(0, dtype=object),
                "class": np.zeros(0, dtype=int),
                "label": np.zeros(0, dtype=object),
            },
            feature_defaults={"score": "", "class": 0, "label": ""},
            text={"string": "{label}", "size": 10, "color": colour},
            metadata={"colour": colour, "class_names": None},
        )
        self.box_predictions_layers[name] = layer
        return layer

    def show_box_predictions(
        self,
        source,
        boxes,
        confidences=None,
        add=False,
        classes=None,
        class_names=None,
    ):
        """Put *boxes* in *source*'s predictions layer, replacing what is there.

        *add* keeps the boxes already shown -- for an ND image, where each
        slice's boxes join the others'. *classes*, one id per box, count
        only with *class_names* (id -> name): then each box is labelled and
        coloured by its class, and keeps it when copied to a box layer.
        """
        layer = self.box_predictions_layer(source)
        n = len(boxes)
        if confidences is None:
            confidences = [None] * n
        scores = [
            "" if c is None or np.isnan(c) else f"{c:.2f}" for c in confidences
        ]
        named = bool(class_names) and classes is not None and len(classes) == n
        ids = [int(c) for c in classes] if named else [0] * n
        labels = [
            f"{class_names.get(c, c)} {s}".strip() if named else s
            for c, s in zip(ids, scores, strict=True)
        ]
        if add:
            old = layer.features
            scores = [*old["score"], *scores]
            ids = [*old["class"], *ids]
            labels = [*old["label"], *labels]
        else:
            layer.data = []
        if n:
            layer.add_rectangles(list(boxes))
        layer.features = {
            "score": np.array(scores, dtype=object),
            "class": np.array(ids, dtype=int),
            "label": np.array(labels, dtype=object),
        }
        if named or not add:
            layer.metadata["class_names"] = (
                dict(class_names) if named else None
            )
        self._colour_predictions(layer)
        layer.refresh()
        return layer

    def _colour_predictions(self, layer):
        """One colour per class for named classes, else the source's colour.

        The palette starts at the source's colour and goes on through the
        other prediction colours, so no class takes a box layer's colour.
        """
        from napari.layers.utils.color_encoding import NominalColorEncoding
        from napari.utils.colormaps.categorical_colormap import (
            CategoricalColormap,
        )

        colour = layer.metadata.get("colour", self.BOX_PREDICTION_COLORS[0])
        if not layer.metadata.get("class_names"):
            if len(layer.data):
                layer.edge_color = colour
            layer.text.color = colour
            layer.refresh_text()
            return
        palette = [colour] + [
            c for c in self.BOX_PREDICTION_COLORS if c != colour
        ]
        classes = [int(c) for c in layer.features["class"]]
        colours = {c: palette[c % len(palette)] for c in set(classes)}
        if classes:
            layer.edge_color = [colours[c] for c in classes]
        layer.text.color = NominalColorEncoding(
            feature="class",
            colormap=CategoricalColormap(
                colormap=colours, fallback_color=colour
            ),
        )
        # Fill the text colours now: deleting a box before they are drawn
        # fails halfway otherwise (see nd_ai_lab._style_boxes).
        layer.refresh_text()

    def _add_predicted_boxes(
        self,
        boxes,
        current_step,
        segmentation_axis,
        segmenter_name,
        confidences=None,
        classes=None,
        class_names=None,
    ):
        """Show a segmenter's predicted boxes in its "Box predictions" layer.

        Boxes from the segmenter are 2D (YX). For a 2D image they replace the
        layer's, so running a detector again shows its latest boxes, not both
        sets. For ND images, leading non-spatial step indices are prepended
        to each vertex so the boxes appear on the correct slice, and each
        slice's boxes are added to the others'.
        """
        image_ndim = self.image_layer.ndim

        # Determine number of leading (non-spatial) dims for the segmentation axis.
        axis = segmentation_axis.replace("C", "")
        spatial_ndim = len(axis)  # "YX" -> 2, "ZYX" -> 3
        leading = list(current_step[: image_ndim - spatial_ndim])

        # Prepend leading indices to every vertex of every box
        nd_boxes = []
        for box in boxes:
            arr = np.asarray(box)
            if leading:
                pad = np.tile(
                    np.array(leading, dtype=arr.dtype), (arr.shape[0], 1)
                )
                arr = np.concatenate([pad, arr], axis=1)
            nd_boxes.append(arr)

        # Run again after its layer was deleted: show it again.
        ai_lab = getattr(self, "ai_lab", None)
        if ai_lab is not None:
            ai_lab.hidden_box_sources.discard(
                box_predictions_name(segmenter_name)
            )
        self.show_box_predictions(
            segmenter_name,
            nd_boxes,
            confidences,
            add=bool(leading),
            classes=classes,
            class_names=class_names,
        )

    def _setup_interactive_layers(self, image_data):
        """Setup interactive annotation layers (points and shapes)."""
        # Points layer
        self._point_choices = ["positive", "negative"]
        LABEL_COLOR_CYCLE = ["red", "blue"]

        annotation_ndim = len(self.annotation_layer.data.shape)

        self.points_layer = self.viewer.add_points(
            name="Point prompts",
            property_choices={"label": self._point_choices},
            border_color="label",
            border_color_cycle=LABEL_COLOR_CYCLE,
            symbol="o",
            face_color="transparent",
            border_width=0.5,
            size=1,
            ndim=annotation_ndim,
            scale=self.image_data_model.get_scale(
                axes_to_collapse=self.axes_to_collapse
            )
            or None,
        )
        self.points_layer.events.data.connect(self._on_points_changed)

        # Shapes layer
        annotation_ndim = min(len(image_data.shape), 3)
        shapes_scale = self.image_data_model.get_scale(
            axes_to_collapse=self.axes_to_collapse
        )
        # Trim to match the (possibly clamped) annotation_ndim by taking
        # the trailing axes (Y/X[/Z]).
        if shapes_scale and len(shapes_scale) >= annotation_ndim:
            shapes_scale = shapes_scale[-annotation_ndim:]
        else:
            shapes_scale = None
        self.shapes_layer = self.viewer.add_shapes(
            name="Box prompts",
            edge_color="green",
            face_color="transparent",
            edge_width=2,
            ndim=annotation_ndim,
            scale=shapes_scale,
        )
