"""
ND Operation Widget for Interactive and Global ND Operations

ND Operations are operations that can be applied to N-dimensional image data,
such as segmentation, filtering, etc.

This module provides a widget that automatically generates form elements
for parameters defined in ND Operation dataclasses.
"""

import contextlib
import dataclasses
import math
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

#: One banner, four colourings. See _add_instructions_if_present.
_BANNER_STYLE = (
    "QLabel {{ font-size: 13px; font-weight: bold;"
    " color: {fg};"
    " background-color: {bg};"
    " border: 1px solid {border};"
    " border-radius: 4px; padding: 4px 6px; }}"
)

#: Instructions longer than SHORT_LINES lines show their first SHOWN_LINES, or
#: the operation's ``summary``, with a "More..." button for the rest.
SHORT_LINES = 5
SHOWN_LINES = 3


def _instructions_of(operation) -> tuple[str, str]:
    """An operation's (full, short) instructions; ("", "") if it has none.

    *short* is the ``summary`` given beside ``instructions`` in the same
    class (a subclass with instructions of its own does not get its
    parent's summary), else all of it up to SHORT_LINES lines, else the
    first SHOWN_LINES.
    """
    full = getattr(operation, "instructions", None)
    summary = None
    for klass in type(operation).__mro__:
        if "instructions" in vars(klass):
            summary = vars(klass).get("summary")
            break
    if not isinstance(full, str) or not full.strip():
        return "", ""
    full = full.strip("\n").rstrip()
    lines = [line for line in full.splitlines() if line.strip()]
    if isinstance(summary, str) and summary.strip():
        short = summary.strip()
    elif len(lines) <= SHORT_LINES:
        short = full
    else:
        short = "\n".join(lines[:SHOWN_LINES]) + " ..."
    return full, short


def _show_instructions(parent, operation, text):
    """The full instructions, in a window of their own."""
    from qtpy.QtWidgets import QMessageBox

    box = QMessageBox(parent)
    box.setWindowTitle(f"{type(operation).__name__}: instructions")
    box.setTextFormat(Qt.PlainText)  # "<name>" is not a tag
    box.setText(text)
    box.setStandardButtons(QMessageBox.Ok)
    box.exec_()


class NDOperationWidget(QWidget):
    """
    A widget that automatically generates form elements from dataclass parameters.

    This widget inspects the dataclass fields of a ND Operation (Interactive or Global)
    and creates appropriate Qt input widgets based on the field metadata.
    """

    # Signal emitted when any parameter value changes
    parameters_changed = Signal(dict)

    # Signal emitted when axis selection changes
    axis_changed = Signal(str)

    # Signal emitted when the starting model changes (training mode only).
    # Empty string means "from scratch".
    initial_model_changed = Signal(str)

    #: Shown first in the "Start from" combo. Not a model name, so it is
    #: translated to an empty ``initial_model_name`` on the way through.
    FROM_SCRATCH = "(train from scratch)"

    def _from_scratch(self) -> str:
        """The "Start from" combo's first entry. An operation whose empty
        start is not nothing -- YOLO starts from a stock model -- names it
        with ``FROM_SCRATCH_LABEL``."""
        return getattr(
            self.nd_operation, "FROM_SCRATCH_LABEL", self.FROM_SCRATCH
        )

    def __init__(
        self,
        nd_operation=None,
        parent=None,
        param_type_to_parse=None,
        show_axis_combo=True,
        model_role="inference",
    ):
        """
        Initialize the ND Operation widget.

        Args:
            nd_operation: The ND Operation instance (dataclass) to create parameter widgets for.
            parent: Parent widget.
            param_type_to_parse: Optional filter for parameter types. If specified, only fields
                with metadata['param_type'] matching this value will have widgets created.
                If None, all fields will have widgets created. This allows creating specialized
                widgets for specific parameter categories (e.g., 'training', 'inference', etc.).
            show_axis_combo: If True (default), automatically add the
                "Axis to Process" combo when the ND Operation declares
                ``supported_axes``.  Set to False when the parent app
                provides an alternate selector — for example the
                training tab swaps the axis combo for a "Patches to
                Process" combo populated from the project directory.
            model_role: What the model combo selects. "inference" (default)
                picks the model that predicts, and writes it through
                ``set_model``. "initial" picks the model training starts
                from, offers a "train from scratch" entry, and writes
                ``initial_model_name`` -- a different question with the same
                list of answers, so the two must not share a destination.
        """
        super().__init__(parent)

        self.nd_operation = nd_operation
        self.param_type_to_parse = param_type_to_parse
        self.show_axis_combo = show_axis_combo
        self.model_role = model_role

        self.parameter_widgets = {}  # Maps field names to widget instances
        self.parameter_values = {}  # Current parameter values
        self._enabled_by = {}  # Field name -> the checkbox that enables it
        # The project's ProjectSettings, or a callable returning it (or None).
        self.settings = None
        self._dependency_label = None  # Dependency status label widget
        self._remote_env_row = None  # Container for remote-env picker row
        self._instructions_text = None  # Instructions label widget
        self._axis_combo = None  # Axis selection combo box
        self.selected_axis = None  # Currently selected axis
        self._model_combo = None  # Model selection combo box
        # Optional "Patches to Process" combo (training mode only).
        self._patches_combo = None
        self._patches_label = None
        self.selected_patches = None

        # Main layout
        self.main_layout = QVBoxLayout(self)
        self.setLayout(self.main_layout)

        # Form layout for parameters
        self.form_layout = QFormLayout()
        self.main_layout.addLayout(self.form_layout)

        # Parse and create widgets if nd_operation is provided
        if nd_operation is not None:
            self.parse_parameters()

    def set_nd_operation(self, nd_operation):
        """
        Set the ND Operation instance and rebuild the parameter form.

        Args:
            nd_operation: The ND Operation instance (dataclass) to create parameter widgets for.
        """
        self.nd_operation = nd_operation
        settings = self._settings()
        if settings is not None and dataclasses.is_dataclass(nd_operation):
            settings.apply(nd_operation)
        self.clear_form()
        self.parse_parameters()

    def _settings(self):
        return self.settings() if callable(self.settings) else self.settings

    def _remember(self, field_name, value):
        """Save a changed value to the project, if one is open."""
        settings = self._settings()
        if settings is not None and self.nd_operation is not None:
            settings.remember(self.nd_operation, field_name, value)

    def clear_form(self):
        """Clear all parameter widgets from the form."""
        # Clear dependency status label if it exists
        if self._dependency_label is not None:
            self._dependency_label.deleteLater()
            self._dependency_label = None

        # Clear the remote-env picker row if it exists
        if self._remote_env_row is not None:
            self._remote_env_row.deleteLater()
            self._remote_env_row = None

        # Clear instructions widget if it exists
        if self._instructions_text is not None:
            self._instructions_text.deleteLater()
            self._instructions_text = None

        # Clear axis combo if it exists
        if self._axis_combo is not None:
            self._axis_combo.deleteLater()
            self._axis_combo = None

        # Clear model combo if it exists
        if self._model_combo is not None:
            self._model_combo.deleteLater()
            self._model_combo = None

        # Clear patches combo if it exists
        if self._patches_combo is not None:
            self._patches_combo.deleteLater()
            self._patches_combo = None
        if self._patches_label is not None:
            self._patches_label.deleteLater()
            self._patches_label = None

        # Clear existing widgets
        while self.form_layout.count():
            child = self.form_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.parameter_widgets.clear()
        self.parameter_values.clear()
        self._enabled_by = {}
        self.selected_axis = None
        self.selected_patches = None

    def parse_parameters(self):
        """
        Parse dataclass fields and create appropriate Qt widgets.

        If param_type_to_parse is set, only fields with metadata['param_type']
        matching that value will have widgets created. This allows filtering
        parameters by category (e.g., only training parameters, only inference
        parameters, etc.).
        """
        if not self.nd_operation or not dataclasses.is_dataclass(
            self.nd_operation
        ):
            return

        # Check if the ND Operation has instructions
        self._add_instructions_if_present()

        # Add axis selection if ND Operation supports multiple axes
        self._add_axis_selection_if_present()

        # Add the model combo. Separate from the axis block above: the
        # training form suppresses the axis combo but still wants a model
        # list, and while the two shared a method it could not have one.
        self._add_model_selection_if_present()

        # Get dataclass fields
        fields = dataclasses.fields(self.nd_operation)

        for field in fields:
            # Check if we should filter by param_type
            if self.param_type_to_parse is not None:
                # Only create widget if field's param_type matches param_type_to_parse
                metadata = field.metadata
                field_param_type = metadata.get("param_type", None)

                # Skip this field if param_type doesn't match
                if field_param_type != self.param_type_to_parse:
                    continue

            # Create widget for this field
            self._create_widget_for_field(field)

        # A field whose metadata names a checkbox ("enabled_by") is greyed
        # out while that checkbox is off.
        self._enabled_by = {
            f.name: f.metadata["enabled_by"]
            for f in fields
            if f.metadata.get("enabled_by")
            and f.name in self.parameter_widgets
        }
        self._refresh_enabled()

    def _is_on(self, name) -> bool:
        """A checkbox counts as on only if it is ticked and not greyed out
        itself -- a setting under a setting under an unticked box is off."""
        controller = self._enabled_by.get(name)
        if controller is not None and not self._is_on(controller):
            return False
        return bool(self.parameter_values.get(name, True))

    def _refresh_enabled(self):
        for name, controller in self._enabled_by.items():
            on = self._is_on(controller)
            widget = self.parameter_widgets[name]
            widget.setEnabled(on)
            label = self.form_layout.labelForField(widget)
            if label is not None:
                label.setEnabled(on)

    def _add_instructions_if_present(self):
        """
        Add dependency status banner and instructions label if present.
        """
        # --- Dependency status banner ---
        if hasattr(self.nd_operation, "are_dependencies_available"):
            deps_ok = self.nd_operation.are_dependencies_available()

            # Four states, not two. An op that runs in its own environment is
            # neither "available here" nor "unavailable", and an environment
            # that has yet to be built costs minutes and gigabytes on first
            # use -- which the user should hear before pressing the button,
            # not after. See napari_ai_lab/Segmenters/availability.py.
            from ..Segmenters.availability import State

            status = None
            if hasattr(self.nd_operation, "availability"):
                with contextlib.suppress(Exception):
                    status = self.nd_operation.availability()
            state = status.state if status is not None else None

            if state is State.WILL_BUILD:
                dep_text = "\u26a1 " + status.message
                dep_style = _BANNER_STYLE.format(
                    fg="#8a5a00", bg="#fff6e0", border="#e0b060"
                )
            elif state is State.READY:
                dep_text = "\u23f3 " + status.message
                dep_style = _BANNER_STYLE.format(
                    fg="#7a6a00", bg="#fbf7d6", border="#d8c860"
                )
            elif deps_ok:
                dep_text = "\u2705 Dependencies available"
                dep_style = _BANNER_STYLE.format(
                    fg="#1a7a1a", bg="#e6f4ea", border="#82c882"
                )
            else:
                dep_text = "\u26a0\ufe0f " + (
                    status.message
                    if status is not None
                    else "Dependencies not available \u2014 install required "
                    "packages to use this segmenter"
                )
                dep_style = _BANNER_STYLE.format(
                    fg="#b30000", bg="#fff0f0", border="#e08080"
                )
            self._dependency_label = QLabel(dep_text)
            self._dependency_label.setStyleSheet(dep_style)
            self._dependency_label.setWordWrap(True)
            self.main_layout.addWidget(self._dependency_label)

            # When deps are missing, offer a "Choose Environment..." picker
            # so the segmenter can be run remotely via appose -- but only for
            # operations that can actually do that. Augmenters run here or not
            # at all, and offering them an environment would promise something
            # that cannot happen.
            if not deps_ok and self._supports_remote_execution():
                self._add_remote_env_row()

        # --- Instructions: a few lines, the rest behind "More..." ---
        full, short = _instructions_of(self.nd_operation)
        if full:
            # One widget, so clearing the form removes the label and button.
            self._instructions_text = QWidget()
            row = QHBoxLayout(self._instructions_text)
            row.setContentsMargins(0, 0, 0, 0)
            label = QLabel(short)
            label.setTextFormat(Qt.PlainText)
            label.setStyleSheet("QLabel { font-size: 14px; color: #357; }")
            label.setWordWrap(True)
            row.addWidget(label, 1)
            if short != full:
                more = QPushButton("More...")
                more.setToolTip("All the instructions, in a window")
                more.clicked.connect(
                    lambda: _show_instructions(self, self.nd_operation, full)
                )
                row.addWidget(more, 0, Qt.AlignTop)
            self.main_layout.addWidget(self._instructions_text)

    def _supports_remote_execution(self) -> bool:
        """Whether this operation can run in another environment via appose.

        True when the class supplies its own ``get_execution_string``; the
        base implementation on GlobalSegmenterBase only raises, so inheriting
        it is a "no". Augmenters do not define the method at all, so they are
        a "no" as well.
        """
        method = getattr(type(self.nd_operation), "get_execution_string", None)
        if method is None:
            return False

        from ..Segmenters.GlobalSegmenters.GlobalSegmenterBase import (
            GlobalSegmenterBase,
        )

        return method is not GlobalSegmenterBase.get_execution_string

    def _add_remote_env_row(self):
        """Show current remote-env pin + a button to (re)pick one.

        Appears under the red 'Dependencies not available' banner so users
        can point the segmenter at an external environment via appose.
        """
        from ..Segmenters.execute_appose import get_registry

        seg_name = type(self.nd_operation).__name__
        pinned = get_registry().resolve(seg_name)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)

        status = QLabel(
            f"Remote env: <b>{pinned.name}</b>"
            if pinned
            else "Remote env: <i>none selected</i>"
        )
        status.setStyleSheet("QLabel { font-size: 12px; color: #444; }")
        row_layout.addWidget(status, stretch=1)

        btn = QPushButton(
            "Change Environment..." if pinned else "Choose Environment..."
        )
        btn.clicked.connect(lambda: self._on_choose_remote_env(status, btn))
        row_layout.addWidget(btn)

        self._remote_env_row = row
        self.main_layout.addWidget(row)

    def _on_choose_remote_env(self, status_label, button):
        """Open the RemoteEnvDialog and refresh the row on accept."""
        from ..apps.remote_env_dialog import RemoteEnvDialog

        seg_name = type(self.nd_operation).__name__
        dlg = RemoteEnvDialog(segmenter_class_name=seg_name, parent=self)
        if dlg.exec_() and dlg.selected_environment is not None:
            env = dlg.selected_environment
            status_label.setText(f"Remote env: <b>{env.name}</b>")
            button.setText("Change Environment...")

    def _add_axis_selection_if_present(self):
        """
        Add axis selection combo box if the ND Operation supports multiple axes.
        """
        if not self.show_axis_combo:
            return
        if hasattr(self.nd_operation, "supported_axes"):
            try:
                # Get supported axes directly from the ND Operation instance
                supported_axes = self.nd_operation.supported_axes

                # An operation with nothing to choose -- e.g. People, which
                # only ever runs on a colour photo -- sets show_axis_choice
                # False: no combo, but the run still needs the axis.
                if supported_axes and not getattr(
                    self.nd_operation, "show_axis_choice", True
                ):
                    existing_axis = getattr(
                        self.nd_operation, "selected_axis", None
                    )
                    self.selected_axis = (
                        existing_axis
                        if existing_axis in supported_axes
                        else supported_axes[0]
                    )
                    self.nd_operation.selected_axis = self.selected_axis
                    return

                if supported_axes and len(supported_axes) > 0:
                    from qtpy.QtWidgets import QComboBox

                    # Create axis selection combo box
                    self._axis_combo = QComboBox()

                    for axis in supported_axes:
                        self._axis_combo.addItem(axis)

                    # Restore previously selected axis if the segmenter already
                    # has one (e.g. when switching segmenters and coming back);
                    # otherwise default to the first supported axis.
                    existing_axis = getattr(
                        self.nd_operation, "selected_axis", None
                    )
                    if existing_axis and existing_axis in supported_axes:
                        self.selected_axis = existing_axis
                        self._axis_combo.setCurrentText(existing_axis)
                    else:
                        self.selected_axis = supported_axes[0]

                    # Connect value changes
                    self._axis_combo.currentTextChanged.connect(
                        self._on_axis_changed
                    )

                    # Add to form with label
                    axis_label = QLabel("Axis to Process:")
                    self.form_layout.addRow(axis_label, self._axis_combo)

                    print(
                        f"Added axis selection for {self.nd_operation.__class__.__name__}: {supported_axes}"
                    )

            except (TypeError, ValueError, AttributeError, RuntimeError) as e:
                print(
                    f"Could not get supported axes for {self.nd_operation.__class__.__name__}: {e}"
                )

    def _add_model_selection_if_present(self):
        """Add the model combo, if the ND Operation offers a model list.

        The same widget answers two different questions depending on
        ``model_role``: which model predicts, or which model training starts
        from. Both list what ``get_model_axis_map`` returns, and each writes
        somewhere of its own -- picking a starting model must not change what
        the segment tab predicts with.
        """
        if not hasattr(self.nd_operation, "get_model_axis_map"):
            return
        try:
            from qtpy.QtWidgets import QComboBox

            model_map = self.nd_operation.get_model_axis_map()
            if not model_map:
                return

            starting = self.model_role == "initial"
            self._model_combo = QComboBox()
            if starting:
                self._model_combo.addItem(self._from_scratch())
            for name in model_map:
                self._model_combo.addItem(name)

            # Restore what the segmenter already has, using blockSignals to
            # avoid overriding the already-restored axis selection.
            attr = "initial_model_name" if starting else "inference_model_name"
            existing_model = getattr(self.nd_operation, attr, None)
            if existing_model and existing_model in model_map:
                self._model_combo.blockSignals(True)
                self._model_combo.setCurrentText(existing_model)
                self._model_combo.blockSignals(False)
            elif not starting and hasattr(self.nd_operation, "set_model"):
                # The combo shows its first entry; make that the one used.
                self.nd_operation.set_model(self._model_combo.currentText())

            self._model_combo.currentTextChanged.connect(
                self._on_model_changed
            )
            self.form_layout.addRow(
                QLabel("Start from:" if starting else "Model:"),
                self._model_combo,
            )
        except (TypeError, ValueError, AttributeError, RuntimeError) as e:
            print(f"Could not add model combo: {e}")

    def _on_model_changed(self, model_name):
        """Handle model selection changes."""
        if self.model_role == "initial":
            name = "" if model_name == self._from_scratch() else model_name
            self.nd_operation.initial_model_name = name
            self.initial_model_changed.emit(name)
            return

        if hasattr(self.nd_operation, "set_model"):
            self.nd_operation.set_model(model_name)
        # Settings that belong to the model, such as its normalization.
        for name in getattr(self.nd_operation, "MODEL_LINKED", ()):
            self.set_parameter(name, getattr(self.nd_operation, name))

        # The axis combo is absent in training mode, where the parent app
        # supplies a "Patches to Process" combo instead.
        if self._axis_combo is not None:
            model_axis = self.nd_operation.get_model_axis_map().get(
                model_name, "YX"
            )
            self._axis_combo.setCurrentText(model_axis)

    def refresh_model_combo(self, select_name=None):
        """Re-populate model combo from nd_operation.get_model_axis_map(), optionally select a model."""
        if getattr(self, "_model_combo", None) is None:
            # No combo when there were no models; the first training makes one.
            self._model_combo = None
            self._add_model_selection_if_present()
            if self._model_combo is None:
                return
        model_map = self.nd_operation.get_model_axis_map()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        if self.model_role == "initial":
            self._model_combo.addItem(self._from_scratch())
        for name in model_map:
            self._model_combo.addItem(name)
        if select_name:
            self._model_combo.setCurrentText(select_name)
        self._model_combo.blockSignals(False)

    def set_parameters_enabled(self, names, enabled):
        """Enable or disable the widgets for *names*, ignoring absent ones."""
        for name in names:
            widget = self.parameter_widgets.get(name)
            if widget is not None:
                widget.setEnabled(enabled)

    def set_model_combo(self, name):
        """Set model combo to name without triggering signals."""
        if hasattr(self, "_model_combo") and self._model_combo is not None:
            self._model_combo.blockSignals(True)
            self._model_combo.setCurrentText(name)
            self._model_combo.blockSignals(False)
            if hasattr(self.nd_operation, "set_model"):
                self.nd_operation.set_model(name)

    def set_axis_combo(self, axis):
        """Set axis combo to axis without triggering signals."""
        if hasattr(self, "_axis_combo") and self._axis_combo:
            self._axis_combo.blockSignals(True)
            self._axis_combo.setCurrentText(axis)
            self._axis_combo.blockSignals(False)
            self.selected_axis = axis
            self.nd_operation.selected_axis = axis

    def _on_axis_changed(self, axis_text):
        """Handle axis selection changes."""
        self.selected_axis = axis_text
        self.nd_operation.selected_axis = axis_text
        print(f"Selected axis: {axis_text}")
        # Emit signal so external code can react to axis changes
        self.axis_changed.emit(axis_text)

    def _create_widget_for_field(self, field):
        """
        Create an appropriate Qt widget for a dataclass field.

        Args:
            field: The dataclass field to create a widget for.
        """
        metadata = field.metadata
        field_name = field.name
        field_type = metadata.get("type", "str")

        # Get constraints from metadata
        min_val = metadata.get("min", None)
        max_val = metadata.get("max", None)
        step = metadata.get("step", 1)

        # Get current value from ND Operation instance, fallback to metadata default
        if self.nd_operation and hasattr(self.nd_operation, field_name):
            current_val = getattr(self.nd_operation, field_name)
        else:
            current_val = metadata.get("default", None)

        # Store current value
        self.parameter_values[field_name] = current_val

        # Create label
        # A field may name itself in words ("label") and explain itself in a
        # tooltip ("help"); otherwise its name, title-cased.
        label = QLabel(
            metadata.get("label") or field_name.replace("_", " ").title()
        )
        if metadata.get("help"):
            label.setToolTip(metadata["help"])

        # Create appropriate widget based on field type
        if field_type == "int":
            widget = self._create_int_widget(
                field_name, min_val, max_val, current_val, step
            )
        elif field_type == "float":
            widget = self._create_float_widget(
                field_name, min_val, max_val, current_val, step
            )
        elif field_type == "bool":
            widget = self._create_bool_widget(field_name, current_val)
        elif field_type == "str" and "choices" in metadata:
            widget = self._create_choice_widget(
                field_name, metadata["choices"], current_val
            )
        elif field_type == "file":
            widget = self._create_file_widget(
                field_name, metadata.get("file_type", "file"), current_val
            )
        elif field_type == "str":
            widget = self._create_text_widget(field_name, current_val)
        else:
            # Default to a generic widget (could be extended for strings, etc.)
            widget = QLabel(f"Unsupported type: {field_type}")

        # Store widget reference
        self.parameter_widgets[field_name] = widget
        if metadata.get("help"):
            widget.setToolTip(metadata["help"])

        # Add to form layout
        self.form_layout.addRow(label, widget)

    def _create_text_widget(self, field_name: str, current_val):
        """A free-text field; the value is taken when editing finishes."""
        line_edit = QLineEdit("" if current_val is None else str(current_val))
        line_edit.editingFinished.connect(
            lambda name=field_name, w=line_edit: self._on_parameter_changed(
                name, w.text()
            )
        )
        return line_edit

    def _create_int_widget(
        self,
        field_name: str,
        min_val: int | None,
        max_val: int | None,
        default_val: int | None,
        step: int,
    ):
        """Create an integer input widget (spinbox with optional slider)."""
        # Create horizontal layout for spinbox and optional slider
        widget_layout = QHBoxLayout()
        container = QWidget()
        container.setLayout(widget_layout)

        # Create spinbox
        spinbox = QSpinBox()
        if min_val is not None:
            spinbox.setMinimum(min_val)
        if max_val is not None:
            spinbox.setMaximum(max_val)
        if default_val is not None:
            spinbox.setValue(default_val)
        spinbox.setSingleStep(step)

        widget_layout.addWidget(spinbox)

        # Add slider if range is reasonable (not too large)
        slider = None
        if (
            min_val is not None
            and max_val is not None
            and (max_val - min_val) <= 1000
        ):
            slider = QSlider()
            slider.setOrientation(Qt.Orientation.Horizontal)
            slider.setMinimum(min_val)
            slider.setMaximum(max_val)
            if default_val is not None:
                slider.setValue(default_val)
            slider.setSingleStep(step)

            widget_layout.addWidget(slider)

            # Connect spinbox and slider (visual sync only)
            spinbox.valueChanged.connect(slider.setValue)
            slider.valueChanged.connect(spinbox.setValue)

        # Fires on arrows, slider and Enter/Tab, not on each typed digit.
        spinbox.setKeyboardTracking(False)
        spinbox.valueChanged.connect(
            lambda value, name=field_name: self._on_parameter_changed(
                name, value
            )
        )

        # Store both widgets for easy access
        container.spinbox = spinbox
        container.slider = slider

        return container

    def _create_float_widget(
        self,
        field_name: str,
        min_val: float | None,
        max_val: float | None,
        default_val: float | None,
        step: float,
    ):
        """Create a float input widget: a spinbox, with a slider if the range is small."""
        spinbox = QDoubleSpinBox()

        # Decimals first, and enough of them to show the step: a learning rate
        # of 1e-5 in a 3-decimal box is stored as 0 and trains nothing.
        decimals = (
            3 if step <= 0 else max(1, min(8, -math.floor(math.log10(step))))
        )
        spinbox.setDecimals(decimals)

        if min_val is not None:
            spinbox.setMinimum(min_val)
        if max_val is not None:
            spinbox.setMaximum(max_val)
        if default_val is not None:
            spinbox.setValue(default_val)
        spinbox.setSingleStep(step)

        # Fires on arrows, slider and Enter/Tab, not on each typed digit.
        spinbox.setKeyboardTracking(False)
        spinbox.valueChanged.connect(
            lambda value, name=field_name: self._on_parameter_changed(
                name, value
            )
        )

        # A slider too, if the range is at most 1000 steps.
        if (
            min_val is None
            or max_val is None
            or step <= 0
            or (max_val - min_val) / step > 1000
        ):
            return spinbox

        slider = QSlider()
        slider.setOrientation(Qt.Orientation.Horizontal)
        slider.setMaximum(round((max_val - min_val) / step))

        def sync_slider():
            # Slider position for the box value, without firing the slider.
            slider.blockSignals(True)
            slider.setValue(round((spinbox.value() - min_val) / step))
            slider.blockSignals(False)

        sync_slider()
        spinbox.valueChanged.connect(lambda _value: sync_slider())
        slider.valueChanged.connect(
            lambda tick: spinbox.setValue(min_val + tick * step)
        )

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(spinbox)
        layout.addWidget(slider)
        container.spinbox = spinbox
        container.slider = slider
        container.sync_slider = sync_slider
        return container

    def _create_bool_widget(self, field_name: str, default_val: bool | None):
        """Create a boolean input widget (checkbox)."""
        checkbox = QCheckBox()

        if default_val is not None:
            checkbox.setChecked(default_val)

        # Connect value changes
        checkbox.toggled.connect(
            lambda checked, name=field_name: self._on_parameter_changed(
                name, checked
            )
        )

        return checkbox

    def _create_choice_widget(
        self, field_name: str, choices: list, default_val: str | None
    ):
        """Create a choice widget (combobox) for string parameters with predefined options."""
        from qtpy.QtWidgets import QComboBox

        combobox = QComboBox()

        for choice in choices:
            combobox.addItem(choice)

        if default_val is not None and default_val in choices:
            combobox.setCurrentText(default_val)

        # Connect value changes
        combobox.currentTextChanged.connect(
            lambda text, name=field_name: self._on_parameter_changed(
                name, text
            )
        )

        return combobox

    def _create_file_widget(
        self, field_name: str, file_type: str, current_val: str | None
    ):
        """Create a file/directory picker widget."""
        from qtpy.QtWidgets import (
            QFileDialog,
            QHBoxLayout,
            QLineEdit,
            QPushButton,
        )

        # Create container widget
        container = QWidget()
        layout = QHBoxLayout()
        container.setLayout(layout)

        # Create text field to show selected path
        line_edit = QLineEdit()
        if current_val:
            line_edit.setText(current_val)
        line_edit.setPlaceholderText("No file/directory selected")

        # Create browse button
        browse_btn = QPushButton("Browse...")

        def browse_for_path():
            if file_type == "directory":
                path = QFileDialog.getExistingDirectory(
                    self, f"Select {field_name.replace('_', ' ').title()}"
                )
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, f"Select {field_name.replace('_', ' ').title()}"
                )

            if path:
                line_edit.setText(path)
                self._on_parameter_changed(field_name, path)

        browse_btn.clicked.connect(browse_for_path)

        # Connect text changes
        line_edit.textChanged.connect(
            lambda text, name=field_name: self._on_parameter_changed(
                name, text
            )
        )

        # Add widgets to layout
        layout.addWidget(line_edit)
        layout.addWidget(browse_btn)
        layout.setContentsMargins(0, 0, 0, 0)

        # Store references for easy access
        container.line_edit = line_edit
        container.browse_btn = browse_btn

        return container

    def _on_parameter_changed(self, field_name: str, value: Any):
        """
        Handle parameter value changes.

        Args:
            field_name: Name of the parameter that changed.
            value: New value of the parameter.
        """
        self.parameter_values[field_name] = value
        self._remember(field_name, value)
        if field_name in self._enabled_by.values():
            self._refresh_enabled()
        self.parameters_changed.emit(self.parameter_values.copy())

    def get_parameters(self) -> dict[str, Any]:
        """
        Get current parameter values.

        Returns:
            dict: Dictionary of parameter names to current values.
        """
        return self.parameter_values.copy()

    def set_parameter(self, field_name: str, value: Any):
        """
        Set a single parameter value programmatically.

        Args:
            field_name: Name of the parameter to set.
            value: Value to set for the parameter.
        """
        if field_name in self.parameter_widgets:
            widget = self.parameter_widgets[field_name]

            # Set value based on widget type
            if hasattr(widget, "line_edit"):  # File widget
                widget.line_edit.setText(str(value))
            elif hasattr(widget, "spinbox"):  # Integer widget with spinbox
                # Set in code: not a change by the user, so no signal.
                widget.spinbox.blockSignals(True)
                widget.spinbox.setValue(value)
                widget.spinbox.blockSignals(False)
                if hasattr(widget, "sync_slider"):
                    widget.sync_slider()
                elif widget.slider is not None:
                    widget.slider.blockSignals(True)
                    widget.slider.setValue(value)
                    widget.slider.blockSignals(False)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(value)
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif hasattr(widget, "setCurrentText"):  # ComboBox
                widget.setCurrentText(str(value))

            # Update stored value
            self.parameter_values[field_name] = value
            self._remember(field_name, value)

    def set_parameters(self, parameters: dict[str, Any]):
        """
        Set parameter values programmatically.

        Args:
            parameters: Dictionary of parameter names to values.
        """
        for field_name, value in parameters.items():
            self.set_parameter(field_name, value)

    def update_nd_operation_parameters(self):
        """
        Update the ND Operation instance with current parameter values from the widget.

        Updates the ND Operation instance in-place with the current form values.
        """
        if not self.nd_operation:
            raise ValueError("No ND Operation instance set")

        # Update ND Operation parameters with current form values
        for field_name, value in self.parameter_values.items():
            if hasattr(self.nd_operation, field_name):
                setattr(self.nd_operation, field_name, value)

        return self.nd_operation

    def sync_nd_operation_instance(self, nd_operation_instance):
        """
        Sync an existing ND Operation instance with current parameter values from the widget.

        Args:
            nd_operation_instance: Existing ND Operation instance to update with current widget values.

        Returns:
            The same ND Operation instance with updated parameter values.
        """
        if nd_operation_instance is None:
            return None

        # Update each parameter in the ND Operation instance
        for field_name, value in self.parameter_values.items():
            if hasattr(nd_operation_instance, field_name):
                setattr(nd_operation_instance, field_name, value)
            else:
                print(
                    f"Warning: ND Operation instance has no attribute '{field_name}'"
                )

        return nd_operation_instance

    def get_selected_axis(self):
        """
        Get the currently selected axis configuration.

        Returns:
            str: The selected axis configuration (e.g., "YX", "ZYX", etc.) or None if no axis selected.
        """
        return self.selected_axis

    def set_selected_axis(self, axis):
        """
        Set the selected axis configuration.

        Args:
            axis (str): The axis configuration to select.
        """
        if self._axis_combo is not None:
            index = self._axis_combo.findText(axis)
            if index >= 0:
                self._axis_combo.setCurrentIndex(index)
                self.selected_axis = axis
            else:
                print(f"Warning: Axis '{axis}' not found in available options")

    # ------------------------------------------------------------------
    # "Patches to Process" combo (training mode)
    # ------------------------------------------------------------------
    def set_patches_options(self, directory_names, current=None):
        """Populate (or refresh) the "Patches to Process" combo.

        This replaces the per-segmenter axis selection on the training
        form with a list of patch subdirectories that actually exist on
        disk (e.g. ``patches_axis_yxc``).  The combo is created on first
        call and re-populated on subsequent calls.

        Args:
            directory_names: Iterable of subdirectory names to offer.
            current: Optional name to preselect.  If omitted (or not in
                ``directory_names``), the first entry is selected.
        """
        from qtpy.QtWidgets import QComboBox

        names = list(directory_names) if directory_names else []

        if self._patches_combo is None:
            self._patches_combo = QComboBox()
            self._patches_label = QLabel("Patches to Process:")
            self._patches_combo.currentTextChanged.connect(
                self._on_patches_changed
            )
            self.form_layout.addRow(self._patches_label, self._patches_combo)

        self._patches_combo.blockSignals(True)
        self._patches_combo.clear()
        for name in names:
            self._patches_combo.addItem(name)
        if current and current in names:
            self._patches_combo.setCurrentText(current)
            self.selected_patches = current
        elif names:
            self.selected_patches = names[0]
            self._patches_combo.setCurrentIndex(0)
        else:
            self.selected_patches = None
        self._patches_combo.blockSignals(False)

    def _on_patches_changed(self, name):
        """Handle changes to the patches-to-process combo."""
        self.selected_patches = name or None

    def get_selected_patches(self):
        """Return the currently selected patches subdirectory name.

        Returns:
            str or None:  Name of the selected ``patches_axis_*``
            subdirectory, or ``None`` when the combo is empty / hasn't
            been populated.
        """
        return self.selected_patches
