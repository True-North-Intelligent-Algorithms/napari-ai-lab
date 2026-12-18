"""
ND Easy Augment - Augmentation interface with dynamic parameter controls.

This module provides an interface for data augmentation with support for
different augmentation frameworks (SimpleAugmenter, AlbumentationsAugmenter, etc.).
Uses nd_operation_widget for dynamic parameter controls based on selected augmenter.
"""

import napari
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..Augmenters import AugmenterBase
from ..models import ImageDataModel
from ..utilities import ProcessorThread, QtProgressLogger, SliceProcessor
from ..utility import get_supported_axes_from_shape
from ..widgets.nd_operation_widget import NDOperationWidget
from .base_nd_app import DEFAULT_ANNOTATION_NAME, BaseNDApp


class NDEasyAugment(BaseNDApp):
    """
    Augmentation app with dynamic parameter controls.

    Provides combo box selection of different augmenters and displays
    their parameters using nd_operation_widget.
    """

    def __init__(
        self,
        viewer: "napari.viewer.Viewer",
        image_data_model: "ImageDataModel" = None,
        embedded: bool = False,
        axes_to_collapse: str | list[str] | None = None,
    ):
        super().__init__(viewer, image_data_model)
        self.embedded = embedded
        self.axes_to_collapse = axes_to_collapse
        self.augmenter_cache = {}  # Cache for augmenter instances
        # Asked before augmenting; NDAILab offers a save first.
        self.before_augment = lambda: True

        # Create Qt progress logger
        self.progress_logger = QtProgressLogger()

        self.setup_ui()

    def setup_ui(self):
        """Set up the user interface."""
        self.setLayout(QVBoxLayout())

        # Which annotation layer to augment from. Inside the AI Lab this is
        # the Label tab's "Active Annotation Layer" -- the same list and the
        # same choice, shown here too (attach_annotation_choice). Hidden
        # until then.
        self.annotations_row = QWidget()
        row = QHBoxLayout(self.annotations_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Annotations:"))
        self.annotations_combo = QComboBox()
        self.annotations_combo.setToolTip(
            "The annotation layer to make patches from. Each layer other "
            "than the default gets its own patch set, patches_axis_<axes>_"
            "<layer>, so Train can pick between them."
        )
        row.addWidget(self.annotations_combo, 1)
        self.annotations_row.setVisible(False)
        self.layout().addWidget(self.annotations_row)

        # Patch mode selection (first — determines how patch positions are sampled)
        self.patch_mode_label = QLabel("Patch Mode:")
        self.layout().addWidget(self.patch_mode_label)

        self.patch_mode_combo = QComboBox()
        self.patch_mode_combo.addItems(ImageDataModel.get_patch_modes())
        self.layout().addWidget(self.patch_mode_combo)

        # Boxes-layer source for `from_label_boxes` mode.
        # "Label box"          → read crops from labels/input0 + labels/truth0  (2D)
        # "3D Bounding Boxes"  → read crops from labels3d/input0 + labels3d/truth0 (3D)
        self.boxes_layer_label = QLabel("Boxes Layer:")
        self.layout().addWidget(self.boxes_layer_label)
        self.boxes_layer_combo = QComboBox()
        self.boxes_layer_combo.addItems(["Label box", "3D Bounding Boxes"])
        self.layout().addWidget(self.boxes_layer_combo)

        # YOLO crops only: photos to keep out of the crop set -- a held-back
        # test set, labelled for checking but never trained on. A list of
        # photo names, one a line, in a .txt file in the project folder.
        self.leave_out_label = QLabel("Leave out photos listed in:")
        self.layout().addWidget(self.leave_out_label)
        self.leave_out_combo = QComboBox()
        self.leave_out_combo.setToolTip(
            "A .txt file in the project folder naming photos, one a line, "
            "to keep out of training even if they have boxes."
        )
        self.layout().addWidget(self.leave_out_combo)

        # Add Augmenter selection
        self.augmenter_label = QLabel("Augmenter:")
        self.layout().addWidget(self.augmenter_label)

        self.augmenter_combo = QComboBox()
        self.augmenter_combo.currentTextChanged.connect(
            self._on_augmenter_changed
        )
        self.layout().addWidget(self.augmenter_combo)

        # Create augmentation parameter form (separate from base parameter_form)
        # This parses "augmentation" param_type instead of "inference"
        self.augmentation_form = NDOperationWidget(
            param_type_to_parse="augmentation"
        )
        self.augmentation_form.settings = self._project_settings
        self.layout().addWidget(self.augmentation_form)

        # Patch size and count rows, each a widget so a box-crop augmenter,
        # which has its own crop size and count, can hide them.
        def _row(label, spinbox):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(QLabel(label))
            row_layout.addWidget(spinbox)
            self.layout().addWidget(row)
            return row

        self.patch_size_xy_spinbox = QSpinBox()
        self.patch_size_xy_spinbox.setMinimum(16)
        self.patch_size_xy_spinbox.setMaximum(2048)
        self.patch_size_xy_spinbox.setValue(128)
        self.patch_size_xy_spinbox.setSingleStep(16)
        self.patch_size_xy_row = _row(
            "Patch Size (XY):", self.patch_size_xy_spinbox
        )

        self.patch_size_z_spinbox = QSpinBox()
        self.patch_size_z_spinbox.setMinimum(1)
        self.patch_size_z_spinbox.setMaximum(512)
        self.patch_size_z_spinbox.setValue(32)
        self.patch_size_z_spinbox.setSingleStep(4)
        self.patch_size_z_row = _row(
            "Patch Size (Z):", self.patch_size_z_spinbox
        )

        self.num_patches_spinbox = QSpinBox()
        self.num_patches_spinbox.setMinimum(1)
        self.num_patches_spinbox.setMaximum(10000)
        self.num_patches_spinbox.setValue(200)
        self.num_patches_spinbox.setSingleStep(10)
        self.num_patches_row = _row(
            "Number of Patches:", self.num_patches_spinbox
        )

        # Remembered by the project: a patch size that reset to 128 on
        # restart is what design 0007 was written after.
        for key, spinbox in self._remembered_spinboxes().items():
            spinbox.valueChanged.connect(
                lambda value, key=key: self._remember(key, value)
            )

        # Add buttons for augmentation operations
        buttons_layout = QHBoxLayout()

        self.perform_augmentation_button = QPushButton("Perform Augmentations")
        self.perform_augmentation_button.clicked.connect(
            self._on_perform_augmentations
        )
        buttons_layout.addWidget(self.perform_augmentation_button)

        self.delete_augmentations_button = QPushButton("Delete Augmentations")
        self.delete_augmentations_button.clicked.connect(
            self._on_delete_augmentations
        )
        buttons_layout.addWidget(self.delete_augmentations_button)

        self.show_patches_button = QPushButton("Show Patches")
        self.show_patches_button.clicked.connect(self._on_show_patches)
        buttons_layout.addWidget(self.show_patches_button)

        self.layout().addLayout(buttons_layout)

        # Add stretch before progress widget to push it to bottom
        self.layout().addStretch()

        # Add progress logger widget at bottom (stretch factor 1 to fill available space)
        self.layout().addWidget(self.progress_logger.get_widget(), 1)

        # Populate augmenter combo with registered frameworks
        self._populate_augmenter_combo()
        self._restore_settings()

    #: The settings.json section for this tab's own widgets.
    SETTINGS_SECTION = "Augment"

    def _remembered_spinboxes(self):
        return {
            "patch_size_xy": self.patch_size_xy_spinbox,
            "patch_size_z": self.patch_size_z_spinbox,
            "num_patches": self.num_patches_spinbox,
        }

    def _remember(self, key, value):
        settings = self._project_settings()
        if settings is not None:
            settings.set(self.SETTINGS_SECTION, key, value)

    def _restore_settings(self):
        """Put back the project's spinbox values and augmenter settings."""
        settings = self._project_settings()
        if settings is None:
            return
        saved = settings.section(self.SETTINGS_SECTION)
        for key, spinbox in self._remembered_spinboxes().items():
            if isinstance(saved.get(key), int):
                spinbox.setValue(saved[key])
        self.sync_augmenter_parameters()

    def _populate_augmenter_combo(self):
        """Populate the augmenter combo box with registered frameworks."""
        # Clear existing items
        self.augmenter_combo.clear()

        # Get registered frameworks
        frameworks = AugmenterBase.get_registered_frameworks()

        if frameworks:
            # Sort augmenter names alphabetically
            framework_names = sorted(frameworks.keys())
            self.augmenter_combo.addItems(framework_names)

            # Trigger selection of first augmenter to populate the form
            if self.augmenter_combo.count() > 0:
                self.augmenter_combo.setCurrentIndex(0)
                self._on_augmenter_changed(self.augmenter_combo.currentText())
        else:
            self.augmenter_combo.addItem("No augmenters available")

    def _on_augmenter_changed(self, augmenter_name: str):
        """Handle augmenter selection change."""
        if augmenter_name == "No augmenters available":
            return

        print(f"Selected augmenter: {augmenter_name}")

        # Check if we already have this augmenter in cache
        if augmenter_name in self.augmenter_cache:
            augmenter = self.augmenter_cache[augmenter_name]
            print(f"Using cached augmenter: {augmenter_name}")
        else:
            # Get the augmenter class from registry
            augmenter_class = AugmenterBase.get_framework(augmenter_name)

            if augmenter_class is None:
                print(f"Warning: Could not find augmenter: {augmenter_name}")
                return

            # Create new instance and cache it
            augmenter = augmenter_class()
            self.augmenter_cache[augmenter_name] = augmenter
            print(f"Created new augmenter instance: {augmenter_name}")
            print(f"Augmenter type: {type(augmenter)}")
            print(
                f"Augmenter has get_parameters_dict: {hasattr(augmenter, 'get_parameters_dict')}"
            )
            if hasattr(augmenter, "get_parameters_dict"):
                print(
                    f"Augmenter parameters: {augmenter.get_parameters_dict()}"
                )

        # Store current augmenter
        self.augmenter = augmenter
        self.sync_augmenter_parameters()

    def sync_augmenter_parameters(self):

        if not hasattr(self, "augmenter") or self.augmenter is None:
            return

        # Filter axes based on current image shape
        if self.image_layer is not None and hasattr(
            self.augmenter, "_potential_axes"
        ):
            filtered = get_supported_axes_from_shape(
                self.image_layer.data.shape,
                self.augmenter._potential_axes,
                getattr(self.image_data_model, "axis_types", "U"),
            )
            self.augmenter.supported_axes = filtered

            # if the current selected axis is not in the filtered list, reset it to the first available axis
            if (
                hasattr(self.augmenter, "selected_axis")
                and self.augmenter.selected_axis not in filtered
                and filtered
            ):
                self.augmenter.selected_axis = filtered[0]

        # Set the new augmenter in the form - this rebuilds the UI with new parameters
        self.augmentation_form.set_nd_operation(self.augmenter)
        self._show_controls_for_augmenter()

    # ------------------------------------------------------------------
    # YOLO crops: an augmenter that makes a whole training set from a box
    # layer (makes_box_crops), rather than patches slice by slice.
    # ------------------------------------------------------------------

    #: The boxes-layer choices of the patch augmenters' from_label_boxes mode.
    LABEL_BOX_SOURCES = ("Label box", "3D Bounding Boxes")

    def set_box_sources(self, sources):
        """The label box layers shown in the viewer, from the app's profile."""
        self._box_sources = tuple(sources)
        self._show_controls_for_augmenter()

    def _makes_box_crops(self):
        return getattr(
            getattr(self, "augmenter", None), "makes_box_crops", False
        )

    def _show_controls_for_augmenter(self):
        """Show the controls the selected augmenter uses.

        YOLO crops has its own crop size and count, and takes its boxes from
        a box annotation layer -- so the patch rows go, and the boxes-layer
        combo lists the project's box layers instead of the label boxes.
        """
        crops = self._makes_box_crops()
        for widget in (
            self.patch_mode_label,
            self.patch_mode_combo,
            self.patch_size_z_row,
        ):
            widget.setVisible(not crops)
        self.boxes_layer_label.setText(
            "Box layer:" if crops else "Boxes Layer:"
        )
        # Patch size and count are the crop size and crops per photo. Each
        # mode keeps its own values: 128 px suits a cell patch, not a photo.
        mode = "crops" if crops else "patches"
        old = getattr(self, "_size_mode", "patches")
        if old != mode:
            saved = self.__dict__.setdefault("_size_values", {})
            saved[old] = (
                self.patch_size_xy_spinbox.value(),
                self.num_patches_spinbox.value(),
            )
            default = (
                (self.augmenter.crop_size, self.augmenter.crops_per_photo)
                if crops
                else (128, 200)
            )
            size, count = saved.get(mode, default)
            self.patch_size_xy_spinbox.setValue(size)
            self.num_patches_spinbox.setValue(count)
            self._size_mode = mode

        current = self.boxes_layer_combo.currentText()
        self.boxes_layer_combo.blockSignals(True)
        self.boxes_layer_combo.clear()
        if crops:
            from ..utilities.box_annotations import box_folders

            project = getattr(self.image_data_model, "parent_directory", None)
            for folder in box_folders(project) if project else []:
                self.boxes_layer_combo.addItem(
                    folder or "Box annotations", folder
                )
        else:
            sources = getattr(self, "_box_sources", self.LABEL_BOX_SOURCES)
            for name in sources:
                self.boxes_layer_combo.addItem(name, name)
        index = self.boxes_layer_combo.findText(current)
        self.boxes_layer_combo.setCurrentIndex(max(index, 0))
        self.boxes_layer_combo.blockSignals(False)
        # A choice of one is no choice: shown only with two or more.
        many = crops or self.boxes_layer_combo.count() > 1
        self.boxes_layer_label.setVisible(many)
        self.boxes_layer_combo.setVisible(many)

        self.leave_out_label.setVisible(crops)
        self.leave_out_combo.setVisible(crops)
        current = self.leave_out_combo.currentText()
        self.leave_out_combo.clear()
        self.leave_out_combo.addItem(self.LEAVE_OUT_NONE)
        if crops:
            project = getattr(self.image_data_model, "parent_directory", None)
            if project is not None:
                self.leave_out_combo.addItems(
                    sorted(p.name for p in project.glob("*.txt"))
                )
        index = self.leave_out_combo.findText(current)
        self.leave_out_combo.setCurrentIndex(max(index, 0))

    LEAVE_OUT_NONE = "(none)"

    def _left_out_stems(self):
        """Stems of the photos the leave-out list names; empty for none."""
        name = self.leave_out_combo.currentText()
        project = getattr(self.image_data_model, "parent_directory", None)
        if name == self.LEAVE_OUT_NONE or not name or project is None:
            return set()
        from pathlib import Path

        stems = set()
        for line in (project / name).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                stems.add(Path(line).stem)
        return stems

    def _label_boxes(self):
        """The project's 2D label boxes, stem -> [(l, t, r, b), ...] in pixels."""
        from pathlib import Path

        out = {}
        for row in self.image_data_model.load_existing_boxes():
            if row.get("middle_positions"):
                continue
            out.setdefault(Path(row["file_name"]).stem, []).append(
                tuple(
                    float(row[k]) for k in ("xstart", "ystart", "xend", "yend")
                )
            )
        return out

    def _crop_dir(self, folder):
        """Where a box layer's crop set goes: patches/yolo_<layer>/."""
        return self.image_data_model.get_patches_directory() / (
            f"yolo_{folder or 'boxes'}"
        )

    def _make_box_crops(self):
        """Write the selected box layer's crop set, for the Train tab."""
        from qtpy.QtWidgets import QApplication

        from ..utilities.box_annotations import read_class_names
        from ..utilities.box_crops import labelled_photos

        model = self.image_data_model
        project = getattr(model, "parent_directory", None)
        if project is None:
            QMessageBox.warning(self, "YOLO crops", "Open a project first.")
            return
        if self.boxes_layer_combo.count() == 0:
            QMessageBox.warning(
                self, "YOLO crops", "The project has no box layers yet."
            )
            return
        folder = self.boxes_layer_combo.currentData() or ""
        layer = self.boxes_layer_combo.currentText()

        # The boxes on screen are saved when the image changes; save now, so
        # the photo being worked on counts as it looks.
        ai_lab = getattr(self, "ai_lab", None)
        if ai_lab is not None and hasattr(ai_lab, "_save_box_annotations"):
            ai_lab._save_box_annotations()
            ai_lab._save_boxes()

        self.augmenter = self.augmentation_form.sync_nd_operation_instance(
            self.augmenter
        )
        self.augmenter.crop_size = self.patch_size_xy_spinbox.value()
        self.augmenter.crops_per_photo = self.num_patches_spinbox.value()
        self.progress_logger.clear()
        photos = labelled_photos(
            project,
            folder,
            model.get_image_paths(),
            model.load_image,
            label_boxes=self._label_boxes(),
        )
        left_out = self._left_out_stems()
        if left_out:
            kept = [p for p in photos if p.stem not in left_out]
            self.progress_logger.log_info(
                f"Leaving out {len(photos) - len(kept)} complete photos listed "
                f"in {self.leave_out_combo.currentText()}"
            )
            photos = kept
        marked = sum(p.regions is not None for p in photos)
        if marked:
            self.progress_logger.log_info(
                f"{marked} of them marked up: only inside their label boxes"
            )
        names = read_class_names(project, folder)
        class_names = (
            [names.get(i, f"class{i}") for i in range(max(names) + 1)]
            if names
            else None
        )
        out = self._crop_dir(folder)
        self.progress_logger.log_info(
            f"{layer}: {len(photos)} complete photos -> {out}"
        )
        self.progress_logger.log_info(
            f"Each training photo with boxes gives 1 whole + "
            f"{self.augmenter.crops_per_photo} crops of "
            f"{self.augmenter.crop_size} px; one complete and empty, only "
            f"itself whole"
        )

        def progress(done, total, stem):
            self.progress_logger.update_progress(done, total, stem)
            # Runs on the GUI thread; let the log and bar repaint.
            QApplication.processEvents()

        self.perform_augmentation_button.setEnabled(False)
        try:
            summary = self.augmenter.write(
                photos,
                out,
                class_names=class_names,
                source=(
                    f"box_annotations/{folder}"
                    if folder
                    else "box_annotations"
                ),
                progress=progress,
            )
        except (ValueError, OSError, ImportError) as e:
            self.progress_logger.log_error(f"YOLO crops failed: {e}")
            return
        finally:
            self.perform_augmentation_button.setEnabled(True)
        self.progress_logger.log_info(
            f"✅ {summary['train']} training images from "
            f"{summary['photos'] - summary['val_photos']} photos, "
            f"{summary['val']} validation images from {summary['val_photos']} "
            f"photos ({', '.join(summary['val_names'])}). "
            f"Train at imgsz {summary['imgsz']}."
        )
        segment = getattr(ai_lab, "segment_widget", None)
        if segment is not None and hasattr(segment, "_refresh_patches_combo"):
            segment._refresh_patches_combo()

    def _show_box_crops(self, limit=300):
        """Open the selected layer's crop set in a second viewer, boxes on."""
        import numpy as np
        from skimage.io import imread

        from ..utilities.box_annotations import read_yolo_boxes
        from ..utilities.box_crops import PAD_GREY, read_pairs

        folder = self.boxes_layer_combo.currentData() or ""
        out = self._crop_dir(folder)
        if not (out / "pairs.json").is_file():
            QMessageBox.warning(
                self,
                "No Crops",
                "No crops for this box layer. Make them first.",
            )
            return
        pairs = read_pairs(out)
        images = pairs["images"][:limit]
        labels = pairs["labels"][:limit]
        size = int(pairs["imgsz"])
        # Whole photos are not square: each sits top-left on a grey square,
        # so all stack.
        stack = np.full((len(images), size, size, 3), PAD_GREY, np.uint8)
        rects = []
        for k, (image, label) in enumerate(zip(images, labels, strict=True)):
            img = imread(image)[..., :3]
            h, w = img.shape[:2]
            stack[k, :h, :w] = img
            boxes, _ = read_yolo_boxes(label, h, w)
            rects += [np.column_stack([np.full(4, k), b]) for b in boxes]

        viewer = napari.Viewer(title=f"YOLO crops: {out.name}")
        viewer.add_image(stack, name="crops", rgb=True)
        viewer.add_shapes(
            rects,
            shape_type="rectangle",
            edge_color="yellow",
            face_color="transparent",
            edge_width=3,
            name="boxes",
        )
        n_val = int(pairs["val_size"])
        first_val = len(pairs["images"]) - n_val
        viewer.text_overlay.visible = True
        viewer.text_overlay.text = (
            f"{len(pairs['images'])} images; validation from {first_val}"
            + (
                f" (showing the first {limit})"
                if len(pairs["images"]) > limit
                else ""
            )
        )

    def _set_image_layer(self, image_layer):
        """
        Set up annotation layer based on the provided image layer.

        For augmentation, we only need the annotations layer (not predictions).
        Augmentation works with annotated data to create training patches.
        """
        self.image_layer = image_layer
        image_data = image_layer.data

        # Load existing labels or create empty ones. Read from the collection
        # the layer is about to be named after -- reading class_0 while
        # creating "Labels (Persistent)" silently pairs a layer with somebody
        # else's annotations, which is how the empty-truth bug happened.
        # Only reached standalone; inside NDAILab the distributor overwrites
        # annotation_layer with the active one.
        labels_data = self.image_data_model.load_existing_annotations(
            self.current_image_index,
            image_data.shape,
            subdirectory=DEFAULT_ANNOTATION_NAME,
            axes_to_collapse=self.axes_to_collapse,
        )

        self.annotation_layer = self.viewer.add_labels(
            labels_data, name=DEFAULT_ANNOTATION_NAME
        )

        print(
            f"Successfully set up annotation layer for image: {image_layer.name}"
        )

    def get_augmentation_parameters(self):
        """Get current augmentation parameters from the selected augmenter."""
        if hasattr(self, "augmenter") and self.augmenter is not None:
            return self.augmenter.get_parameters_dict()
        return {}

    def attach_annotation_choice(self, active_combo):
        """Show the Label tab's active-layer combo's choice here as well.

        One model behind both combos, so a layer added on the Label tab is
        listed here at once; choosing in either sets the other.
        """
        self._active_combo = active_combo
        self.annotations_combo.setModel(active_combo.model())
        self.annotations_combo.setCurrentIndex(active_combo.currentIndex())
        active_combo.currentIndexChanged.connect(self._on_active_moved)
        self.annotations_combo.currentIndexChanged.connect(
            self._on_annotations_chosen
        )
        self.annotations_row.setVisible(True)

    def _on_active_moved(self, index):
        if self.annotations_combo.currentIndex() != index:
            self.annotations_combo.setCurrentIndex(index)

    def _on_annotations_chosen(self, index):
        combo = getattr(self, "_active_combo", None)
        if combo is not None and combo.currentIndex() != index:
            combo.setCurrentIndex(index)  # makes that layer the active one

    def _refresh_training_patches(self):
        """Have the Train tab list the patch folders now on disk.

        Its "Patches to Process" combo is filled when the training form is
        built, so patches made afterwards were missing from it until a
        segmenter change, and training then read ``patches/`` itself:
        "No such file or directory: ...patches\\info.json".
        """
        ai_lab = getattr(self, "ai_lab", None)
        segment = getattr(ai_lab, "segment_widget", None)
        if segment is not None and hasattr(segment, "_refresh_patches_combo"):
            segment._refresh_patches_combo()

    def _on_perform_augmentations(self):
        """Perform augmentations by generating patches."""
        try:
            self._perform_augmentations()
        finally:
            # Every path, including the ones that return early.
            self._refresh_training_patches()

    def _perform_augmentations(self):
        if not self.before_augment():
            return
        # Validate that we have an augmenter
        if not hasattr(self, "augmenter") or self.augmenter is None:
            print("⚠️ No augmenter selected!")
            return

        # From a box layer's saved files, not the labels layer.
        if self._makes_box_crops():
            self._make_box_crops()
            return

        # Which annotations to augment from: the active layer, chosen here or
        # on the Label tab. Its crops and patch set get folders of their own
        # (see ImageDataModel.annotation_collection).
        collection = self._active_annotation_name()
        self.image_data_model.set_annotation_collection(collection)
        self.progress_logger.log_info(
            f"Augmenting from annotations '{collection or 'default'}'"
        )

        # Validate that we have image and annotations
        if not hasattr(self, "image_layer") or self.image_layer is None:
            print("⚠️ No image loaded!")
            return

        if (
            not hasattr(self, "annotation_layer")
            or self.annotation_layer is None
        ):
            print("⚠️ No annotations layer!")
            return

        try:
            patch_mode = self.patch_mode_combo.currentText()

            if patch_mode == "from_label_boxes":
                self.progress_logger.clear()
                self.augmenter = (
                    self.augmentation_form.sync_nd_operation_instance(
                        self.augmenter
                    )
                )
                patch_size_xy = self.patch_size_xy_spinbox.value()
                num_patches = self.num_patches_spinbox.value()
                selected_axis = self.augmentation_form.get_selected_axis()
                # Route to the right saved-crops directory based on combo.
                boxes_source = self.boxes_layer_combo.currentText()
                use_3D = boxes_source == "3D Bounding Boxes"
                if use_3D or "Z" in selected_axis:
                    patch_size_z = self.patch_size_z_spinbox.value()
                    patch_size = (patch_size_z, patch_size_xy, patch_size_xy)
                else:
                    patch_size = (patch_size_xy, patch_size_xy)
                self.image_data_model.set_augmenter(self.augmenter)
                self.image_data_model.set_patch_size(patch_size)
                self.image_data_model.set_num_patches(num_patches)
                # Label crops are derived from image × annotation × boxes, so
                # regenerate them here rather than trusting whatever the last
                # save left behind.  Sequence mode drives from boxes.csv since
                # the boxes layer only holds the current image's boxes -- the
                # live-layer path would cover one image and wipe the rest.
                sequence_mode = (
                    not use_3D
                    and not self.image_data_model._is_stacked_sequence()
                )
                if sequence_mode:
                    self.progress_logger.log_info(
                        "Sequence mode — regenerating label crops from boxes.csv"
                    )
                    self.image_data_model.crop_and_save_all_label_patches(
                        progress_logger=self.progress_logger,
                        annotation_name=self._active_annotation_name(),
                        open_index=self.current_image_index,
                        open_image=self.image_layer.data,
                        open_annotation=self.annotation_layer.data,
                    )
                self.image_data_model.generate_patches_from_labels(
                    progress_logger=self.progress_logger,
                    use_3D=use_3D,
                )
                return

            # Get current values from UI
            patch_size_xy = self.patch_size_xy_spinbox.value()
            num_patches = self.num_patches_spinbox.value()

            # Sync augmenter parameters from form back to augmenter instance
            self.augmenter = self.augmentation_form.sync_nd_operation_instance(
                self.augmenter
            )

            annotations = self.annotation_layer.data

            selected_axis = self.augmentation_form.get_selected_axis()

            if "Z" in selected_axis:
                patch_size_z = self.patch_size_z_spinbox.value()
                patch_size = (patch_size_z, patch_size_xy, patch_size_xy)
            else:
                patch_size = (patch_size_xy, patch_size_xy)

            # Configure the model
            self.image_data_model.set_augmenter(self.augmenter)
            self.image_data_model.set_patch_size(patch_size)
            self.image_data_model.set_num_patches(num_patches)
            image_shape = self.image_layer.data.shape

            print("\n🔧 Setting up augmentation...")
            print(f"  Image shape: {image_shape}")
            print(f"  Selected axis: {selected_axis}")
            print(f"  Patch size: {patch_size}")
            print(f"  Number of patches: {num_patches}")

            self.progress_logger.clear()

            processor = SliceProcessor(
                image_shape,
                selected_axis,
                self.axes_to_collapse,
                self.image_data_model.axis_types,
            )

            print(f"Total slices to augment: {processor.total_slices}")
            self.progress_logger.log_info(
                f"Total slices to augment: {processor.total_slices}"
            )

            # Disable button while running
            self.perform_augmentation_button.setEnabled(False)

            def do_augment_slice(current_step):
                return self.image_data_model.augment_slice(
                    annotations,
                    current_step,
                    selected_axis,
                    patch_mode=patch_mode,
                    progress_logger=self.progress_logger,
                )

            use_threading = False

            if use_threading:
                self._augment_thread = ProcessorThread(
                    processor, do_augment_slice
                )
                self._augment_thread.progress.connect(
                    self._on_augment_all_progress
                )
                self._augment_thread.finished.connect(
                    self._on_augment_all_finished
                )
                self._augment_thread.error.connect(self._on_augment_all_error)
                self._augment_thread.start()
            else:
                processor.process_all(
                    do_augment_slice,
                    on_progress=lambda cur, tot: print(
                        f"Augmenting slice {cur}/{tot}"
                    ),
                )
                self._on_augment_all_finished()

        except (
            ImportError,
            ValueError,
            RuntimeError,
            OSError,
            AttributeError,
        ) as e:
            # ImportError included so that selecting an augmenter whose
            # optional dependency is missing reports in the log rather than
            # escaping to the console. The augmenter is listed with a red
            # banner and the button stays live, so pressing it is a thing
            # users will do.
            error_msg = f"Error during augmentation: {e}"
            self.progress_logger.log_error(error_msg)

            import traceback

            traceback.print_exc()

    def _on_augment_all_progress(self, current, total):
        """Handle progress updates from the augmentation worker thread."""
        self.progress_logger.update_progress(
            current, total, f"Processing slice {current}/{total}"
        )
        print(f"Augmenting slice {current}/{total}")

    def _on_augment_all_finished(self):
        """Handle completion of threaded augment-all."""
        self.perform_augmentation_button.setEnabled(True)
        total = getattr(self, "_augment_thread", None)
        total_str = (
            str(total.worker.processor.total_slices) if total else "all"
        )
        print(f"✅ Completed augmentation of {total_str} slices")
        self.progress_logger.log_info(
            f"✅ Completed augmentation of {total_str} slices"
        )
        self._augment_thread = None
        self._refresh_training_patches()

    def _on_augment_all_error(self, error_msg):
        """Handle errors from the augmentation worker thread."""
        self.perform_augmentation_button.setEnabled(True)
        print(f"Error during augment all: {error_msg}")
        self.progress_logger.log_error(f"Augmentation failed: {error_msg}")
        self._augment_thread = None

    def _on_delete_augmentations(self):
        """Delete augmentation patches by removing the patches directory."""
        try:
            print("\n🗑️  Deleting augmentation patches...")

            # Delete patches (axis=None means delete base patches/ directory)
            self.image_data_model.delete_patches(axis=None)

            print("✅ Augmentation patches deleted successfully!")

        except (OSError, AttributeError) as e:
            print(f"\n❌ Error deleting patches: {e}")
            import traceback

            traceback.print_exc()

    def _on_show_patches(self):
        """Open a second napari viewer showing input/truth patch stacks."""

        import numpy as np
        from skimage.io import imread

        if self._makes_box_crops():
            self._show_box_crops()
            return

        # The active annotation layer's patch set, as augmenting writes it.
        self.image_data_model.set_annotation_collection(
            self._active_annotation_name()
        )
        # Get the selected axis from the form (matches what was used during augmentation)
        selected_axis = self.augmentation_form.get_selected_axis()
        if selected_axis:
            patches_dir = self.image_data_model.get_patches_directory(
                axis=selected_axis.lower()
            )
        else:
            # Fallback: find any existing patches directory
            patch_dirs = self.image_data_model.list_patches_directories()
            if not patch_dirs:
                QMessageBox.warning(
                    self,
                    "No Patches",
                    "No patches found. Run augmentation first.",
                )
                return
            # Use the first available patches directory
            patches_dir = self.image_data_model.get_patches_directory_by_name(
                patch_dirs[0]
            )

        input_dir = patches_dir / "input0"
        truth_dir = patches_dir / "ground_truth0"

        if not input_dir.exists() or not truth_dir.exists():
            QMessageBox.warning(
                self, "No Patches", "No patches found. Run augmentation first."
            )
            return

        input_files = sorted(input_dir.glob("*.tif"))
        truth_files = sorted(truth_dir.glob("*.tif"))

        if len(input_files) == 0:
            QMessageBox.warning(
                self, "No Patches", "No .tif files found in patches."
            )
            return

        inputs_stack = np.stack([imread(str(f)) for f in input_files])
        truths_stack = np.stack([imread(str(f)) for f in truth_files])

        viewer = napari.Viewer(title="Patch Viewer")
        viewer.add_image(inputs_stack, name="input")
        viewer.add_labels(truths_stack, name="truth")
