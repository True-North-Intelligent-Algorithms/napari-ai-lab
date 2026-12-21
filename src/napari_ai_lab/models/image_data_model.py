"""
Simple ImageDataModel for managing image directories and file organization.

This model handles:
- Image directory scanning
- Result directory organization
- Path generation for different result types
- Annotation and prediction shape mapping (collapsing axes as needed)

Annotation/Prediction Axis Collapsing
--------------------------------------
When working with multi-dimensional images, annotations and predictions may need
different dimensionality than the source image. For example:
- Image: ZYXC (3D + channels) -> Annotations/Predictions: ZYX (3D only)
- Image: TYXC (time + channels) -> Annotations/Predictions: TYX (time, no channels)

Usage example:
    # For ZYXC image, get ZYX annotations (collapse channels)
    labels = model.load_existing_annotations(
        image_index=0,
        image_shape=(10, 512, 512, 3),
        axes_to_collapse="C"
    )
    # Returns shape (10, 512, 512)

    # Same for predictions
    predictions = model.load_existing_predictions(
        image_index=0,
        image_shape=(10, 512, 512, 3),
        axes_to_collapse="C"
    )
    # Returns shape (10, 512, 512)

    # Load without providing shape (if file exists)
    labels = model.load_existing_annotations(image_index=0)

    # For future: collapse multiple axes
    labels = model.load_existing_annotations(
        image_index=0,
        image_shape=(5, 10, 512, 512, 3),
        axes_to_collapse=["T", "C"]  # Collapse time and channels
    )
    # Returns shape (10, 512, 512)
"""

from enum import Enum
from functools import partial
from pathlib import Path

import numpy as np
from skimage.io import imread

from napari_ai_lab.utilities.image_util import (
    compute_collapsed_shape,
    read_image,
)
from napari_ai_lab.utility import (
    collect_all_image_names,
    create_empty_instance_image,
    get_axis_info,
    get_axis_info_from_shape,
    get_current_slice_indices,
    remove_trivial_axes,
)

from ..artifact_io import get_artifact_io
from ..utilities.project_settings import (
    ProjectSettings,
    image_directory_of,
    task_images,
)
from ..utilities.slice_processor import SliceProcessor


def label_crops_fingerprint(labels_dir) -> str:
    """Hash of the pixels in ``input0/`` and ``truth0/`` under *labels_dir*.

    Pixels, not file times: Save rewrites every crop, changed or not.
    """
    import hashlib

    h = hashlib.sha1()
    for sub in ("input0", "truth0"):
        for f in sorted((Path(labels_dir) / sub).glob("*.tif")):
            a = np.ascontiguousarray(imread(str(f)))
            h.update(f"{sub}/{f.name}{a.shape}{a.dtype}".encode())
            h.update(a.tobytes())
    return h.hexdigest()


NORMALIZATION_FILE = "normalization.json"


def _read_with_ndevio(path):
    """(array, axes, microns per axis) through ndevio, the whole image in
    memory; None if ndevio or its reader for *path* is not installed."""
    try:
        from ndevio import nImage

        image = nImage(str(path))
        axes = "".join(image.layer_axis_labels)
        data = np.asarray(image.layer_data[0])
    except ImportError:
        return None
    scale = dict(zip(axes, map(float, image.layer_scale), strict=False))
    print(f"Read with ndevio: {axes} {data.shape}, scale {scale}")
    return data, axes, scale


def plane_percentiles(image, slices) -> list[float]:
    """Gray 1-99 percentiles of the whole plane a crop is cut from: patches
    are then normalized as the whole image is at prediction."""
    from ..utilities.dl_util import gray_percentiles

    plane = image[
        tuple(s if isinstance(s, int) else slice(None) for s in slices)
    ]
    return [float(v) for v in gray_percentiles(plane)]


def write_crop_normalization(labels_dir, stats: dict) -> None:
    """``labels/normalization.json``: crop file name -> [low, high]."""
    import json

    (Path(labels_dir) / NORMALIZATION_FILE).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


def read_crop_normalization(labels_dir) -> dict:
    import json

    try:
        return json.loads((Path(labels_dir) / NORMALIZATION_FILE).read_text())
    except (OSError, ValueError):
        return {}


SPLITS_FILE = "splits.json"
#: Patch folders for crops from validation boxes, beside input0/ground_truth0.
VALIDATION_INPUT = "input_validation0"
VALIDATION_TRUTH = "ground_truth_validation0"


def write_crop_splits(labels_dir, splits: dict) -> None:
    """``labels/splits.json``: crop file name -> "validation", for those only."""
    import json

    validation = {k: v for k, v in splits.items() if v == "validation"}
    (Path(labels_dir) / SPLITS_FILE).write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )


def read_crop_splits(labels_dir) -> dict:
    import json

    try:
        return json.loads((Path(labels_dir) / SPLITS_FILE).read_text())
    except (OSError, ValueError):
        return {}


#: Annotation collections whose label crops and patches keep the original,
#: unsuffixed folders: the app's default layer, and the legacy class_0.
DEFAULT_COLLECTIONS = (None, "", "Labels (Persistent)", "class_0")


def collection_suffix(annotation_name) -> str:
    """The folder suffix for an annotation collection: "" for the default,
    else its name made folder-safe -- "Blebs 2" is "blebs_2"."""
    import re

    if annotation_name in DEFAULT_COLLECTIONS:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(annotation_name).lower()).strip("_")


class PatchMode(str, Enum):
    """Strategies for selecting patch locations during augmentation."""

    FROM_LABEL_BOXES = "from_label_boxes"  # positions derived from drawn boxes
    VALID_COORDINATES = (
        "valid_coordinates"  # only positions containing a label
    )
    RANDOM_CROP = "random_crop"  # fully random crop anywhere in image


class ImageDataModel:
    """
    Simple model for managing image data and result organization.

    Handles image directory scanning and provides organized paths
    for saving different types of results (segmentations, embeddings, etc.).
    """

    def __init__(self, parent_directory: str):
        """
        Initialize with a parent directory containing images.

        Args:
            parent_directory: Path to directory containing images
        """
        # parent_directory: where everything is written (the task).
        # image_directory: where images are read (its project), spec 0010.
        self.parent_directory = Path(parent_directory).resolve()
        self.image_directory = image_directory_of(self.parent_directory)
        self.results_directory = self.parent_directory / "results"
        self._image_paths: list[Path] | None = None
        self.segmenter_cache: dict = {}
        # Looked up on each use: load_image_list can move parent_directory.
        self.settings = ProjectSettings(lambda: self.parent_directory)
        self.annotation_io_type: str = "tiff"
        self.prediction_io_type: str = "tiff"
        self.input_images_io_type: str | None = None
        self._annotations_io = None
        self._predictions_io = None
        self._input_images_io = None
        self._current_segmenter_name: str | None = None
        self.axis_types: str | None = None
        # Set when a sequence viewer is attached; the segment buttons differ.
        self.viewer_type: str = "none"
        self.scale: list[float] | None = None
        self.annotation_save_granularity: str = "file"
        self.prediction_save_granularity: str = "file"

        # Load image list on initialization
        self._populate_image_list(str(self.parent_directory))

    def get_image_paths(self) -> list[Path]:
        """Get sorted list of image file paths in the directory."""
        if self._image_paths is None:
            self._scan_images()
        return self._image_paths

    def _scan_images(self):
        """Scan directory for supported image files."""
        if not self.image_directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {self.image_directory}"
            )
        # Centralized image name collection
        paths = collect_all_image_names(self.image_directory)
        # A task may use only some of the project's images (spec 0010).
        names = task_images(self.parent_directory)
        if names is not None:
            paths = [p for p in paths if p.name in set(names)]
        self._image_paths = paths

    def get_result_path(
        self, result_type: str, algorithm: str, image_path: str
    ) -> Path:
        """
        Get organized path for saving results.

        Args:
            result_type: Type of result ("segmentations", "embeddings", etc.)
            algorithm: Algorithm name ("otsu", "sam3d", etc.)
            image_path: Path to source image

        Returns:
            Path where result should be saved
        """
        # Deprecated: use the organized directories API (get_predictions_directory)
        # This method was removed because callers should use the dedicated
        # directory accessors like get_base_embeddings_directory and
        # get_predictions_directory.
        raise NotImplementedError(
            "get_result_path has been removed; use get_predictions_directory or get_base_embeddings_directory"
        )

    def ensure_result_directories(
        self, result_types: list[str], algorithms: list[str]
    ):
        """
        Create directory structure for results.

        Args:
            result_types: List of result types to create directories for
            algorithms: List of algorithms to create subdirectories for
        """
        for result_type in result_types:
            for algorithm in algorithms:
                result_dir = self.results_directory / result_type / algorithm
                result_dir.mkdir(parents=True, exist_ok=True)

    def get_image_count(self) -> int:
        """Get total number of images in directory."""
        return len(self.get_image_paths())

    def get_scale(
        self, axes_to_collapse: str | list[str] | None = None
    ) -> list[float]:
        """Return per-axis scale, optionally with some axes dropped.

        Parameters
        ----------
        axes_to_collapse : str | list[str] | None
            Axis letters to omit from the returned scale (e.g. ``"C"``).
            Matches the same convention used by
            ``load_existing_annotations``.

        Returns
        -------
        list[float]
            Scale list of length ``len(self.axis_types) - len(axes_to_collapse)``.
            Falls back to all-ones if ``self.scale`` is not yet populated.
        """
        if self.scale is None or self.axis_types is None:
            # Best-effort fallback: no image loaded yet.
            return []

        if not axes_to_collapse:
            return list(self.scale)

        if isinstance(axes_to_collapse, str):
            drop = set(axes_to_collapse)
        else:
            drop = set(axes_to_collapse)

        return [
            s
            for ax, s in zip(self.axis_types, self.scale, strict=False)
            if ax not in drop
        ]

    def load_image(
        self, image_index: int, stacked: bool = False
    ) -> np.ndarray:
        """
        Load image data at the specified index.

        Args:
            image_index: Index of the image to load
            stacked: If True, load all images as a single stack using
                     StackedSequenceArtifactIO (normalised).

        Returns:
            numpy array with image data, squeezed to remove singleton dimensions

        Raises:
            IndexError: If image_index is out of range
            OSError: If image cannot be loaded
        """

        if stacked:
            self.set_input_images_io_type("stacked_sequence")
            stacked_sequence_io = self.get_input_images_io()
            stacked_images = stacked_sequence_io.load_full_stack(
                str(self.image_directory), normalize=False
            )
            print(f"Cached stack shape: {stacked_images.shape}")
            self.image_data = stacked_images
            return stacked_images

        image_paths = self.get_image_paths()
        if not 0 <= image_index < len(image_paths):
            raise IndexError(
                f"Image index {image_index} out of range (0-{len(image_paths)-1})"
            )

        image_path = image_paths[image_index]
        print(f"Loading image: {image_path}")

        # Scaling per axis letter, in microns.  Populated for CZI; left empty
        # (-> defaults to 1.0 per axis) for everything else.
        scale_by_axis: dict[str, float] = {}

        # TODO: refactor to use io classes and eventually ndev-io
        ndev = (
            _read_with_ndevio(image_path)
            if image_path.suffix.lower() == ".czi"
            else None
        )
        if ndev is not None:
            self.image_data, self.axis_types, scale_by_axis = ndev
        elif image_path.suffix.lower() == ".czi":
            # Use czifile for .czi format
            from czifile import CziFile

            with CziFile(str(image_path)) as czi:
                self.image_data = czi.asarray()
                self.axis_types = czi.axes

                from xml.etree import ElementTree as ET

                metadata = czi.metadata()

                root = ET.fromstring(metadata)

                # CZI stores Distance/Value in meters -> convert to microns.
                for axis_letter in ("X", "Y", "Z"):
                    node = root.find(
                        f".//Scaling/Items/Distance[@Id='{axis_letter}']/Value"
                    )
                    if node is not None and node.text:
                        try:
                            meters = float(node.text)
                        except ValueError:
                            continue
                        microns = meters * 1.0e6
                        scale_by_axis[axis_letter] = microns
                        print(f"{axis_letter}: {microns:.4f} \u00b5m")
        else:
            # skimage for most formats; HEIC through pillow-heif
            self.image_data = read_image(image_path)
            self.axis_types = get_axis_info_from_shape(self.image_data.shape)

        # Remove axis characters corresponding to trivial dimensions
        if self.axis_types and len(self.axis_types) == len(
            self.image_data.shape
        ):
            self.axis_types = remove_trivial_axes(
                self.axis_types, self.image_data.shape
            )

        # Squeeze to remove singleton dimensions
        self.image_data = np.squeeze(self.image_data)

        # Build self.scale aligned with the final self.axis_types.  Axes
        # without a known physical scale (e.g. T, C, or any non-CZI image)
        # get 1.0 so passing scale to a napari layer is always safe.
        if self.axis_types is not None and len(self.axis_types) == len(
            self.image_data.shape
        ):
            self.scale = [
                float(scale_by_axis.get(ax, 1.0)) for ax in self.axis_types
            ]
        else:
            self.scale = [1.0] * self.image_data.ndim

        # If the last dimension is a channel (RGB/RGBA, size ≤ 3), napari treats
        # it as colour and does not expect a scale entry for that axis — use
        # only the spatial axes for scale.  Otherwise include all axes.
        if self.image_data.ndim >= 2 and self.image_data.shape[-1] <= 3:
            self.scale = [1.0] * (self.image_data.ndim - 1)
        # else:
        #    self.scale = [1.0] * self.image_data.ndim

        print(f"Loaded image shape: {self.image_data.shape}")
        print(f"Axis types: {self.axis_types}")
        print(f"Scale (per axis): {self.scale}")

        return self.image_data

    def _populate_image_list(self, directory: str):
        """
        Load image list from directory - compatible with sequence viewer interface.

        Args:
            directory: Path to directory containing images
        """
        # Update parent directory if different
        new_parent = Path(directory).resolve()
        if new_parent != self.parent_directory:
            self.parent_directory = new_parent
            self.image_directory = image_directory_of(new_parent)
            self.results_directory = self.parent_directory / "results"
            self._image_paths = None

        # Use existing _scan_images functionality
        self._scan_images()

    def get_annotations_directory(self, subdirectory: str = "class_0") -> Path:
        """
        Get the base directory for storing annotations.

        Args:
            subdirectory: Subdirectory name under 'annotations' (default: "class_0")

        Returns:
            Path to annotations/subdirectory/ folder
        """
        annotation_dir = self.parent_directory / "annotations" / subdirectory

        annotation_dir.mkdir(parents=True, exist_ok=True)

        return annotation_dir

    def list_annotation_subdirectories(self) -> list[str]:
        """Return the names of existing subdirectories under ``annotations/``.

        Mirrors how predictions are discovered (each subdirectory is a
        named annotation collection).  Returns an empty list when the
        parent directory or the ``annotations/`` folder doesn't yet exist.
        """
        if self.parent_directory is None:
            return []
        root = self.parent_directory / "annotations"
        if not root.exists():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir())

    # ------------------------------------------------------------------
    # Masks (SAM-style point-driven mask/image stacks)
    # ------------------------------------------------------------------
    def get_masks_directory(self, name: str) -> Path:
        """Return ``masks/<name>/`` (created on demand).

        Each named mask collection lives in its own subdirectory and contains
        ``input0/`` (image patches) and ``ground_truth0/`` (label masks),
        following the same convention as the augmented-patches directories.
        """
        masks_dir = self.parent_directory / "masks" / name
        masks_dir.mkdir(parents=True, exist_ok=True)
        return masks_dir

    def list_mask_subdirectories(self) -> list[str]:
        """Return the names of existing subdirectories under ``masks/``."""
        if self.parent_directory is None:
            return []
        root = self.parent_directory / "masks"
        if not root.exists():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir())

    def save_masks(
        self,
        name: str,
        image_stack: np.ndarray,
        mask_stack: np.ndarray,
    ) -> Path:
        """Save a stack of mask/image pairs under ``masks/<name>/``.

        Both stacks are saved as single multi-page TIFFs:

        - ``masks/<name>/input0/<name>.tif``         — image stack
        - ``masks/<name>/ground_truth0/<name>.tif``  — label stack (uint16)

        Args:
            name: Collection name (also used as the file stem).
            image_stack: Array shaped ``(N, Y, X[, C])``.
            mask_stack:  Array shaped ``(N, Y, X)``.

        Returns:
            Path to the ``masks/<name>/`` directory.
        """
        from skimage.io import imsave

        masks_dir = self.get_masks_directory(name)
        input_dir = masks_dir / "input0"
        truth_dir = masks_dir / "ground_truth0"
        input_dir.mkdir(parents=True, exist_ok=True)
        truth_dir.mkdir(parents=True, exist_ok=True)

        image_path = input_dir / f"{name}.tif"
        mask_path = truth_dir / f"{name}.tif"

        imsave(str(image_path), np.asarray(image_stack))
        imsave(str(mask_path), np.asarray(mask_stack).astype(np.uint16))

        print(
            f"📦 Saved masks '{name}': image {image_stack.shape} → "
            f"{image_path}, mask {mask_stack.shape} → {mask_path}"
        )
        return masks_dir

    def load_masks(
        self, name: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load a previously saved mask/image stack pair, or ``(None, None)``.

        Looks for ``masks/<name>/input0/<name>.tif`` and
        ``masks/<name>/ground_truth0/<name>.tif``.
        """
        masks_dir = self.parent_directory / "masks" / name
        image_path = masks_dir / "input0" / f"{name}.tif"
        mask_path = masks_dir / "ground_truth0" / f"{name}.tif"
        if not image_path.exists() or not mask_path.exists():
            return None, None
        image_stack = imread(str(image_path))
        mask_stack = imread(str(mask_path))
        return image_stack, mask_stack

    def get_patches_directory(self, axis: int | None = None) -> Path:
        """
        Get the base directory for storing patches.

        Args:
            axis: Optional axis identifier to append to directory name.
                  If None, returns base patches directory.
                  If specified, returns patches/patches_axis_{axis}/ directory.

        Returns:
            Path to patches/ folder or patches/patches_axis_{axis}/ folder
        """
        if axis is None:
            patches_dir = self.parent_directory / "patches"
        else:
            # One patch set per annotation collection: patches_axis_yx for
            # the default one, as always, and patches_axis_yx_<name> for any
            # other, so augmenting from one does not overwrite another's.
            suffix = collection_suffix(self.annotation_collection)
            patches_dir = (
                self.parent_directory
                / "patches"
                / f"patches_axis_{axis}{'_' + suffix if suffix else ''}"
            )

        patches_dir.mkdir(parents=True, exist_ok=True)

        return patches_dir

    #: The annotation collection augmentation reads, and so the one whose
    #: label crops and patch set are written. None means the default.
    annotation_collection: str | None = None

    def set_annotation_collection(self, name: str | None):
        """Augment from annotation collection *name* (an annotations/ subdir)."""
        self.annotation_collection = name

    def _record_collection(self, patches_dir, labels_dir=None) -> None:
        """Add to a patch set's info.json which annotations it came from,
        and a fingerprint of the label crops, for patches_out_of_date."""
        import json

        info = Path(patches_dir) / "info.json"
        try:
            data = json.loads(info.read_text())
        except (OSError, ValueError):
            return
        data["annotation_collection"] = self.annotation_collection
        if labels_dir is not None:
            labels_dir = Path(labels_dir)
            data["labels_dir"] = labels_dir.relative_to(
                self.parent_directory
            ).as_posix()
            data["labels_fingerprint"] = label_crops_fingerprint(labels_dir)
        info.write_text(json.dumps(data, indent=2))

    def patches_out_of_date(self, patches_dir) -> bool | None:
        """True if the label crops changed since this patch set was made.

        None when the set records no fingerprint (made before 0.1.0a23).
        """
        import json

        try:
            data = json.loads((Path(patches_dir) / "info.json").read_text())
        except (OSError, ValueError):
            return None
        recorded = data.get("labels_fingerprint")
        if recorded is None or "labels_dir" not in data:
            return None
        labels_dir = self.parent_directory / data["labels_dir"]
        return label_crops_fingerprint(labels_dir) != recorded

    def get_label_crops_directory(self, annotation_name=None) -> Path:
        """Where the label crops of *annotation_name* go: ``labels/`` for the
        default collection, ``labels/<name>/`` for any other. ``boxes.csv``
        stays in ``labels/``: the boxes are shared, the truth is not."""
        labels_dir = self.get_labels_directory()
        suffix = collection_suffix(annotation_name)
        if suffix:
            labels_dir = labels_dir / suffix
            labels_dir.mkdir(parents=True, exist_ok=True)
        return labels_dir

    def list_patches_directories(self) -> list[str]:
        """Return the names of existing ``patches_axis_*`` subdirectories.

        Patches are stored under ``patches/patches_axis_<axes>/`` where
        ``<axes>`` is the lowercase axis string of the source image
        (e.g. ``patches_axis_yxc`` for a YXC image).  This method
        enumerates those subdirectories so the training UI can present
        them to the user as a "Patches to Process" choice rather than
        relying on a separately-tracked axis selection.

        YOLO crop sets (``utilities.box_crops``, e.g. ``yolo_bibs``) are
        listed too: any subdirectory holding a ``pairs.json``.

        Returns:
            Sorted list of subdirectory names under ``patches/`` that
            start with ``patches_axis_`` or hold a crop set.  Returns an
            empty list when ``parent_directory`` is unset or no patches
            have been generated yet.
        """
        if self.parent_directory is None:
            return []
        root = self.parent_directory / "patches"
        if not root.exists():
            return []
        return sorted(
            d.name
            for d in root.iterdir()
            if d.is_dir()
            and (
                d.name.startswith("patches_axis_")
                or (d / "pairs.json").is_file()
            )
        )

    def get_patches_directory_by_name(self, name: str) -> Path:
        """Return the full path to a named patches subdirectory.

        Args:
            name: Subdirectory name as returned by
                :meth:`list_patches_directories`, e.g. ``patches_axis_yxc``.

        Returns:
            Path to ``patches/<name>/``.  The directory is **not**
            created here — callers should ensure it exists (it normally
            does, since names come from
            :meth:`list_patches_directories`).
        """
        return self.parent_directory / "patches" / name

    def delete_patches(self, axis: int | None = None):
        """
        Delete all patch files in the patches directory.

        Args:
            axis: Optional axis identifier to specify which patches directory to clear.
                  If None, clears the base patches/ directory.
                  If specified, clears patches/patches_axis_{axis}/ directory.
        """
        patches_dir = self.get_patches_directory(axis)

        if patches_dir.exists() and patches_dir.is_dir():
            import shutil

            shutil.rmtree(patches_dir)
        else:
            print(f"Patches directory does not exist: {patches_dir}")

    def get_models_directory(self) -> Path:
        """
        Get the directory for storing trained models.

        Returns:
            Path to models/ folder
        """
        models_dir = self.parent_directory / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        return models_dir

    def generate_model_name(self, segmenter) -> str:
        """
        Generate a unique model name based on segmenter type and current datetime.

        Args:
            segmenter: The segmenter instance to generate a name for

        Returns:
            str: Model name in format <SegmenterClassName>_YYYYMMDD_HHMMSS.pth
        """
        from datetime import datetime

        # Generate model name: <SegmenterClassName>_YYYYMMDD_HHMMSS.pth
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        segmenter_class_name = segmenter.__class__.__name__
        model_name = f"{segmenter_class_name}_{timestamp}.pth"
        return model_name

    def get_parent_directory(self) -> Path:
        """
        Get the parent directory containing images.

        Returns:
            Path to parent directory
        """
        return self.parent_directory

    @property
    def mode(self) -> str:
        """ "2d" when every image is a plane. N is the sequence axis and C is
        colour; neither makes an image 3D."""
        return "2d" if set(self.axis_types or "Z") <= set("NYXC") else "nd"

    def get_base_embeddings_directory(self) -> Path:
        """
        Get the base directory for storing embeddings.

        Returns:
            Path to embeddings/ folder
        """
        return self.parent_directory / "embeddings"

    def get_predictions_directory(self, algorithm: str | None = None) -> Path:
        """
        Get the base directory for storing prediction results.

        Args:
            algorithm: Optional algorithm/method name to create subdirectory for organizing
                      predictions by segmentation method (e.g., "StarDist", "Cellpose").
                      If None, returns base predictions/ folder.

        Returns:
            Path to predictions/ folder or predictions/{algorithm}/ subfolder
        """
        if algorithm:
            return self.parent_directory / "predictions" / algorithm
        return self.parent_directory / "predictions"

    def get_prediction_subdirectories(self) -> list[Path]:
        """
        Get list of prediction subdirectories (segmenter method names).

        Returns:
            List of Path objects for subdirectories in predictions/, or empty list if none found.
        """
        predictions_dir = self.parent_directory / "predictions"
        if not predictions_dir.exists():
            return []
        return [d for d in predictions_dir.iterdir() if d.is_dir()]

    def _detect_artifact_io_type(
        self, artifact_dir: Path, default_type: str = "tiff"
    ) -> str:
        """
        Detect artifact IO type by examining existing files in directory.

        Args:
            artifact_dir: Directory to scan for artifacts
            default_type: Default type if no files found (default: "tiff")

        Returns:
            Detected IO type string ("tiff", "zarr", "numpy", "tiff_slice", "stacked_sequence")
        """
        if not artifact_dir.exists():
            return default_type

        # Check for different file types in order of specificity
        # Zarr stores are directories with .zarr extension or .zarray file
        if list(artifact_dir.glob("**/*.zarr")) or list(
            artifact_dir.glob("**/.zarray")
        ):
            return "zarr"

        # Numpy files (.npy)
        if list(artifact_dir.glob("**/*.npy")):
            return "numpy"

        # TIFF files (.tif, .tiff)
        if list(artifact_dir.glob("**/*.tif")) or list(
            artifact_dir.glob("**/*.tiff")
        ):
            # Could be tiff or tiff_slice - for now return "tiff"
            # TODO: Add more sophisticated detection if needed
            return "tiff"

        # No files found, use default
        return default_type

    def _plane_shape(self):
        """Label shape if the image is nD but the task works in mD, m < n;
        else None. Then labels are saved slice by slice, skipping empty ones.
        """
        axes = self.axis_types or ""
        if self.image_data is None or len(axes) != self.image_data.ndim:
            return None
        shape = [
            n
            for a, n in zip(axes, self.image_data.shape, strict=False)
            if a != "C"
        ]
        return tuple(shape) if len(shape) > 2 else None

    def _slice_io(self, io_type, io):
        """If the image is nD but annotations/predictions are mD, m < n, save
        them slice by slice, so empty slices are not written."""
        shape = self._plane_shape()
        if io_type == "tiff" and shape is not None:
            io_type, io = "tiff_slice", get_artifact_io("tiff_slice")
        if io_type == "tiff_slice" and shape is not None:
            io.set_axis_slice("YX")
            io.set_shape_total(shape)
        return io_type, io

    def get_annotations_io(self):
        """Get annotation artifact io, auto-detecting type if not set."""
        if self._annotations_io is not None:
            self.annotation_io_type, self._annotations_io = self._slice_io(
                self.annotation_io_type, self._annotations_io
            )
        if self._annotations_io is None:
            # Auto-detect IO type from existing files if not explicitly set
            annotation_dir = self.parent_directory / "annotations"

            if self.annotation_io_type is None:
                self.annotation_io_type = self._detect_artifact_io_type(
                    annotation_dir, default_type="tiff"
                )

            self._annotations_io = get_artifact_io(self.annotation_io_type)

            # Transfer metadata from input_images_io if both are stacked_sequence
            if (
                self.annotation_io_type == "stacked_sequence"
                and self.input_images_io_type == "stacked_sequence"
                and self._input_images_io is not None
            ):
                image_names = self._input_images_io.get_image_names()
                original_shapes = self._input_images_io.get_original_shapes()
                axes_infos = self._input_images_io.get_axes_infos()
                self._annotations_io.set_image_names(image_names)
                self._annotations_io.set_original_shapes_and_axes_infos(
                    original_shapes,
                    axes_infos,
                    self._annotations_io_axes_to_collapse,
                )
            elif (
                self.annotation_io_type == "stacked_sequence"
                and self.input_images_io_type != "stacked_sequence"
            ):
                # Create metadata from model's current image data
                image_paths = self.get_image_paths()
                image_names = [path.stem for path in image_paths]

                # Use current image data as template (assuming all images have same shape/axes)
                if self.image_data is not None and self.axis_types is not None:
                    # Create lists with same shape/axes for each image
                    original_shapes = [self.image_data.shape] * len(
                        image_paths
                    )
                    axes_infos = [self.axis_types] * len(image_paths)

                    self._annotations_io.set_image_names(image_names)
                    self._annotations_io.set_original_shapes_and_axes_infos(
                        original_shapes,
                        axes_infos,
                        self._annotations_io_axes_to_collapse,
                    )
            else:
                self.annotation_io_type, self._annotations_io = self._slice_io(
                    self.annotation_io_type, self._annotations_io
                )

            # Configure save granularity for stacked_sequence
            if self.annotation_io_type == "stacked_sequence":
                self._annotations_io.set_save_axis(
                    self.annotation_save_granularity
                )

        return self._annotations_io

    def set_annotation_io_type(
        self, io_type: str, axes_to_collapse: str = None
    ):
        """Set annotation artifact io type."""
        self.annotation_io_type = io_type
        self._annotations_io_axes_to_collapse = (
            axes_to_collapse  # Store axis to collapse for later use
        )
        self._annotations_io = None

    def set_annotation_save_granularity(self, granularity: str):
        """Set save granularity for annotations ('file', 'YX', 'ZYX', etc.)."""
        self.annotation_save_granularity = granularity
        # Reset IO so it picks up new setting
        self._annotations_io = None

    def load_existing_annotations(
        self,
        image_index: int,
        image_shape=None,
        subdirectory: str = "class_0",
        axes_to_collapse: str | list[str] | None = None,
    ):
        """
        Load existing annotation array for the image at image_index, or return an
        empty array matching annotation shape if no saved data exists.

        Args:
            image_index: Index of the image in the model's image list.
            image_shape: Shape of the image to match for empty array creation.
                        Optional if loading existing file, required if file doesn't exist.
            subdirectory: Subdirectory under 'annotations' to look in (default: class_0).
            axes_to_collapse: Axis names to collapse from image shape (e.g., "C" for channels).
                            Pass "C" to get ZYX annotations from ZYXC image.
                            Pass ["C", "T"] to collapse multiple axes.
                            Pass None to match image shape exactly.

        Returns:
            numpy ndarray containing annotation labels (dtype preserved by io or uint16 zeros).

        Raises:
            ValueError: If file doesn't exist and image_shape is None.
        """
        # Defer imports to here to avoid bringing numpy/io into top-level module load
        import numpy as np

        annotation_dir = self.get_annotations_directory(subdirectory)

        image_paths = self.get_image_paths()
        if 0 <= image_index < len(image_paths):
            dataset_name = image_paths[image_index].stem
        else:
            dataset_name = "unknown"

        io = self.get_annotations_io()
        data = io.load(str(annotation_dir), dataset_name)

        # If data exists, return it
        if data is not None and getattr(data, "size", 0) > 0:
            return data

        # If no data and no shape provided, can't create empty array
        if image_shape is None:
            raise ValueError(
                f"No annotation file found for image {image_index} ('{dataset_name}') "
                f"and image_shape not provided. Cannot create empty array without shape."
            )

        # Compute target annotation shape (may be smaller than image if axes collapsed)
        annotation_shape = compute_collapsed_shape(
            image_shape, self.axis_types, axes_to_collapse
        )

        # Create an empty instance image using centralized helper so
        # annotations and predictions share the same shape rules.
        return create_empty_instance_image(annotation_shape, dtype=np.uint16)

    def get_predictions_io(self):
        """Get prediction artifact io, auto-detecting type if not set."""
        subdirectory = self.get_current_segmenter_name()

        if self._predictions_io is not None:
            self.prediction_io_type, self._predictions_io = self._slice_io(
                self.prediction_io_type, self._predictions_io
            )
        if self._predictions_io is None:
            # Create IO with subdirectory
            self._predictions_io = get_artifact_io(
                self.prediction_io_type, subdirectory=subdirectory
            )

            # Transfer metadata from input_images_io if both are stacked_sequence
            if (
                self.prediction_io_type == "stacked_sequence"
                and self.input_images_io_type == "stacked_sequence"
                and self._input_images_io is not None
            ):
                image_names = self._input_images_io.get_image_names()
                original_shapes = self._input_images_io.get_original_shapes()
                axes_infos = self._input_images_io.get_axes_infos()
                self._predictions_io.set_image_names(image_names)
                self._predictions_io.set_original_shapes_and_axes_infos(
                    original_shapes,
                    axes_infos,
                    self._predictions_io_axes_to_collapse,
                )
            elif (
                self.prediction_io_type == "stacked_sequence"
                and self.input_images_io_type != "stacked_sequence"
            ):
                # Create metadata from model's current image data
                image_paths = self.get_image_paths()
                image_names = [path.stem for path in image_paths]

                # Use current image data as template (assuming all images have same shape/axes)
                if self.image_data is not None and self.axis_types is not None:
                    # Create lists with same shape/axes for each image
                    original_shapes = [self.image_data.shape] * len(
                        image_paths
                    )
                    axes_infos = [self.axis_types] * len(image_paths)

                    self._predictions_io.set_image_names(image_names)
                    self._predictions_io.set_original_shapes_and_axes_infos(
                        original_shapes,
                        axes_infos,
                        self._predictions_io_axes_to_collapse,
                    )

            if self.prediction_io_type != "stacked_sequence":
                self.prediction_io_type, self._predictions_io = self._slice_io(
                    self.prediction_io_type, self._predictions_io
                )
                self._predictions_io.subdirectory = subdirectory

            # Configure save granularity for stacked_sequence
            if self.prediction_io_type == "stacked_sequence":
                self._predictions_io.set_save_axis(
                    self.prediction_save_granularity
                )

        return self._predictions_io

    def set_prediction_io_type(
        self,
        io_type: str,
        axes_to_collapse: str | None = None,
        axis_slice: str = None,
    ):
        """Set prediction artifact io type."""
        self.prediction_io_type = io_type
        self._predictions_io = get_artifact_io(self.prediction_io_type)
        if axis_slice is not None and hasattr(
            self._predictions_io, "set_axis_slice"
        ):
            self._predictions_io.set_axis_slice(axis_slice)

        self._predictions_io_axes_to_collapse = (
            axes_to_collapse  # Store axis to collapse for later use
        )

    def set_prediction_save_granularity(self, granularity: str):
        """Set save granularity for predictions ('file', 'YX', 'ZYX', etc.)."""
        self.prediction_save_granularity = granularity
        # Reset IO so it picks up new setting
        self._predictions_io = None

    def set_current_segmenter_name(self, name: str):
        """Set current segmenter name for organizing predictions."""
        if name != self._current_segmenter_name:
            self._current_segmenter_name = name
            # Reset predictions_io to use new subdirectory
            self._predictions_io = None

    def get_current_segmenter_name(self) -> str:
        """Return the active segmenter name used to organize predictions."""
        if not self._current_segmenter_name:
            raise RuntimeError(
                "Current segmenter name is not set. Call set_current_segmenter_name() before saving or loading predictions."
            )
        return self._current_segmenter_name

    def get_input_images_io(self):
        """Get input images io."""
        if self._input_images_io is None and self.input_images_io_type:
            self._input_images_io = get_artifact_io(self.input_images_io_type)
        return self._input_images_io

    def set_input_images_io_type(self, io_type: str):
        """Set input images io type."""
        self.input_images_io_type = io_type
        self._input_images_io = get_artifact_io(self.input_images_io_type)

    def load_existing_predictions(
        self,
        image_index: int,
        image_shape=None,
        subdirectory: str | None = None,
        axes_to_collapse: str | list[str] | None = None,
    ):
        """
        Load existing prediction array for the image at image_index, or return an
        empty array matching prediction shape if no saved data exists.

        Args:
            image_index: Index of the image in the model's image list.
            image_shape: Shape of the image to match for empty array creation.
                        Optional if loading existing file, required if file doesn't exist.
            subdirectory: Subdirectory under 'predictions' to look in.
                         If None, uses the current segmenter name.
            axes_to_collapse: Axis names to collapse from image shape (e.g., "C" for channels).
                            Pass "C" to get ZYX predictions from ZYXC image.
                            Pass ["C", "T"] to collapse multiple axes.
                            Pass None to match image shape exactly.

        Returns:
            numpy ndarray containing prediction labels (dtype preserved by io or uint16 zeros).

        Raises:
            ValueError: If file doesn't exist and image_shape is None.
        """
        import numpy as np

        if subdirectory is None:
            subdirectory = self.get_current_segmenter_name()

        preds_dir = self.get_predictions_directory(subdirectory)

        image_paths = self.get_image_paths()
        if 0 <= image_index < len(image_paths):
            dataset_name = image_paths[image_index].stem
        else:
            dataset_name = "unknown"

        io = self.get_predictions_io()

        if hasattr(io, "set_shape_total"):
            io.set_shape_total(self.image_data.shape)

        data = io.load(str(preds_dir), dataset_name)

        # If data exists, return it
        if data is not None and getattr(data, "size", 0) > 0:
            return data

        # If no data and no shape provided, can't create empty array
        if image_shape is None:
            raise ValueError(
                f"No prediction file found for image {image_index} ('{dataset_name}') "
                f"in subdirectory '{subdirectory}' and image_shape not provided. "
                f"Cannot create empty array without shape."
            )

        # Compute target prediction shape (may be smaller than image if axes collapsed)
        prediction_shape = compute_collapsed_shape(
            image_shape, self.axis_types, axes_to_collapse
        )

        return create_empty_instance_image(prediction_shape, dtype=np.uint16)

    # ------------------------------------------------------------------
    # Boxes / bounding-box ROI  (saved as CSV in labels/ directory)
    # ------------------------------------------------------------------

    def get_labels_directory(self) -> Path:
        """
        Get the directory for storing label-related CSV files (e.g., boxes).

        Returns:
            Path to labels/ folder (created on demand)
        """
        labels_dir = self.parent_directory / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        return labels_dir

    def get_boxes_csv_path(self) -> Path:
        """Return the path to boxes.csv inside the labels directory."""
        return self.get_labels_directory() / "boxes.csv"

    def get_labels3d_directory(self) -> Path:
        """Get the directory for 3D-box CSV (mirrors labels/ for 2D boxes)."""
        labels3d_dir = self.parent_directory / "labels3d"
        labels3d_dir.mkdir(parents=True, exist_ok=True)
        return labels3d_dir

    def get_boxes3d_csv_path(self) -> Path:
        """Return the path to boxes.csv inside the labels3d directory."""
        return self.get_labels3d_directory() / "boxes.csv"

    def save_3D_boxes(
        self,
        boxes_layer_data: list,
        image_index: int,
    ) -> bool:
        """Save all 3D bounding boxes to ``labels3d/boxes.csv``.

        Each box is stored as one row with the full vertex array JSON-encoded
        in a single ``coords`` column (simplest round-trippable format).

        Columns: ``file_name, ndim, n_vertices, coords``.
        """
        import csv
        import json

        import numpy as np

        csv_path = self.get_boxes3d_csv_path()

        try:
            image_paths = self.get_image_paths()
            if not 0 <= image_index < len(image_paths):
                print(
                    f"⚠️  save_3D_boxes: image_index {image_index} out of range"
                )
                return False
            file_name = image_paths[image_index].name
        except (AttributeError, IndexError, OSError) as e:
            print(f"⚠️  save_3D_boxes: could not resolve file name ({e})")
            return False

        rows: list[dict] = []
        for box in boxes_layer_data:
            arr = np.asarray(box, dtype=float)
            rows.append(
                {
                    "file_name": file_name,
                    "ndim": arr.shape[-1] if arr.ndim >= 2 else arr.shape[0],
                    "n_vertices": arr.shape[0] if arr.ndim >= 2 else 1,
                    "coords": json.dumps(arr.tolist()),
                }
            )

        fieldnames = ["file_name", "ndim", "n_vertices", "coords"]
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"📦 Saved {len(rows)} 3D box(es) → {csv_path}")
        return True

    def load_3D_boxes(self) -> list[np.ndarray]:
        """Load 3D bounding boxes from ``labels3d/boxes.csv``.

        Returns a list of vertex arrays (one per box), or [] when missing.
        """
        import csv
        import json

        import numpy as np

        csv_path = self.get_boxes3d_csv_path()
        if not csv_path.exists():
            return []

        boxes: list[np.ndarray] = []
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    coords = json.loads(row["coords"])
                    boxes.append(np.asarray(coords, dtype=float))
                except (ValueError, KeyError, TypeError) as e:
                    print(f"⚠️  load_3D_boxes: skipping bad row ({e})")
        return boxes

    def _is_stacked_sequence(self) -> bool:
        """Return True when the input images are loaded as a stacked sequence."""
        return self.input_images_io_type == "stacked_sequence"

    def _get_stacked_image_names(self) -> list[str]:
        """
        Return the ordered list of image *stems* from the stacked-sequence IO.

        Returns an empty list when not in stacked_sequence mode or the IO has
        not been initialised yet.
        """
        if (
            self._input_images_io is not None
            and self.input_images_io_type == "stacked_sequence"
        ):
            names = self._input_images_io.get_image_names()
            return list(names) if names else []
        return []

    def save_boxes(
        self,
        boxes_layer_data: list,
        image_index: int,
        splits: list | None = None,
    ) -> bool:
        """
        Save all boxes in *boxes_layer_data* to ``labels/boxes.csv``.

        **Normal mode** (one image per viewer slot)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        Every box in *boxes_layer_data* belongs to the image identified by
        *image_index*.  ``file_name`` is set to
        ``image_paths[image_index].name``.

        **Stacked-sequence mode** (many images stacked on axis 0)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        Each box vertex array has shape ``(N, 3)`` where column 0 is the
        **frame/sequence index** within the stack.  The model uses that index
        to look up the original file name from the stacked-sequence IO so that
        each row in the CSV correctly records which source image the box
        belongs to.  All previously saved rows for *all* images that appear
        in the current stack are replaced; rows for images not in the current
        stack are preserved.

        CSV columns::

            file_name, xstart, ystart, xend, yend

        Args:
            boxes_layer_data: ``boxes_layer.data`` — list of vertex arrays.
            image_index: Index of the current image in non-stacked mode
                         (ignored for per-box lookup in stacked mode, but
                         used to replace the right rows when the list is empty).

        Returns:
            True on success.
        """
        import csv

        import numpy as np

        csv_path = self.get_boxes_csv_path()
        stacked = self._is_stacked_sequence()
        stacked_names = self._get_stacked_image_names() if stacked else []

        # Rows for images other than the ones being written are preserved.
        # The CSV is shared by the whole project: it is keyed by file_name,
        # not split per image, so a wholesale rewrite silently deletes every
        # other image's boxes. That is what made a box drawn on one image
        # reappear -- and then be re-stamped -- under another image's name.
        #
        # Which names are being replaced is the one thing the two viewer modes
        # disagree about. Stacked holds every image at once, so a save covers
        # all of them; sequence holds one, so it covers only the current image.
        # See docs/spec/0005-ai-lab-cleanup.md.
        if stacked:
            names_to_replace: set[str] = set(stacked_names)
        else:
            image_paths = self.get_image_paths()
            if not (0 <= image_index < len(image_paths)):
                print(f"⚠️  save_boxes: image_index {image_index} out of range")
                return False
            names_to_replace = {image_paths[image_index].name}

        existing_rows: list[dict] = []
        if csv_path.exists():
            with open(csv_path, newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if row.get("file_name") not in names_to_replace:
                        existing_rows.append(row)
        # ------------------------------------------------------------------ #
        # Build new rows from every box in boxes_layer_data                  #
        # ------------------------------------------------------------------ #
        # Box columns map to axis_types ignoring 'C'. Last two are (y, x);
        # any preceding columns are "middle" axes recorded as m3pos, m4pos…
        # (named by their negative index from the end of the box columns).
        n_middle = (
            max((np.asarray(b).shape[-1] for b in boxes_layer_data), default=2)
            - 2
        )
        middle_keys = [f"m{i + 3}pos" for i in range(n_middle)]
        fieldnames = [
            "file_name",
            "xstart",
            "ystart",
            "xend",
            "yend",
            *middle_keys,
            # "train" or "validation": validation boxes' patches are held out.
            "split",
        ]

        new_rows: list[dict] = []
        for n, box in enumerate(boxes_layer_data):
            box = np.asarray(box)

            # Resolve file name
            if stacked and box.shape[-1] >= 3:
                frame_idx = int(round(float(box[0, 0])))
                if not 0 <= frame_idx < len(stacked_names):
                    print(
                        f"⚠️  save_boxes: frame index {frame_idx} out of range "
                        f"(stack has {len(stacked_names)} frames) — skipping box"
                    )
                    continue
                file_name = f"{stacked_names[frame_idx]}.tif"
            else:
                image_paths = self.get_image_paths()
                file_name = image_paths[image_index].name

            # Coordinates: last two columns are always (y, x)
            # Use floor for start and ceil for end to ensure end > start
            ystart = int(np.floor(np.min(box[:, -2])))
            yend = int(np.ceil(np.max(box[:, -2])))
            xstart = int(np.floor(np.min(box[:, -1])))
            xend = int(np.ceil(np.max(box[:, -1])))

            row = {
                "file_name": file_name,
                "xstart": xstart,
                "ystart": ystart,
                "xend": xend,
                "yend": yend,
                "split": (
                    splits[n] if splits is not None and n < len(splits) else ""
                )
                or "train",
            }
            # Middle axes: column -3 -> m3pos, -4 -> m4pos, etc.
            for i, key in enumerate(middle_keys):
                col = -(i + 3)
                row[key] = int(box[0, col]) if box.shape[-1] >= -col else 0
            new_rows.append(row)

        # Rewrite the file from the rows kept above plus the ones just built,
        # so images that were not part of this save keep their boxes.
        # DictWriter needs every key it is given, and a preserved row may
        # predate a middle-axis column, so fill what is missing.
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
            writer.writerows(new_rows)

        print(
            f"📦 Saved {len(new_rows)} box(es) for this image, "
            f"{len(existing_rows)} kept for others → {csv_path}"
        )
        return True

    def load_existing_boxes(self) -> list[dict]:
        """
        Load all bounding-box rows from boxes.csv.

        Each returned dict always contains::

            file_name, xstart, ystart, xend, yend, middle_positions

        ``middle_positions`` is a list of ints corresponding to any
        ``m3pos, m4pos, …`` columns present in the CSV (ordered from
        outermost to innermost, i.e. the same order as the box's leading
        axis columns).  The list is empty for purely 2D data.

        In **stacked-sequence mode** an additional key ``frame_index`` is
        included — the position of the image within the current stack — so
        callers can place the rectangle at the correct frame when rebuilding
        the boxes layer.  Images whose file name is not found in the current
        stack receive ``frame_index = None`` and should be skipped.

        Returns:
            List of dicts (empty if the file does not exist).
        """
        import csv
        import re

        csv_path = self.get_boxes_csv_path()
        if not csv_path.exists():
            return []

        stacked = self._is_stacked_sequence()
        stacked_names = self._get_stacked_image_names() if stacked else []

        # Build a stem → index lookup for fast resolution
        stem_to_idx: dict[str, int] = {}
        if stacked:
            for idx, name in enumerate(stacked_names):
                # names are stems; also accept full filename with extension
                stem_to_idx[name] = idx
                stem_to_idx[Path(name).stem] = idx

        rows: list[dict] = []
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)

            # Discover m{N}pos columns from the header, ordered by N ascending
            # (m3pos, m4pos, …). m3pos is the innermost middle axis (column
            # -3 of the original box), so reverse for outer-first order.
            middle_cols: list[str] = []
            if reader.fieldnames:
                m_pat = re.compile(r"^m(\d+)pos$")
                matched = [
                    (int(m.group(1)), name)
                    for name in reader.fieldnames
                    if (m := m_pat.match(name))
                ]
                matched.sort(key=lambda x: x[0])
                middle_cols = [name for _, name in matched]

            for row in reader:
                # Outer-first ordering for the leading axes of the rect
                middle_positions = [
                    int(float(row[c])) for c in reversed(middle_cols)
                ]
                entry: dict = {
                    "file_name": row["file_name"],
                    "xstart": int(row["xstart"]),
                    "ystart": int(row["ystart"]),
                    "xend": int(row["xend"]),
                    "yend": int(row["yend"]),
                    "middle_positions": middle_positions,
                    "split": row.get("split") or "train",
                }

                rows.append(entry)
        return rows

    def get_boxes_for_image(self, image_name: str) -> dict | None:
        """
        Return the saved bounding-box row for a specific image, or None.

        Args:
            image_name: File name to look up (e.g. ``"image1.jpg"``).

        Returns:
            Dict with keys ``xstart, ystart, xend, yend``, or None if not found.
        """
        for row in self.load_existing_boxes():
            if row["file_name"] == image_name:
                return {
                    "xstart": row["xstart"],
                    "ystart": row["ystart"],
                    "xend": row["xend"],
                    "yend": row["yend"],
                }
        return None

    def crop_and_save_label_patches(
        self,
        boxes_layer_data: list,
        image_array: np.ndarray,
        annotations_array: np.ndarray,
        image_index: int,
        annotation_name: str | None = None,
    ) -> Path:
        """
        For every box in *boxes_layer_data*, crop the supplied image and
        annotation arrays and save paired patch files under
        ``labels/input0/`` and ``labels/truth0/``.

        Caller passes the live arrays directly (same pattern as save_annotations),
        so no disk read is needed here.

        Args:
            boxes_layer_data: ``boxes_layer.data`` — list of vertex arrays.
            image_array: The full image numpy array (from ``image_layer.data``).
            annotations_array: The full annotation numpy array (from ``annotation_layer.data``).
            image_index: Index of the current image in the model's image list
                         (used to derive the stem for output filenames).

        Returns:
            Path to the ``labels/`` directory where patches were saved.
        """
        import shutil

        import numpy as np
        from skimage.io import imsave

        from ..utilities.io_util import generate_patch_names

        stacked = self._is_stacked_sequence()

        image_paths = self.get_image_paths()

        # Output directories: labels/input0  and  labels/truth0
        labels_dir = self.get_label_crops_directory(annotation_name)
        input_dir = labels_dir / "input0"
        truth_dir = labels_dir / "truth0"

        # Erase and recreate to avoid stale/doubled patches
        for d in (input_dir, truth_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

        saved_count = 0
        norm = {}

        for box in boxes_layer_data:
            box = np.asarray(box)

            # Coordinates: last two columns are always (y, x)
            # Use floor for start and ceil for end to ensure end > start
            ystart = int(np.floor(np.min(box[:, -2])))
            yend = int(np.ceil(np.max(box[:, -2])))
            xstart = int(np.floor(np.min(box[:, -1])))
            xend = int(np.ceil(np.max(box[:, -1])))

            if stacked:
                n = int(box[0, 0]) if box.shape[-1] == 3 else image_index
            else:
                n = image_index

            stem = image_paths[n].stem

            if yend <= ystart or xend <= xstart:
                print(f"⚠️  Degenerate box for '{stem}' — skipping")
                continue

            # Build crop slices generically: leading N (optional), arbitrary
            # middle axes (indexed by their box column), then Y, X, and an
            # optional trailing C (taken in full).
            non_c_axes = [a for a in self.axis_types if a != "C"]
            slices = []
            for ax in self.axis_types:
                if ax == "C":
                    slices.append(slice(None))
                elif ax == "Y":
                    slices.append(slice(ystart, yend))
                elif ax == "X":
                    slices.append(slice(xstart, xend))
                else:
                    slices.append(int(box[0, non_c_axes.index(ax)]))

            image_crop = image_array[tuple(slices)]

            # Annotations may have C collapsed; drop the C slice if so.
            if annotations_array.ndim == image_array.ndim:
                ann_slices = slices
            else:
                ann_slices = [
                    s
                    for ax, s in zip(self.axis_types, slices, strict=False)
                    if ax != "C"
                ]
            annotation_crop = annotations_array[tuple(ann_slices)]

            image_name, mask_name = generate_patch_names(
                str(input_dir), str(truth_dir), stem
            )

            imsave(image_name, image_crop)
            imsave(mask_name, annotation_crop.astype(np.uint16))
            norm[Path(image_name).name] = plane_percentiles(
                image_array, slices
            )

            print(
                f"✅ Saved patch pair: {Path(image_name).name} "
                f"({yend - ystart}×{xend - xstart})"
            )
            saved_count += 1

        write_crop_normalization(labels_dir, norm)
        print(
            f"📦 crop_and_save_label_patches: saved {saved_count} patch pair(s) → {labels_dir}"
        )
        return labels_dir

    def crop_and_save_all_label_patches(
        self,
        progress_logger=None,
        annotation_name: str | None = None,
        open_index: int | None = None,
        open_image=None,
        open_annotation=None,
    ) -> Path:
        """
        Regenerate label crops for **every** image that has boxes, driving from
        ``labels/boxes.csv`` instead of the live layers.

        Sequence mode holds one image at a time, so the boxes layer only ever
        contains the current image's boxes — the CSV is the only place the
        whole set lives.  Both Save Project and Augment need the complete set,
        so both call this.

        The label crops under ``labels/input0`` and ``labels/truth0`` are wiped
        once at the start and then rebuilt from every image, so the result is
        the whole project rather than whichever image happened to be current.
        They are derived data, so rebuilding picks up any annotation or box the
        user has changed.  ``patches/`` is untouched — augmentation output
        accumulates and is only removed by Delete Augmentations.

        Args:
            progress_logger: Optional ProgressLogger; falls back to print.
            annotation_name: Which annotation collection to crop, naming a
                subdirectory of ``annotations/``. Annotations are a collection
                (one subdirectory per labels layer), and stacked mode picks
                between them with the active-layer combo; this is the same
                choice, spelled as a name because the images being cropped are
                not loaded and so have no layer to read. Defaults to
                ``load_existing_annotations``' own default, which is only
                right for a project that predates named collections.

        Returns:
            Path to the ``labels/`` directory.
        """
        import json
        import shutil
        from itertools import groupby

        from skimage.io import imsave

        from ..utilities.io_util import generate_patch_names

        def emit(message):
            if progress_logger is not None:
                progress_logger.log_info(message)
            else:
                print(message)

        def warn(message):
            if progress_logger is not None:
                progress_logger.log_warning(message)
            else:
                print(message)

        labels_dir = self.get_label_crops_directory(annotation_name)

        rows = self.load_existing_boxes()
        if not rows:
            emit("📦 crop_and_save_all_label_patches: no rows in boxes.csv")
            return labels_dir

        image_paths = self.get_image_paths()

        def index_of(file_name):
            stem = Path(file_name).stem
            for idx, path in enumerate(image_paths):
                if path.name == file_name or path.stem == stem:
                    return idx
            return None

        # Group by file so each image is loaded once, however many boxes it has
        rows = sorted(rows, key=lambda r: r["file_name"])
        grouped = [
            (k, list(g)) for k, g in groupby(rows, lambda r: r["file_name"])
        ]

        emit(
            f"📦 crop_and_save_all_label_patches — "
            f"{len(rows)} box row(s) across {len(grouped)} image(s)"
        )
        emit(f"   boxes.csv: {self.get_boxes_csv_path()}")
        emit(f"   annotations: {annotation_name or 'class_0 (default)'}")

        # Wipe the label crops once for the whole pass, not per image: every
        # image with boxes is rebuilt below, so anything left over is stale.
        # This is labels/, not patches/ -- augmentation output is never
        # touched here.
        input_dir = labels_dir / "input0"
        truth_dir = labels_dir / "truth0"
        for d in (input_dir, truth_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

        # load_image() overwrites the model's current image state, so put it
        # back — this pass must not disturb what the viewer is showing.
        # getattr rather than direct access: load_image sets these lazily, so
        # on a model that has not loaded an image yet they do not exist.
        saved_image_data = getattr(self, "image_data", None)
        saved_axis_types = getattr(self, "axis_types", None)
        saved_scale = getattr(self, "scale", None)

        saved_count = 0
        norm = {}
        splits = {}

        try:
            for file_name, group in grouped:
                idx = index_of(file_name)
                emit(f"── {file_name}  (index {idx}, {len(group)} box(es))")

                if idx is None:
                    warn("   not found in image paths — skipping")
                    continue

                if idx == open_index and open_image is not None:
                    image = open_image
                    annotation = np.asarray(open_annotation)
                else:
                    image = self.load_image(idx)
                    annotation = (
                        self.load_existing_annotations(
                            idx,
                            image_shape=image.shape,
                            subdirectory=annotation_name,
                        )
                        if annotation_name is not None
                        else self.load_existing_annotations(
                            idx, image_shape=image.shape
                        )
                    )
                emit(
                    f"   image:      shape={image.shape} dtype={image.dtype} "
                    f"axis_types={self.axis_types}"
                )
                nonzero = int(np.count_nonzero(annotation))
                emit(
                    f"   annotation: shape={annotation.shape} "
                    f"dtype={annotation.dtype} nonzero={nonzero}"
                )
                if nonzero == 0:
                    warn(f"   {file_name} has an empty annotation")

                stem = image_paths[idx].stem

                # Axes that are neither Y, X nor C need a single position each;
                # boxes.csv stores those as middle_positions, outer-first.
                middle_axes = [
                    ax for ax in (self.axis_types or "") if ax not in "YXC"
                ]

                for i, row in enumerate(group):
                    ystart, yend = row["ystart"], row["yend"]
                    xstart, xend = row["xstart"], row["xend"]

                    if yend <= ystart or xend <= xstart:
                        warn(f"   box {i}: degenerate — skipping")
                        continue

                    middle = list(row["middle_positions"])
                    if len(middle) < len(middle_axes):
                        warn(
                            f"   box {i}: boxes.csv has {len(middle)} middle "
                            f"position(s) but the image needs "
                            f"{len(middle_axes)} ({''.join(middle_axes)}) "
                            f"— padding with 0"
                        )
                        middle += [0] * (len(middle_axes) - len(middle))

                    middle_iter = iter(middle)
                    slices = []
                    for ax in self.axis_types or "":
                        if ax == "C":
                            slices.append(slice(None))
                        elif ax == "Y":
                            slices.append(slice(ystart, yend))
                        elif ax == "X":
                            slices.append(slice(xstart, xend))
                        else:
                            slices.append(int(next(middle_iter)))

                    image_crop = image[tuple(slices)]

                    # Annotations may have C collapsed; drop the C slice if so.
                    if annotation.ndim == image.ndim:
                        ann_slices = slices
                    else:
                        ann_slices = [
                            s
                            for ax, s in zip(
                                self.axis_types or "", slices, strict=False
                            )
                            if ax != "C"
                        ]
                    annotation_crop = annotation[tuple(ann_slices)]

                    image_name, mask_name = generate_patch_names(
                        str(input_dir), str(truth_dir), stem
                    )
                    imsave(image_name, image_crop)
                    imsave(mask_name, annotation_crop.astype(np.uint16))
                    norm[Path(image_name).name] = plane_percentiles(
                        image, slices
                    )
                    splits[Path(image_name).name] = row.get("split", "train")

                    emit(
                        f"   box {i}: y[{ystart}:{yend}] x[{xstart}:{xend}] "
                        f"middle={middle} → {Path(image_name).name} "
                        f"{image_crop.shape}"
                    )
                    saved_count += 1
        finally:
            self.image_data = saved_image_data
            self.axis_types = saved_axis_types
            self.scale = saved_scale

        # Record which annotation collection these crops came from. The choice
        # is the active-layer combo, which is transient UI state, while the
        # crops are a persisted artifact -- so without this the same project
        # yields different truth depending on what happened to be selected,
        # with nothing on disk saying which. Mirrors the info.json the
        # augmenter writes beside the patches.
        write_crop_normalization(labels_dir, norm)
        write_crop_splits(labels_dir, splits)
        info_path = labels_dir / "info.json"
        with open(info_path, "w") as fh:
            json.dump(
                {
                    "annotation_collection": annotation_name,
                    "n_crop_pairs": saved_count,
                    "n_images": len(grouped),
                },
                fh,
                indent=2,
            )

        emit(f"📦 saved {saved_count} label crop pair(s) → {labels_dir}")
        return labels_dir

    def crop_and_save_3D_label_patches(
        self,
        boxes_3D_layer_data: list,
        image_array: np.ndarray,
        annotations_array: np.ndarray,
        image_index: int,
    ) -> Path:
        """
        Mirror of :py:meth:`crop_and_save_label_patches` for 3D bounding boxes.

        Saves paired Z-Y-X image/annotation crops under
        ``labels3d/input0/`` and ``labels3d/truth0/``.  Each 3D box's
        Z/Y/X extents are taken directly from its 8 vertices (columns
        -3, -2, -1).  Channel (``C``) axes are taken in full; any
        additional leading non-spatial axes fall back to ``image_index``
        (0 for non-stacked).
        """
        import shutil

        import numpy as np
        from skimage.io import imsave

        from ..utilities.io_util import generate_patch_names

        image_paths = self.get_image_paths()
        labels3d_dir = self.get_labels3d_directory()
        input_dir = labels3d_dir / "input0"
        truth_dir = labels3d_dir / "truth0"

        for d in (input_dir, truth_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

        stem = image_paths[image_index].stem
        saved_count = 0
        norm = {}
        volume_range = None

        for box in boxes_3D_layer_data:
            box = np.asarray(box)
            if box.ndim != 2 or box.shape[-1] < 3:
                print(f"⚠️  3D box has unexpected shape {box.shape} — skipping")
                continue

            zstart = int(np.floor(np.min(box[:, -3])))
            zend = int(np.ceil(np.max(box[:, -3])))
            ystart = int(np.floor(np.min(box[:, -2])))
            yend = int(np.ceil(np.max(box[:, -2])))
            xstart = int(np.floor(np.min(box[:, -1])))
            xend = int(np.ceil(np.max(box[:, -1])))

            if zend <= zstart or yend <= ystart or xend <= xstart:
                print(f"⚠️  Degenerate 3D box for '{stem}' — skipping")
                continue

            slices = []
            for ax in self.axis_types:
                if ax == "C":
                    slices.append(slice(None))
                elif ax == "Z":
                    slices.append(slice(zstart, zend))
                elif ax == "Y":
                    slices.append(slice(ystart, yend))
                elif ax == "X":
                    slices.append(slice(xstart, xend))
                else:
                    slices.append(image_index)

            image_crop = image_array[tuple(slices)]

            if annotations_array.ndim == image_array.ndim:
                ann_slices = slices
            else:
                ann_slices = [
                    s
                    for ax, s in zip(self.axis_types, slices, strict=False)
                    if ax != "C"
                ]
            annotation_crop = annotations_array[tuple(ann_slices)]

            image_name, mask_name = generate_patch_names(
                str(input_dir), str(truth_dir), stem
            )

            imsave(image_name, image_crop)
            imsave(mask_name, annotation_crop.astype(np.uint16))
            # The whole volume's percentiles, as prediction uses them.
            if volume_range is None:
                volume_range = plane_percentiles(image_array, slices)
            norm[Path(image_name).name] = volume_range

            print(
                f"✅ Saved 3D patch pair: {Path(image_name).name} "
                f"({zend - zstart}×{yend - ystart}×{xend - xstart})"
            )
            saved_count += 1

        write_crop_normalization(labels3d_dir, norm)
        print(
            f"📦 crop_and_save_3D_label_patches: saved {saved_count} patch pair(s) → {labels3d_dir}"
        )
        return labels3d_dir

    def save_annotations(
        self,
        annotations_array,
        image_index: int,
        subdirectory: str = "class_0",
        current_step: tuple = None,
        axes_to_collapse: str | list[str] | None = None,
    ):
        """
        Save the provided labels array for the image at image_index under the
        annotations/subdirectory directory.

        Args:
            labels_array: numpy array containing labels to save.
            image_index: Index of the image to associate the labels with.
            subdirectory: Subdirectory under annotations to save into (default: class_0).
            current_step: Viewer dimension position (for stacked mode).
            axes_to_collapse: Axis names that were collapsed (for documentation).
                            Should match what was passed to load_existing_annotations.
                            Not used during save, but kept for API consistency.

        Returns:
            The result of the io.save(...) call.
        """
        annotation_dir = self.get_annotations_directory(subdirectory)
        annotation_dir.mkdir(parents=True, exist_ok=True)

        image_paths = self.get_image_paths()

        dataset_name = image_paths[image_index].stem

        io = self.get_annotations_io()

        # Ensure uint16 to match previous behavior
        labels_to_save = np.asarray(annotations_array).astype(np.uint16)

        return io.save(
            str(annotation_dir), dataset_name, labels_to_save, current_step
        )

    def save_box_predictions(self, segmenter, image_index: int):
        """Save the boxes *segmenter* just found, if any, for one image.

        To ``box_predictions/<segmenter class>/<image stem>.txt``, with a
        confidence per box where the segmenter gave them (see
        utilities.box_annotations). Every run saves, replacing what the same
        segmenter found on that image before.

        Only for a 2D image -- YX, or YXC -- since a YOLO file has no axis
        beyond y and x, and only when the segmenter returns boxes at all.
        Returns the file written, or None.
        """
        from ..utilities.box_annotations import (
            prediction_file,
            write_prediction_class_names,
            write_yolo_boxes,
        )

        boxes = getattr(segmenter, "last_napari_boxes", None)
        if boxes is None or self.axis_types not in ("YX", "YXC"):
            return None
        height, width = self.image_data.shape[:2]
        stem = self.get_image_paths()[image_index].stem
        source = type(segmenter).__name__
        path = prediction_file(self.parent_directory, source, stem)
        classes = getattr(segmenter, "last_box_classes", None)
        write_yolo_boxes(
            path,
            boxes,
            classes if classes is not None else [0] * len(boxes),
            height,
            width,
            confidences=getattr(segmenter, "last_box_scores", None),
        )
        # The names of the model that ran last; none for one without them.
        write_prediction_class_names(
            self.parent_directory,
            source,
            getattr(segmenter, "last_box_class_names", None),
        )
        return path

    def save_predictions(
        self,
        predictions_array,
        image_index: int,
        subdirectory: str = None,
        current_step: tuple = None,
        selected_axis: str = None,
        axes_to_collapse: str | list[str] | None = None,
    ):
        """
        Save prediction array for the image at image_index under predictions/subdirectory.

        Args:
            preds_array: numpy array with predictions to save.
            image_index: Index of the associated image.
            subdirectory: Subdirectory under predictions to save into.
                         If None, uses the current segmenter name.
            current_step: Viewer dimension position (for stacked mode).
            selected_axis: Axis string like "YX", "ZYX", "YXC", etc.
            axes_to_collapse: Axis names that were collapsed (for documentation).
                            Should match what was passed to load_existing_predictions.
                            Not used during save, but kept for API consistency.

        Returns:
            Result of io.save(...)
        """
        import numpy as np

        if subdirectory is None:
            subdirectory = self.get_current_segmenter_name()

        predictions_dir = self.get_predictions_directory(subdirectory)
        predictions_dir.mkdir(parents=True, exist_ok=True)

        image_paths = self.get_image_paths()

        if self.prediction_io_type == "stacked_sequence":
            if len(image_paths) == 1:
                dataset_name = image_paths[0].stem
            else:
                dataset_name = image_paths[current_step[0]].stem
        else:
            dataset_name = image_paths[image_index].stem

        io = self.get_predictions_io()

        predictions_to_save = np.asarray(predictions_array)

        return io.save(
            str(predictions_dir),
            dataset_name,
            predictions_to_save,
            current_step,
            selected_axis,
        )

    def get_segmenter(self, segmenter_name: str):
        """
        Return a cached segmenter instance by name, creating and caching it if needed.
        """
        # Return from cache if available
        if segmenter_name in self.segmenter_cache:
            return self.segmenter_cache[segmenter_name]

        # Try Interactive segmenters first
        try:
            from ..Segmenters.InteractiveSegmenters import (
                InteractiveSegmenterBase,
            )

            seg_cls = InteractiveSegmenterBase.get_framework(segmenter_name)
            if seg_cls:
                inst = seg_cls()
                self.segmenter_cache[segmenter_name] = inst
                return inst
        except (ImportError, AttributeError, TypeError, RuntimeError):
            # Import or construction failed; return None and allow caller to handle
            pass

        # Try Global segmenters
        try:
            from ..Segmenters.GlobalSegmenters import GlobalSegmenterBase

            seg_cls = GlobalSegmenterBase.get_framework(segmenter_name)
            if seg_cls:
                inst = seg_cls()
                self.segmenter_cache[segmenter_name] = inst
                return inst
        except (ImportError, AttributeError, TypeError, RuntimeError):
            # Import or construction failed; return None and allow caller to handle
            pass

        return None

    def set_augmenter(self, augmenter):
        """
        Set the augmenter to use for patch generation.

        Args:
            augmenter: An augmenter instance (SimpleAugmenter, AlbumentationsAugmenter, etc.)
        """
        self.augmenter = augmenter

    def set_patch_size(self, patch_size: tuple[int, ...]):
        """
        Set the patch size for augmentation.

        Args:
            patch_size: Tuple specifying patch dimensions (e.g., (128, 128) or (1, 128, 128))
        """
        self.patch_size = patch_size

    def set_num_patches(self, num_patches: int):
        """
        Set the number of patches to generate.

        Args:
            num_patches: Number of patches to generate during augmentation
        """
        self.num_patches = num_patches

    @staticmethod
    def get_patch_modes() -> list[str]:
        """Return the available patch sampling mode names for GUI population."""
        return [mode.value for mode in PatchMode]

    def setup_augmentation(
        self,
        image: np.ndarray,
        annotations: np.ndarray,
        mode: str = "valid_coordinates",
        compute_global_stats: bool = True,
        percentile_low: float = 1.0,
        percentile_high: float = 99.0,
    ):
        """
        Setup augmentation by computing normalization stats and/or valid coordinates.

        Args:
            image: Full image array
            annotations: Full annotations array
            mode: Augmentation mode - "valid_coordinates", "marked_roi", or "random_crop"
                  (currently only "valid_coordinates" is implemented)
            compute_global_stats: Whether to compute global normalization statistics
            percentile_low: Lower percentile for normalization (default: 1.0)
            percentile_high: Upper percentile for normalization (default: 99.0)

        Raises:
            ValueError: If augmenter or patch_size not set
            NotImplementedError: If mode is not "valid_coordinates"
        """
        if not hasattr(self, "augmenter") or self.augmenter is None:
            raise ValueError("Augmenter not set. Call set_augmenter() first.")

        if not hasattr(self, "patch_size") or self.patch_size is None:
            raise ValueError(
                "Patch size not set. Call set_patch_size() first."
            )

        # Compute global normalization statistics if requested
        if compute_global_stats and hasattr(
            self.augmenter, "compute_global_normalization_stats"
        ):
            print(
                "Computing global normalization statistics from full image..."
            )
            self.augmenter.compute_global_normalization_stats(
                image, percentile_low, percentile_high
            )

        # Tell the augmenter which mode it's running in
        self.augmenter.patch_mode = mode

        # Setup augmentation mode
        if mode == "valid_coordinates":
            if hasattr(self.augmenter, "create_valid_coordinates"):
                print("Computing valid coordinates for patches...")
                self.augmenter.create_valid_coordinates(
                    annotations, image.shape, self.patch_size, axis=None
                )
                if hasattr(self.augmenter, "valid_coordinates"):
                    print(
                        f"Found {len(self.augmenter.valid_coordinates)} valid positions"
                    )
            else:
                print(
                    "Warning: Augmenter does not support create_valid_coordinates"
                )
        elif mode == "marked_roi":
            raise NotImplementedError(
                "marked_roi mode not yet implemented. Use 'valid_coordinates' or 'random_crop'."
            )
        elif mode == "random_crop":
            # Random crop mode doesn't need special setup
            print("Using random crop mode (no coordinate pre-computation)")
        elif mode == "from_label_boxes":
            print("Using label box mode")
        else:
            raise ValueError(
                f"Unknown augmentation mode: {mode}. Use 'valid_coordinates', 'marked_roi', or 'random_crop'."
            )

    def generate_patches_from_layer_data(
        self,
        image: np.ndarray,
        annotations: np.ndarray,
        axis: str | None = None,
        patch_base_name: str = "patch",
        axes_string: str = "YX",
        num_inputs: int = 1,
        num_truths: int = 1,
        sub_sample: int = 1,
        progress_logger=None,
    ) -> Path:
        """
        Generate augmented patches and save them to the patches directory.

        Args:
            image: Full image array
            annotations: Full annotations array
            axis: Optional axis identifier for patches directory (e.g., "yx")
            patch_base_name: Base name for patch files (default: "patch")
            axes_string: String describing axes for info.json (e.g., "YX", "ZYX")
            num_inputs: Number of input channels for info.json (default: 1)
            num_truths: Number of truth classes for info.json (default: 1)
            sub_sample: Subsampling factor for info.json (default: 1)
            progress_logger: Optional ProgressLogger for tracking progress and logging.
                           If None, falls back to print statements.

        Returns:
            Path to the patches directory

        Raises:
            ValueError: If augmenter, patch_size, or num_patches not set
        """
        if not hasattr(self, "augmenter") or self.augmenter is None:
            raise ValueError("Augmenter not set. Call set_augmenter() first.")

        if not hasattr(self, "patch_size") or self.patch_size is None:
            raise ValueError(
                "Patch size not set. Call set_patch_size() first."
            )

        if not hasattr(self, "num_patches") or self.num_patches is None:
            raise ValueError(
                "Number of patches not set. Call set_num_patches() first."
            )

        # Get patches directory
        patches_dir = self.get_patches_directory(axis=axis)

        # Generate patches with progress tracking
        if progress_logger:
            progress_logger.log_info(
                f"🎨 Generating {self.num_patches} patches..."
            )
        else:
            print(f"\nGenerating {self.num_patches} patches...")

        if hasattr(self.augmenter, "take_reports"):
            self.augmenter.take_reports()
        for i in range(self.num_patches):
            self.augmenter.augment_and_save(
                image,
                annotations,
                str(patches_dir),
                patch_base_name,
                self.patch_size,
                axis=None,
            )

            # Update progress
            if progress_logger:
                progress_logger.update_progress(
                    i + 1, self.num_patches, "Generating patches"
                )
            elif (i + 1) % 10 == 0 or (i + 1) == self.num_patches:
                print(f"  Created {i+1}/{self.num_patches} patches")

        self._log_augmenter_reports(progress_logger)

        # Write info.json
        if progress_logger:
            progress_logger.log_info(
                "📝 Writing patch metadata (info.json)..."
            )
        else:
            print("\nWriting info.json...")

        if hasattr(self.augmenter, "write_info"):
            self.augmenter.write_info(
                patch_path=str(patches_dir),
                axes=axes_string,
                num_inputs=num_inputs,
                num_truths=num_truths,
                sub_sample=sub_sample,
            )
            self._record_collection(patches_dir)

        # Log completion
        if progress_logger:
            progress_logger.log_info(
                f"✅ Created {self.num_patches} patches in {patches_dir}"
            )
        else:
            print(f"✅ Created {self.num_patches} patches in {patches_dir}")

        return patches_dir

    def _log_augmenter_reports(self, progress_logger):
        """The augmenter's warnings (scale, min objects) in the Augment log."""
        take = getattr(self.augmenter, "take_reports", None)
        for message in take() if take else []:
            if progress_logger:
                progress_logger.log_info(f"ℹ️ {message}")

    def generate_patches_from_labels(
        self,
        progress_logger=None,
        use_3D: bool = False,
    ) -> Path:
        """
        Generate augmented patches from the saved label crops.

        When ``use_3D`` is False (default), reads from ``labels/input0`` and
        ``labels/truth0`` (2D crops saved from the "Label box" layer).  When
        True, reads from ``labels3d/input0`` and ``labels3d/truth0`` (3D crops
        saved from the "3D Bounding Boxes" layer).

        Outer loop: every saved label pair (image crop + annotation crop).
        Inner loop: num_patches augmented patches drawn from that crop.

        Axis is auto-detected from the first input file.

        Returns:
            Path to the patches directory.
        """
        if not hasattr(self, "augmenter") or self.augmenter is None:
            raise ValueError("Augmenter not set. Call set_augmenter() first.")
        if not hasattr(self, "patch_size") or self.patch_size is None:
            raise ValueError(
                "Patch size not set. Call set_patch_size() first."
            )
        if not hasattr(self, "num_patches") or self.num_patches is None:
            raise ValueError(
                "Number of patches not set. Call set_num_patches() first."
            )

        labels_dir = (
            self.get_labels3d_directory()
            if use_3D
            else self.get_label_crops_directory(self.annotation_collection)
        )
        input_dir = labels_dir / "input0"
        truth_dir = labels_dir / "truth0"

        if not input_dir.exists() or not truth_dir.exists():
            kind = "3D" if use_3D else "2D"
            raise FileNotFoundError(
                f"{kind} label crops not found. Run 'Save Project' first to generate "
                f"input0/truth0 under {labels_dir}"
            )

        # Collect paired files — sort so input[i] matches truth[i]
        input_files = sorted(input_dir.glob("*.tif"))
        truth_files = sorted(truth_dir.glob("*.tif"))

        if len(input_files) == 0:
            raise FileNotFoundError(f"No .tif files found in {input_dir}")
        if len(input_files) != len(truth_files):
            raise ValueError(
                f"Mismatch: {len(input_files)} input crops vs {len(truth_files)} truth crops"
            )

        # Auto-detect axis from the first input file
        first_image = imread(str(input_files[0]))
        axes_string = get_axis_info(first_image)

        patches_dir = self.get_patches_directory(axis=axes_string.lower())
        total = len(input_files) * self.num_patches

        msg = (
            f"🎨 Generating {self.num_patches} patches × "
            f"{len(input_files)} label crop(s) = {total} total..."
        )
        if progress_logger:
            progress_logger.log_info(msg)
        else:
            print(msg)

        done = 0
        if hasattr(self.augmenter, "take_reports"):
            self.augmenter.take_reports()
        # Whole-image percentiles recorded at Save; crops saved before
        # 0.1.0a23 have none and use their own.
        norm = read_crop_normalization(labels_dir)
        splits = read_crop_splits(labels_dir)
        train_dirs = (
            self.augmenter.input_dir,
            self.augmenter.ground_truth_dir,
        )

        for image_path, truth_path in zip(
            input_files, truth_files, strict=False
        ):
            image_crop = imread(str(image_path))
            truth_crop = imread(str(truth_path))
            # A validation box's patches go to their own folders.
            if splits.get(image_path.name) == "validation":
                self.augmenter.input_dir = VALIDATION_INPUT
                self.augmenter.ground_truth_dir = VALIDATION_TRUTH
            else:
                self.augmenter.input_dir, self.augmenter.ground_truth_dir = (
                    train_dirs
                )

            if image_path.name in norm:
                low, high = norm[image_path.name]
                self.augmenter.global_norm_low = low
                self.augmenter.global_norm_high = high
            else:
                self.augmenter.compute_global_normalization_stats(image_crop)

            for _ in range(self.num_patches):
                # Name patches after the crop they came from, so a patch can
                # be traced back to its image. The crops are already named
                # after theirs -- comb_03_00000.tif -- by
                # crop_and_save_label_patches.
                self.augmenter.augment_and_save(
                    image_crop,
                    truth_crop,
                    str(patches_dir),
                    image_path.stem,
                    self.patch_size,
                    axis=None,
                )
                done += 1
                msg = f"Generating patches for {image_path.name} ({done}/{total})"
                if progress_logger:
                    progress_logger.update_progress(done, total, msg)
                elif done % 10 == 0 or done == total:
                    print(f"  {msg}")

        self.augmenter.input_dir, self.augmenter.ground_truth_dir = train_dirs
        if hasattr(self.augmenter, "write_info"):
            self.augmenter.write_info(
                patch_path=str(patches_dir),
                axes=axes_string,
                num_inputs=1,
                num_truths=1,
                sub_sample=1,
            )
            self._record_collection(patches_dir, labels_dir)

        self._log_augmenter_reports(progress_logger)
        msg = f"✅ Created {done} patches in {patches_dir}"
        if progress_logger:
            progress_logger.log_info(msg)
        else:
            print(msg)

        return patches_dir

    def segment(self, segmenter, image_slice, points=None, shapes=None):
        """
        Perform segmentation using the provided segmenter.

        This method wraps the segmenter's segment call and automatically
        provides the parent_directory from the model.

        If the segmenter reports its dependencies are not available in the
        current environment (``are_dependencies_available() == False``),
        the call is transparently routed to :func:`run_segmenter_remotely`,
        which resolves an environment from the registry (or raises with a
        friendly message if none is configured).

        Args:
            segmenter: The segmenter instance to use
            image_slice: The image data to segment
            points: Optional points for interactive segmentation
            shapes: Optional shapes for interactive segmentation

        Returns:
            numpy.ndarray: Segmentation mask
        """
        # Local execution when possible.
        if getattr(segmenter, "are_dependencies_available", lambda: True)():
            return segmenter.segment(
                image_slice,
                points=points,
                shapes=shapes,
                parent_directory=self.parent_directory,
            )

        # Otherwise run in a user-configured remote env.
        from ..Segmenters.execute_appose import run_segmenter_remotely

        print(
            f"ℹ️  {type(segmenter).__name__} dependencies missing locally — "
            "attempting remote execution via appose."
        )
        return run_segmenter_remotely(
            segmenter, image_slice, points=points, shapes=shapes
        )

    def segment_slice(self, segmenter, current_step, selected_axis):
        """Extract a slice from image_data and segment it.

        Pure data operation — no GUI, no saving.

        Args:
            segmenter: The segmenter instance to use.
            current_step: Tuple of indices identifying the slice position.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX", "YXC".

        Returns:
            numpy.ndarray: The segmentation mask for this slice.
        """
        ignore_channel = len(self.image_data.shape) > len(current_step)
        indices = get_current_slice_indices(
            current_step, selected_axis, ignore_channel
        )
        slice_data = self.image_data[indices]

        # Crop to original shape if using StackedSequenceArtifactIO
        from ..artifact_io.stacked_sequence_artifact_io import (
            StackedSequenceArtifactIO,
        )

        if isinstance(self._input_images_io, StackedSequenceArtifactIO):
            img_idx = current_step[0]
            orig_shape = self._input_images_io._original_shapes[img_idx]
            slice_data = slice_data[tuple(slice(0, s) for s in orig_shape)]

        return self.segment(segmenter, slice_data)

    def process_slice(
        self, segmenter, current_step, selected_axis, axes_to_collapse, on_done
    ):
        """Process a single slice with SliceProcessor.

        Args:
            segmenter: The segmenter instance to use.
            current_step: Tuple of indices identifying the slice position.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX", "YXC".
            axes_to_collapse: Axis names to collapse (for documentation).
            on_done: Callback function(current_step, mask) called when done.
        """
        processor = SliceProcessor(
            self.image_data.shape,
            selected_axis,
            axes_to_collapse,
            self.axis_types,
        )
        process_fn = partial(
            self.segment_slice, segmenter, selected_axis=selected_axis
        )
        processor.process_slice(current_step, process_fn, on_done)

    def segment_image_file(
        self,
        segmenter,
        image_index: int,
        save_prediction: bool = True,
    ):
        """Segment a single image file by index.

        Simple file-based segmentation: load image, segment, optionally save.

        Args:
            segmenter: The segmenter instance to use.
            image_index: Index of the image file to segment.
            save_prediction: If True, save the prediction to disk.

        Returns:
            numpy.ndarray: The segmentation mask for this image.
        """
        self.set_current_segmenter_name(segmenter.__class__.__name__)

        # Load the image file
        image = self.load_image(image_index)

        # Segment it
        mask = self.segment(segmenter, image)

        # Save if requested
        if save_prediction:
            self.save_predictions(
                mask,
                image_index=image_index,
                current_step=None,
                selected_axis=None,
                axes_to_collapse=None,
            )

        return mask

    def segment_file_range(
        self,
        segmenter,
        start_index: int = None,
        end_index: int = None,
        save_predictions: bool = True,
        on_image_done=None,
        on_progress=None,
    ):
        """Segment a range of image files.

        Simple file-based segmentation that loops through a range of image files.
        For stacked/sliced segmentation, use segment_range() instead.

        Args:
            segmenter: The segmenter instance to use.
            start_index: Index of first file to segment (default: 0).
            end_index: Index of last file to segment (default: last file).
            save_predictions: If True, save predictions to disk (default: True).
            on_image_done: Optional callable(image_index, mask) called
                after each image is segmented.
            on_progress: Optional callable(current_index, total_images)
                called before each image for progress reporting.

        Returns:
            dict: {image_index: mask} for all segmented images.
        """
        self.set_current_segmenter_name(segmenter.__class__.__name__)

        image_paths = self.get_image_paths()
        total_images = len(image_paths)

        # Set defaults for start and end
        if start_index is None:
            start_index = 0
        if end_index is None:
            end_index = total_images - 1

        results = {}

        for idx in range(start_index, end_index + 1):
            if on_progress:
                on_progress(idx - start_index + 1, end_index - start_index + 1)

            mask = self.segment_image_file(
                segmenter, idx, save_prediction=save_predictions
            )
            results[idx] = mask

            if on_image_done:
                on_image_done(idx, mask)

        return results

    def segment_all_files(
        self,
        segmenter,
        save_predictions: bool = True,
        on_image_done=None,
        on_progress=None,
    ):
        """Segment all image files in the directory.

        Simple file-based segmentation that loops through all image files.
        For stacked/sliced segmentation, use segment_range() instead.

        Args:
            segmenter: The segmenter instance to use.
            save_predictions: If True, save predictions to disk (default: True).
            on_image_done: Optional callable(image_index, mask) called
                after each image is segmented.
            on_progress: Optional callable(current_index, total_images)
                called before each image for progress reporting.

        Returns:
            dict: {image_index: mask} for all segmented images.
        """
        return self.segment_file_range(
            segmenter=segmenter,
            start_index=None,
            end_index=None,
            save_predictions=save_predictions,
            on_image_done=on_image_done,
            on_progress=on_progress,
        )

    def segment_range(
        self,
        segmenter,
        selected_axis,
        start_index=None,
        end_index=None,
        axes_to_collapse=None,
        on_slice_done=None,
        on_progress=None,
        use_threading=False,
    ):
        """Segment a range of non-spatial slices of image_data.

        Reusable method for both GUI and notebook workflows. Can optionally
        use threading for non-blocking execution.

        Args:
            segmenter: The segmenter instance to use.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX".
            start_index: Optional inclusive flat index of the first slice
                to process. Defaults to 0.
            end_index: Optional inclusive flat index of the last slice to
                process. Defaults to ``total_slices - 1``.
            axes_to_collapse: Optional list of axis names that are collapsed.
            on_slice_done: Optional callable(current_step, mask) called
                after each slice is segmented.
            on_progress: Optional callable(current_index, total_slices)
                called before each slice for progress reporting.
            use_threading: If True, returns a ProcessorThread that must
                be started by the caller. If False, executes synchronously.

        Returns:
            If use_threading=False: SliceProcessor (for access to total_slices etc.)
            If use_threading=True: (SliceProcessor, ProcessorThread)
                The thread must be started by the caller with .start()
        """
        from ..utilities.processor_thread import ProcessorThread

        self.set_current_segmenter_name(segmenter.__class__.__name__)

        processor = SliceProcessor(
            self.image_data.shape,
            selected_axis,
            axes_to_collapse,
            self.axis_types,
        )

        def operation(step):
            return self.segment_slice(segmenter, step, selected_axis)

        if use_threading:
            # Return thread for caller to start and manage
            thread = ProcessorThread(
                processor,
                operation,
                start_index=start_index,
                end_index=end_index,
            )
            # Connect callbacks if provided
            if on_slice_done:
                thread.slice_done.connect(
                    lambda step, result: on_slice_done(step, result)
                )
            if on_progress:
                thread.progress.connect(lambda cur, tot: on_progress(cur, tot))
            return processor, thread
        else:
            # Synchronous execution
            processor.process_all(
                operation,
                on_slice_done,
                on_progress,
                start_index=start_index,
                end_index=end_index,
            )
            return processor

    def segment_sequence(
        self,
        segmenter,
        selected_axis,
        start_index=None,
        end_index=None,
        axes_to_collapse=None,
        current_index=None,
        on_slice_done=None,
        on_progress=None,
        use_threading=False,
    ):
        """Segment every image in a range of the sequence, slice by slice.

        The sequence counterpart of segment_range: same arguments, same
        return, but the indices count images rather than slices and each
        image's predictions are saved as they are produced.  Images the
        segmenter cannot handle are skipped and listed in
        ``processor.summary()`` rather than stopping the run.

        Args:
            segmenter: The segmenter instance to use.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX".
            start_index: Optional inclusive index of the first image.
                Defaults to 0.
            end_index: Optional inclusive index of the last image.
                Defaults to the last image in the sequence.
            axes_to_collapse: Optional list of axis names that are collapsed.
            current_index: The image the viewer is showing.  Reloaded when the
                batch ends, and the only one reported to on_slice_done.
            on_slice_done: Optional callable(current_step, mask) called after
                each slice of ``current_index``.
            on_progress: Optional callable(current_image, total_images)
                called before each image.
            use_threading: If True, returns a ProcessorThread that must be
                started by the caller.  If False, executes synchronously.

        Returns:
            If use_threading=False: SequenceProcessor (for summary() etc.)
            If use_threading=True: (SequenceProcessor, ProcessorThread)
                The thread must be started by the caller with .start()
        """
        from ..utilities.processor_thread import ProcessorThread
        from ..utilities.sequence_processor import SequenceProcessor

        self.set_current_segmenter_name(segmenter.__class__.__name__)

        processor = SequenceProcessor(
            self,
            segmenter,
            selected_axis,
            axes_to_collapse,
            current_index=current_index,
        )

        def operation(step):
            return self.segment_slice(segmenter, step, selected_axis)

        if use_threading:
            thread = ProcessorThread(
                processor,
                operation,
                start_index=start_index,
                end_index=end_index,
            )
            if on_slice_done:
                thread.slice_done.connect(
                    lambda step, result: on_slice_done(step, result)
                )
            if on_progress:
                thread.progress.connect(lambda cur, tot: on_progress(cur, tot))
            return processor, thread
        else:
            processor.process_all(
                operation,
                on_slice_done,
                on_progress,
                start_index=start_index,
                end_index=end_index,
            )
            return processor

    def augment_slice(
        self,
        annotations,
        current_step,
        selected_axis,
        patch_mode="valid_coordinates",
        progress_logger=None,
    ):
        """Extract a slice from image_data and annotations, then augment it.

        Combines setup_augmentation + generate_patches_from_layer_data on a
        single spatial slice.  Pure data operation — no GUI.

        Args:
            annotations: Full ND annotations array (same leading dims as
                image_data).
            current_step: Tuple of indices identifying the slice position.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX".
            patch_mode: Augmentation mode forwarded to setup_augmentation.
            progress_logger: Optional progress logger.

        Returns:
            Path to the patches directory for this slice.
        """
        indices = get_current_slice_indices(current_step, selected_axis)
        image_slice = self.image_data[indices]
        annotation_slice = annotations[indices]

        if not np.any(annotation_slice):
            return None

        self.setup_augmentation(
            image=image_slice,
            annotations=annotation_slice,
            mode=patch_mode,
            compute_global_stats=True,
        )

        return self.generate_patches_from_layer_data(
            image=image_slice,
            annotations=annotation_slice,
            axis=selected_axis.lower(),
            axes_string=selected_axis,
            progress_logger=progress_logger,
        )

    def augment_all(
        self,
        annotations,
        selected_axis,
        patch_mode="valid_coordinates",
        axes_to_collapse=None,
        on_slice_done=None,
        on_progress=None,
        progress_logger=None,
    ):
        """Augment all non-spatial slices of image_data.

        Creates a SliceProcessor and iterates, calling augment_slice for
        each step.  The caller controls what happens after each slice via
        on_slice_done.

        Args:
            annotations: Full ND annotations array.
            selected_axis: Spatial axis string, e.g. "YX", "ZYX".
            patch_mode: Augmentation mode forwarded to setup_augmentation.
            axes_to_collapse: Optional list of axis names that are collapsed.
            on_slice_done: Optional callable(current_step, result) called
                after each slice is augmented.
            on_progress: Optional callable(current_index, total_slices)
                called before each slice for progress reporting.
            progress_logger: Optional progress logger forwarded to each slice.

        Returns:
            SliceProcessor: The processor used (for access to total_slices etc.).
        """
        processor = SliceProcessor(
            self.image_data.shape,
            selected_axis,
            axes_to_collapse,
            self.axis_types,
        )

        def operation(step):
            return self.augment_slice(
                annotations,
                step,
                selected_axis,
                patch_mode=patch_mode,
                progress_logger=progress_logger,
            )

        processor.process_all(operation, on_slice_done, on_progress)
        return processor

    def __str__(self) -> str:
        return f"ImageDataModel({self.parent_directory}, {self.get_image_count()} images)"
