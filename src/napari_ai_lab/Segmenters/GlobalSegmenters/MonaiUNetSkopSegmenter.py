"""MONAI UNet semantic segmentation as a scikit-ops segmenter, 2D or 3D.

Every pixel gets a class: 1 background, 2 and up the rest. No built-in
models: you train one, or pick an old project's ``models/*.pth``.
"""

import contextlib
import json
import os
from dataclasses import dataclass, field

from ...mixins import TrainingBase
from .GlobalSegmenterBase import GlobalSegmenterBase
from .SkopSegmenter import SkopSegmenter, _get_runner, _report

try:
    from skop.models import monai_unet_config
    from skop.ops.segment.monai_unet import monai_unet
except ImportError:
    monai_unet = monai_unet_config = None

try:
    # Separate: a scikit-ops without the training op loses the Train button,
    # not the segmenter.
    from skop.ops.train import train_monai_unet
except ImportError:
    train_monai_unet = None


def _float(default, minimum, maximum, step, param_type):
    return field(
        default=default,
        metadata={
            "type": "float",
            "param_type": param_type,
            "min": minimum,
            "max": maximum,
            "step": step,
            "default": default,
        },
    )


def _int(default, minimum, maximum, step, param_type):
    return field(
        default=default,
        metadata={
            "type": "int",
            "param_type": param_type,
            "min": minimum,
            "max": maximum,
            "step": step,
            "default": default,
        },
    )


def _bool(default, param_type):
    return field(
        default=default,
        metadata={
            "type": "bool",
            "param_type": param_type,
            "default": default,
        },
    )


def parse_class_weights(text) -> list[float]:
    """ "1, 5, 2" -> [1.0, 5.0, 2.0]; trailing 1s dropped, as they change
    nothing and would otherwise count as classes the model may not have."""
    weights = [
        float(t)
        for t in str(text or "").replace(";", ",").split(",")
        if t.strip()
    ]
    while weights and weights[-1] == 1:
        weights.pop()
    return weights


@dataclass
class MonaiUNetSkopSegmenter(SkopSegmenter, TrainingBase):
    """A 2D or 3D MONAI UNet through scikit-ops, trained on the project's
    patches. ZYX patches train a 3D model."""

    # Inference.
    tile_size: int = _int(1024, 64, 4096, 64, "inference")
    #: Tile depth, for a 3D model.
    tile_size_z: int = _int(64, 8, 1024, 8, "inference")
    use_tiles: bool = _bool(True, "inference")
    normalize: bool = _bool(True, "inference")
    #: Set from the chosen model's .json; the model's patches were made so.
    norm_low_percentile: float = _float(1.0, 0.0, 50.0, 0.1, "inference")
    norm_high_percentile: float = _float(99.0, 50.0, 100.0, 0.1, "inference")
    norm_clip: bool = _bool(False, "inference")
    #: Off gives background 0, so it is transparent in a labels layer.
    label_background: bool = _bool(True, "inference")
    use_gpu: bool = _bool(True, "inference")

    # Training.
    #: 0 in the labels means "not labelled"; 1 is background.
    sparse: bool = _bool(True, "training")
    num_epochs: int = _int(100, 1, 5000, 1, "training")
    learning_rate: float = _float(1e-4, 0.0, 1.0, 0.00001, "training")
    train_batch_size: int = _int(8, 1, 64, 1, "training")
    depth: int = _int(5, 1, 8, 1, "training")
    features: int = _int(32, 4, 256, 4, "training")
    dropout: float = _float(0.2, 0.0, 0.9, 0.05, "training")
    #: Loss weight per class, in label order: "1, 5, 2". Raise a rare
    #: class's. Classes not listed get 1.
    class_weights: str = field(
        default="",
        metadata={
            "type": "str",
            "param_type": "training",
            "default": "",
            "label": "Class weights",
            "help": (
                "One number per class, in label order, e.g. 1, 5, 2 for "
                "background, vessel, cell. Blank or missing: 1."
            ),
        },
    )
    downsize_factor: int = _int(1, 1, 16, 1, "training")
    #: Off: the augmenter normalizes patches when it writes them.
    normalize_patches: bool = _bool(False, "training")
    val_size: int = _int(2, 0, 100, 1, "training")
    save_interval: int = _int(10, 0, 1000, 1, "training")

    # staticmethod, or `self.TRAIN_OP` is a bound method and skop cannot read
    # its spec.
    TRAIN_OP = staticmethod(train_monai_unet)
    #: (low, high) of the whole image, set while a crop of it is segmented.
    image_range = None

    instructions = """
MONAI UNet (semantic):
• labels: 0 not labelled, 1 background, 2+ your classes
• no built-in model: train one first, or pick one in models/
• output: 1 background, 2+ classes (0 background with label background off)
• raise a class weight when a thin or rare class disappears
    """

    def __post_init__(self):
        super().__post_init__()
        TrainingBase.__init__(self)
        # ZYX runs a 3D model on the whole volume; YX a 2D one per plane.
        self._potential_axes = ["YX", "YXC", "ZYX", "ZYXC"]
        self._supported_axes = ["YX", "YXC", "ZYX", "ZYXC"]
        # Set by the app before segment() and train().
        self.model_save_dir = ""
        self.training_model_name = ""
        self.inference_model_name = ""
        self.initial_model_name = ""

    @property
    def op(self):
        return monai_unet

    def get_model_axis_map(self) -> dict:
        """The project's MONAI models, name -> axes from their .json. An old
        pickled model's axes are unknown: it keeps the axis already chosen."""
        current = getattr(self, "selected_axis", None) or "YX"
        return {
            name: current if config.get("legacy") else config.get("axes", "YX")
            for name, (_, config) in self._model_files().items()
        }

    def _model_files(self) -> dict:
        """Name -> (path, config). ``models/`` too, where old projects keep
        them. Anything that is not a MONAI UNet is skipped."""
        if monai_unet_config is None or not self.model_save_dir:
            return {}
        found = {}
        directories = [
            self.model_save_dir,
            os.path.join(self.model_save_dir, "models"),
        ]
        # A task made from an old Easy Augment project also lists the old
        # project's models. model_save_dir is the task or its models/.
        from ...utilities.project_settings import (
            ProjectSettings,
            image_directory_of,
        )

        for folder in (
            self.model_save_dir,
            os.path.dirname(self.model_save_dir),
        ):
            task = ProjectSettings(folder).section("task")
            if task.get("from") == "easy-augment":
                directories.append(str(image_directory_of(folder) / "models"))
                break
        for directory in directories:
            if not os.path.isdir(directory):
                continue
            for entry in sorted(os.listdir(directory)):
                path = os.path.join(directory, entry)
                if not entry.endswith(".pth") or not os.path.isfile(path):
                    continue
                # <name>_full.pth: the same model pickled, for notebooks.
                if entry.endswith("_full.pth"):
                    continue
                try:
                    found[entry] = (path, monai_unet_config(path))
                except (ValueError, OSError):
                    continue
        return found

    #: Parameters set_model changes; the form shows them again.
    MODEL_LINKED = ("norm_low_percentile", "norm_high_percentile", "norm_clip")

    def set_model(self, model_name):
        """Select a model and take its normalization. Nothing is loaded
        here -- the worker holds it."""
        from ...utilities.normalization import of_model

        self.inference_model_name = model_name
        found = self._model_files().get(model_name)
        if found:
            norm = of_model(found[1])
            self.norm_low_percentile = norm["low"]
            self.norm_high_percentile = norm["high"]
            self.norm_clip = norm["clip"]

    def get_recommended_axis(self) -> str:
        return self.get_model_axis_map().get(self.inference_model_name, "YX")

    def _model_path(self, name: str) -> str:
        found = self._model_files().get(name)
        return found[0] if found else os.path.join(self.model_save_dir, name)

    def _op_params(self) -> dict:
        if not self.inference_model_name:
            # The combo's first entry, as shown.
            self.inference_model_name = next(iter(self._model_files()), "")
        if not self.inference_model_name:
            raise ValueError(
                "No MONAI model selected. Train one first, or put a .pth in "
                "the project's models folder."
            )
        return {
            "model": self._model_path(self.inference_model_name),
            "tile_size": self.tile_size,
            "tile_size_z": self.tile_size_z,
            "use_tiles": self.use_tiles,
            **getattr(self, "_norm", {"normalize": False}),
            "label_background": self.label_background,
            "use_gpu": self.use_gpu,
        }

    def _run(self, image):
        """Percentiles from the whole image, as the patches; the op scales
        each tile with them, so no float copy of the whole image here."""
        self._norm = {"normalize": False}
        if self.normalize:
            from ...utilities.dl_util import gray_percentiles

            _report(
                "Intensity range of the whole image, then tile sizes from the model"
            )

            low, high = self.image_range or gray_percentiles(
                image, self.norm_low_percentile, self.norm_high_percentile
            )
            self._norm = {
                "normalize": True,
                "norm_low": float(low),
                "norm_high": float(high),
                "norm_clip": self.norm_clip,
            }
        return super()._run(image)

    def train(self, updater=None):
        """Train from the app's patch directory. The op gets two lists of
        paths -- design 0011."""
        if self.TRAIN_OP is None:
            return {
                "success": False,
                "message": "scikit-ops has no MONAI training op -- upgrade it.",
            }
        if not self.patch_path:
            return {"success": False, "message": "patch_path is not set."}
        if not self.model_save_dir:
            return {"success": False, "message": "model_save_dir is not set."}

        name = os.path.splitext(self.training_model_name or "monai_unet")[0]
        info_path = os.path.join(self.patch_path, "info.json")
        info = {}
        if os.path.isfile(info_path):
            with open(info_path) as f:
                info = json.load(f)

        images, labels = self._patch_pairs()
        if not images:
            return {
                "success": False,
                "message": f"No .tif pairs found under {self.patch_path}.",
            }

        # Patches from validation label boxes, if any were marked (press v).
        val_images, val_labels = self._patch_pairs(
            "input_validation0", "ground_truth_validation0"
        )
        extra = (
            {"val_images": val_images, "val_labels": val_labels}
            if val_images
            else {}
        )

        try:
            weights = parse_class_weights(self.class_weights)
        except ValueError:
            return {
                "success": False,
                "message": f"Class weights: {self.class_weights!r} is not a "
                "list of numbers, e.g. 1, 5, 2.",
            }
        model_path = _get_runner().run(
            self.TRAIN_OP,
            images=images,
            labels=labels,
            model_dir=self.model_save_dir,
            name=name,
            initial_model=(
                self._model_path(self.initial_model_name)
                if self.initial_model_name
                else ""
            ),
            # ZYX patches (from 3D boxes) train a 3D model.
            spatial_dims=3 if info.get("axes", "YX").startswith("Z") else 2,
            sparse=self.sparse,
            class_weights=weights or None,
            depth=self.depth,
            features=self.features,
            dropout=self.dropout,
            epochs=self.num_epochs,
            learning_rate=self.learning_rate,
            batch_size=self.train_batch_size,
            downsize_factor=self.downsize_factor,
            normalize=self.normalize_patches,
            val_size=self.val_size,
            save_interval=self.save_interval,
            dataset_id=info.get("dataset_id", ""),
            use_gpu=self.use_gpu,
            on_progress=self._reporter(updater),
            **extra,
        )

        # The model keeps the normalization its patches were made with.
        if info.get("normalization"):
            from ...utilities.normalization import record

            record(
                os.path.splitext(model_path)[0] + ".json",
                info["normalization"],
            )

        # Selectable without a restart: the combo rescans model_save_dir.
        self.set_model(os.path.basename(model_path))
        return {
            "success": True,
            "message": f"Training complete. Model saved to: {model_path}",
        }

    def _reporter(self, updater):
        """Bounce progress to the GUI thread; it arrives on Appose's reader
        thread."""
        if updater is None:
            return None

        def on_progress(event):
            with contextlib.suppress(RuntimeError):
                updater(
                    event.current or 0,
                    event.maximum or self.num_epochs,
                    event.message or "",
                )

        from ...utilities.processor_thread import on_gui_thread

        return on_gui_thread(on_progress)

    def _patch_pairs(self, inputs="input0", truths="ground_truth0"):
        """*inputs*/*truths* folders as two lists, matched by name."""
        input_dir = os.path.join(self.patch_path, inputs)
        truth_dir = os.path.join(self.patch_path, truths)
        images, labels = [], []
        if not os.path.isdir(input_dir):
            return images, labels
        for entry in sorted(os.listdir(input_dir)):
            if not entry.endswith(".tif"):
                continue
            truth = os.path.join(truth_dir, entry)
            if not os.path.isfile(truth):
                raise FileNotFoundError(
                    f"{entry} has no ground truth: {truth} does not exist."
                )
            images.append(os.path.join(input_dir, entry))
            labels.append(truth)
        return images, labels

    @classmethod
    def register(cls):
        return GlobalSegmenterBase.register_framework(
            "MONAI UNet (scikit-ops)", cls
        )
