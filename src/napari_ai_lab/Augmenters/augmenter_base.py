from abc import ABC, abstractmethod

import numpy as np

from ..utilities.dl_util import (
    gray_percentiles,
    normalize_intensity,
    normalize_like_patches,
)


class AugmenterBase(ABC):
    """
    Abstract base class for image and mask augmentation with registry system.

    This class provides the interface for augmenting images and their corresponding
    masks, with support for saving augmented patches to disk and framework registration.

    Attributes
    ----------
    input_dir : str
        Subdirectory name for saving input images (default: "input0")
    ground_truth_dir : str
        Subdirectory name for saving ground truth masks (default: "ground_truth0")
    seed : int or None
        Random seed for reproducibility (default: None)
    rng : np.random.RandomState
        Random number generator instance for this augmenter
    global_norm_low : float or None
        Global low value for normalization (computed from full image)
    global_norm_high : float or None
        Global high value for normalization (computed from full image)
    """

    # Registry for all augmenter frameworks
    registry = {}

    #: Labels with fewer pixels than this in a patch are set to 0. A crop
    #: edge can leave 1 px of a cell, which crashes Cellpose 3 training.
    MIN_OBJECT_PIXELS = 5

    @classmethod
    def drop_tiny_objects(cls, mask: np.ndarray) -> np.ndarray:
        """*mask* with labels under MIN_OBJECT_PIXELS pixels set to 0."""
        ids, counts = np.unique(mask, return_counts=True)
        tiny = ids[(counts < cls.MIN_OBJECT_PIXELS) & (ids != 0)]
        if tiny.size == 0:
            return mask
        mask = mask.copy()
        mask[np.isin(mask, tiny)] = 0
        return mask

    @classmethod
    def are_dependencies_available(cls) -> bool:
        """Whether this augmenter can actually be constructed.

        Mirrors ``GlobalSegmenterBase.are_dependencies_available``. The default
        is True; an augmenter whose optional dependency may be missing
        overrides it. The UI draws this as the green or red banner -- see
        docs/spec/0003-optional-dependencies.md.
        """
        return True

    def availability(self):
        """How ready this augmenter is, in the segmenters' vocabulary.

        Green or red only, never the amber states. Those describe an operation
        that runs in *another* environment via appose, and augmenters run here
        or not at all -- promising an environment that will be built would be
        a lie. Mirrors ``GlobalSegmenterBase.availability``, which is likewise
        two-state for everything except SkopSegmenter.
        """
        from ..Segmenters.availability import available, unavailable

        if self.are_dependencies_available():
            return available()
        return unavailable(
            "Dependencies not available — install required packages to use "
            "this augmenter"
        )

    @classmethod
    def register_framework(cls, name, framework):
        """
        Add a framework to the registry.

        Registers regardless of whether the dependencies are there, so a
        missing library shows as a red banner on a listed augmenter rather
        than as an augmenter that silently does not exist. This is what the
        segmenters do, and the difference was confusing: albumentations simply
        vanished from the combo box with no indication why.

        Args:
            name (str): The name of the framework.
            framework (AugmenterBase): The framework class to register.
        """
        cls.registry[name] = framework
        if framework.are_dependencies_available():
            print(f"Registered augmenter: {name}")
        else:
            print(
                f"Registered augmenter: {name} (dependencies not available; "
                f"it will list with a red banner)"
            )

    @classmethod
    def get_registered_frameworks(cls):
        """
        Get all registered frameworks for this augmenter type.

        Returns:
            dict: Dictionary of registered frameworks {name: framework_class}
        """
        return cls.registry.copy()

    @classmethod
    def get_framework(cls, name):
        """
        Get a specific framework by name.

        Args:
            name (str): The name of the framework to retrieve.

        Returns:
            AugmenterBase: The framework class, or None if not found.
        """
        return cls.registry.get(name)

    @classmethod
    def list_frameworks(cls):
        """
        List all registered framework names for this augmenter type.

        Returns:
            list: List of registered framework names.
        """
        return list(cls.registry.keys())

    def __init__(self, seed: int | None = None):
        """
        Initialize the augmenter with default directory names and optional seed.

        Parameters
        ----------
        seed : int or None
            Random seed for reproducibility. If None, uses random state.
        """
        self.input_dir = "input0"
        self.ground_truth_dir = "ground_truth0"
        self.seed = seed
        self._potential_axes = ["YX"]
        self.supported_axes = ["YX"]
        self.selected_axis = "YX"
        self.valid_coordinates = None
        self.patch_mode = (
            "valid_coordinates"  # set by model before generating patches
        )
        self.global_norm_low = None
        self.global_norm_high = None
        # Overridden by the augmenters' fields; see utilities/normalization.
        if not hasattr(self, "norm_low_percentile"):
            self.norm_low_percentile = 1.0
            self.norm_high_percentile = 99.0
            self.norm_clip = False
        self.normalization_jitter = 0.1

        # Create a dedicated random number generator for this augmenter instance
        # This ensures reproducibility and isolation from global random state
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState()

    def compute_global_normalization_stats(
        self,
        image: np.ndarray,
        percentile_low: float | None = None,
        percentile_high: float | None = None,
    ):
        """
        Compute global normalization statistics from full image.

        This should be called once with the full image before augmentation
        to ensure all patches use the same normalization.

        Parameters
        ----------
        image : np.ndarray
            Full image to compute statistics from
        percentile_low : float
            Lower percentile (default: 1)
        percentile_high : float
            Upper percentile (default: 99, as Cellpose)

        RGB: percentiles of the colour average, as Cellpose grayscale.
        """
        from ..utilities.normalization import of_augmenter

        norm = of_augmenter(self)
        self.global_norm_low, self.global_norm_high = gray_percentiles(
            image,
            norm["low"] if percentile_low is None else percentile_low,
            norm["high"] if percentile_high is None else percentile_high,
        )
        print(
            f"Computed global normalization stats: low={self.global_norm_low:.4f}, high={self.global_norm_high:.4f}"
        )

    def normalize_image(
        self, image: np.ndarray, use_global_stats: bool = False
    ) -> np.ndarray:
        """
        Normalize image using percentile normalization.

        Parameters
        ----------
        image : np.ndarray
            Input image array
        use_global_stats : bool
            If True, use global normalization statistics (if available).
            If False, compute statistics from the image itself.

        Returns
        -------
        np.ndarray
            Normalized image, p_low -> 0 and p_high -> 1, not clipped
        """
        if use_global_stats and self.global_norm_low is not None:
            global_low = self.global_norm_low
            global_high = self.global_norm_high

            if self.normalization_jitter > 0:
                # Each end moves by up to jitter x the range, most often by
                # little: sign(s)*s**2 for s uniform in [-1, 1]. A fraction of
                # the range, not of the values: multiplying 188 and 237 (a
                # brightfield range) by even 1.1 turned most patches black.
                def _shift(rng):
                    s = 2.0 * rng.uniform() - 1.0
                    return (1.0 if s >= 0 else -1.0) * (s * s)

                span = (global_high - global_low) * self.normalization_jitter
                global_low = global_low + span * _shift(self.rng)
                global_high = global_high + span * _shift(self.rng)

                # Safety: if the two factors happened to cross the ends,
                # swap so low < high.
                if global_low > global_high:
                    global_low, global_high = global_high, global_low
            # No clip by default, as csbdeep: dark cell edges outside the
            # mostly background range keep their detail.
            return normalize_intensity(
                image, global_low, global_high, clip=bool(self.norm_clip)
            )
        else:
            from ..utilities.normalization import of_augmenter

            norm = of_augmenter(self)
            return normalize_like_patches(
                image,
                p_low=norm["low"],
                p_high=norm["high"],
                clip=norm["clip"],
            )

    @abstractmethod
    def augment(
        self,
        im: np.ndarray,
        mask: np.ndarray,
        patch_size: tuple[int, ...],
        axis: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Augment an image and its corresponding mask.

        Parameters
        ----------
        im : np.ndarray
            Input image array
        mask : np.ndarray
            Input mask array corresponding to the image
        patch_size : tuple[int, ...]
            Size of the patch to extract/augment
        axis : Optional[int]
            Axis along which to perform augmentation. If None, augment across all axes.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Augmented image and mask as a tuple (augmented_image, augmented_mask)
        """

    def augment_and_save(
        self,
        im: np.ndarray,
        mask: np.ndarray,
        patch_path: str,
        patch_base_name: str,
        patch_size: tuple[int, ...],
        axis: int | None = None,
    ) -> tuple[str, str]:
        """
        Augment an image and mask, then save the results to disk.

        Parameters
        ----------
        im : np.ndarray
            Input image array
        mask : np.ndarray
            Input mask array corresponding to the image
        patch_path : str
            Directory path where patches will be saved
        patch_base_name : str
            Base name for the saved patch files
        patch_size : tuple[int, ...]
            Size of the patch to extract/augment
        axis : Optional[int]
            Axis along which to perform augmentation. If None, augment across all axes.

        Returns
        -------
        tuple[str, str]
            Paths to the saved image and mask files as (image_path, mask_path)
        """
        import os

        from ..utilities.io_util import generate_patch_names

        if self.normalize:
            im = self.normalize_image(
                im, use_global_stats=self.use_global_stats
            )

        # Augment the image and mask
        augmented_im, augmented_mask = self.augment(im, mask, patch_size, axis)
        augmented_mask = self.drop_tiny_objects(augmented_mask)

        # Create subdirectories for input and ground truth
        input_path = os.path.join(patch_path, self.input_dir)
        ground_truth_path = os.path.join(patch_path, self.ground_truth_dir)

        # Ensure the output directories exist
        os.makedirs(input_path, exist_ok=True)
        os.makedirs(ground_truth_path, exist_ok=True)

        # One name, free in both folders: training pairs a patch with the
        # mask of the same name. Numbering each folder on its own once paired
        # every new patch with a stale mask from an earlier run.
        im_path, mask_path = generate_patch_names(
            input_path, ground_truth_path, f"{patch_base_name}", ".tif"
        )

        # get rid of trivial dimensions before saving
        augmented_im = np.squeeze(augmented_im)
        augmented_mask = np.squeeze(augmented_mask)

        # Save the augmented image and mask
        self._save_array(augmented_im, im_path)
        self._save_array(augmented_mask, mask_path)

        return im_path, mask_path

    def create_valid_coordinates(
        self,
        sparse_annotation: np.ndarray,
        im_shape: tuple[int, ...],
        patch_size: tuple[int, ...],
        axis: int | None = None,
    ) -> list[tuple[int, ...]]:
        """
        Create and cache list of valid crop starting coordinates.

        Parameters
        ----------
        sparse_annotation : np.ndarray
            Sparse annotation array with labeled pixels (non-zero values)
        im_shape : tuple[int, ...]
            Shape of the input image
        patch_size : tuple[int, ...]
            Size of the patch to extract
        axis : Optional[int]
            Specific axis to crop along. If None, crop along all axes.

        Returns
        -------
        list[tuple[int, ...]]
            List of valid starting coordinates
        """
        binary = sparse_annotation != 0
        coords = np.argwhere(binary)

        print("num coords:", len(coords))

        self.valid_coordinates = [tuple(c) for c in coords]
        print(f"Found {len(self.valid_coordinates)} valid positions")
        return self.valid_coordinates

    def _get_random_crop_indices(
        self,
        im_shape: tuple[int, ...],
        patch_size: tuple[int, ...],
        axis: int | None = None,
    ) -> tuple[int, ...]:
        """
        Generate random starting indices for cropping.

        Uses self.patch_mode (set by the model before patching) to decide:
        - "valid_coordinates": sample from self.valid_coordinates if populated
        - anything else (e.g. "random_crop"): fully random, even if valid_coordinates exists
        """
        if (
            self.patch_mode == "valid_coordinates"
            and self.valid_coordinates is not None
        ):
            center = self.valid_coordinates[
                self.rng.randint(len(self.valid_coordinates))
            ]
            # Compute start so the labeled pixel lands near the centre of the patch
            return tuple(
                max(0, min(c - p // 2, s - p))
                for c, p, s in zip(center, patch_size, im_shape, strict=False)
            )

        # Standard random cropping
        start_indices = []
        for i, (img_dim, patch_dim) in enumerate(
            zip(im_shape, patch_size, strict=False)
        ):
            if axis is not None and i != axis:
                start_indices.append(0)
            else:
                max_start = img_dim - patch_dim
                start = (
                    self.rng.randint(0, max_start + 1) if max_start > 0 else 0
                )
                start_indices.append(start)
        return tuple(start_indices)

    def _save_array(self, array: np.ndarray, filepath: str) -> None:
        """
        Save a numpy array to disk as a TIFF file.

        Parameters
        ----------
        array : np.ndarray
            Array to save
        filepath : str
            Path where the file will be saved
        """
        try:
            import tifffile

            tifffile.imwrite(filepath, array)
        except ImportError:
            # Fallback to numpy if tifffile is not available
            import numpy as np

            np.save(filepath.replace(".tif", ".npy"), array)

    def write_info(
        self,
        patch_path: str,
        axes: str,
        num_inputs: int = 1,
        num_truths: int = 1,
        sub_sample: int = 1,
    ) -> None:
        """
        Write info.json file with patch dataset information.

        Parameters
        ----------
        patch_path : str
            Directory path where info.json will be saved
        axes : str
            String describing the axes (e.g., "ZYX", "YX")
        num_inputs : int
            Number of input channels/images (default: 1)
        num_truths : int
            Number of ground truth channels/classes (default: 1)
        sub_sample : int
            Subsampling factor (default: 1)
        """
        import json
        import os

        from ..utilities.io_util import zero_pad_index

        info_path = os.path.join(patch_path, "info.json")

        # A counter bumped every time patches are written, so training can
        # record which set it used and a loss curve can mark where the data
        # changed. It says *that* they changed, not how -- new labels and a
        # different augmentation look identical from here.
        previous = 0
        if os.path.exists(info_path):
            with open(info_path) as f:
                previous = int(json.load(f).get("dataset_id", -1)) + 1

        info = {
            "axes": axes,
            "num_inputs": num_inputs,
            "num_truths": num_truths,
            "sub_sample": sub_sample,
            "dataset_id": zero_pad_index(previous, width=3),
        }
        # Training copies this into the model's .json; prediction reads it.
        if getattr(self, "normalize", True):
            from ..utilities.normalization import of_augmenter

            info["normalization"] = of_augmenter(self)

        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

        print(f"✓ Created info.json at {info_path}")

    def get_parameters_dict(self):
        """
        Get current parameters as a dictionary.

        This method should be overridden by derived classes that use dataclass
        parameters to return the current parameter values.

        Returns:
            dict: Dictionary of parameter names to current values.
        """
        return {}
