"""
RegionGrow Interactive Segmenter.

Simple, fast seeded 2D or 3D region growing (flood fill) intended as an
annotation-assistance tool — not a deep-learning model.

For each positive seed point the segmenter:
  1. Extracts a local cube of size ``window_size`` centred on the seed.
  2. (Optionally) Gaussian-smooths the cube.
  3. Builds a candidate binary mask using asymmetric intensity bounds
     ``[I_seed - tolerance_below, I_seed + tolerance_above]`` and then runs
     :func:`skimage.segmentation.flood` on that binary mask from the seed
     voxel with the configured ``connectivity`` to pick the connected
     component containing the seed.
  4. Pastes the resulting binary mask back into a full-sized output volume.

Results from multiple seeds are combined by union.  Shapes are ignored
(matching how SAM3D treats them as optional context only).
"""

from dataclasses import dataclass, field

import numpy as np

from .InteractiveSegmenterBase import InteractiveSegmenterBase
from .seed_window import seed_window, to_gray, union_bbox

try:
    from scipy.ndimage import gaussian_filter
    from skimage.segmentation import flood

    _is_available = True
except ImportError:
    flood = None
    gaussian_filter = None
    _is_available = False
    print(
        "Warning: scikit-image / scipy not installed. RegionGrow will not work."
    )


@dataclass
class RegionGrow(InteractiveSegmenterBase):
    """
    Local seeded 2D or 3D region-growing segmenter.

    Click one or more points; each becomes a seed for a flood fill
    restricted to a local cube around it.  Returns a binary uint8 mask
    the same shape as the input volume.
    """

    # Opt-in: the host app may re-run segment() with the last seed points
    # whenever any harvested parameter changes, giving live visual feedback.
    supports_live_param_update = True

    # Name before 2D support; saved settings may still use it.
    old_names = ("RegionGrow3D",)

    instructions = """
Instructions for Region Grow:
1. Click one or more points inside the structure of interest.
2. A local cube of side `window_size` is taken around each seed.
3. Voxels are grown while (I_seed - tolerance_below) <= I <= (I_seed + tolerance_above).
   Use asymmetric bounds to grow more toward brighter or dimmer pixels.
4. `connectivity` chooses 6 / 18 / 26 neighbours.
5. Optional Gaussian smoothing (`gaussian_sigma`) for noisy data.
6. Multiple positive points are combined by union.
    """

    window_size: int = field(
        default=64,
        metadata={
            "type": "int",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 4,
            "max": 512,
            "step": 2,
            "default": 64,
        },
    )

    tolerance_below: float = field(
        default=100,
        metadata={
            "type": "float",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 0.0,
            "max": 1e6,
            "step": 10.0,
            "default": 100,
        },
    )

    tolerance_above: float = field(
        default=100.0,
        metadata={
            "type": "float",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 0.0,
            "max": 1e6,
            "step": 10.0,
            "default": 1000,
        },
    )

    connectivity: int = field(
        default=6,
        metadata={
            "type": "int",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "choices": [6, 18, 26],
            "default": 6,
        },
    )

    gaussian_sigma: float = field(
        default=0.0,
        metadata={
            "type": "float",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 0.0,
            "max": 10.0,
            "step": 0.1,
            "default": 0.0,
        },
    )

    def __init__(self):
        """Initialize the RegionGrow segmenter."""
        super().__init__()
        self._supported_axes = ["ZYX", "ZYXC", "YX", "YXC"]
        self._potential_axes = ["ZYX", "ZYXC", "YX", "YXC"]
        self.selected_axis = self._supported_axes[0]
        # Optional bbox of the most recent segmentation (tuple of slices) or
        # None if no seeds were processed.  Mirrors Otsu3D.last_roi_bbox.
        self.last_roi_bbox = None

    @property
    def supported_axes(self):
        """Get the list of axis configurations this segmenter supports."""
        return self._supported_axes

    @supported_axes.setter
    def supported_axes(self, value):
        self._supported_axes = value

    @property
    def potential_axes(self):
        """Get the list of all axis configurations this could potentially support."""
        return self._potential_axes

    @potential_axes.setter
    def potential_axes(self, value):
        self._potential_axes = value

    def are_dependencies_available(self):
        """Check if required dependencies (scikit-image, scipy) are available."""
        return _is_available

    # ------------------------------------------------------------------
    # Connectivity helper
    # ------------------------------------------------------------------
    @staticmethod
    def _connectivity_rank(connectivity: int) -> int:
        """Map 6/18/26 neighbour counts to skimage's connectivity rank (1/2/3)."""
        if connectivity <= 6:
            return 1
        if connectivity <= 18:
            return 2
        return 3

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def segment(self, image, points=None, shapes=None, **kwargs):
        """Grow a region from each point, in 2D (YX) or 3D (ZYX).

        Returns a uint8 mask the shape of the image without channels.
        """
        if not _is_available:
            print("RegionGrow: dependencies unavailable, returning None")
            return None

        image_gray = to_gray(image, self.selected_axis)
        if image_gray.ndim not in (2, 3):
            raise ValueError(
                f"RegionGrow needs a 2D or 3D image. Got shape: {image.shape}"
            )
        full_mask = np.zeros(image_gray.shape, dtype=np.uint8)
        self.last_roi_bbox = None

        if points is None or len(points) == 0:
            print("RegionGrow: no seed points provided")
            return full_mask

        half = max(1, int(self.window_size) // 2)
        # 6/18/26 neighbours is rank 1/2/3; 2D has rank 1 or 2 only.
        rank = min(
            self._connectivity_rank(int(self.connectivity)), image_gray.ndim
        )

        for raw_pt in points:
            found = seed_window(raw_pt, image_gray.shape, half)
            if found is None:
                print(f"RegionGrow: seed {raw_pt} outside image, skipped")
                continue
            window, seed_local = found

            cube_f = image_gray[window].astype(np.float32, copy=False)
            if self.gaussian_sigma > 0:
                cube_f = gaussian_filter(
                    cube_f, sigma=float(self.gaussian_sigma)
                )

            seed_val = float(cube_f[seed_local])
            lo = seed_val - float(self.tolerance_below)
            hi = seed_val + float(self.tolerance_above)
            candidate = (cube_f >= lo) & (cube_f <= hi)
            # Rounding can leave the seed out; flood needs it in.
            candidate[seed_local] = True
            try:
                grown = flood(
                    candidate, seed_point=seed_local, connectivity=rank
                )
            except (ValueError, IndexError) as e:
                print(f"RegionGrow: flood failed at {seed_local}: {e}")
                continue

            # Union into the full mask (this window only).
            full_mask[window] |= grown.astype(np.uint8)
            self.last_roi_bbox = union_bbox(self.last_roi_bbox, window)
            print(
                f"RegionGrow: seed={seed_local} window={window} "
                f"grown={int(grown.sum())}"
            )

        return full_mask

    @classmethod
    def register(cls):
        """Register this segmenter with the framework."""
        return InteractiveSegmenterBase.register_framework("RegionGrow", cls)
