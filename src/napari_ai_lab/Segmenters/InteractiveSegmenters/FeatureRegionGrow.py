"""
FeatureRegionGrow Interactive Segmenter.

Local seeded 2D or 3D region growing in *feature space* (intensity, smoothed
intensity, gradient magnitude, Laplacian, optional Frangi vesselness).
Designed as an annotation-assistance tool — not a deep-learning model —
that resists leakage between nearby structures with similar raw intensity
(e.g. two adjacent vessels or touching cells).

For each positive seed point the segmenter:
  1. Extracts a local cube of side ``window_size`` centred on the seed.
  2. Computes per-voxel feature images inside the cube (only inside the
     cube — never on the full volume) and stacks them into an
     ``(N_features, Z, Y, X)`` array ``F``.
  3. Records the seed feature vector ``F0 = F[:, seed]``.
  4. Region-grows from the seed using a BFS queue, accepting a neighbour
     voxel when ``||F[:, n] - F0|| < feature_threshold``.
  5. Pastes the resulting binary mask back into a full-sized output volume.

Results from multiple seeds are combined by union.  Shapes are ignored
(matching how SAM3D / RegionGrow treat them as optional context only).
"""

import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .InteractiveSegmenterBase import InteractiveSegmenterBase
from .seed_window import seed_window, to_gray, union_bbox

try:
    from scipy.ndimage import gaussian_filter, laplace, sobel

    _is_available = True
except ImportError:
    gaussian_filter = None
    laplace = None
    sobel = None
    _is_available = False
    print("Warning: scipy not installed. FeatureRegionGrow will not work.")

try:
    from skimage.filters import frangi

    _has_frangi = True
except ImportError:
    frangi = None
    _has_frangi = False


@dataclass
class FeatureRegionGrow(InteractiveSegmenterBase):
    """
    Local seeded 2D or 3D region-growing segmenter in feature space.

    Click one or more points; each becomes a seed for a BFS region grow
    restricted to a local cube around it, accepting neighbours whose
    feature-vector distance to the seed is below ``feature_threshold``.
    Returns a binary uint8 mask the same shape as the input volume.
    """

    # Opt-in: the host app may re-run segment() with the last seed points
    # whenever any harvested parameter changes, giving live visual feedback.
    supports_live_param_update = True

    # Name before 2D support; saved settings may still use it.
    old_names = ("FeatureRegionGrow3D",)

    instructions = """
Instructions for Feature Region Grow:
1. Click one or more points inside the structure of interest.
2. A local cube of side `window_size` is taken around each seed.
3. Per-voxel features are computed inside the cube:
     - raw intensity I
     - Gaussian-smoothed intensity G (sigma = `gaussian_sigma`)
     - gradient magnitude (optional, `use_gradient`)
     - Laplacian (optional, `use_laplacian`)
     - Frangi vesselness (optional, `use_vesselness`)
4. The seed's feature vector F0 is recorded.
5. BFS grows the region, accepting neighbours with
   ||F - F0|| < feature_threshold, where each feature is z-score
   standardized inside the cube so the threshold is in σ-units
   (typical useful range: 0.5 – 3.0).
6. `connectivity` chooses 6 / 18 / 26 neighbours.
7. Multiple positive points are combined by union.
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

    feature_threshold: float = field(
        default=1.5,
        metadata={
            "type": "float",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 0.0,
            "max": 10.0,
            "step": 0.1,
            "default": 1.5,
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
        default=1.0,
        metadata={
            "type": "float",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "min": 0.0,
            "max": 10.0,
            "step": 0.1,
            "default": 1.0,
        },
    )

    use_gradient: bool = field(
        default=True,
        metadata={
            "type": "bool",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "default": True,
        },
    )

    use_laplacian: bool = field(
        default=True,
        metadata={
            "type": "bool",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "default": True,
        },
    )

    use_vesselness: bool = field(
        default=False,
        metadata={
            "type": "bool",
            "param_type": "inference",
            "harvest": True,
            "advanced": False,
            "training": False,
            "default": False,
        },
    )

    def __init__(self):
        """Initialize the FeatureRegionGrow segmenter."""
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
        """Check if required dependencies (scipy) are available."""
        return _is_available

    # ------------------------------------------------------------------
    # Connectivity helper
    # ------------------------------------------------------------------
    @staticmethod
    def _neighbour_offsets(connectivity: int, ndim: int = 3):
        """Neighbour offsets for 6/18/26 connectivity; in 2D, 4 or 8."""
        offsets = []
        for off in itertools.product((-1, 0, 1), repeat=ndim):
            steps = sum(abs(o) for o in off)
            if steps == 0:
                continue
            if connectivity <= 6 and steps != 1:
                continue
            if connectivity <= 18 and steps > 2:
                continue
            offsets.append(off)
        return offsets

    # ------------------------------------------------------------------
    # Feature computation (cube-local only)
    # ------------------------------------------------------------------
    def _compute_features(self, cube_f):
        """Feature stack (N_features, *window shape), each z-scored in the window.

        Raw and smoothed intensity always; gradient, Laplacian, vesselness optional.
        """
        feats = [cube_f]

        if float(self.gaussian_sigma) > 0:
            gsmoothed = gaussian_filter(
                cube_f, sigma=float(self.gaussian_sigma)
            )
        else:
            gsmoothed = cube_f
        feats.append(gsmoothed)

        if bool(self.use_gradient):
            grads = [sobel(gsmoothed, axis=a) for a in range(gsmoothed.ndim)]
            grad_mag = np.sqrt(sum(g * g for g in grads))
            feats.append(grad_mag.astype(np.float32, copy=False))

        if bool(self.use_laplacian):
            lap = laplace(gsmoothed)
            feats.append(lap.astype(np.float32, copy=False))

        if bool(self.use_vesselness) and _has_frangi:
            try:
                ves = frangi(gsmoothed).astype(np.float32, copy=False)
                feats.append(ves)
            except (ValueError, RuntimeError) as e:
                print(f"FeatureRegionGrow: vesselness failed ({e}); skipping.")

        stack = np.stack(feats, axis=0).astype(np.float32, copy=False)

        # Z-score each feature in the window so all count about the same
        # in the distance. eps guards flat windows.
        axes = tuple(range(1, stack.ndim))
        means = stack.mean(axis=axes, keepdims=True)
        stds = stack.std(axis=axes, keepdims=True)
        eps = np.float32(1e-6)
        stack = (stack - means) / (stds + eps)
        return stack

    # ------------------------------------------------------------------
    # BFS region grow in feature space (cube-local)
    # ------------------------------------------------------------------
    def _grow_from_seed(self, features, seed_local, offsets, threshold):
        """Grow from seed_local, accepting neighbours with ||F - F0|| < threshold.

        Returns a boolean mask the shape of the window.
        """
        shape = features.shape[1:]
        accepted = np.zeros(shape, dtype=bool)
        seed = tuple(seed_local)
        if not all(0 <= s < n for s, n in zip(seed, shape, strict=True)):
            return accepted

        f0 = features[(slice(None), *seed)].astype(np.float32, copy=False)
        accepted[seed] = True

        queue = deque([seed])
        thr2 = float(threshold) * float(threshold)

        while queue:
            cur = queue.popleft()
            for off in offsets:
                nb = tuple(c + o for c, o in zip(cur, off, strict=True))
                if not all(0 <= p < n for p, n in zip(nb, shape, strict=True)):
                    continue
                if accepted[nb]:
                    continue
                diff = features[(slice(None), *nb)] - f0
                # squared distance, no sqrt needed
                if float(np.dot(diff, diff)) < thr2:
                    accepted[nb] = True
                    queue.append(nb)

        return accepted

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def segment(self, image, points=None, shapes=None, **kwargs):
        """Grow a region in feature space from each point, in 2D or 3D.

        Returns a uint8 mask the shape of the image without channels.
        """
        if not _is_available:
            print(
                "FeatureRegionGrow: dependencies unavailable, returning None"
            )
            return None

        image_gray = to_gray(image, self.selected_axis)
        if image_gray.ndim not in (2, 3):
            raise ValueError(
                "FeatureRegionGrow needs a 2D or 3D image. "
                f"Got shape: {image.shape}"
            )
        full_mask = np.zeros(image_gray.shape, dtype=np.uint8)
        self.last_roi_bbox = None

        if points is None or len(points) == 0:
            print("FeatureRegionGrow: no seed points provided")
            return full_mask

        half = max(1, int(self.window_size) // 2)
        offsets = self._neighbour_offsets(
            int(self.connectivity), image_gray.ndim
        )
        threshold = float(self.feature_threshold)

        for raw_pt in points:
            found = seed_window(raw_pt, image_gray.shape, half)
            if found is None:
                print(
                    f"FeatureRegionGrow: seed {raw_pt} outside image, skipped"
                )
                continue
            window, seed_local = found

            cube_f = image_gray[window].astype(np.float32, copy=False)
            try:
                features = self._compute_features(cube_f)
            except (ValueError, RuntimeError) as e:
                print(f"FeatureRegionGrow: feature computation failed: {e}")
                continue

            try:
                grown = self._grow_from_seed(
                    features, seed_local, offsets, threshold
                )
            except (ValueError, IndexError) as e:
                print(f"FeatureRegionGrow: grow failed at {seed_local}: {e}")
                continue

            # Union into the full mask (this window only).
            full_mask[window] |= grown.astype(np.uint8)
            self.last_roi_bbox = union_bbox(self.last_roi_bbox, window)
            print(
                f"FeatureRegionGrow: seed={seed_local} window={window} "
                f"n_feats={features.shape[0]} grown={int(grown.sum())}"
            )

        return full_mask

    @classmethod
    def register(cls):
        """Register this segmenter with the framework."""
        return InteractiveSegmenterBase.register_framework(
            "FeatureRegionGrow", cls
        )
