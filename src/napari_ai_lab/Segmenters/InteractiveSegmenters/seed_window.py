"""Helpers for seeded segmenters that work in 2D (YX) or 3D (ZYX)."""

import numpy as np


def to_gray(image, selected_axis):
    """Average the channel axis away if the selected axis has C."""
    if "C" not in (selected_axis or ""):
        return image
    if image.shape[-1] == 3:
        return np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
    return np.mean(image, axis=-1)


def seed_window(point, shape, half):
    """Window of side 2*half around a point, clipped to the image.

    Returns (window slices, seed inside the window), or None if the
    point is outside the image.
    """
    nd = len(shape)
    pt = np.asarray(point)
    if pt.size < nd:
        return None
    center = [int(round(float(v))) for v in pt[-nd:]]
    if not all(0 <= c < n for c, n in zip(center, shape, strict=True)):
        return None
    lo = [max(0, c - half) for c in center]
    hi = [min(n, c + half) for c, n in zip(center, shape, strict=True)]
    window = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    seed = tuple(c - a for c, a in zip(center, lo, strict=True))
    return window, seed


def union_bbox(bbox, window):
    """Bounding box that holds both bbox (or None) and window."""
    if bbox is None:
        return window
    return tuple(
        slice(min(b.start, w.start), max(b.stop, w.stop))
        for b, w in zip(bbox, window, strict=True)
    )
