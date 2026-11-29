"""Count AI Lab patches that are mostly pure white or pure black.

Usage: python patch_stats.py <project>/patches/patches_axis_<axes>/input0
"""

import sys
from pathlib import Path

import numpy as np
import tifffile

#: A patch counts as clipped when more than this fraction is at one end.
CLIPPED = 0.25


def ends(a):
    """The values that mean black and white for this patch's type."""
    if np.issubdtype(a.dtype, np.integer):
        return np.iinfo(a.dtype).min, np.iinfo(a.dtype).max
    return 0.0, 1.0


def main(directory):
    files = sorted(Path(directory).glob("*.tif"))
    if not files:
        sys.exit(f"No .tif files in {directory}")
    rows = []
    for f in files:
        a = tifffile.imread(f)
        black, white = ends(a)
        rows.append((f.name, np.mean(a >= white), np.mean(a <= black)))
    n_white = sum(w > CLIPPED for _, w, _ in rows)
    n_black = sum(b > CLIPPED for _, _, b in rows)
    print(f"{len(rows)} patches, shape {a.shape}, {a.dtype}")
    print(f"more than {CLIPPED:.0%} pure white: {n_white}")
    print(f"more than {CLIPPED:.0%} pure black: {n_black}")
    print("most white:")
    for name, w, b in sorted(rows, key=lambda r: -r[1])[:5]:
        print(f"  {name}  white {w:.0%}  black {b:.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
