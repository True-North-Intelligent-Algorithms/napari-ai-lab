"""Percentile normalization settings, linked to the model they trained:
patches record them in info.json, training copies them into the model's
.json, prediction reads them back."""

import json
from pathlib import Path

#: AI Lab's: gray 1-99 percentiles, not clipped.
DEFAULT = {"low": 1.0, "high": 99.0, "clip": False}
#: napari-easy-augment-batch-dl's quantile_normalization: 1-99.8, clipped.
LEGACY = {"low": 1.0, "high": 99.8, "clip": True}


def of_augmenter(augmenter) -> dict:
    """The settings an augmenter normalizes patches with."""
    return {
        "low": float(
            getattr(augmenter, "norm_low_percentile", DEFAULT["low"])
        ),
        "high": float(
            getattr(augmenter, "norm_high_percentile", DEFAULT["high"])
        ),
        "clip": bool(getattr(augmenter, "norm_clip", DEFAULT["clip"])),
    }


def of_model(config: dict) -> dict:
    """A model's settings from its .json: recorded, else the old plugin's
    for a pickled model, else AI Lab's default."""
    recorded = config.get("normalization")
    if isinstance(recorded, dict):
        return {**DEFAULT, **recorded}
    return dict(LEGACY if config.get("legacy") else DEFAULT)


def record(json_path, normalization: dict) -> None:
    """Add ``normalization`` to a .json (a patch set's info or a model's)."""
    path = Path(json_path)
    try:
        data = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    data["normalization"] = normalization
    path.write_text(json.dumps(data, indent=2))
