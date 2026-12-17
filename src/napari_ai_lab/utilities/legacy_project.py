"""Old napari-easy-augment-batch-dl projects: detected, and converted into a
task so the old folder is never written to (spec 0010)."""

import shutil
from pathlib import Path

import numpy as np

FROM = "easy-augment"


def is_easy_augment_project(folder) -> bool:
    """Easy Augment wrote ``labels/training_labels.csv`` and ``ground truth0``
    folders (with a space); AI Lab writes ``boxes.csv`` and ``truth0``."""
    folder = Path(folder)
    return (
        (folder / "labels" / "training_labels.csv").is_file()
        or (folder / "labels" / "ground truth0").is_dir()
        or (folder / "patches" / "ground truth0").is_dir()
    )


def guess_profile(folder) -> str:
    """Semantic when the annotations hold only a few values, else instance."""
    from tifffile import imread

    top = 0
    for f in sorted((Path(folder) / "annotations").rglob("*.tif"))[:20]:
        try:
            top = max(top, int(np.max(imread(f))))
        except Exception:  # noqa: BLE001
            continue
    return "2d-semantic" if 0 < top <= 16 else "2d-instance"


def convert_easy_augment(project, name: str, profile: str) -> Path:
    """Make task *name* from an Easy Augment project: copies of its
    annotations and label boxes. Nothing in *project* is changed."""
    from ..apps.new_task import create_task
    from .project_settings import ProjectSettings

    project = Path(project)
    task = create_task(project, name, profile)
    ProjectSettings(task).set("task", "from", FROM)
    if (project / "annotations").is_dir():
        shutil.copytree(project / "annotations", task / "annotations")
    boxes = project / "labels" / "training_labels.csv"
    if boxes.is_file():
        (task / "labels").mkdir(exist_ok=True)
        _copy_boxes(project, boxes, task / "labels" / "boxes.csv")
    return task


def _old_splits(project) -> dict:
    """(file stem, xstart, ystart, xend, yend) -> split, from the ``.json``
    Easy Augment wrote beside each label crop; "train" when it has none."""
    import json

    splits = {}
    for f in (Path(project) / "labels" / "input0").glob("*.json"):
        try:
            data = json.loads(f.read_text())
            stem = data["base_name"].rsplit("_", 1)[0]
            splits[(stem, *map(int, data["bbox"]))] = data.get(
                "split", "train"
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return splits


def _copy_boxes(project, source, target) -> None:
    """training_labels.csv as boxes.csv, with each box's train/validation."""
    import csv

    splits = _old_splits(project)
    with open(source, newline="") as fh:
        rows = list(csv.DictReader(fh))
    fields = ["file_name", "xstart", "ystart", "xend", "yend", "split"]
    with open(target, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            key = (
                Path(row["file_name"]).stem,
                *(
                    int(float(row[k]))
                    for k in ("xstart", "ystart", "xend", "yend")
                ),
            )
            row = {k: row.get(k, "") for k in fields[:-1]}
            row["split"] = splits.get(key, "train")
            writer.writerow(row)
