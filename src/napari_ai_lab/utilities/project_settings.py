"""``<project>/settings.json``: one section per class or tab, changed values
only; names that no longer exist are ignored -- design 0007."""

import contextlib
import dataclasses
import json
import os
from pathlib import Path

FILENAME = "settings.json"


class ProjectSettings:
    """Reads and writes one project's settings.json, fresh on every call."""

    def __init__(self, directory):
        # A path, or a callable returning one: a model's directory can change.
        self._directory = directory

    @property
    def path(self) -> Path | None:
        directory = (
            self._directory() if callable(self._directory) else self._directory
        )
        return Path(directory) / FILENAME if directory else None

    def read(self) -> dict:
        """The whole file; {} when missing or unreadable, never an error."""
        path = self.path
        if path is None or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"Ignoring unreadable {path}: {e}")
            return {}
        return data if isinstance(data, dict) else {}

    def section(self, name: str) -> dict:
        section = self.read().get(name, {})
        return section if isinstance(section, dict) else {}

    def set(self, name: str, key: str, value) -> None:
        """Remember one value. Values JSON cannot hold are skipped."""
        path = self.path
        if path is None:
            return
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            return
        data = self.read()
        if not isinstance(data.get(name), dict):
            data[name] = {}
        if data[name].get(key, object()) == value:
            return
        data[name][key] = value
        # Written whole then renamed, so a crash never leaves half a file.
        tmp = path.with_name(FILENAME + ".tmp")
        try:
            tmp.write_text(
                json.dumps(data, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, path)
        except OSError as e:
            print(f"Could not save {key} to {path}: {e}")
            with contextlib.suppress(OSError):
                tmp.unlink()

    def apply(self, operation) -> None:
        """Set an augmenter's or segmenter's saved parameters on it."""
        saved = self.section(type(operation).__name__)
        # Nothing under the name: look under a name it had before.
        for old in getattr(operation, "old_names", ()):
            saved = saved or self.section(old)
        for f in dataclasses.fields(operation):
            if f.name in saved and "param_type" in f.metadata:
                # A setter may load what it names, which may be gone.
                try:
                    setattr(operation, f.name, saved[f.name])
                except Exception as e:  # noqa: BLE001
                    print(f"Not restoring {f.name}={saved[f.name]!r}: {e}")

    def remember(self, operation, key: str, value) -> None:
        self.set(type(operation).__name__, key, value)


def image_directory_of(folder) -> Path:
    """Where *folder*'s images are: its project for a task sub-folder
    (``task.project`` in its settings.json, spec 0010), else *folder* itself.
    """
    folder = Path(folder).resolve()
    project = ProjectSettings(folder).section("task").get("project")
    if isinstance(project, str) and project:
        return (folder / project).resolve()
    return folder


def task_images(folder) -> list[str] | None:
    """``task.images``: the image names a task uses; None means all."""
    images = ProjectSettings(folder).section("task").get("images")
    if isinstance(images, list) and all(isinstance(i, str) for i in images):
        return images
    return None


def _has_files(directory: Path) -> bool:
    return directory.is_dir() and any(
        p.is_file() for p in directory.rglob("*")
    )


def recorded_profile(folder) -> str | None:
    """``task.profile`` in *folder*'s settings.json, if there is one."""
    profile = ProjectSettings(folder).section("task").get("profile")
    return profile if isinstance(profile, str) and profile else None


def inferred_profile(folder) -> str | None:
    """A legacy project's profile from what it holds (spec 0010): saved boxes
    2d-detect, labels 2d-instance, nothing None."""
    folder = Path(folder)
    if _has_files(folder / "box_annotations"):
        return "2d-detect"
    if _has_files(folder / "annotations"):
        return "2d-instance"
    return None


def folder_profile(folder) -> str | None:
    """The profile *folder* was made with: recorded, else inferred."""
    return recorded_profile(folder) or inferred_profile(folder)


def record_profile(folder, profile: str) -> None:
    """Write ``task.profile`` once; a recorded profile is never changed.
    "all" is not a profile a project is made with, so it is not written."""
    from .legacy_project import is_easy_augment_project

    if is_easy_augment_project(folder):
        return  # an old Easy Augment folder stays as it was
    if profile and profile != "all" and recorded_profile(folder) is None:
        ProjectSettings(folder).set("task", "profile", profile)


def find_tasks(project) -> list[Path]:
    """Task sub-folders of *project*, one level down only (spec 0010)."""
    project = Path(project)
    if not project.is_dir():
        return []
    return sorted(
        (
            d
            for d in project.iterdir()
            if d.is_dir()
            and ProjectSettings(d).section("task").get("project") == ".."
        ),
        key=lambda d: d.name.lower(),
    )


def task_choices(project) -> list[tuple[str, Path]]:
    """(label, folder) for the project and each task, last used first;
    [] when the project has no tasks, so nothing changes for it."""
    project = Path(project)
    tasks = find_tasks(project)
    if not tasks:
        return []
    from .legacy_project import is_easy_augment_project

    # An old Easy Augment root is not offered: its converted task is.
    root = (
        []
        if is_easy_augment_project(project)
        else [
            (
                f"(project)   {folder_profile(project) or 'no profile yet'}",
                project,
            )
        ]
    )
    choices = root + [
        (f"{t.name}   {folder_profile(t) or '?'}", t) for t in tasks
    ]
    last = ProjectSettings(project).section("tasks").get("last")
    if last:
        # "." is the project itself; sort is stable, so the rest keep order.
        choices.sort(
            key=lambda c: (
                (c[1] != project) if last == "." else (c[1].name != last)
            )
        )
    return choices


def remember_task(folder) -> None:
    """Record which task of a project was opened last."""
    folder = Path(folder).resolve()
    project = image_directory_of(folder)
    name = folder.name if folder != project else "."
    from .legacy_project import is_easy_augment_project

    if find_tasks(project) and not is_easy_augment_project(project):
        ProjectSettings(project).set("tasks", "last", name)
