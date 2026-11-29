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
        for f in dataclasses.fields(operation):
            if f.name in saved and "param_type" in f.metadata:
                # A setter may load what it names, which may be gone.
                try:
                    setattr(operation, f.name, saved[f.name])
                except Exception as e:  # noqa: BLE001
                    print(f"Not restoring {f.name}={saved[f.name]!r}: {e}")

    def remember(self, operation, key: str, value) -> None:
        self.set(type(operation).__name__, key, value)
