"""`ai-lab FOLDER [--profile 2d-detect]`: open ND AI Lab on a project folder.

Without --profile, the folder's own (settings.json), else inferred, else 2d-instance.
"""

import argparse

import napari

from napari_ai_lab.apps.nd_ai_lab_launcher import launch_nd_ai_lab
from napari_ai_lab.apps.profiles import list_profiles
from napari_ai_lab.utilities.project_settings import (
    folder_profile,
    record_profile,
    remember_task,
    task_choices,
)


def main():
    parser = argparse.ArgumentParser(
        prog="ai-lab", description="Open ND AI Lab on a folder"
    )
    parser.add_argument(
        "folder", help="project folder (a folder of images), or a task in one"
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=list_profiles(),
        help="what AI Lab offers (default: the folder's own, else 2d-instance)",
    )
    args = parser.parse_args()
    folder = args.folder

    viewer = napari.Viewer()
    choices = task_choices(folder)
    if len(choices) == 1:
        # An old Easy Augment project with one converted task: open that.
        folder = str(choices[0][1])
    elif choices:
        from qtpy.QtWidgets import QInputDialog

        labels = [label for label, _ in choices]
        label, ok = QInputDialog.getItem(
            viewer.window._qt_window, "Open task", "Task:", labels, 0, False
        )
        if not ok:
            return
        folder = str(dict(choices)[label])
        remember_task(folder)
    else:
        from napari_ai_lab.apps.new_task import resolve_legacy

        folder = resolve_legacy(viewer.window._qt_window, folder)
        if folder is None:
            return

    found = folder_profile(folder)
    profile = args.profile or found or "2d-instance"
    record_profile(folder, found or profile)

    launch_nd_ai_lab(
        viewer,
        folder,
        viewer_type="sequence",
        axes_to_collapse="C",
        axis_types="NYXC",
        profile=profile,
    )
    print(f"ND AI Lab on {folder}, profile {profile}")
    napari.run()
