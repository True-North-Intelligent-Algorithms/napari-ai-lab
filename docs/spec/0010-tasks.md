# 0010 — Tasks

One folder of images, several pieces of work on them: Cellpose instance labels,
MONAI semantic labels, YOLO boxes. Each is a **task**: a sub-folder of the
project holding everything AI Lab writes for that work.

**Status:** planned 2026-12-03. Nothing built.

## Why

- Annotation layers became a collection (*New...* on the Label tab), but label
  boxes, label crops, models, predictions and settings are still one per
  project. Making each of them "several" means touching every feature.
- 2026_11_17_mammalian_cells: Cellpose instance labels and new semantic labels
  on the same images. The label boxes of one are wrong for the other.
- The alternative, a copy of the images per piece of work, means 20 projects
  and 20 copies.

## Layout

```
2026_11_17_mammalian_cells/          the project: images
  image.jpg, S01_cropped.tif
  annotations/ labels/ models/ ...   the legacy task, still works
  cells_semantic/                    a task
    settings.json                    profile, image list, parameters
    annotations/ labels/ labels3d/ models/ patches/ predictions/
  blebs_instance/
    ...
```

- Images live only in the project folder. A task never holds images.
- A task is always directly under its project, so copying the project copies
  everything, and a task always knows where its images are (`..`).
- A folder is a task if it holds a `settings.json` with a `task` section.

## Legacy projects

- The project root is itself a task: today's folders, opened as they are.
- Nothing converted. A project can hold a root task and sub-folder tasks.

## settings.json

```json
{
  "task": {
    "profile": "2d-semantic",
    "images": ["image.jpg"]
  }
}
```

- `profile`: opening the task opens AI Lab with this profile.
- `images`: optional. Missing means every image in the project. Names are
  relative to the project folder.
- The other sections stay as now (spec 0007).

## Ways in

Menu today: *2D Instance AI Lab*, *2D Detect AI Lab* (napari.yaml). Each opens
AI Lab with its profile; *Open Project* picks the folder.

**Nothing changes for that workflow.** *2D Instance AI Lab* → *Open Project* →
folder → OK opens the folder as now. The Task row defaults to the root, so it
can be ignored.

- **General entry, *AI Lab*:** same dialog, the profile comes from the task.
  For a legacy root with no profile recorded, asks once and writes it to
  `settings.json`.
- **Profile entries** (*2D Instance*, *2D Detect*, *2D Semantic*): shortcuts
  into the same dialog. *New task...* has the profile preset; matching tasks
  listed first. A legacy root opens with the entry's profile, as now.
- **A task of another profile** chosen from a profile entry: "This is a
  2d-semantic task. Open it as 2d-semantic?" Yes switches the profile; AI Lab
  never opens a task with the wrong one.
- **Command line:** `launch_project.py FOLDER --task cells_semantic --profile
  2d-semantic` opens the task, creating it if missing. Without `--task`, the
  root, as now.
- **Task folder chosen directly** (Browse, or FOLDER on the command line):
  AI Lab sees the `task` section and reads the images from the parent.

## Open dialog

```
Project directory:  D:\...\2026_11_17_mammalian_cells   [Browse]
Task:               [ (project)  2d-instance        ▾ ]
                      (project)  2d-instance          the legacy root
                      cells_semantic  2d-semantic
                      New task...
Viewer type:        [ sequence ▾ ]
```

- The Task list fills when a directory is chosen: the root, then each task
  sub-folder, with its profile.
- *New task...* adds two fields: **Name**, **Profile**. OK creates the folder
  and its `settings.json`, then opens it.
- The task also stores viewer type, axes to collapse and axis types. Choosing
  a task fills the rest of the dialog.
- Switching profile inside a running AI Lab: `register_all` already rebuilds
  the registries. If the tabs do not rebuild cleanly, say so and ask the user
  to reopen instead.

## Code

- `ImageDataModel` gets two folders:
  - `image_directory`: where images are listed and read (`get_image_paths`).
  - `parent_directory` keeps its meaning: where everything is written. For a
    task it is the task folder.
- About 20 places build output paths from `parent_directory`
  (`/ "annotations"`, `"patches"`, `"models"`, `"predictions"`, `"labels"`,
  `"labels3d"`, `"masks"`, `"embeddings"`, `"results"`). They need no change if
  `parent_directory` is the task folder.
- The changes are in image listing and loading, and in finding image files by
  name (annotations and predictions are named after images).
- `launch_project.py FOLDER`: FOLDER may be a task. `--profile` overrides the
  task's.

## What this replaces

- OPEN.md "Annotation layers do not record whether they are instance or
  semantic": the task's profile says it.
- OPEN.md "Every profile shows every annotation layer": a task shows its own.
- *New...* annotation layer stays: several classes within one task.

## Order

1. `image_directory` in `ImageDataModel`; a task folder opens from
   `launch_project.py`.
2. `settings.json` `task` section: profile and image list.
3. Open dialog: Task row, *New task...*; `--task` on the command line.
4. Profile from the task; the "open it as ...?" question; *2D Semantic AI Lab*
   and the general *AI Lab* in napari.yaml.
5. Move mammalian_cells' semantic labels into a task, as the first real one.

## Open questions

- Should a task's sub-folders be found from a project folder only one level
  down, or anywhere below it?
- Image list: written by hand, or picked in the GUI?
- A model trained in one task, used in another: copy it, or list the models
  of sibling tasks?

## Needs more explanation

- Why a task, and not a project per piece of work (the image copies, the
  20 projects).
