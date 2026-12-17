# 0010 — Tasks

One folder of images, several pieces of work on them: Cellpose instance labels,
MONAI semantic labels, YOLO boxes. Each is a **task**: a sub-folder of the
project holding everything AI Lab writes for that work.

**Status:** planned 2026-12-03. Step 1 built 2026-12-04. Step 2, *New task...*,
the *2D Semantic AI Lab* entry, the Task row and the *AI Lab* entry built
2026-12-16.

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
- A sub-folder is a task if its `settings.json` has a `task` section with
  `"project": ".."`. The root's `task` section, if any, has no `project`.

## Legacy projects

- The project root is itself a task: today's folders, opened as they are.
- Nothing converted. A project can hold a root task and sub-folder tasks.
- A root with work but no profile recorded: the profile is inferred, not taken
  from the menu entry, and written to `settings.json` once.
  - Saved boxes: 2d-detect. Labels: 2d-instance (2d-semantic did not exist
    before tasks).
  - Taking the entry's profile would open the bleb set's Cellpose labels as
    semantic when opened from *2D Semantic AI Lab*.

## settings.json

```json
{
  "task": {
    "project": "..",
    "profile": "2d-semantic",
    "images": ["image.jpg"]
  }
}
```

- `project`: where the images are, relative to the task. `..` for a
  sub-folder task; absent for the root, which holds its own images.
- `profile`: opening the task opens AI Lab with this profile.
- `images`: optional. Missing means every image in the project. Names are
  relative to the project folder.
- The other sections stay as now (spec 0007).

## Ways in

Menu today: *2D Instance AI Lab*, *2D Detect AI Lab* (napari.yaml). Each opens
AI Lab with its profile; *Open Project* picks the folder.

**Nothing changes for that workflow.** Someone who only uses one profile never
needs to know tasks exist.

Menu after:

- *AI Lab*: the general entry and the way into tasks.
- *2D Instance AI Lab*, *2D Semantic AI Lab*, *2D Detect AI Lab*: as today.
  They also show what exists.

### AI Lab entry

Asks for a folder, then:

| Folder chosen | What happens |
|---|---|
| Project with only the root task | Opens it |
| Project with several tasks | Task chooser: tasks with their profiles, last used selected, *New task...* |
| A task sub-folder | Opens it |
| Empty, or images only | Asks for a profile, records it |
| Legacy root, no profile recorded | Infers it, records it (see *Legacy projects*) |

### Profile entries

- *Open Project* → folder → OK opens the root with the entry's profile, as now.
- The Task row in the open dialog defaults to the root, so it can be ignored.
  Matching tasks are listed first; *New task...* has the profile preset.
- A task of another profile: "This is a 2d-semantic task. Open it as
  2d-semantic?" Yes switches the profile. AI Lab never opens a task with the
  wrong one.

### New task inside AI Lab

- A project with one task skips the chooser, so a second task is created from
  inside AI Lab: *New task...* next to the project name.
- Asks name and profile, creates the sub-folder and its `settings.json`, opens it.

### Command line

- `launch_project.py FOLDER --task cells_semantic --profile 2d-semantic` opens
  the task, creating it if missing. Without `--task`, the root, as now.
- FOLDER may be a task folder: AI Lab sees the `task` section and reads the
  images from the parent.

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

1. **Done.** `image_directory` in `ImageDataModel`; a task folder opens from
   `launch_project.py`. Semantic on the bleb set works from the command line.
2. **Done.** `settings.json` `task` section: profile and image list. Infer and
   record a legacy root's profile.
3. **Done.** *AI Lab* menu entry: folder, then the table above; task chooser.
4. *New task...* inside AI Lab (**done**). `--task` on the command line.
5. Profile entries: Task row in the open dialog (**done**, no *New task...*
   in it yet), the "open it as ...?" question (**done**), *2D Semantic AI Lab*
   in napari.yaml (**done**). `launch_project.py` on a project with tasks
   asks which (**done**).
6. Make the bleb set's semantic labels the first real task.

## Decided

- Tasks are found one level down only.
- A task uses every image in the project unless `settings.json` lists some.
  A picker in the GUI later.
- Models trained in another task: not in the first version. Later, the model
  list may show sibling tasks' models of the same profile.

## Needs more explanation

- Why a task, and not a project per piece of work (the image copies, the
  20 projects).
