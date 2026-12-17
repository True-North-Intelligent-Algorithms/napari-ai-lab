# Tasks

Tasks allow you to work with different types of models on the same image
set. Say you labelled cells one by one for Cellpose,
and now you want to label background, edge and cell for a semantic model.
You don't need a second copy of the images. Make a task.

- A task is a sub-folder of your project with its own labels, patches,
  models and profile.
- The images stay in the project folder. Tasks never hold images.
- A project without tasks works as it always did. You never need to know
  tasks exist.

```
2026_11_29_cell_bleb_color/        the project: images, and the Cellpose work
  HT1080_Q1_fov1.tif ...
  annotations/ labels/ models/ ...
  blebs_semantic/                  a task: semantic labels and models
    settings.json
    annotations/ labels/ models/ ...
```

## Make a task

- In AI Lab, next to **Open Project**, click **New task...**
- Give it a name and pick a profile. AI Lab reopens on the task.

![New task](images/new_task_dialog.png)

## Open a task

- **Open Project** on a project with tasks shows a **Task** row. Pick the
  project itself or one of its tasks. The one you used last comes first.

![Open Project with a Task row](images/open_project_task_row.png)

- From the command line, `pixi run project FOLDER` asks the same question.
- You can also open the task folder directly. AI Lab knows its images are
  one folder up.

## Profiles follow the folder

Every project and task remembers the profile it was made with, so your
Cellpose labels never open as semantic classes by mistake.

- From **AI Lab** in the menu: the folder's profile is used. A new folder
  asks for one.

![A new project asks for a profile](images/new_project_profile.png)

- From a menu entry with a profile, such as **2D Instance AI Lab**: opening a
  folder made with another profile asks first.

![Open it as its own profile?](images/open_as_profile.png)

- Older projects with no profile recorded: AI Lab works it out from what is
  there. Saved boxes mean 2D Detect, labels mean 2D Instance.
