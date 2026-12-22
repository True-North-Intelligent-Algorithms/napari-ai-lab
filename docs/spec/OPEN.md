# Open items

Things known to be wrong or undecided, too small or too unresolved to deserve
their own numbered spec. One heading each, newest at the top.

**Status** is one of:

- `open` — known, not yet decided what to do.
- `decided: <what>` — the call has been made, not yet built.
- `done` — built. Move the item to the *Resolved* section at the bottom with
  a one-line note on what happened, rather than deleting it: the next person
  to hit the same symptom should find the answer, not the question.

Ask "what else to do" in any session and this file is the answer.

---

## Idea: make a class thicker or thinner in existing labels

**Status:** open

- Opening and closing exist only in the Otsu interactive segmenters (`Otsu2D.py`, `Otsu3D.py`), on the mask they make.
- Idea: on the Label tab, pick a class and an area (a box, or the current slice); **Thicker** / **Thinner** (dilate / erode by N pixels), **Open**, **Close**.
- Use: copy a weak model's prediction into the labels, fix it in a few clicks, retrain.
- To decide: in sparse labels, pixels freed by thinning become 0 (unlabelled, ignored) or 1 (background).

## Full-volume prediction with an AI Lab model

**Status:** open

- Alex predicts whole lightsheet volumes in a notebook (notebook 40), as small computers cannot do it in the GUI.
- Needed: notebook 40 loads `<name>_full.pth` and normalizes with the model's `.json` `normalization`.

## Validation boxes are ignored in stacked mode

**Status:** open

- Only sequence mode records `split`; stacked mode's `crop_and_save_label_patches` treats every box as train.
- Not fixing unless stacked mode stays.

## Live loss plot during training

**Status:** open

- The loss curve is drawn only after training. A plot updated each epoch would show when to stop.

## Suggest class weights for rare classes

**Status:** open

- Count labelled pixels per class in the patches; propose weights for **Class weights**.

## Patch count from GPU memory

**Status:** open

- Propose a patch number and batch size that fit the GPU, instead of a fixed default.

## An explicit `--profile` is not recorded when one is inferred

**Status:** open

- `launch_project.py` records `found or profile`, so `--profile` loses to a profile inferred from the folders.

## Spec 0010 leftovers: `--task`, and New task in the Task row

**Status:** open

- `launch_project.py --task NAME` to open a task directly.
- A "New task..." entry in the open dialog's Task row.

## No warning when a label box is smaller than the patch size

**Status:** open

- The crop is clamped to the box, so cells are enlarged beyond Max Scale. Only a log line says so.
- Proposed: a warning at Save or Augment naming the boxes smaller than the patch size.

## Cells at the edge of a label crop are rarely in a patch

**Status:** open -- measured 2026-12-03, fix not chosen.

- `RandomSizedCrop` puts the crop anywhere in the label crop, uniformly. An
  edge pixel is covered far less often than a central one.
- 2026_11_17_mammalian_cells, 400 patches: cell at the right edge in 12
  (3%), on average 1,156 of its 3,631 px. Central cells in 28-35%.
- min_objects only asks for *some* object; it is usually a central one.
- Balanced patches (50 per cell, window centred on the cell, background
  padding) raised that cell's self-prediction IoU 0.894 -> 0.903 (0.914 at
  lr 0.02). Options: pad the crop with background, or centre on objects.
- Not mirror padding: a cell 4 px from the edge becomes a joined twin with
  the same label.

## Cellpose 3 training: hidden scaling and a flat learning rate

**Status:** open -- found reading cellpose/train.py, 2026-12-03.

- `rescale=False` sets Cellpose's own random zoom to 0.5-1.5
  (`scale_range=1.0`); `rescale=True` gives 0.75-1.25. The op does not
  expose `scale_range`, so patches at true size are still zoomed in training.
- Up to 100 epochs the learning rate stays at full value to the end; 101-300
  anneal over the last 50, >300 over the last 100.
- One cell alone, 1000 steps: IoU 0.974 at scale_range 0, 0.968 at 1.0.
  Small blebs are learnt last: 100-300 steps give a smooth outline.
- Add `scale_range` to `train_cellpose3`.

## Float parameters update only when the spinbox loses focus

**Status:** open -- found reading the code, not seen in use.

- `_create_float_widget` in `widgets/nd_operation_widget.py` connects only
  `editingFinished`, not `valueChanged`.
- Arrows and the mouse wheel change the number shown, but not
  `parameter_values`, until Enter, Tab or a click elsewhere.
- A run started while focus is still in the box uses the old value: a
  shortcut, or a button that takes no focus.
- Int widgets have a slider that updates live; floats have none.

---

## "generator already executing" when adding a point

**Status:** open -- seen once, not chased. Watching for a recurrence.

napari's Points `add` drag generator re-entered while still running, raised
from `mouse_move_callbacks` via superqt's throttled mouse-move. Something in
the callback spins the Qt event loop, so the next mouse move arrives before
the generator finishes.

Nothing in this repo calls `processEvents`, so the suspects are both in the
point-add path, and both arrived with 717bfb7:

- `_ensure_segmenter_initialized()` at the top of `_on_points_changed` lets
  micro_sam compute embeddings inside the drag generator -- seconds of work,
  with a progress bar running.
- `_initialize_segmenter` can raise `QMessageBox.critical`, and a modal dialog
  runs a nested event loop by definition.

Before 717bfb7 embeddings were computed on segmenter selection or on layer
setup, never during a drag.

If it comes back: a reentrancy guard on `_on_points_changed`, like the
`_processing_image_change` lock in nd_ai_lab.py, stops the exception;
deferring the init with `QTimer.singleShot(0, ...)` moves the heavy work out
of the generator, at the cost of the triggering click not segmenting.

---

## nd_easy_segment still has its own interactive segmentation

**Status:** decided: delete it, once the shipping launchers are settled.

`NDEasySegment` carries a second interactive segmenter -- the
`Interactive (Points/Shapes)` radio, `_on_points_changed`,
`_setup_interactive_layers`, and three `is_interactive_mode()` branches. The
label panel owns the complete version. 2421d19 hid the switch when embedded,
so AI Lab no longer stacks two of them in one dock, but standalone still
offers it.

What it offers is a strict subset: shapes were never implemented there,
despite the radio's name, and `nd_ai_lab.py` guards the connection with
`hasattr(self.segment_widget, "_on_shapes_changed")`, which is always False.
Every shipped entry point already forces Automatic, so nothing reaches it.

Deleting it touches the mode widgets, the `Interactive Mode Methods` section,
`_setup_interactive_layers`, the three call sites, the event-connect block in
`nd_ai_lab.py`, and the `automatic_mode_btn.setChecked(True)` lines in
`launch_nd_easy_segment.py`, `launch_nd_easy_local.py` and
`tests/test_nd_easy_segment.py`.

Waiting on which launchers go into the production version: the case for
deleting rests on the labeling app shipping alongside the segment one, since
that is where interactive segmentation would then only exist.

---

## Vendored napari_bbox tracks napari's private API, one variant per release

**Status:** open — a 0.9 variant exists; the pattern is the problem.

`vendored/napari_bbox/boundingbox/` now holds six version directories, one
per napari release that moved something private under it. 0.8 needed
`_get_layer_slicing_state`; 0.9 needed `_view_indices`, without which adding
the layer raises from napari's own text drawing. Each fix is a few lines, and
each is found by crashing.

Three ways out, none chosen: upstream a public hook, drop the layer for a
plain Shapes layer with a bounding-box mode, or accept the tax and add a
variant per release. The last is what is happening by default.

---

## Starting empty and choosing a directory from the GUI

**Status:** decided: this is the user's path — needs testing, soon.

`launch_nd_ai_lab.py` picks its data by an `if/elif` chain over a hardcoded
`test_set` variable (lines 127-237), one branch per folder under
`tests/test_images/`. That is the developer harness and it stays one: a
dataset is chosen by editing the file, which nobody but us can do.

The user's path is the opposite — the lab opens with nothing loaded and the
user points it at their own directory. That already exists but has not been
exercised much, and it is the thing a new user meets first, so it is the thing
most worth getting right. Command-line selection of a built-in set stays
alongside it for our own use.

---

## Users need pixi on the command line, and appose's copy is not it

**Status:** open — a documentation gap, not a bug.

Appose downloads and manages its own pixi at
`~/.local/share/appose/.pixi/bin/pixi` (`appose/tool/pixi.py`, invoked from
`PixiBuilder.build`). It covers all six platforms, it is never put on PATH,
and it is enough to build every op environment without the user having pixi.

It cannot bootstrap the lab itself. `pixi run lab`
(`pixi/pytorch_napari/pixi.toml:158`) has to run before any Python exists, so
the user needs their own pixi — `winget install prefix-dev.pixi` on Windows,
the pixi.sh installer elsewhere. The two copies share `~/.cache/rattler`, so
having both costs one 58 MB binary and nothing more.

What is missing is saying so. A user who installs napari-ai-lab, wants pixi at
a terminal, and finds nothing there has no way to learn that a pixi already
came with it, or that installing a second one is harmless. Install docs should
say both.

Separately, there is no `[project.scripts]` entry point, and
`launch_nd_ai_lab.py` is a flat script with no `main()`, so a pip install
leaves nothing to type. Only worth doing if a pip route is wanted alongside
the pixi one.

---

## Segmenting channels separately

**Status:** open — a real use case the slicing cannot express.

`SliceProcessor` iterates *leading* axes. A channel axis is trailing, so YXC
asked to iterate loops over Y instead — 780 "slices" of nonsense. The only way
through is to collapse C, and `can_process` refuses the alternative rather
than let it happen quietly.

That refusal is a limitation, not a judgement about channels. Three distinct
channels — nuclei, mito, CY3 — are often exactly what one wants segmented
separately, and the collapse is right sometimes and wrong other times. Nothing
today lets the user say which.

Fixing it means either moving the iterated axis to the front before slicing,
or teaching `SliceProcessor` to iterate an arbitrary axis rather than assuming
the leading ones.

---

## Cellpose reloads its model once per image

**Status:** open — performance only, found running spec 0006's batcher.

`Using CellposeSAM model: cpsam` prints once per image in a sequence run: ten
images, ten initialisations. VRAM is flat across them (2.77 GB reserved), so
nothing leaks, but the load is most of the wall clock on small images.

A batch has one segmenter instance throughout, so the model could be loaded
once. Whether that belongs in `CellposeSegmenter` or in a general
"segmenter is about to see many images" hook is undecided — the same question
applies to every model-backed segmenter.

---

## Which pollen images suit instance segmentation

**Status:** open — the decision exists only as folder membership.

`tests/test_images/pollen_count` and `pollen_morphology` are a 10/10 split of
the 20-image pollen set, made in an earlier session: many grains per field
versus one to three large ones. The criterion is written down nowhere.
`pollen SOURCES.md` covers provenance and licences and does not mention the
split, and `tests/test_images/` is gitignored, so there is no commit history
to recover it from either.

If the folders are ever lost the judgement goes with them. `pollen SOURCES.md`
lives outside the project folders and is the natural place to record it.

## Reading image shapes without a full load

**Status:** open — deferred out of spec 0006, not a blocker.

Spec 0006 wanted a pre-flight pass telling the user "84 of 100 will be
processed, 16 skipped" before a batch starts, rather than discovering it in a
summary twenty minutes later. It settled for post-hoc reporting because the
count needs every image's `axis_types`, and getting those today means
`load_image` on all of them — which is the batch itself.

Both tiff and czi headers carry shape and axes; the IO layer does not expose a
way to read them without the pixels. If it did, pre-flight is cheap and the
decision in 0006 flips.

Wider than 0006: anything wanting to describe a folder before working through
it has the same problem.

---

## Annotations are a collection; labels and patches are still singular

**Status:** open — deliberately deferred. The immediate bug is fixed; the
generalisation is not.

`annotations/` became a collection — one `annotations/<layer name>/` directory
per labels layer, so several classes can be annotated separately. Everything
downstream stayed singular:

```
annotations/<name>/          a collection, one per labels layer
labels/input0, labels/truth0 one pair, whichever collection was active
patches/patches_axis_*/      one set, from that one pair
```

So `truth0` holds whichever collection the active-layer combo happened to
select when Save Project or Augment ran. Switching the combo and re-running
silently rewrites it with a different class. `labels/info.json` now records
which collection was used, which makes that visible after the fact but does not
make it correct.

The generalisation is that `labels/` and `patches/` become per-collection too,
and it reaches further than it first looks. Consumers of the `input0` /
`ground_truth0` convention:

- `generate_patches_from_labels` and both crop methods in `image_data_model.py`
- `dl_util.py:102` (`load_patches`), `io_util.py:37`
- `nd_easy_augment.py:500` (the "show patches" viewer)
- training in `MonaiUNetSegmenter`, `MonaiUNetSegmenter3D`, `MicroSamSegmenter`
- `TrainingBase.py`, which already documents `ground_truth0, ground_truth1, …`
  as a numbered series — so the convention anticipated this and nothing uses it

Worth deciding before building: whether a collection maps to a **numbered**
truth directory beside one input set (`truth0`, `truth1`, sharing `input0` —
which is what the numbering above was for, and is the multi-class training
shape), or to a **separate patch tree** per collection. The first is smaller
and matches what training frameworks expect; the second generalises to
collections that do not share crop geometry.

Not urgent while there is one collection. It becomes urgent the day there are
two, and the symptom will be silently mixed-up training data rather than an
error.

Prompted by the empty-truth bug: writes had moved to `subdirectory=<layer
name>` while two readers still defaulted to `class_0`, so `truth0` was cropped
from an empty `annotations/class_0/`. Fixed by threading the active layer's
name through; `annotations/class_0/` is left on disk here and is stale.

---

## Does appose still report environment-build progress, and under what name?

**Status:** open — found incidentally, not chased.

`pixi/pytorch_napari/pixi.toml` took appose from a sibling checkout rather than
PyPI because `PixiInstallMonitor` was in no release, and without it the first
run of an op is a silent multi-minute hang while an environment builds.

That symbol is no longer in the checkout either. It landed in appose 3e97f55
(2026-06-24), which *is* an ancestor of the checkout's HEAD, so it was removed
or renamed upstream some time after. So the stated reason for preferring a
checkout no longer holds, and nobody has checked what replaced it.

Three things to find out, in order:

1. What happened to `PixiInstallMonitor` — renamed, folded into `Service`, or
   dropped. `git log -S PixiInstallMonitor` in `../appose-python` answers it.
2. Whether build progress reaches the user today at all. The symptom to look
   for is the original one: trigger a first-run environment build from the
   segmenter list and see whether anything appears before it finishes.
3. Whether the checkout is still needed, or PyPI would now do.

Not urgent — nothing regressed, this was always the state. It surfaced because
adding albumentations forced a full re-resolve, which is also how the appose
source came to be declared explicitly in that file; the comment there has the
detail.

---

## Stacked mode writes boxes.csv in a different format than sequence mode

**Status:** open — fix or deprecate, undecided.

Stacked mode is a *view* over the same images, so it should not write the
underlying project data differently. It does.

Same two boxes, same project, written by the two modes:

```
file_name,xstart,ystart,xend,yend,m3pos
cell_00176.png,388,967,1012,1475,        <- sequence mode
cell_00173.png,526,846,1497,1774,        <- sequence mode
cell_00176.tif,388,967,1012,1475,4       <- stacked mode
cell_00173.tif,526,846,1497,1774,1       <- stacked mode
```

Two divergences, not one:

1. **File name.** Stacked mode names the row after the `.tif` it built the
   stack from; sequence mode names it after the `.png` it loaded directly.
   The same image ends up in `boxes.csv` twice under two names, so a
   whole-project pass such as `crop_and_save_all_label_patches` treats it as
   two images and crops it twice.
2. **`m3pos`.** Stacked mode writes the image's index within the stack into a
   middle-position column. Sequence mode has no such axis and leaves the cell
   empty. `load_existing_boxes` (`image_data_model.py:1288`) assumes every row
   has a value once the header carries the column, so a mixed file raises
   `ValueError: could not convert string to float: ''`.

The second one is a crash and would need handling whichever way this goes; the
first is the actual design question.

**The two ways out.**

*Fix.* Stacked mode writes rows in the same shape sequence mode does — named
after the source image, with middle positions describing axes the image
genuinely has, not the stack's N. The N index is a property of the view and
belongs nowhere in `boxes.csv`. Stacked mode then keeps earning its place as a
test that the indexing works for general ND (`NYXC`) and not just `N` separate
`YXC`.

*Deprecate.* If sequence mode is fast enough for the datasets that matter,
stacked mode is a second code path carrying complex indexing for no user-facing
gain, and removing it deletes this problem along with a good deal else.

Undecided because the value of stacked mode is not really about this dataset —
it is about whether the ND indexing gets exercised anywhere. Decide that first.

Reproduce with the same images through both paths:

```sh
cd pixi/dev/editable
pixi run lab-sequence
pixi run lab-stacked
```

---

## Two StarDist segmenters, and duplicated model-map code

**Status:** open — deliberate, deferred until the skop one can train.

`StardistSkopSegmenter` carries its own copy of `BUILTIN_MODEL_MAP`,
`build_pretrained_model_map`, `get_custom_model_from_path` and
`get_model_axis_map` rather than sharing them with `StardistSegmenter`.
Around 80 lines of `os.listdir` plus `json.load` on `config.json`, duplicated
on purpose so the commit adding the skop segmenter does not also refactor the
working one.

The real question underneath is whether `StardistSkopSegmenter` eventually
*replaces* `StardistSegmenter`. It cannot yet — the direct one trains and the
skop one does not, and inference through skop needs `stardist2d_custom` in
scikit-ops before a user-trained model is reachable at all.

- If the skop one replaces it, the duplicate leaves with the old class and no
  refactor is needed.
- If both stay, the four move to a `StardistModelMap` mixin in `mixins/`,
  matching `TrainingBase`.

Decide once the skop segmenter can train. Until then the risk is a scan fix
landing in one copy and not the other.

## CUDA drops out silently, and everything falls back to CPU

**Status:** open — a workaround is known, the cause is not. Blocks a tutorial.

`nvidia-smi` reports the RTX 4070 healthy and idle while torch, inside the
appose environments, raises `CUDA initialization: CUDA unknown error ...
Setting the available devices to be zero`. Rebooting while plugged in restores
it; why it goes is unknown. Suspected trigger is closing the lid or running on
battery.

Nothing announces the fallback. Cellpose and the ops just run on CPU, so the
only symptom is wall-clock: on 2026-09-07 the `cellpose_mixed` notebook
appeared to hang, and it was CPSAM on CPU at `niter=2000` — not an environment
build, as first assumed.

That silence is the part that matters for a tutorial. A room full of people
watching a segmentation take fifteen minutes, with no message saying why, is a
worse failure than an error would be. Two separable pieces of work: find the
cause, and make the CPU fallback say so.

Not chased yet: whether suspend/resume drops the nvidia kernel modules,
whether `nvidia-persistenced` is running, and whether the same error appears
outside the appose environments at the same moment.

---

## Non-ASCII prints crash wherever stdout is cp1252

**Status:** open. Found 2026-11-23 in a minimal environment (napari 0.10 and
napari-ai-lab from pip, nothing else).

On Windows, a `print` of an emoji raises `UnicodeEncodeError` when stdout is a
redirected stream using the ANSI code page (cp1252): a pipe, a log file, some
IDEs and launchers. A real console is fine, since Python writes it as UTF-8.
The napari bundle runs `python.exe -m napari` in a hidden console, so a
bundle user probably never sees it.

Three of these ran while the plugin loads (the "not available" notes in
`Segmenters/GlobalSegmenters/__init__.py` and `apps/register_all.py`) and took
every widget down; they are ASCII now. About 85 more `print` calls in
`src/napari_ai_lab` still carry emoji or other non-ASCII characters. They run
later, from user actions, and would fail the action rather than the plugin.
Replacing them with ASCII, or moving to `logging`, closes it.

---

## No minimal-environment check; interactive_local_learning needs scikit-learn

**Status:** open.

Spec 0003 asks for a smoke test in a minimal environment, and the bundle
route makes it the configuration codeless users actually get. Done by hand on
2026-11-23 (napari 0.10.0 with PyQt5 and with PySide6, plus
`pip install napari-ai-lab` from the branch): all three widgets open, and
`SkopSegmenter` finds scikit-ops. Modules that fail to import there, all
off the plugin path:

- `Segmenters/GlobalSegmenters/MonaiUNetSegmenter*`: torch, expected; the
  lazy segmenter lookup turns them into `None`.
- `apps/interactive_local_learning`: imports `sklearn` at module level, which
  is not a declared dependency. Guard it per spec 0003, or declare it.

Turning that into CI (import every module, open every widget) is what would
stop a release breaking this again.

---

## Eight tests fail in pytorch_napari

**Status:** open — found 2026-10-16, the first suite run in this environment.

`pytest -m "not bioio"`: 8 failed, 44 passed, 11 skipped. The same 8 fail at
7002d10, before the detect-mode commit, so none is new.

- Missing from the environment: MONAI (`test_segment.py` ×2,
  `test_training.py::test_monai_training`) and CellCast
  (`test_cellcast_segmenter.py`). Install them, or skip when absent.
- Broken: the vendored `napari_bbox` `test_reader`, two
  `TestSimpleAugmenter` error checks in `test_augmenters.py`, and
  `test_nd_easy_segment_creates_prediction`.

---

## YOLO boxes show as class 0

**Status:** open

Detect mode shows every YOLO box as class 0. The YOLO detector now runs
scikit-ops' `yolo` op (it ran `jdll_yolo`, since retired, which dropped
classes), and `yolo` returns `Detections` with a class per box -- but
`SkopDetector` reads only `result.boxes` and `result.confidences`, and the
op does not return the model's id → name table (`results[0].names`), so even
with ids the boxes would read `22`, not `zebra`.

---

## A plain script using the runner does not exit

**Status:** open

A script that runs a detect op (then `jdll_yolo`) through `_get_runner()` finished its
detections and then hung until killed. The scikit-ops worker apparently
outlives the script. AI Lab itself is unaffected.
`pkill -f "share/appose/skop-"` clears leftovers.

---

## Box annotations silently skip a non-2D image

**Status:** open

`_save_box_annotations` and `_load_box_annotations` in `nd_ai_lab.py` do
nothing, and say nothing, when the image's box frame is not 2D. That is how
an RGB image opened without collapsing C lost its boxes; colour is now always
dropped, but a Z stack would still lose them without a word. At least print
that the boxes were not saved.

---

## Three of the four bee test sets point at folders that do not exist

**Status:** open — found while repointing `bees` at the i2k-2026 project.

`tests/test_images/` contains no bee or comb folder at all. Of the four
branches in `launch_nd_ai_lab.py` that name one, only `bees` resolves, and
only because it was repointed away from `tests/test_images/`:

| # | entry | path | |
|---|---|---|---|
| 17 | `bees` | `../i2k-2026/notebooks/data/bees` | exists |
| 18 | `bees on comb` | `tests/test_images/bees on comb` | missing |
| 19 | `bees on comb medium` | `tests/test_images/bees on comb medium` | missing |
| 20 | `bees on comb test` | `tests/test_images/bees on comb test` | missing |

Selecting 18, 19 or 20 fails at load, and nothing in the list says which of
the twenty entries are live: `tests/test_images/` is gitignored, so the list
is the only surviving record that the folders were ever there.

What "medium" held is not recoverable from the tree — the string occurs
nowhere but the list and its own branch. Either a downsample of the seven
combs that was never generated, or a folder from another machine.

Undecided whether to delete the three dead entries or regenerate the data.
Deleting loses the only trace of what was once there; keeping them means the
harness offers datasets that cannot load.

---

## Resolved

## Dev environment no longer solves

**Status:** done (2026-12-22): appose now comes from PyPI (`>=0.13,<0.14`); the `../appose-python` checkout is no longer used here.

- `pixi/dev/editable` installs appose from the `../appose-python` checkout: `0.12.1.dev0`, 44 commits behind origin, uncommitted changes in `src/appose/builder/`.
- oprunner `0.1.0.dev6` (2026-12-22) requires `appose>=0.13,<0.14`, so the solve fails. appose 0.13.0 is on PyPI.
- `pixi run --frozen` still runs the installed environment.

## Annotation layers do not record whether they are instance or semantic

**Status:** done (2026-12-16) by spec 0010 (tasks): a task's profile says what its labels are, so instance and semantic work live in separate tasks. *New...* inside one task can still add a layer of the other kind.

- Label tab *New...* (2026-12-03) adds a named annotation layer, e.g. "Semantic labels", beside "Labels (Persistent)".
- Nothing records what a layer holds. Instance labels (one number per cell) trained by MONAI become one class per cell: 50 cells, 50 classes, no error.
- Proposal: a kind per collection in `settings.json` (`instance` / `semantic`), asked for in *New...*.
- Then: the MONAI segmenter warns when training on an instance patch set, and Cellpose on a semantic one.

---

## Every profile shows every annotation layer

**Status:** done (2026-12-16) by spec 0010 (tasks): each task has its own `annotations/`, so it shows only its own layers.

- One project, several kinds of labels: 20 layers in the combo and the layer list is too many.
- Proposal: a profile shows only its kind: `2d-semantic` the semantic layers, `2d-instance` the instance ones. Others stay on disk, untouched.
- Patch sets on the Train tab filtered the same way.

---

## Not on napari hub: hidden, and blocked on scikit-ops reaching PyPI

**Status:** done (2026-11-23, for 0.1.0a9): `visibility: public`, and `scikit-ops>=0.1.0.dev3` is a declared dependency, so a plain
`pip install napari-ai-lab` (the hub, the plugin manager) gets the model route. scikit-ops 0.1.0.dev3 reached PyPI on 2026-11-19.

`napari.yaml` has `visibility: hidden` (from the template, since the initial
commit), and npe2api skips any manifest that is not public — that, not the
alpha versions, is why the hub has no page. Flipping it is one line plus a
release. But the hub installs with plain `pip install napari-ai-lab`, and
PyPI rejects git-URL dependencies, so scikit-ops (with opspec, ophelper and
oprunner) must be published to PyPI first.

---

## scikit-ops is a copy, not an editable install, in pytorch_napari

**Status:** done — the environment no longer depends on skop-napari.

Both declarations said `editable = true`; uv drops that flag when applying a
path dependency's sources transitively, so the transitive one arrived
non-editable and collided with the direct one. Declaring it in only one place
was the fix, and the choice of place was made for us: nothing in napari-ai-lab
has imported skop-napari since 7b36e20 removed the generated parameter form,
so it left the environment and took the second declaration with it.

The `pip install -e` workaround this item used to prescribe is gone with it,
and would not have worked on a rebuilt environment anyway: that environment
has no pip.

## Train does not warn when patches are older than the labels

**Status:** done (after 0.1.0a22). Augment records a fingerprint of the label crops in the patch set's `info.json`; Train asks before training if labels are unsaved or the crops changed since. Pixels, not file times: Save rewrites every crop.
