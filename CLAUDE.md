# napari-ai-lab — notes for Claude

A collection of napari plugins and utilities for ND segmentation with Cellpose,
StarDist, SAM and friends. Generated from the napari-plugin-template (copier,
npe2), published on PyPI as `napari-ai-lab`.

App-shaped, where skop-napari is one generic panel driven by op signatures:
this repo is several purpose-built apps with their own UIs.

## Where this is heading

Ongoing iterations of ND AI Lab aim to **build on scikit-ops**, migrating code
there where that is the right home and deliberately not where it is not. The
split being aimed at:

- **scikit-ops** owns the deep-learning **ops** — training and inference
  wrapped so that many callers can consume them, of which this repo is one.
  An op that others would want belongs there, not here.
- **napari-ai-lab** owns **annotation, inference and training as widgets and
  workflows** that are friendly and enjoyable to use. The user experience is
  the product here, and it is not something an op signature can express.

So when adding something, ask which side of that line it falls on. A model
wrapper, a training loop, a pre/post-processing step with no UI in it: likely
scikit-ops. Anything about how a person draws, corrects, reviews or launches:
here. Some things are genuinely UI-shaped and should not be forced into an op
— avoiding that mistake matters as much as making the migration.

## Layout

```
src/napari_ai_lab/napari.yaml   npe2 manifest
src/napari_ai_lab/apps/         the apps: nd_ai_lab, easy_label, easy_segment,
                                easy_augment, edit_masks, interactive local
                                learning, launcher and dialogs
src/napari_ai_lab/Augmenters/   augmentation
src/napari_ai_lab/artifact_io/  saving and loading
src/napari_ai_lab/datasets/     dataset handling
src/napari_ai_lab/vendored/     vendored third-party code (napari_bbox)
src/launch_*.py                 top-level launchers, one per app
pixi/install/<flavour>/         user installs from PyPI: lite, microsam
pixi/dev/editable/              development: editable checkouts, tests, docs
docs/user/                      the website (mkdocs.yml points here)
docs/spec/, docs/dev/           specs and OPEN.md; developer notes
skills/napari-ai-lab/           Claude skill for users of AI Lab (see below)
notebooks/, experiments/, scripts/, temp_scripts/
```

## Writing style (docs, GUI text, comments, commit messages)

- Facts as short bullet points, not prose. Numbers where there are numbers.
- Headings name the thing: "Check the patches", not "What training sees".
- No framing sentences ("This page explains...", "What the tab holds..."), no
  abstract or polished phrasing.
- Comments and docstrings: two lines at most.
- The user writes longer explanations where needed. Instead of writing them,
  point out places that need more explanation.
- When editing the user's text, fix grammar, spelling and what is wrong. Keep
  their voice.

Bad:
> ## What the patches hold
> A closer look at what training will actually see, and why it matters.

Good:
> ## Check the patches
> - **Show Patches**: opens them in a second napari viewer
> - On disk: `patches/patches_axis_yxc/input0/` (images), `ground_truth0/` (labels)

## Open items

`docs/spec/OPEN.md` is the register of known-broken and undecided things — one
heading each, with a `**Status:**` of `open`, `decided: <what>`, or `done`.

- When asked **"what else to do"**, read it and report the items that are not
  `done`. It is the answer to that question; do not go hunting the codebase
  instead.
- When something turns up that is worth fixing but is not the task at hand,
  add a heading there rather than leaving it in the conversation.
- When one is resolved, move it to the *Resolved* section at the bottom with a
  line on what happened. Do not delete it.

Numbered specs in `docs/spec/` are the other half: designed work with a plan.
`OPEN.md` is for what does not have one yet.

## The skill

`skills/napari-ai-lab/` is a Claude skill, so people can use AI Lab by talking
to Claude.

- Add to it as things come up: a measured observation, a setting that works,
  a symptom and its cause. Each goes under a heading in `reference/<topic>.md`,
  with its numbers, the image and the AI Lab version.
- Organise it later. For now, collect.

## Commands

```sh
ai-lab FOLDER                       # current AI Lab: the folder's profile, else 2D Instance
ai-lab FOLDER --profile 2d-detect   # (same as python src/launch_project.py FOLDER)
python src/launch_nd_ai_lab.py      # old developer harness: every legacy segmenter, hard-coded test sets
python src/launch_nd_ai_lab.py --stacked   # force stacked; --sequence forces sequence
pytest                              # dependency group is `testing`, not `dev`
pytest -m "not bioio"               # skip the slow bioio tests
cd pixi/dev/editable && pixi run test   # the suite, in the dev env
cd pixi/dev/editable && pixi run docs   # serve the docs site
```

Environments are pixi projects under `pixi/`: `install/lite` and
`install/microsam` are what users download, `dev/editable` is for work here.
Model stacks are not host environments; scikit-ops builds each on first use.
Kernels registered user-wide show up in every notebook picker on this machine.

## Facts worth not rediscovering

- Runtime dependencies are deliberately light — numpy, magicgui, qtpy,
  scikit-image — with `napari-ai-lab[all]` pulling `napari[all]`. The model
  stacks are not runtime dependencies.
- When a heavy dependency is missing, the code can fall back to running it
  through appose in a separate environment, and there is a dialog for choosing
  a remote environment (see the `remote_env_dialog` app module and recent
  history).
- The working tree is usually dirty: notebooks and `pixi/*/pixi.lock` pick up
  incidental changes. Do not sweep them into unrelated commits.
- `src/` holds both the package and loose launcher scripts, including some
  copies (`launch_nd_ai_lab copy.py`, `launch_temp.py`). Not all of it is live.

## Related repositories (siblings)

- `../scikit-ops` — ops plus the machinery that runs them in isolated
  environments; the appose approach here is the same idea, and the intended
  home for the deep-learning ops this repo builds on. See *Where this is
  heading* above.
- `../skop-napari` — the generic op panel for napari.
- `../tnia-python` — utilities; an
  [install rework](../tnia-python/docs/specs/0001-improve-installation.md) is pending.
