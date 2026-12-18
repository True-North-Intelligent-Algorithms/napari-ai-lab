"""Named sets of what ND AI Lab offers.

A profile narrows the app: which segmenters and augmenters register, and
which parts of the GUI are worth showing.  It never adds anything -- what a
profile allows still has to be registered and still has to suit the project.
Visibility is the intersection of the three, so a profile and a 2D project
cannot disagree about whether to show a 3D control.

Names are class names, matched case-insensitively, because the name a
segmenter registers under is not always its class name -- the registry lists
``MicroSamYoloSegmenter`` as "MicrosamYoloSegmenter" and
``StardistSkopSegmenter`` as "StarDist2D (scikit-ops)".

``None`` for a field means "everything available".  A tuple is an allow-list:
new segmenters do not appear in a curated profile until someone adds them,
which is the behaviour a teaching setup wants.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Environment variable consulted when no profile is passed explicitly.
ENV_VAR = "NAPARI_AI_LAB_PROFILE"

DEFAULT = "all"

#: Layer names for a profile without labels (show_labels=False). The words
#: are the ones the labels side uses: annotations are what you drew,
#: predictions what a model found.
BOX_ANNOTATIONS = "Box annotations"


def box_predictions_name(detector: str) -> str:
    """The layer holding *detector*'s boxes, e.g. "Box predictions (yolo)"."""
    return f"Box predictions ({detector})"


@dataclass(frozen=True)
class Profile:
    """One named configuration.  See the module docstring."""

    name: str
    description: str
    global_segmenters: tuple[str, ...] | None = None
    interactive_segmenters: tuple[str, ...] | None = None
    augmenters: tuple[str, ...] | None = None
    #: False hides the 3D box layer and its button, whatever the project is.
    show_3d: bool = True
    #: False keeps the 2D "Label box" layer out, for a 3D profile.
    show_label_box: bool = True
    #: False leaves the Shapes layer uncreated. Shape prompts go with it.
    show_shapes: bool = True
    #: False drops every labels layer -- annotations, working, predictions --
    #: for a project whose annotations are boxes. The Shapes layer becomes
    #: "Box annotations" and a detector's output "Box predictions (<name>)".
    show_labels: bool = True
    #: Optional GUI groups to keep, by key -- see FEATURES. None keeps all.
    features: tuple[str, ...] | None = None
    #: Segmenter axes to offer, e.g. 2D only. None offers all the image allows.
    axes: tuple[str, ...] | None = None

    def allows(self, cls, kind: str) -> bool:
        """Whether *cls* is in this profile's list for *kind*.

        *kind* is "global", "interactive" or "augmenter".  A missing class --
        None, because an optional dependency is absent -- is never allowed.
        """
        if cls is None:
            return False
        allowed = {
            "global": self.global_segmenters,
            "interactive": self.interactive_segmenters,
            "augmenter": self.augmenters,
        }[kind]
        if allowed is None:
            return True
        return cls.__name__.lower() in {n.lower() for n in allowed}

    def allows_feature(self, key: str) -> bool:
        """Whether the GUI group *key* belongs in this profile. See FEATURES."""
        return self.features is None or key in self.features


#: GUI groups a profile can drop, and what each covers. The label widget
#: owns the widgets; this is the vocabulary the two ends agree on.
FEATURES = {
    "interactive-layer": "Interactive Layer combo and Add Interactive-Label Layer",
    "label-preview": "Label preview combo and Show labels in 2nd Napari",
    "local-ml": "Local Machine Learning",
    "edit-masks": "Edit Masks",
    "copy-predictions": "Copy predictions to labels",
    "auto-increment": "Auto-increment label checkbox, on; off when dropped",
}


PROFILES: dict[str, Profile] = {
    "all": Profile(
        name="all",
        description="Everything that is installed.",
    ),
    "2d-instance": Profile(
        name="2d-instance",
        description=(
            "2D instance segmentation. Global segmenters are the scikit-ops "
            "ones, which run in their own environments, where a scikit-ops "
            "version exists; CellCast has none, so it runs in the host. "
            "SAM3D runs micro_sam in the host when it is installed there, and "
            "otherwise in scikit-ops' pytorch environment, whose worker keeps "
            "each image's embedding between clicks."
        ),
        global_segmenters=(
            "Cellpose4SkopSegmenter",
            "Cellpose3SkopSegmenter",
            "StardistSkopSegmenter",
            "MicroSamSkopSegmenter",
            "MicroSam2SkopSegmenter",
            "CellCastStardistSegmenter",
        ),
        interactive_segmenters=(
            "Otsu2D",
            "SAM3D",
        ),
        augmenters=(
            "SimpleAugmenter",
            "AlbumentationsAugmenter",
        ),
        show_3d=False,
        show_shapes=False,
        # None of the optional groups. "Active box size" is not among them --
        # it stays, because the box size is what tells you whether a box is
        # big enough for the patch size you mean to train at.
        features=("auto-increment",),
        axes=("YX", "YXC"),
    ),
    "2d-semantic": Profile(
        name="2d-semantic",
        description=(
            "2D semantic segmentation: every pixel gets a class. Label 1 "
            "for background, 2 and up for your classes, 0 for not labelled. "
            "The MONAI UNet runs in scikit-ops' pytorch environment. "
            "Spec 0009."
        ),
        global_segmenters=("MonaiUNetSkopSegmenter",),
        # Trying these (spec 0009); drop any that do not help.
        interactive_segmenters=(
            "Otsu2D",
            "RegionGrow",
            "FeatureRegionGrow",
            "SAM3D",
        ),
        augmenters=(
            "SimpleAugmenter",
            "AlbumentationsAugmenter",
        ),
        show_3d=False,
        show_shapes=False,
        features=(),
        axes=("YX", "YXC"),
    ),
    "3d-semantic": Profile(
        name="3d-semantic",
        description=(
            "3D semantic segmentation: draw 3D boxes, label inside them, "
            "train a 3D MONAI UNet on the crops. Label 1 for background, "
            "2 and up for your classes, 0 for not labelled. The UNet runs "
            "in scikit-ops' pytorch environment. Spec 0011."
        ),
        global_segmenters=("MonaiUNetSkopSegmenter",),
        interactive_segmenters=(
            "RegionGrow",
            "FeatureRegionGrow",
            "SAM3D",
            "Otsu3D",
        ),
        augmenters=(
            "AlbumentationsAugmenter",
            "SimpleAugmenter",
        ),
        show_3d=True,
        show_label_box=False,
        show_shapes=False,
        features=("interactive-layer", "label-preview", "copy-predictions"),
        axes=("ZYX", "ZYXC", "TZYX", "TZYXC"),
    ),
    "2d-detect": Profile(
        name="2d-detect",
        description=(
            "2D object detection, the YOLO kind. You draw boxes on the "
            "Shapes layer, and those boxes are the annotations -- not "
            "prompts, so no interactive segmenter is offered to turn them "
            "into masks. The global segmenter is the one that detects boxes. "
            "Its augmenter cuts random-zoom crops around a box layer's "
            "boxes, so small objects in big photos are big enough to learn "
            "from."
        ),
        # FastSAM first, so it is the one selected: it finds any object,
        # where a stock YOLO finds nothing that is not a COCO thing. YOLO
        # is the one that trains, on FastSAM's boxes corrected.
        global_segmenters=(
            "FastSamSkopDetector",
            "YoloSkopDetector",
            "ObjectAwareYoloSkopDetector",
            "MicroSamYoloSegmenter",
            # tnia-ops: photo-enhance's people and race-bib detectors.
            "TniaPeopleDetector",
            "TniaBibDetector",
        ),
        interactive_segmenters=(),
        augmenters=("YoloCropAugmenter",),
        show_3d=False,
        show_shapes=True,
        show_labels=False,
        features=(),
        axes=("YX", "YXC"),
    ),
}


def get_profile(profile: str | Profile | None = None) -> Profile:
    """Resolve *profile*, falling back to the environment, then to "all".

    Accepts a Profile so a caller can pass one that is not in PROFILES.
    """
    if isinstance(profile, Profile):
        return profile
    name = profile or os.environ.get(ENV_VAR) or DEFAULT
    try:
        return PROFILES[name]
    except KeyError:
        known = ", ".join(sorted(PROFILES))
        raise KeyError(
            f"Unknown profile {name!r}. Known profiles: {known}"
        ) from None


def list_profiles() -> list[str]:
    """Profile names, for a caller that wants to show the choices."""
    return sorted(PROFILES)
