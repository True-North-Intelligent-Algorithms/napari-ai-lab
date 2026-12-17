"""Train or validation, per Label box. Press v on the selected boxes to
switch; validation boxes' patches are held out of training."""

import numpy as np

FEATURE = "split_set"


def setup_split(layer, on_change=None) -> None:
    """New boxes are "train"; v switches the selected ones."""
    if FEATURE not in layer.features:
        _write(layer, ["train"] * len(layer.data))
    # Set as a whole: changing the returned table in place is not kept.
    layer.feature_defaults = {
        **layer.feature_defaults.iloc[0].to_dict(),
        FEATURE: "train",
    }

    @layer.bind_key("v", overwrite=True)
    def _toggle(layer):
        selected = list(layer.selected_data)
        if not selected:
            return
        values = list(box_splits(layer))
        for i in selected:
            values[i] = "train" if values[i] == "validation" else "validation"
        _write(layer, values)
        if on_change is not None:
            on_change()


def box_splits(layer) -> list[str]:
    """One "train" or "validation" per box, in layer order."""
    if FEATURE not in layer.features:
        return ["train"] * len(layer.data)
    values = [str(v) if v else "train" for v in layer.features[FEATURE]]
    return values + ["train"] * (len(layer.data) - len(values))


def set_splits(layer, first: int, splits: list[str]) -> None:
    """Set the split of boxes *first* onward, after loading them."""
    values = box_splits(layer)
    values[first : first + len(splits)] = splits
    _write(layer, values)


def _write(layer, values: list[str]) -> None:
    # Whole table set, so napari sees the change and redraws the text.
    table = layer.features.copy()
    table[FEATURE] = np.array(values, dtype=object)
    layer.features = table
    layer.refresh_text()
