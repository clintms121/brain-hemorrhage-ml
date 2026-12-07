"""Figures that show the image processing and the model results (saved by train.py)."""

import numpy as np
from matplotlib.patches import Rectangle

from ml.reporting import (
    AXIS,
    BLUE,
    FONT_SIZE,
    LIGHT_BLUE,
    MUTED_TEXT,
    ORANGE,
    SURFACE,
    TEXT,
    add_title,
    fold_dot_plot,
    new_figure,
    style_axes,
)

from .predict import hex_to_rgb, overlay_image

STEP_TITLES = [
    "1. Original image",
    "2. Skull found, cropped",
    "3. Brain inside the skull",
    "4. Brightness scale",
    "5. Bright, blood-like regions",
]


def label_name(label):
    if label == 1:
        return "hemorrhage"
    return "normal"


def pipeline_steps_figure(examples):
    """One row per example image, one column per processing step.

    `examples` is a list of dicts with id, label, original (grayscale array)
    and scan (the dict from preprocess()).
    """
    rows = len(examples)
    figure = new_figure(11, 2.3 * rows + 0.7)
    add_title(
        figure,
        "Evidence of image processing: each CT slice, step by step",
        "Blue: the brain found inside the skull. Orange: brain areas bright enough to be blood. "
        "Step 4 shows brightness on the brain scale (black = typical brain or darker, white = bone).",
    )
    grid = figure.add_gridspec(rows, len(STEP_TITLES), top=0.86, bottom=0.02, left=0.08, right=0.99, wspace=0.05, hspace=0.12)

    for row, example in enumerate(examples):
        scan = example["scan"]
        panels = [
            np.clip(example["original"], 0, 255) / 255,
            skull_panel(scan),
            brain_panel(scan),
            np.clip(scan["level"], 0, 1) * scan["brain"],
            np.asarray(overlay_image(scan)) / 255,
        ]
        for column, image in enumerate(panels):
            axes = figure.add_subplot(grid[row, column])
            if image.ndim == 2:
                axes.imshow(image, cmap="gray", vmin=0, vmax=1)
            else:
                axes.imshow(image)
            axes.set_xticks([])
            axes.set_yticks([])
            for spine in axes.spines.values():
                spine.set_color(AXIS)
            if row == 0:
                axes.set_title(STEP_TITLES[column], fontsize=FONT_SIZE, color=TEXT, loc="left")
            if column == 0:
                axes.set_ylabel(
                    f"Image {example['id']}\n{label_name(example['label'])}", fontsize=FONT_SIZE, color=TEXT
                )
    return figure


def skull_panel(scan):
    """The cropped slice with the skull tinted light blue."""
    gray = np.clip(scan["gray"], 0, 255) / 255
    rgb = np.stack([gray, gray, gray], axis=-1)
    tint = np.array(hex_to_rgb(LIGHT_BLUE)) / 255
    rgb[scan["skull"]] = 0.4 * rgb[scan["skull"]] + 0.6 * tint
    return rgb


def brain_panel(scan):
    """The cropped slice with everything outside the brain dimmed."""
    gray = np.clip(scan["gray"], 0, 255) / 255
    dimmed = np.where(scan["brain"], gray, gray * 0.25)
    rgb = np.stack([dimmed, dimmed, dimmed], axis=-1)
    tint = np.array(hex_to_rgb(BLUE)) / 255
    rgb[scan["brain"]] = 0.85 * rgb[scan["brain"]] + 0.15 * tint
    return rgb


def model_comparison_figure(fold_scores, selected):
    """Validation AUC of each model: one light dot per fold, a dark dot for the mean."""
    return fold_dot_plot(
        fold_scores,
        selected,
        title="Validation AUC by model (training images only)",
        subtitle="Light dots: each of the 25 validation folds. Dark dot: the average. 0.5 is guessing, 1.0 is perfect.",
        axis_label="AUC",
        guessing=0.5,
        limits=(0.3, 1.02),
    )


def importance_figure(importances, top=12):
    """Horizontal bars: how much worse the test log loss gets when one measurement is shuffled.

    `importances` is a DataFrame indexed by feature name with mean and sd columns.
    """
    shown = importances.sort_values("mean", ascending=False).head(top).iloc[::-1]
    figure = new_figure(8, 0.32 * len(shown) + 1.4)
    add_title(
        figure,
        "Which measurements the selected model relies on",
        "Increase in test log loss when one measurement is shuffled across the 40 test images "
        "(30 shuffles, line = ±1 SD). Longer bar = relied on more.",
    )
    axes = figure.add_axes([0.32, 0.1, 0.62, 0.7])
    style_axes(axes, grid_axis="x")

    positions = np.arange(len(shown))
    axes.barh(positions, shown["mean"], height=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2)
    axes.errorbar(shown["mean"], positions, xerr=shown["sd"], fmt="none", ecolor=MUTED_TEXT, elinewidth=1, capsize=0)
    axes.set_yticks(positions)
    axes.set_yticklabels(shown.index, fontsize=FONT_SIZE, color=TEXT)
    axes.axvline(0, color=AXIS, linewidth=1)
    axes.set_xlabel("Increase in log loss (lower log loss is better)", fontsize=FONT_SIZE, color=MUTED_TEXT)
    return figure


def test_gallery_figure(examples, columns=8):
    """Every test image with what the model measured and its answer; wrong answers are boxed and marked.

    `examples` is a list of dicts with id, label, probability and scan.
    """
    rows = int(np.ceil(len(examples) / columns))
    figure = new_figure(1.45 * columns, 1.75 * rows + 0.7)
    wrong_count = 0
    for example in examples:
        if (example["probability"] >= 0.5) != (example["label"] == 1):
            wrong_count += 1
    add_title(
        figure,
        f"All {len(examples)} test images: true label and the model's chance of hemorrhage",
        f"Orange tint: bright, blood-like regions. Boxed and marked WRONG: the {wrong_count} images the model got wrong at a 50% cut-off.",
    )
    grid = figure.add_gridspec(rows, columns, top=0.88, bottom=0.01, left=0.01, right=0.99, wspace=0.06, hspace=0.32)

    for index, example in enumerate(examples):
        axes = figure.add_subplot(grid[index // columns, index % columns])
        axes.imshow(overlay_image(example["scan"]))
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(False)

        predicted = example["probability"] >= 0.5
        correct = predicted == (example["label"] == 1)
        caption = f"{label_name(example['label'])} · {example['probability']:.0%}"
        weight = "normal"
        if not correct:
            caption = "WRONG\n" + caption
            weight = "bold"
            axes.add_patch(Rectangle((1, 1), 253, 253, fill=False, edgecolor=ORANGE, linewidth=2.5))
        axes.set_title(caption, fontsize=7.5, color=TEXT, pad=3, fontweight=weight)
    return figure
