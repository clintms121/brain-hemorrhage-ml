"""Shared helpers for the reports and charts the training scripts write to output/.

Charts use matplotlib's Figure class directly instead of pyplot, so they save
the same way from a script and display inline in a notebook.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"

# Chart colors. Blue, light blue and orange were checked for color-blind
# separation and contrast against the SURFACE background.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED_TEXT = "#52514e"
BLUE = "#2a78d6"
LIGHT_BLUE = "#86b6ef"
ORANGE = "#eb6834"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
FONT_SIZE = 9


def output_folder(name):
    """output/<name>/, created if needed."""
    folder = OUTPUT_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def new_figure(width, height):
    """A blank figure on the chart background, size in inches."""
    return Figure(figsize=(width, height), dpi=150, facecolor=SURFACE)


def style_axes(axes, grid_axis="x"):
    """Light grid behind the data, thin gray axis lines, muted tick labels."""
    axes.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=MUTED_TEXT, labelsize=FONT_SIZE, length=0)
    axes.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)


def add_title(figure, title, subtitle):
    """Left-aligned title with a muted one-line explanation underneath."""
    figure.text(0.01, 0.98, title, ha="left", va="top", fontsize=11, fontweight="bold", color=TEXT)
    figure.text(0.01, 0.93, subtitle, ha="left", va="top", fontsize=FONT_SIZE, color=MUTED_TEXT)


def fold_dot_plot(fold_scores, selected, title, subtitle, axis_label, guessing, limits):
    """One row per model: a light dot for each validation fold and a dark dot for the average.

    `fold_scores` maps model name to its fold scores, listed top to bottom.
    `selected` is the name marked "(selected)". A dashed line marks `guessing`.
    """
    names = list(fold_scores)
    figure = new_figure(8, 0.55 * len(names) + 1.4)
    add_title(figure, title, subtitle)
    axes = figure.add_axes([0.36, 0.14, 0.6, 0.68])
    style_axes(axes, grid_axis="x")
    rng = np.random.default_rng(0)

    for position, name in enumerate(names):
        y = len(names) - 1 - position
        scores = np.asarray(fold_scores[name])
        jitter = rng.uniform(-0.18, 0.18, len(scores))
        axes.scatter(scores, y + jitter, s=14, color=LIGHT_BLUE, edgecolor=SURFACE, linewidth=0.5, zorder=2)
        mean = scores.mean()
        axes.scatter([mean], [y], s=64, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        # The background box keeps the dashed guessing line from running through the label.
        axes.text(
            mean, y + 0.3, f"{mean:.3f}", ha="center", va="bottom", fontsize=FONT_SIZE, color=TEXT, zorder=4,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1},
        )

    labels = []
    for name in reversed(names):
        if name == selected:
            labels.append(f"{name}  (selected)")
        else:
            labels.append(name)
    axes.set_yticks(range(len(names)))
    axes.set_yticklabels(labels, fontsize=FONT_SIZE, color=TEXT)
    axes.set_ylim(-0.6, len(names) - 0.3)
    axes.set_xlim(limits)
    axes.axvline(guessing, color=MUTED_TEXT, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    axes.set_xlabel(axis_label, fontsize=FONT_SIZE, color=MUTED_TEXT)
    return figure


def save_figure(figure, path):
    figure.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    print(f"Saved {path}")


def markdown_table(frame, decimals=3):
    """A pandas DataFrame as a Markdown table, index included."""
    headers = [str(frame.index.name or "")]
    for column in frame.columns:
        headers.append(str(column))

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "---|" * len(headers))
    # itertuples keeps each column's own type, so whole-number columns stay whole numbers.
    for row in frame.itertuples(index=True, name=None):
        cells = [str(row[0])]
        for value in row[1:]:
            cells.append(format_cell(value, decimals))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_cell(value, decimals):
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)
