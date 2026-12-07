"""The head CT images: download them and list each image with its label.

Dataset: "Head CT - hemorrhage" by Felipe Kitamura on Kaggle
(felipekitamura/head-ct-hemorrhage), public domain (CC0). 200 axial head CT
slices saved as PNG, 100 with a hemorrhage and 100 without, each from a
different person. It has no hemorrhage types, sizes or outlines, only
hemorrhage yes/no. The author collected the images from Google Images, so
they come from many sources and differ in size, contrast and labelling.

The first download needs internet. After that, kagglehub reuses its copy in
~/.cache/kagglehub.
"""

from pathlib import Path

import kagglehub
import pandas as pd
from PIL import Image

DATASET = "felipekitamura/head-ct-hemorrhage"


def download_dataset():
    """Return the folder holding labels.csv and head_ct/, downloading it the first time."""
    return Path(kagglehub.dataset_download(DATASET))


def load_labels(folder):
    """One row per image: id, path, hemorrhage (1 = yes, 0 = no)."""
    labels = pd.read_csv(folder / "labels.csv", skipinitialspace=True)
    image_folder = folder / "head_ct" / "head_ct"

    paths = []
    for image_id in labels["id"]:
        path = image_folder / f"{int(image_id):03d}.png"
        if not path.exists():
            raise FileNotFoundError(f"Missing image {path}")
        paths.append(path)

    labels["path"] = paths
    return labels[["id", "path", "hemorrhage"]]


def file_facts(path):
    """Facts about the image file itself, not what it shows.

    Used only to check for a shortcut: if a model can tell the two groups
    apart from these alone, the groups differ in how they were saved.
    """
    with Image.open(path) as image:
        width, height = image.size
        has_transparency = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info

    return {
        "width": width,
        "height": height,
        "file_kb": path.stat().st_size / 1024,
        "transparent": int(has_transparency),
    }
