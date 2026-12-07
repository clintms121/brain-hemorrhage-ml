"""Use the saved CT model on one image.

From the project root:
    from ml.vision import load_model, check_scan, overlay_image
    model = load_model()
    result = check_scan(model, "scan.png")
    result["probability"]           # chance this slice shows a hemorrhage, 0 to 1
    overlay_image(result["scan"])   # the cropped slice with what was measured drawn on it
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from ml.reporting import BLUE, ORANGE

from .features import FEATURE_NAMES, extract_features
from .preprocess import preprocess

MODEL_PATH = Path(__file__).resolve().parent / "vision_model.joblib"


def load_model(path=MODEL_PATH):
    """Load what train.py saved: the fitted model plus the facts the app shows about it."""
    if not path.exists():
        raise FileNotFoundError(
            f"No trained CT model at {path}. From the project root, run: python -m ml.vision.train"
        )
    return joblib.load(path)


def check_scan(model, source):
    """Preprocess one image and score it.

    `source` is a file path or a PIL image. Returns a dict with:
    - probability: chance the slice shows a hemorrhage, 0 to 1
    - bright_share: share of the brain covered by bright, blood-like regions
    - scan: every preprocessing stage, for overlay_image()

    Raises ValueError if the image doesn't look like a head CT slice.
    """
    scan = preprocess(source)
    features = extract_features(scan)
    row = pd.DataFrame([features], columns=FEATURE_NAMES)

    pipeline = model["pipeline"]
    hemorrhage_column = list(pipeline.classes_).index(1)
    probability = float(pipeline.predict_proba(row)[0, hemorrhage_column])

    return {
        "probability": probability,
        "bright_share": features["bright_share"],
        "scan": scan,
    }


def overlay_image(scan):
    """The cropped slice in gray, with the brain outlined in blue and bright regions tinted orange."""
    gray = np.clip(scan["gray"], 0, 255)
    rgb = np.stack([gray, gray, gray], axis=-1)

    bright = scan["bright"]
    rgb[bright] = 0.45 * rgb[bright] + 0.55 * np.array(hex_to_rgb(ORANGE))

    outline = scan["brain"] & ~ndimage.binary_erosion(scan["brain"], iterations=2)
    rgb[outline] = hex_to_rgb(BLUE)

    return Image.fromarray(rgb.astype(np.uint8))


def hex_to_rgb(color):
    """'#2a78d6' -> (42, 120, 214)"""
    color = color.lstrip("#")
    return (int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16))
