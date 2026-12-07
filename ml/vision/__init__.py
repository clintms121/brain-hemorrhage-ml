"""Computer vision: does a head CT slice show a hemorrhage?

From the project root:
    python -m ml.vision.train    # download the images, compare models, test, train and save

    from ml.vision import load_model, check_scan, overlay_image
"""

from .predict import check_scan, load_model, overlay_image
