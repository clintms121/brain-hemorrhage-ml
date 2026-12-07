"""Turn a preprocessed CT slice into numbers a model can use.

Every feature is measured inside the brain, on the brain brightness scale
(0 = typical brain tissue, 1 = bone; see preprocess.py), so it doesn't
depend on the image's size or contrast settings. They fall into five groups:

- Bright regions: how much of the brain looks like blood, and the shape and
  position of the biggest such region. A hemorrhage is usually one compact
  blob; normal bright spots are small (calcifications) or long and thin
  (the falx between the two halves of the brain).
- Brightness: how bright the brightest parts of the brain are, and how the
  brain's pixels spread across the brightness scale.
- Symmetry: a healthy brain looks about the same on both sides; a
  hemorrhage usually sits on one side.
- Texture: how sharp the edges inside the brain are.
- Slice size: how much of the crop the brain fills (slices near the top of
  the head show less brain).
"""

import numpy as np
from PIL import Image
from scipy import ndimage, stats

from .preprocess import largest_piece

# Edges of the brightness bins, on the brain scale.
HISTOGRAM_EDGES = [-np.inf, -0.5, -0.25, -0.1, 0.1, 0.25, 0.35, 0.5, 0.7, 0.9, np.inf]
# Values are clipped to this range before comparing the two sides, so bone doesn't dominate.
CLIP_LOW, CLIP_HIGH = -1.0, 1.5
# Size of the small image used by the plain-pixels comparison model.
PIXEL_SIZE = 32


def histogram_names():
    """One name per brightness bin, e.g. share_level_0.5_to_0.7."""
    names = []
    for index in range(len(HISTOGRAM_EDGES) - 1):
        low = HISTOGRAM_EDGES[index]
        high = HISTOGRAM_EDGES[index + 1]
        if low == -np.inf:
            names.append(f"share_level_below_{high:g}")
        elif high == np.inf:
            names.append(f"share_level_above_{low:g}")
        else:
            names.append(f"share_level_{low:g}_to_{high:g}")
    return names


# Every measurement, in the four groups described at the top of this file (plus slice size).
FEATURE_GROUPS = {
    "Bright regions": [
        "bright_share",
        "region_count",
        "largest_region_share",
        "largest_region_level",
        "largest_region_compactness",
        "largest_region_distance",
    ],
    "Brightness": [
        "level_p75",
        "level_p90",
        "level_p95",
        "level_p99",
        "level_spread",
        "level_skew",
        "very_bright_share",
        "dark_share",
        *histogram_names(),
    ],
    "Left-right symmetry": ["asymmetry", "bright_asymmetry"],
    "Texture": ["edge_strength"],
    "Slice size": ["brain_share"],
}

FEATURE_NAMES = []
for group_features in FEATURE_GROUPS.values():
    FEATURE_NAMES.extend(group_features)


def extract_features(scan):
    """Return {feature name: value} for one preprocessed scan (the dict from preprocess())."""
    brain = scan["brain"]
    level = scan["level"]
    bright = scan["bright"]
    brain_pixels = brain.sum()
    brain_values = level[brain]

    features = {}
    features.update(bright_region_features(bright, brain, level, brain_pixels))
    features.update(brightness_features(brain_values))
    features.update(symmetry_features(level, brain, bright, brain_pixels))
    features["edge_strength"] = edge_strength(level, brain)
    features["brain_share"] = brain_pixels / brain.size

    ordered = {}
    for name in FEATURE_NAMES:
        ordered[name] = float(features[name])
    return ordered


def bright_region_features(bright, brain, level, brain_pixels):
    regions, count = ndimage.label(bright)
    features = {
        "bright_share": bright.sum() / brain_pixels,
        "region_count": count,
    }

    if count == 0:
        # No bright region: zero size, and placed at the brain's edge, the least blood-like spot.
        features["largest_region_share"] = 0.0
        features["largest_region_level"] = 0.0
        features["largest_region_compactness"] = 0.0
        features["largest_region_distance"] = 1.0
        return features

    largest = largest_piece(bright)
    features["largest_region_share"] = largest.sum() / brain_pixels
    features["largest_region_level"] = level[largest].mean()
    features["largest_region_compactness"] = compactness(largest)
    features["largest_region_distance"] = distance_from_center(largest, brain)
    return features


def compactness(region):
    """Area divided by the area of the smallest upright box around it.

    About 0.6-0.8 for a round blob, much lower for a thin line or curve.
    """
    rows = np.flatnonzero(region.any(axis=1))
    columns = np.flatnonzero(region.any(axis=0))
    box_area = (rows[-1] - rows[0] + 1) * (columns[-1] - columns[0] + 1)
    return region.sum() / box_area


def distance_from_center(region, brain):
    """How far the region's center is from the brain's center: 0 = center, about 1 = edge."""
    region_center = np.array(ndimage.center_of_mass(region))
    brain_center = np.array(ndimage.center_of_mass(brain))
    brain_radius = np.sqrt(brain.sum() / np.pi)
    return np.linalg.norm(region_center - brain_center) / brain_radius


def brightness_features(brain_values):
    p25, p75, p90, p95, p99 = np.percentile(brain_values, [25, 75, 90, 95, 99])
    features = {
        "level_p75": p75,
        "level_p90": p90,
        "level_p95": p95,
        "level_p99": p99,
        "level_spread": p75 - p25,
        "level_skew": stats.skew(np.clip(brain_values, CLIP_LOW, CLIP_HIGH)),
        "very_bright_share": (brain_values >= 0.8).mean(),
        "dark_share": (brain_values <= -0.5).mean(),
    }

    counts, _ = np.histogram(brain_values, bins=HISTOGRAM_EDGES)
    shares = counts / len(brain_values)
    for name, share in zip(histogram_names(), shares):
        features[name] = share
    return features


def symmetry_features(level, brain, bright, brain_pixels):
    """Compare the brain with its mirror image, flipped around the brain's center line."""
    center_column = int(round(ndimage.center_of_mass(brain)[1]))
    width = brain.shape[1]

    # Shift so the brain's center line is the middle of the image, then flip left to right.
    shift = width // 2 - center_column
    centered_level = np.roll(np.clip(level, CLIP_LOW, CLIP_HIGH), shift, axis=1)
    centered_brain = np.roll(brain, shift, axis=1)
    mirrored_level = centered_level[:, ::-1]
    mirrored_brain = centered_brain[:, ::-1]

    both = centered_brain & mirrored_brain
    if both.any():
        asymmetry = np.abs(centered_level - mirrored_level)[both].mean()
    else:
        asymmetry = 0.0

    left_bright = bright[:, :center_column].sum()
    right_bright = bright[:, center_column:].sum()
    return {
        "asymmetry": asymmetry,
        "bright_asymmetry": abs(left_bright - right_bright) / brain_pixels,
    }


def edge_strength(level, brain):
    """Average edge sharpness inside the brain (Sobel filter), away from the skull."""
    clipped = np.clip(level, CLIP_LOW, CLIP_HIGH)
    gradient = np.hypot(ndimage.sobel(clipped, axis=0), ndimage.sobel(clipped, axis=1))
    inner = ndimage.binary_erosion(brain, iterations=4)
    if not inner.any():
        inner = brain
    return gradient[inner].mean()


def pixel_features(scan):
    """The cropped slice shrunk to 32 x 32, as 1,024 numbers from 0 to 1.

    For the comparison model that learns from plain pixels instead of the
    measurements above.
    """
    small = Image.fromarray(scan["gray"].astype(np.float32)).resize((PIXEL_SIZE, PIXEL_SIZE), Image.Resampling.BILINEAR)
    return (np.asarray(small, dtype=np.float64) / 255.0).ravel()
