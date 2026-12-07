"""Find the brain on a head CT slice and mark the bright areas that could be blood.

Every image goes through the same steps:
1. Read it as grayscale, from 0 (black) to 255 (white).
2. Find the skull: the very bright ring that encloses the most area.
   The brain is everything inside it. If the ring has a gap (for example
   after surgery), small gaps are closed first; if that fails, the brain is
   taken as the head minus its outer band.
3. Crop to the skull and resize it to 256 x 256, so the original image size
   (which differs between the hemorrhage and normal images in the dataset)
   can't be used as a clue.
4. Put the brain on a common brightness scale. 0 is typical brain tissue and
   1 is as bright as bone, so scans saved with different contrast settings
   can be compared.
5. Mark bright areas: brain pixels well above typical tissue. On CT, fresh
   blood is brighter than brain tissue.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

SIZE = 256
# Bigger images are shrunk to this many pixels on their long side first, to keep processing fast.
MAX_INPUT_SIZE = 1024

# A pixel belongs to the head if it's brighter than this share of the image's bright level.
HEAD_LEVEL = 0.12
# Bone is looked for above this point between typical tissue (0) and the brightest pixels (1).
BONE_POINT = 0.75
# Gaps in the skull ring are closed with these widths, as a share of the image size, until one works.
GAP_SIZES = [0.0, 0.01, 0.02, 0.04]
# The skull must enclose at least this share of the image to count as found.
MIN_INSIDE_SHARE = 0.05
# Fallback only: the outer band of the head where the skull is looked for, in pixels of the crop.
RIM_WIDTH = 20
# Brain pixels at least this bright on the brain scale (0 = typical tissue, 1 = bone) can be blood.
BLOOD_LEVEL = 0.35
# Bright spots smaller than this share of the brain are ignored (calcifications, noise).
MIN_REGION_SHARE = 0.002


def read_grayscale(source):
    """Read an image file (or a PIL image) as a grayscale array of 0-255 values.

    Transparent pixels are treated as black, the same as the scan background.
    Images over MAX_INPUT_SIZE pixels on their long side are shrunk first.
    """
    if isinstance(source, Image.Image):
        image = source
    else:
        image = Image.open(source)

    long_side = max(image.size)
    if long_side > MAX_INPUT_SIZE:
        scale = MAX_INPUT_SIZE / long_side
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.BILINEAR)

    has_transparency = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    if has_transparency:
        image = image.convert("RGBA")
        black = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(black, image)

    return np.asarray(image.convert("L"), dtype=np.float64)


def preprocess(source):
    """Run every step on one image and return a dict with each stage.

    Keys:
    - gray: the cropped slice, 256 x 256, values 0-255
    - skull, brain, bright: True/False masks of the same size
    - level: brightness on the brain scale (0 = typical brain, 1 = bone)
    - brain_level, bone_level: the gray values used for that scale
    - skull_found: False if the fallback (head minus outer band) was used
    - original_size: (width, height) of the image before cropping

    Raises ValueError if no head can be found.
    """
    gray = read_grayscale(source)
    original_size = (gray.shape[1], gray.shape[0])

    skull, inside = find_skull(gray)
    skull_found = skull is not None
    if skull_found:
        box = bounding_box(ndimage.binary_fill_holes(skull), margin=0.03)
        gray, skull, inside = crop_to_square(box, gray, skull, inside)
    else:
        head = find_head(gray)
        gray, head = crop_to_square(bounding_box(head, margin=0.0), gray, head)
        skull, inside = skull_from_head(gray, head)

    # Step in from the skull a little, where bone and brain blur together.
    brain = largest_piece(ndimage.binary_erosion(inside, iterations=3))
    if brain.sum() < 0.05 * brain.size:
        raise ValueError("Couldn't find the brain inside the skull in this image.")

    level, brain_level, bone_level = brain_scale(gray, brain, skull)
    bright = find_bright_regions(level, brain)

    return {
        "gray": gray,
        "skull": skull,
        "brain": brain,
        "bright": bright,
        "level": level,
        "brain_level": brain_level,
        "bone_level": bone_level,
        "skull_found": skull_found,
        "original_size": original_size,
    }


def bone_threshold(gray):
    """A gray value between typical tissue and bone."""
    bright_level = np.percentile(gray, 99.5)
    if bright_level <= 0:
        raise ValueError("The image is completely black.")
    foreground = gray > HEAD_LEVEL * bright_level
    tissue_level = np.median(gray[foreground])
    return tissue_level + BONE_POINT * (bright_level - tissue_level)


def find_skull(gray):
    """Return (skull, inside) masks, or (None, None) if no closed skull ring is found.

    The skull is the very bright ring around the largest enclosed area. A
    bright blob inside the brain doesn't touch that ring, so it isn't counted
    as skull and stays part of the brain.
    """
    very_bright = gray >= bone_threshold(gray)
    image_size = max(gray.shape)

    for gap_share in GAP_SIZES:
        gap = int(round(gap_share * image_size))
        if gap > 0:
            candidate = ndimage.binary_closing(very_bright, iterations=gap)
        else:
            candidate = very_bright

        region = largest_piece(ndimage.binary_fill_holes(candidate))
        outline = region & ~ndimage.binary_erosion(region)
        pieces, count = ndimage.label(candidate & region)

        ring = np.zeros_like(region)
        for piece in np.unique(pieces[outline]):
            if piece > 0:
                ring |= pieces == piece

        inside = ndimage.binary_fill_holes(ring) & ~ring
        if inside.sum() >= MIN_INSIDE_SHARE * gray.size:
            return ring, inside

    return None, None


def find_head(gray):
    """Fallback: the largest piece clearly brighter than the background, holes filled."""
    bright_level = np.percentile(gray, 99)
    if bright_level <= 0:
        raise ValueError("The image is completely black.")

    mask = gray > HEAD_LEVEL * bright_level
    # Opening cuts thin lines like rulers and letters away from the head.
    mask = ndimage.binary_opening(mask, iterations=2)
    head = ndimage.binary_fill_holes(largest_piece(mask))

    if head.mean() < 0.05:
        raise ValueError("Couldn't find a head in this image. Is it an axial head CT slice?")
    return head


def skull_from_head(gray, head):
    """Fallback: the skull is every very bright piece in the head's outer band; the brain is inside that band."""
    inner = ndimage.binary_erosion(head, iterations=RIM_WIDTH)
    rim = head & ~inner
    very_bright = head & (gray >= bone_threshold(gray))

    pieces, count = ndimage.label(very_bright)
    skull = np.zeros_like(head)
    for piece in np.unique(pieces[rim]):
        if piece > 0:
            skull |= pieces == piece
    return skull, inner & ~skull


def bounding_box(mask, margin):
    """(top, bottom, left, right) around the True pixels, widened by `margin` of its size."""
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    top, bottom = rows[0], rows[-1] + 1
    left, right = columns[0], columns[-1] + 1

    extra = int(round(margin * max(bottom - top, right - left)))
    top = max(top - extra, 0)
    left = max(left - extra, 0)
    bottom = min(bottom + extra, mask.shape[0])
    right = min(right + extra, mask.shape[1])
    return top, bottom, left, right


def crop_to_square(box, gray, *masks):
    """Crop the image and masks to `box`, pad to a square, and resize to SIZE x SIZE.

    Returns the resized gray image followed by each resized mask.
    """
    top, bottom, left, right = box
    height = bottom - top
    width = right - left
    side = max(height, width)
    pad_top = (side - height) // 2
    pad_left = (side - width) // 2

    square = np.zeros((side, side))
    square[pad_top:pad_top + height, pad_left:pad_left + width] = gray[top:bottom, left:right]
    resized_gray = Image.fromarray(square.astype(np.float32)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    results = [np.asarray(resized_gray, dtype=np.float64)]

    for mask in masks:
        square_mask = np.zeros((side, side), dtype=np.uint8)
        square_mask[pad_top:pad_top + height, pad_left:pad_left + width] = mask[top:bottom, left:right] * 255
        resized_mask = Image.fromarray(square_mask).resize((SIZE, SIZE), Image.Resampling.NEAREST)
        results.append(np.asarray(resized_mask) > 0)

    return results


def brain_scale(gray, brain, skull):
    """Rescale brightness so typical brain tissue is 0 and bone is 1.

    Returns (level, brain_level, bone_level). The same blood looks brighter or
    darker depending on how the scan was saved, but its place between brain
    and bone stays about the same.
    """
    brain_level = np.median(gray[brain])
    if skull.any():
        bone_level = np.median(gray[skull])
    else:
        bone_level = np.percentile(gray[brain], 99.5)
    # Guard against flat images where bone and brain look the same.
    gap = max(bone_level - brain_level, 10.0)
    level = (gray - brain_level) / gap
    return level, brain_level, bone_level


def find_bright_regions(level, brain):
    """Brain pixels bright enough to be blood, as connected regions, small specks removed."""
    candidate = brain & (level >= BLOOD_LEVEL)
    # Opening removes single bright pixels and thin bright edges.
    candidate = ndimage.binary_opening(candidate, iterations=1)

    min_pixels = MIN_REGION_SHARE * brain.sum()
    regions, count = ndimage.label(candidate)
    bright = np.zeros_like(brain)
    for region in range(1, count + 1):
        region_mask = regions == region
        if region_mask.sum() >= min_pixels:
            bright |= region_mask
    return bright


def largest_piece(mask):
    """Keep only the largest connected piece of a True/False mask."""
    pieces, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, pieces, range(1, count + 1))
    biggest = int(np.argmax(sizes)) + 1
    return pieces == biggest
