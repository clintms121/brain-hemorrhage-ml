# CT hemorrhage detector: results

Written by `python -m ml.vision.train`. Re-running it rewrites this file.

## Data

- Dataset: Kaggle `felipekitamura/head-ct-hemorrhage` (public domain): 200 axial head CT slices, 100 with a hemorrhage and 100 without, each from a different person.
- Split: 160 training images and 40 test images, stratified, `random_state=42`.
  The test images were scored once, after the model was chosen.

## Evidence of image processing

![Processing steps](pipeline_steps.png)

Every image goes through the same steps (`ml/vision/preprocess.py`):

1. Read as grayscale; transparent pixels become black.
2. Find the skull: the very bright ring that encloses the largest area. Small gaps in the ring are closed first.
   For 17 of 200 images the ring stayed open, and the brain was taken as the head minus its outer band.
3. Crop to the skull and resize to 256 x 256, so the original image size can't be used as a clue.
4. Rescale brightness so typical brain tissue is 0 and bone is 1, so scans saved with different contrast can be compared.
5. Mark brain areas at 0.35 or above on that scale, in pieces of at least 0.2% of the brain. Fresh blood is brighter than brain tissue.

From each processed slice, `ml/vision/features.py` measures 28 numbers: how much of the brain is bright,
the size, brightness, shape and position of the largest bright region, how brightness is spread,
how different the two halves of the brain look, and edge sharpness.

## Model comparison (training images only)

5-fold cross-validation repeated 5 times (25 folds) on the 160 training images.
The candidate with the highest average validation AUC is chosen.

| model | can be chosen | validation AUC | AUC fold SD | validation accuracy | train accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|
| Guessing | no | 0.500 | 0.000 | 0.500 | 0.500 | 0.000 | 1.000 |
| Shortcut check: file size only | no | 0.773 | 0.094 | 0.666 | 0.686 | 0.667 | 0.665 |
| Plain pixels (32x32) + PCA + logistic | yes | 0.817 | 0.071 | 0.736 | 0.844 | 0.703 | 0.770 |
| Measurements + logistic regression | yes | 0.975 | 0.025 | 0.926 | 0.967 | 0.945 | 0.907 |
| Measurements + random forest | yes | 0.979 | 0.021 | 0.936 | 0.979 | 0.938 | 0.935 |

![Model comparison](model_comparison.png)

**Chosen: Measurements + random forest.**

## Shortcut check

The hemorrhage images in this dataset are larger files with more pixels than the normal ones,
probably because the two groups came from different web pages. A model that only sees the file's width,
height, size and transparency reaches a validation AUC of 0.773, well above guessing.
That's why every image is cropped to the skull and resized before anything is measured.

Within each group, the chosen model's answers barely follow image width (Spearman correlation,
out-of-fold: hemorrhage +0.12, normal -0.13).

## Test result (scored once)

| score | test value | 95% interval / counts |
|---|---|---|
| AUC | 0.993 | 0.972 to 1.000 |
| Accuracy (50% cut-off) | 0.925 | 0.850 to 1.000 |
| Sensitivity (hemorrhages found) | 0.900 | 18 of 20 |
| Specificity (normal called normal) | 0.950 | 19 of 20 |

With only 40 test images, each one is worth 2.5% of accuracy, so the intervals are wide.

![Test images](test_images.png)

## What the model relies on

Shuffling a measurement across the test images breaks its link to the label;
the more the test log loss rises, the more the model relied on it.
Related measurements can stand in for each other, so the groups are also shuffled together.

| group | measurements | log loss increase | SD |
|---|---|---|---|
| Brightness | 18 | 0.341 | 0.057 |
| Bright regions | 6 | 0.237 | 0.045 |
| Left-right symmetry | 2 | 0.045 | 0.012 |
| Slice size | 1 | 0.002 | 0.002 |
| Texture | 1 | 0.001 | 0.001 |

![Feature importance](feature_importance.png)

## Limits

- 200 images from web pages, not a clinical dataset. Images were chosen by the dataset author and many show large, obvious bleeds.
- One slice per person. A real scan has 30 or more slices; a small bleed can be missed on the slice shown.
- The preprocessing settings were chosen by looking at the masks for all 200 images, test images included
  (never by looking at model scores). That could make the test score slightly optimistic.
- Bright areas can also be bone at the skull base, calcifications, or the falx; the shape measurements
  help, but some normal slices still get high scores (see the test images).
- It answers hemorrhage yes/no only: no type, location label or volume.
- For learning only, not for clinical decisions.
