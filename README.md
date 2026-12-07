# Brain Hemorrhage ML

A machine learning project with two models and a desktop app that uses both:

1. **Outcome model (tabular data).** Given a patient's age, hemorrhage type and year, it estimates the chance of each of four outcomes: Recovered, Rehabilitation Required, Severe Disability or Fatal. It is a random forest trained on 5,000 patient records.
2. **CT hemorrhage detector (computer vision).** Given one axial head CT slice, it estimates the chance that the slice shows a hemorrhage. Each image is processed step by step (find the skull, crop, find the brain, normalize brightness, mark bright regions that could be blood). A random forest then works from 28 measurements of the result. It is trained on 200 labelled slices.

The app also calculates the published **ICH score** (Hemphill et al., 2001) for intracerebral hemorrhage, next to the model's estimate.

> **For learning only, not for clinical decisions.** The patient data is synthetic, and the CT images were collected from the web. Neither model has been validated on real patients.

## Contents

- [Quick start](#quick-start)
- [Setup](#setup)
- [Running the project](#running-the-project)
- [The desktop app](#the-desktop-app)
- [How it works](#how-it-works)
  - [Patient data pipeline](#1-patient-data-pipeline)
  - [Outcome model](#2-outcome-model)
  - [CT hemorrhage detector](#3-ct-hemorrhage-detector)
  - [ICH score](#4-ich-score)
- [How the models were tested](#how-the-models-were-tested)
- [Results](#results)
- [Project history](#project-history)
- [Using the code from Python](#using-the-code-from-python)
- [Project layout](#project-layout)
- [Data sources](#data-sources)
- [Limitations](#limitations)
- [Development notes](#development-notes)
- [References](#references)

## Quick start

From the project root:

```
pip install -r requirements.txt
python -m ml.outcome.train     # train the outcome model
python -m ml.vision.train      # train the CT model (downloads 24 MB of images the first time)
python -m ui.main              # open the desktop app
```

If both trained model files (`ml/outcome/outcome_model.joblib` and `ml/vision/vision_model.joblib`) are already present, you can skip the two training steps and open the app straight away.

## Setup

### Requirements

- **Python 3.14** (the version the project was tested with).
- The packages in `requirements.txt`: numpy, pandas, scipy, scikit-learn, matplotlib, pillow, joblib and kagglehub.
- **tkinter** for the desktop app. It comes with the standard Python installers for Windows and macOS. On Linux you may need to install it from your package manager (for example `sudo apt install python3-tk`).
- **Internet access** the first time you train the CT model. `kagglehub` downloads the images (about 24 MB) from Kaggle and keeps a copy in `~/.cache/kagglehub`. You do not need a Kaggle account.
- **Jupyter** (optional), only to open the notebook `ml/baseline_progress.ipynb`. Use `pip install notebook`, or the Jupyter extension in VS Code.

### Install

```
git clone https://github.com/clintms121/brain-hemorrhage-ml.git
cd brain-hemorrhage-ml

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

### Run from the project root

Modules import each other by package name (`data.cleaning`, `ml.outcome`, ...), so run them **from the project root with `python -m`**, as in the commands below. Running a file by its path (`python ml/outcome/train.py`) fails with an import error. The modules in `ml/outcome/` and `ml/vision/` use relative imports, so they only work with `python -m`. For the others, see [Development notes](#development-notes).

## Running the project

| Command | What it does | What it writes |
|---|---|---|
| `python -m data.cleaning` | Loads the raw patient CSV, runs the data quality checks, cleans and encodes it. Prints a quality report. | `data/processed/brain_hemorrhage_processed.csv` (5,000 rows x 36 columns) |
| `python -m ml.baseline.train` | Trains the Checkpoint 1 baseline (logistic regression on all 33 features) and prints its accuracy, macro F1, a per-outcome report and the confusion matrix. | Nothing |
| `python -m ml.outcome.train` | Compares outcome models with cross-validation, scores the chosen one once on the held-out test set, retrains it on all patients and saves it. | `ml/outcome/outcome_model.joblib`, and `output/outcome/` (report, tables, chart) |
| `python -m ml.vision.train` | Downloads and preprocesses the CT images, compares models with cross-validation, scores the chosen one once on the test set, retrains it on all images and saves it. | `ml/vision/vision_model.joblib`, and `output/vision/` (report, tables, figures) |
| `python -m ui.main` | Opens the desktop app. | Nothing |

Each training script prints its progress and results to the terminal and writes a full `report.md` with tables and figures to its `output/` folder. Re-running a script overwrites its report. All random splits use `random_state=42`, so re-running gives the same results.

### Files written to `output/`

**`output/outcome/`**

| File | Contents |
|---|---|
| `report.md` | Protocol, model comparison, the class-weight check, test result and limits |
| `model_comparison.csv` / `.png` | Cross-validation scores for every model, and a dot plot of each fold |
| `test_results.csv` | Test set scores for guessing, the baseline and the chosen model |
| `test_confusion_matrix.csv` | Actual vs. predicted outcome for the 1,000 test patients |

**`output/vision/`**

| File | Contents |
|---|---|
| `report.md` | Data, image processing, model comparison, shortcut check, test result and what the model relies on |
| `pipeline_steps.png` | Four example slices shown at each processing step |
| `model_comparison.csv` / `.png` | Cross-validation scores for every model, and a dot plot of each fold |
| `test_predictions.csv` | Every test image with its true label, predicted probability and whether the model was right |
| `test_images.png` | All 40 test images with the bright regions marked, and the wrong answers boxed |
| `feature_importance.csv` / `.png` | How much worse the model gets when each measurement is shuffled |

## The desktop app

`python -m ui.main` opens a window titled **Brain Hemorrhage Outcome Classifier** with three panels.

**1. Patient form**

- **Age** in whole years (0-120).
- **Year** is set automatically to the current year, capped at the latest year in the training data (2026).
- **Hemorrhage type**, one of: Epidural Hematoma, Intracerebral Hemorrhage (ICH), Intraventricular Hemorrhage, Subarachnoid Hemorrhage (SAH), Subdural Hematoma.
- **ICH score inputs** (optional). These only switch on when the type is Intracerebral Hemorrhage: Glasgow Coma Scale (3-15), bleed volume on CT in mL, whether blood has spread into the ventricles, and whether the bleed started in the brainstem or cerebellum. Fill in both GCS and volume, or leave both blank.

Press **Classify** (or Enter) to score the patient. **Clear** resets the form and both result panels.

**2. Results**

- **Risk of death**: the model's probability of the Fatal outcome, and how it compares with the average patient's risk (31%). The app warns you if the age is outside the range the model learned from (20-95).
- **Probability by outcome**: a bar for each of the four outcomes.
- **What moved the risk**: how much each input changed the risk of death, in percentage points, compared with a typical patient. Each input is swapped for a typical value on its own (median age 63, the mix of all hemorrhage types, or the median year), and the risk is measured again.
- **ICH score**: the total out of 6, the 30-day mortality from the original study, and the points behind it. For other hemorrhage types it shows "Not applicable".

**3. CT scan check** (optional, separate from the outcome estimate)

- **Choose CT image…** opens a PNG, JPG, BMP or TIFF of one axial head CT slice, shown in a brain window.
- The app shows the cropped slice with the brain outlined in blue and the bright, blood-like areas tinted orange.
- It reports the chance that the slice shows a hemorrhage ("Hemorrhage likely" at 50% or more, otherwise "No hemorrhage found") and how much of the brain on that slice is covered by bright regions.
- If the image does not look like a head CT (no head or brain found), or cannot be read, the panel shows the reason instead of a result.

If a model file is missing, the app still opens. The matching panel explains which training command to run, and the CT button is disabled until the CT model exists.

## How it works

### 1. Patient data pipeline

Code: `data/cleaning/`

The raw file `data/brain_hemorrhage_dataset.csv` has 5,000 patients and 10 columns:

| Column | Example |
|---|---|
| Patient ID | `BH-10000` |
| Age | `48` |
| Gender | `Male` / `Female` |
| Region | one of 8 world regions, e.g. `Eastern Europe` |
| Date, Year | `2004-01-25`, `2004` |
| Hemorrhage Type | one of 5 types, e.g. `Intracerebral Hemorrhage (ICH)` |
| Medical History (Risk Factors) | comma-separated list, e.g. `Hypertension, Alcohol Consumption` |
| Symptoms | comma-separated list, e.g. `Vision Loss, Nausea/Vomiting, Severe Headache` |
| Outcome | `Recovered`, `Rehabilitation Required`, `Severe Disability` or `Fatal` |

The pipeline (`run_pipeline()` in `process.py`) runs these steps:

1. **Load** the CSV as-is (`import_data.py`).
2. **Rename** columns to short snake_case names, e.g. `Patient ID` -> `patient_id` (`clean.py`).
3. **Check quality.** It counts missing values, duplicate rows, duplicate patient IDs, text with extra spaces, ages outside 0-120, and dates that are invalid or don't match the year. The raw data has none of these problems, so nothing is filled in, trimmed or removed. The check runs every time and stops the pipeline if a new version of the data has problems.
4. **Split list columns.** Risk factors and symptoms become Python lists.
5. **Encode as numbers** (`process.py`):
   - each risk factor and symptom gets its own 0/1 column (`risk_smoking`, `symptom_seizures`, ...)
   - gender, region and hemorrhage type are one-hot encoded
   - the outcome is coded 0 (Recovered) to 3 (Fatal), so a higher code means a worse outcome
   - age is left unscaled on purpose, so any scaler can be fitted on the training split only
6. **Save** the result to `data/processed/brain_hemorrhage_processed.csv`.

`split_features_target()` then returns 33 feature columns and the outcome. It leaves out the patient ID (no medical meaning) and the date (it repeats the year).

**What the data shows.** Outcomes: Fatal 30.9%, Rehabilitation Required 28.5%, Recovered 22.1%, Severe Disability 18.5%. Hemorrhage types: ICH 58.8%, SAH 16.0%, intraventricular 10.2%, subdural 9.7%, epidural 5.2%. Ages run from 20 to 95. The clearest pattern is hemorrhage type: 39% of ICH patients died, compared with 17-21% for each other type. Symptoms, risk factors, gender and region showed no link to the outcome.

`data/cleaning/print_helpers.py` has small helpers for exploring the data from Python (see [Using the code from Python](#using-the-code-from-python)).

### 2. Outcome model

Code: `ml/outcome/`

**Features (`features.py`).** The model uses only age, hemorrhage type and year, turned into 13 numbers:

| Feature | Count | Meaning |
|---|---|---|
| `age`, `year` | 2 | as recorded |
| `age_80_plus` | 1 | 1 if age is 80 or over (the ICH score's age cut-off) |
| `type_<name>` | 5 | 1 for the patient's hemorrhage type, 0 for the others |
| `age_x_<name>` | 5 | the patient's age in their own type's column, 0 in the others, so age can matter more for some types than others |

Leaving out symptoms, risk factors, gender and region scored better in cross-validation than using all 33 columns.

**Candidates (`train.py`).** Five models are scored with the same 5-fold cross-validation on the 4,000 training patients:

| Model | Can be chosen? |
|---|---|
| Guessing: predicts the training outcome mix for everyone | No (reference) |
| Checkpoint 1 baseline: logistic regression on all 33 features | No (reference) |
| Logistic regression on the 13 features | Yes |
| Random forest on the 13 features (300 trees, at least 50 patients per leaf) | Yes |
| The same forest with `class_weight="balanced"` | Yes |

The candidate with the highest average **validation balanced accuracy** is chosen. Balanced accuracy is the average recall across the four outcomes, so each outcome counts equally however common it is. Guessing scores 0.25. The plain random forest won. The requirement of at least 50 patients per leaf stops the trees from memorizing the training data.

**The class-weight check.** Balanced weights make the forest predict Severe Disability some of the time (recall 0.168 instead of 0). However, it loses more on Fatal (recall 0.674 instead of 0.873), so balanced accuracy drops. It also lowers the average predicted risk of death to 25% when the real rate is 31%. The app shows that risk as a number, so the weights are not used.

**The saved model.** After testing, the chosen model is retrained on all 5,000 patients. It is saved together with the facts the app displays: outcome names, average outcome rates, hemorrhage type shares, the typical patient (median age and year), the age and year ranges, and the test scores.

**Explanations (`predict.py`).** `explain_fatal_risk()` measures how much each input moves one patient's risk of death. It swaps each input for a typical value and predicts again. For hemorrhage type, "typical" means the average over all five types, weighted by how common each one is. Each input is changed on its own, so the changes don't add up exactly to the gap from the average.

### 3. CT hemorrhage detector

Code: `ml/vision/`

**Data (`dataset.py`).** The model uses 200 axial head CT slices saved as PNG files, 100 with a hemorrhage and 100 without, each from a different person. The only label is hemorrhage yes or no. There are no types, sizes or outlines.

**Image processing (`preprocess.py`).** Every image goes through the same five steps:

1. **Read as grayscale**, 0 (black) to 255 (white). Transparent pixels become black. Images over 1,024 pixels on their long side are shrunk first.
2. **Find the skull**: the very bright ring that encloses the largest area. Bone is anything above 75% of the way from typical tissue to the brightest pixels. If the ring has a gap (for example after surgery), increasingly large gaps are closed until it holds. If that still fails, the brain is taken as the head minus its 20-pixel outer band. This fallback was used for 17 of the 200 images.
3. **Crop** to the skull, pad to a square and resize to 256 x 256. In this dataset the hemorrhage images are larger files than the normal ones, so this step stops the model from using image size as a clue.
4. **Rescale brightness** so typical brain tissue is 0 and bone is 1. This lets scans saved with different contrast settings be compared.
5. **Mark bright regions**: brain pixels at 0.35 or above on that scale, in connected pieces at least 0.2% of the brain's area. On CT, fresh blood is brighter than brain tissue.

![Each CT slice, step by step](output/vision/pipeline_steps.png)

**Measurements (`features.py`).** From each processed slice the model measures 28 numbers, all inside the brain and on the brain brightness scale, so they don't depend on the image's size or contrast:

| Group | Count | Measures |
|---|---|---|
| Bright regions | 6 | share of the brain that is bright, number of regions, and the size, brightness, compactness and distance from center of the largest region |
| Brightness | 18 | 75th to 99th percentiles of brightness, spread, skew, very bright and dark shares, and a 10-bin histogram |
| Left-right symmetry | 2 | how different the brain looks from its mirror image, and how unevenly the bright area is split between the two sides |
| Texture | 1 | average edge sharpness inside the brain (Sobel filter) |
| Slice size | 1 | how much of the crop the brain fills |

Compactness separates a hemorrhage, which is usually one compact blob, from normal bright structures, which are small specks (calcifications) or long thin lines (the falx between the two halves of the brain).

**Candidates (`train.py`).** Five models are scored with 5-fold cross-validation repeated 5 times (25 folds) on the 160 training images:

| Model | Can be chosen? |
|---|---|
| Guessing | No (reference) |
| Shortcut check: logistic regression on the image file's width, height, size and transparency only | No (reference) |
| Plain pixels: the cropped slice shrunk to 32 x 32, PCA to 20 components, logistic regression | Yes |
| The 28 measurements + logistic regression | Yes |
| The 28 measurements + random forest (500 trees) | Yes |

The candidate with the highest average **validation AUC** wins. AUC is the chance that the model ranks a random hemorrhage slice above a random normal one: 0.5 is guessing and 1.0 is perfect. The random forest on the measurements won.

**Shortcut check.** The file-facts model reaches a validation AUC of 0.773 without looking at the brain at all. This means the two groups in the dataset were saved differently, probably because they came from different web pages. Cropping and resizing removes that clue from the inputs. As a further check, the chosen model's answers barely follow the original image width within each group (Spearman correlation +0.12 for hemorrhage, -0.13 for normal).

**What the model relies on.** On the test images, the training script shuffles one measurement at a time, then whole groups of related measurements, and records how much worse the model gets. Brightness and the bright-region measurements carry almost all of the weight. Symmetry adds a little, and texture and slice size add almost nothing. The single most important measurements are the size of the largest bright region, the share of the brain at 0.5-0.7 on the brightness scale, and the overall bright share.

### 4. ICH score

Code: `ml/outcome/ich_score.py`

The ICH score is a published bedside score for intracerebral hemorrhage. It uses details the patient dataset doesn't have (coma scale, bleed size and location), so it is not learned from this project's data. The app shows it next to the model's estimate as a clinical reference point.

| Finding | Points |
|---|---|
| Glasgow Coma Scale 3-4 / 5-12 / 13-15 | 2 / 1 / 0 |
| Bleed volume 30 mL or more | 1 |
| Blood in the ventricles | 1 |
| Bleed started in the brainstem or cerebellum | 1 |
| Age 80 or over | 1 |

| Total score | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 30-day mortality in the original study | 0% | 13% | 26% | 72% | 97% | 100% | 100%* |

\* Nobody in the study scored 6. Like a score of 5, it is usually listed as 100%.

## How the models were tested

Both training scripts follow the same protocol, designed so the test score is an honest estimate:

1. **Hold out a test set first.** 20% of the data is set aside before anything else: 1,000 patients and 40 images. The split keeps the same mix of labels in both parts (stratified, `random_state=42`).
2. **Choose the model with cross-validation on the training part only.** Every model gets the same folds. Scalers and PCA are inside each model's pipeline, so they are only fitted on each fold's training part.
3. **Score the chosen model once on the test set.** The test set is not used to compare or tune models.
4. **Report uncertainty.** 95% intervals come from resampling the test set with replacement 2,000 times (bootstrap).
5. **Retrain on all the data and save** the model for the app. The test numbers describe the model trained on the training part only.

Guessing and earlier models are scored the same way for reference, but cannot be chosen.

## Results

| Model | Test set | Main score | Guessing |
|---|---|---|---|
| Outcome (4 outcomes) | 1,000 patients | balanced accuracy **0.337** (95% CI 0.315-0.359); AUC for death **0.638** (0.604-0.672) | 0.25 / 0.50 |
| CT detector (yes/no) | 40 images | AUC **0.993** (0.972-1.000); accuracy **0.925**, 37 of 40 correct | 0.50 |

### Outcome model

Cross-validation on the 4,000 training patients:

| Model | Validation balanced acc. | Train balanced acc. | AUC for death |
|---|---|---|---|
| Guessing (outcome mix) | 0.250 | 0.250 | 0.500 |
| Baseline: logistic, 33 features | 0.317 | 0.335 | 0.644 |
| Logistic, 13 features | 0.331 | 0.338 | 0.665 |
| **Forest, 13 features (chosen)** | **0.340** | 0.354 | 0.668 |
| Forest, 13 features, balanced weights | 0.333 | 0.382 | 0.670 |

![Outcome model comparison](output/outcome/model_comparison.png)

Test set, 1,000 patients, scored once:

| Model | Balanced accuracy | Accuracy | AUC for death |
|---|---|---|---|
| Guessing (outcome mix) | 0.250 | 0.309 | 0.500 |
| Baseline: logistic, 33 features | 0.306 | 0.348 | 0.627 |
| **Forest, 13 features** | **0.337** | **0.389** | **0.638** |

The test score (0.337) is very close to the validation score (0.340), so the model did not overfit to the validation folds. Recall by outcome: Recovered 0.253, Rehabilitation Required 0.235, Severe Disability 0.000, Fatal 0.861. The model never predicts Severe Disability. It is the least common outcome (18.5%), and its rate barely changes with hemorrhage type (16-19% for every type), so it is never the most likely outcome for any patient.

Scores this close to guessing are expected. The dataset is synthetic, and only hemorrhage type, age and year carry any signal. The model is more useful for its probabilities, such as risk of death, than for its single best guess.

### CT hemorrhage detector

Cross-validation on the 160 training images (25 folds):

| Model | Validation AUC | Validation accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Guessing | 0.500 | 0.500 | 0.000 | 1.000 |
| Shortcut check: file size only | 0.773 | 0.666 | 0.667 | 0.665 |
| Plain pixels (32x32) + PCA + logistic | 0.817 | 0.736 | 0.703 | 0.770 |
| Measurements + logistic regression | 0.975 | 0.926 | 0.945 | 0.907 |
| **Measurements + random forest (chosen)** | **0.979** | **0.936** | 0.938 | 0.935 |

![CT model comparison](output/vision/model_comparison.png)

Test set, 40 images, scored once:

| Score | Value | 95% interval / counts |
|---|---|---|
| AUC | 0.993 | 0.972 to 1.000 |
| Accuracy (50% cut-off) | 0.925 | 0.850 to 1.000 |
| Sensitivity (hemorrhages found) | 0.900 | 18 of 20 |
| Specificity (normal slices called normal) | 0.950 | 19 of 20 |

The processing and measurement steps make the difference: the same images as plain pixels reach only 0.817 AUC. With 40 test images, each one is worth 2.5% of accuracy, so the intervals are wide. See [`output/vision/test_images.png`](output/vision/test_images.png) for every test image and the three the model got wrong.

The full reports are in [`output/outcome/report.md`](output/outcome/report.md) and [`output/vision/report.md`](output/vision/report.md).

## Project history

The project was built in checkpoints. The notebook `ml/baseline_progress.ipynb` records the first two.

**Checkpoint 1: data and baseline.** Load and inspect the data, build the cleaning pipeline, and train a baseline: logistic regression on all 33 features (`ml/baseline/`). On the 1,000 test patients:

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Always predict Fatal (`ml/baseline/dummy.py`) | 0.309 | 0.250 | 0.118 |
| Logistic regression baseline | 0.348 | 0.306 | 0.270 |

**Checkpoint 2: model development and selection.** Compare candidates with 5-fold cross-validation on the training patients:
- A random forest on all 33 features memorized the training data (train balanced accuracy 1.000, validation 0.309).
- A sweep of `min_samples_leaf` showed that requiring larger leaves closes that gap.
- Reducing the inputs to age, hemorrhage type and year (13 features) helped both logistic regression (0.317 -> 0.331) and the forest.
- A random forest with `min_samples_leaf=50` on the 13 features was selected (0.340). Whether balanced class weights would help was left open.

**Final.**
- `ml/outcome/train.py` repeats the Checkpoint 2 comparison as a script, settles the class-weight question (no), scores the test set once and saves the model.
- The CT detector (`ml/vision/`), the ICH score and the desktop app were added.

## Using the code from Python

Run these from the project root.

**Explore the patient data**

```python
from data.cleaning import run_pipeline, print_overview, print_where, print_counts, print_crosstab, print_patient

clean, processed = run_pipeline()          # cleaned data (lists kept) and the encoded table

print_overview(clean)                                       # shape, missing and unique counts per column
print_counts(clean, "symptoms")                             # how often each symptom appears
print_where(clean, "age >= 80", outcome="Fatal", n=5)       # filter with a query and/or column=value
print_crosstab(clean, "hemorrhage_type", "outcome", percent=True)
print_patient(clean, "BH-10042")
```

**Outcome model**

```python
from ml.outcome import load_model, predict_outcomes, explain_fatal_risk, ich_score

model = load_model()
patient = {"age": 72, "hemorrhage_type": "Subdural Hematoma", "year": 2026}

predict_outcomes(model, patient)     # {"Recovered": ..., "Rehabilitation Required": ..., "Severe Disability": ..., "Fatal": ...}
explain_fatal_risk(model, patient)   # [{"input": "Age", "detail": "72 vs. typical 63", "change": ...}, ...]

ich_score(gcs=9, volume_ml=35, intraventricular=True, infratentorial=False, age=82)
# {"score": 4, "mortality": 0.97, "points": [("GCS 9 (5-12)", 1), ...]}
```

**CT detector**

```python
from ml.vision import load_model, check_scan, overlay_image

model = load_model()
result = check_scan(model, "scan.png")   # a file path or a PIL image
result["probability"]                    # chance the slice shows a hemorrhage, 0 to 1
result["bright_share"]                   # share of the brain covered by bright regions
overlay_image(result["scan"]).save("overlay.png")
```

`check_scan()` raises `ValueError` if it cannot find a head or brain in the image.

## Project layout

```
brain-hemorrhage-ml/
├── data/
│   ├── brain_hemorrhage_dataset.csv     raw patient records (5,000 rows)
│   ├── processed/                       encoded table written by the pipeline
│   └── cleaning/
│       ├── __main__.py                  `python -m data.cleaning` runs the pipeline
│       ├── import_data.py               load the raw CSV; file paths
│       ├── clean.py                     rename columns, quality checks, split list columns
│       ├── process.py                   encode as numbers, save, split features and target
│       └── print_helpers.py             helpers for exploring the data
├── ml/
│   ├── baseline/                        Checkpoint 1: data split, dummy and logistic baseline
│   ├── outcome/
│   │   ├── features.py                  the 13 model inputs
│   │   ├── ich_score.py                 the published ICH score
│   │   ├── train.py                     compare, test, retrain and save
│   │   ├── predict.py                   load the model, predict, explain
│   │   └── outcome_model.joblib         the saved model (written by train.py)
│   ├── vision/
│   │   ├── dataset.py                   download the CT images, list labels, file facts
│   │   ├── preprocess.py                skull, crop, brain, brightness scale, bright regions
│   │   ├── features.py                  the 28 measurements, plus plain pixels for comparison
│   │   ├── figures.py                   processing steps, model comparison, test gallery, importance
│   │   ├── train.py                     compare, test, retrain and save
│   │   ├── predict.py                   load the model, check one image, draw the overlay
│   │   └── vision_model.joblib          the saved model (written by train.py)
│   ├── reporting.py                     shared chart colors, figure and Markdown table helpers
│   └── baseline_progress.ipynb          Checkpoints 1 and 2 notebook
├── ui/
│   └── main.py                          tkinter desktop app
├── src/
│   └── clint.py                         scratch script used during development
├── output/                              reports and figures written by the training scripts
│   ├── outcome/
│   └── vision/
├── .vscode/                             puts the project root on PYTHONPATH in VS Code
└── requirements.txt
```

## Data sources

**Patient records:** [`zkskhurram/brain-hemorrhage-synthetic-dataset-2014-2024`](https://www.kaggle.com/datasets/zkskhurram/brain-hemorrhage-synthetic-dataset-2014-2024) on Kaggle, saved as `data/brain_hemorrhage_dataset.csv`. The data is synthetic, as the dataset's title says. It is not real patient data.

**CT slices:** ["Head CT - hemorrhage"](https://www.kaggle.com/datasets/felipekitamura/head-ct-hemorrhage) by Felipe Kitamura on Kaggle (`felipekitamura/head-ct-hemorrhage`), public domain (CC0). The set has 200 slices, 100 with a hemorrhage and 100 without, each from a different person. The author collected them from Google Images, so they differ in size, contrast and labelling. The images are downloaded at training time and are not stored in this repository.

## Limitations

**Outcome model**
- The data is synthetic. Only hemorrhage type, age and year carry signal, so no model gets far above guessing, and the patterns may not match real patients.
- The early exploratory analysis looked at all 5,000 patients, test patients included. No model was fitted on the test patients, but those patterns informed the choice of the 13 features.
- The app's model is retrained on all 5,000 patients after testing, so it has seen every patient. The test numbers describe the version trained on 4,000.
- It never predicts Severe Disability as the single most likely outcome.

**CT detector**
- 200 images from the web is not a clinical dataset. The dataset author chose the images, and many show large, obvious bleeds.
- It looks at one slice per person. A real scan has 30 or more slices, so a small bleed can be missed on the slice shown.
- The preprocessing settings were tuned by looking at the masks for all 200 images, test images included, but never by looking at model scores. This could make the test score slightly optimistic.
- Bright areas can also be bone at the skull base, calcifications or the falx. The shape measurements help, but some normal slices still get high scores.
- It answers hemorrhage yes or no only: no type, location or volume.

**Both:** for learning only, not for clinical decisions.

## Development notes

- **VS Code.** `.vscode/settings.json` puts the project root on `PYTHONPATH` in VS Code terminals, and `.vscode/launch.json` does the same for F5 debugging. Files that use only absolute imports (`ui/main.py`, `src/clint.py`, `ml/baseline/*.py`) can then be run with the Run button or F5. The training and prediction modules in `ml/outcome/` and `ml/vision/` use relative imports, so run those with `python -m` from the project root.
- **Reproducibility.** Splits, folds, forests, PCA and bootstraps all use `random_state=42`. Re-running a training script gives the same numbers and overwrites its report.
- **File paths** are built from each module's own location, so the scripts work from any working directory as long as the imports resolve.
- **Charts** use matplotlib's `Figure` class directly instead of `pyplot`, so they save the same way from a script and display inline in the notebook. Colors are set in `ml/reporting.py`.
- **`src/clint.py`** is a scratch script used during development. It prints the Checkpoint 1 evidence (data quality checks, feature counts and the baseline table).

## References

- Hemphill JC, Bonovich DC, Besmertis L, Manley GT, Johnston SC. "The ICH Score: a simple, reliable grading scale for intracerebral hemorrhage." *Stroke.* 2001;32(4):891-897.
- Kitamura F. "Head CT - hemorrhage." Kaggle dataset, `felipekitamura/head-ct-hemorrhage`.
- "Brain Hemorrhage Synthetic Dataset 2014-2024." Kaggle dataset, `zkskhurram/brain-hemorrhage-synthetic-dataset-2014-2024`.
