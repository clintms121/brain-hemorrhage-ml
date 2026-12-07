"""Train the CT hemorrhage detector, check it, and save it.

From the project root:
    python -m ml.vision.train

Steps:
1. Download the 200 labelled CT slices (first run only) and preprocess each one.
2. Set aside 40 images (20%) as the test set. They aren't used until step 4.
3. Compare models on the other 160 images with 5-fold cross-validation,
   repeated 5 times (25 folds). The model with the highest average
   validation AUC is chosen. Two reference points are scored the same way
   but can't be chosen: guessing, and a shortcut check that only sees the
   image file's size.
4. Score the chosen model once on the 40 test images.
5. Train it on all 200 images and save it to ml/vision/vision_model.joblib for the app.

Reports and figures go to output/vision/.
"""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, make_scorer, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.reporting import markdown_table, output_folder, save_figure

from .dataset import DATASET, download_dataset, file_facts, load_labels
from .features import FEATURE_GROUPS, FEATURE_NAMES, PIXEL_SIZE, extract_features, pixel_features
from .figures import importance_figure, model_comparison_figure, pipeline_steps_figure, test_gallery_figure
from .predict import MODEL_PATH
from .preprocess import preprocess, read_grayscale

TEST_SHARE = 0.2
RANDOM_STATE = 42
FOLDS = 5
REPEATS = 5
BOOTSTRAP_ROUNDS = 2000
SHUFFLES = 30
# Shown step by step in output/vision/pipeline_steps.png: two hemorrhages, two normal slices,
# all from the training images.
EVIDENCE_IDS = [1, 58, 122, 135]

SCORING = {
    "AUC": "roc_auc",
    "accuracy": "accuracy",
    "sensitivity": "recall",  # share of hemorrhages found
    "specificity": make_scorer(recall_score, pos_label=0),  # share of normal slices called normal
}


def make_dummy():
    return DummyClassifier(strategy="prior")


def make_file_size_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def make_pixel_model():
    return make_pipeline(StandardScaler(), PCA(n_components=20, random_state=RANDOM_STATE), LogisticRegression(max_iter=5000))


def make_logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def make_forest():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)


# Listed in the order they're reported. Only candidates can be chosen.
MODELS = [
    {"name": "Guessing", "make": make_dummy, "inputs": "measurements", "candidate": False},
    {"name": "Shortcut check: file size only", "make": make_file_size_model, "inputs": "file", "candidate": False},
    {"name": f"Plain pixels ({PIXEL_SIZE}x{PIXEL_SIZE}) + PCA + logistic", "make": make_pixel_model, "inputs": "pixels", "candidate": True},
    {"name": "Measurements + logistic regression", "make": make_logistic, "inputs": "measurements", "candidate": True},
    {"name": "Measurements + random forest", "make": make_forest, "inputs": "measurements", "candidate": True},
]


def load_images():
    """Preprocess every image. Returns (labels, scans, inputs) where inputs holds three tables:
    measurements (from features.py), pixels, and file facts (for the shortcut check)."""
    folder = download_dataset()
    labels = load_labels(folder)
    print(f"Dataset {DATASET}: {len(labels)} images in {folder}")

    scans = []
    measurement_rows = []
    pixel_rows = []
    file_rows = []
    for path in labels["path"]:
        scan = preprocess(path)
        scans.append(scan)
        measurement_rows.append(extract_features(scan))
        pixel_rows.append(pixel_features(scan))
        file_rows.append(file_facts(path))

    inputs = {
        "measurements": pd.DataFrame(measurement_rows, columns=FEATURE_NAMES),
        "pixels": pd.DataFrame(np.array(pixel_rows)).add_prefix("pixel_"),
        "file": pd.DataFrame(file_rows),
    }

    fallback_count = 0
    for scan in scans:
        if not scan["skull_found"]:
            fallback_count += 1
    print(f"Preprocessed {len(scans)} images; the skull ring had a gap in {fallback_count}, so the fallback was used.")
    return labels, scans, inputs


def compare_models(inputs, y, train_index):
    """Cross-validate every model on the training images. Returns (summary table, fold AUCs by model)."""
    folds = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=RANDOM_STATE)
    summary_rows = []
    fold_aucs = {}

    for model in MODELS:
        X_train = inputs[model["inputs"]].iloc[train_index]
        scores = cross_validate(
            model["make"](), X_train, y[train_index], cv=folds, scoring=SCORING, return_train_score=True
        )
        fold_aucs[model["name"]] = scores["test_AUC"]
        if model["candidate"]:
            can_be_chosen = "yes"
        else:
            can_be_chosen = "no"
        summary_rows.append({
            "model": model["name"],
            "can be chosen": can_be_chosen,
            "validation AUC": scores["test_AUC"].mean(),
            "AUC fold SD": scores["test_AUC"].std(),
            "validation accuracy": scores["test_accuracy"].mean(),
            "train accuracy": scores["train_accuracy"].mean(),
            "sensitivity": scores["test_sensitivity"].mean(),
            "specificity": scores["test_specificity"].mean(),
        })

    summary = pd.DataFrame(summary_rows).set_index("model")
    return summary, fold_aucs


def choose_model(summary):
    """The candidate with the highest average validation AUC."""
    best = None
    for model in MODELS:
        if not model["candidate"]:
            continue
        if best is None or summary.loc[model["name"], "validation AUC"] > summary.loc[best["name"], "validation AUC"]:
            best = model
    return best


def test_scores(y_true, probability):
    """AUC, accuracy, sensitivity and specificity at a 50% cut-off, with confusion counts."""
    predicted = (probability >= 0.5).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "AUC": roc_auc_score(y_true, probability),
        "accuracy": accuracy_score(y_true, predicted),
        "sensitivity": true_positive / (true_positive + false_negative),
        "specificity": true_negative / (true_negative + false_positive),
        "hemorrhages found": f"{true_positive} of {true_positive + false_negative}",
        "normal slices called normal": f"{true_negative} of {true_negative + false_positive}",
    }


def bootstrap_interval(y_true, probability, metric):
    """95% interval for a test score: resample the test images with replacement 2,000 times."""
    rng = np.random.default_rng(RANDOM_STATE)
    values = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[sample])) < 2:
            continue
        values.append(metric(y_true[sample], probability[sample]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def accuracy_at_half(y_true, probability):
    return accuracy_score(y_true, (probability >= 0.5).astype(int))


def size_shortcut_check(chosen, inputs, y, train_index):
    """Does the chosen model's answer follow image width within each group?

    Uses out-of-fold predictions on the training images. A correlation near 0
    means the model isn't leaning on how big the original image was.
    """
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_train = inputs[chosen["inputs"]].iloc[train_index]
    probability = cross_val_predict(chosen["make"](), X_train, y[train_index], cv=folds, method="predict_proba")[:, 1]
    width = inputs["file"]["width"].to_numpy()[train_index]

    results = {}
    for label, name in [(1, "hemorrhage"), (0, "normal")]:
        in_group = y[train_index] == label
        correlation, _ = spearmanr(width[in_group], probability[in_group])
        results[name] = float(correlation)
    return results


def group_importance(model, X_test, y_test):
    """Shuffle each group of related measurements together and see how much worse the test log loss gets.

    Related measurements (like the bright share and the brightness bins) can
    stand in for each other, so shuffling one at a time understates them.
    Shuffling a whole group at once shows how much that kind of evidence matters.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    starting_loss = log_loss(y_test, model.predict_proba(X_test))
    rows = []
    for group, columns in FEATURE_GROUPS.items():
        increases = []
        for _ in range(SHUFFLES):
            shuffled = X_test.copy()
            new_order = rng.permutation(len(shuffled))
            shuffled[columns] = shuffled[columns].to_numpy()[new_order]
            increases.append(log_loss(y_test, model.predict_proba(shuffled)) - starting_loss)
        rows.append({
            "group": group,
            "measurements": len(columns),
            "log loss increase": float(np.mean(increases)),
            "SD": float(np.std(increases)),
        })
    return pd.DataFrame(rows).set_index("group").sort_values("log loss increase", ascending=False)


def main():
    output = output_folder("vision")

    # Step 1: load and preprocess
    labels, scans, inputs = load_images()
    y = labels["hemorrhage"].to_numpy()

    # Step 2: hold out the test images
    all_index = np.arange(len(y))
    train_index, test_index = train_test_split(all_index, test_size=TEST_SHARE, stratify=y, random_state=RANDOM_STATE)
    print(f"Training images: {len(train_index)}. Test images, held out until the end: {len(test_index)}.")
    print()

    # Step 3: compare models on the training images
    summary, fold_aucs = compare_models(inputs, y, train_index)
    chosen = choose_model(summary)
    print(f"{FOLDS}-fold cross-validation repeated {REPEATS} times, training images only")
    print(summary.round(3).to_string())
    print(f"\nChosen (highest validation AUC): {chosen['name']}")
    size_check = size_shortcut_check(chosen, inputs, y, train_index)
    print(f"Correlation of its answer with image width: hemorrhage {size_check['hemorrhage']:+.2f}, normal {size_check['normal']:+.2f}")
    print()

    # Step 4: one score on the test images
    X = inputs[chosen["inputs"]]
    test_model = chosen["make"]()
    test_model.fit(X.iloc[train_index], y[train_index])
    test_probability = test_model.predict_proba(X.iloc[test_index])[:, 1]
    y_test = y[test_index]
    scores = test_scores(y_test, test_probability)
    auc_interval = bootstrap_interval(y_test, test_probability, roc_auc_score)
    accuracy_interval = bootstrap_interval(y_test, test_probability, accuracy_at_half)
    print(f"Test set ({len(test_index)} images, scored once):")
    print(f"  AUC {scores['AUC']:.3f} (95% interval {auc_interval[0]:.3f}-{auc_interval[1]:.3f})")
    print(f"  accuracy {scores['accuracy']:.3f} (95% interval {accuracy_interval[0]:.3f}-{accuracy_interval[1]:.3f})")
    print(f"  hemorrhages found: {scores['hemorrhages found']}; normal slices called normal: {scores['normal slices called normal']}")
    print()

    # What the model relies on: shuffle one measurement (then one group) at a time on the test images.
    importances = None
    groups = None
    if chosen["inputs"] == "measurements":
        importance = permutation_importance(
            test_model, X.iloc[test_index], y_test, scoring="neg_log_loss", n_repeats=SHUFFLES, random_state=RANDOM_STATE
        )
        importances = pd.DataFrame(
            {"mean": importance.importances_mean, "sd": importance.importances_std}, index=X.columns
        )
        groups = group_importance(test_model, X.iloc[test_index], y_test)
        print("Increase in test log loss when each group of measurements is shuffled:")
        print(groups.round(3).to_string())
        print()

    # Step 5: train on every image and save for the app
    final_model = chosen["make"]()
    final_model.fit(X, y)
    if list(final_model.classes_) != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], got {list(final_model.classes_)}")
    joblib.dump({
        "pipeline": final_model,
        "model_name": chosen["name"],
        "feature_names": list(X.columns),
        "images": len(y),
        "test_images": len(test_index),
        "test_scores": {"AUC": float(scores["AUC"]), "accuracy": float(scores["accuracy"])},
        "dataset": DATASET,
    }, MODEL_PATH)
    print(f"Trained on all {len(y)} images and saved to {MODEL_PATH}")
    print()

    # Reports and figures
    summary.round(4).to_csv(output / "model_comparison.csv")
    predictions = pd.DataFrame({
        "id": labels["id"].to_numpy()[test_index],
        "hemorrhage": y_test,
        "probability": test_probability.round(4),
        "predicted": (test_probability >= 0.5).astype(int),
    })
    predictions["correct"] = predictions["hemorrhage"] == predictions["predicted"]
    predictions.to_csv(output / "test_predictions.csv", index=False)
    print(f"Saved {output / 'model_comparison.csv'} and test_predictions.csv")

    save_figure(evidence_figure(labels, scans), output / "pipeline_steps.png")
    save_figure(model_comparison_figure(fold_aucs, chosen["name"]), output / "model_comparison.png")
    save_figure(gallery_figure(labels, scans, test_index, test_probability), output / "test_images.png")
    if importances is not None:
        importances.sort_values("mean", ascending=False).round(4).to_csv(output / "feature_importance.csv")
        save_figure(importance_figure(importances), output / "feature_importance.png")

    report = write_report(
        labels, scans, train_index, test_index, summary, chosen, size_check,
        scores, auc_interval, accuracy_interval, importances, groups,
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(f"Saved {output / 'report.md'}")


def evidence_figure(labels, scans):
    examples = []
    for image_id in EVIDENCE_IDS:
        position = int(np.flatnonzero(labels["id"].to_numpy() == image_id)[0])
        examples.append({
            "id": image_id,
            "label": int(labels["hemorrhage"].iloc[position]),
            "original": read_grayscale(labels["path"].iloc[position]),
            "scan": scans[position],
        })
    return pipeline_steps_figure(examples)


def gallery_figure(labels, scans, test_index, test_probability):
    examples = []
    for i, position in enumerate(test_index):
        examples.append({
            "id": int(labels["id"].iloc[position]),
            "label": int(labels["hemorrhage"].iloc[position]),
            "probability": float(test_probability[i]),
            "scan": scans[position],
        })

    # Hemorrhages first, then normal slices, each in id order.
    hemorrhages = []
    normals = []
    for example in sorted(examples, key=example_id):
        if example["label"] == 1:
            hemorrhages.append(example)
        else:
            normals.append(example)
    return test_gallery_figure(hemorrhages + normals)


def example_id(example):
    return example["id"]


def write_report(labels, scans, train_index, test_index, summary, chosen, size_check,
                 scores, auc_interval, accuracy_interval, importances, groups):
    fallback_count = 0
    for scan in scans:
        if not scan["skull_found"]:
            fallback_count += 1

    file_only = summary.loc["Shortcut check: file size only"]
    test_table = pd.DataFrame(
        [
            ["AUC", f"{scores['AUC']:.3f}", f"{auc_interval[0]:.3f} to {auc_interval[1]:.3f}"],
            ["Accuracy (50% cut-off)", f"{scores['accuracy']:.3f}", f"{accuracy_interval[0]:.3f} to {accuracy_interval[1]:.3f}"],
            ["Sensitivity (hemorrhages found)", f"{scores['sensitivity']:.3f}", scores["hemorrhages found"]],
            ["Specificity (normal called normal)", f"{scores['specificity']:.3f}", scores["normal slices called normal"]],
        ],
        columns=["score", "test value", "95% interval / counts"],
    ).set_index("score")
    reliance_lines = []
    if importances is not None:
        reliance_lines = [
            "## What the model relies on",
            "",
            "Shuffling a measurement across the test images breaks its link to the label;",
            "the more the test log loss rises, the more the model relied on it.",
            "Related measurements can stand in for each other, so the groups are also shuffled together.",
            "",
            markdown_table(groups),
            "",
            "![Feature importance](feature_importance.png)",
            "",
        ]

    lines = [
        "# CT hemorrhage detector: results",
        "",
        "Written by `python -m ml.vision.train`. Re-running it rewrites this file.",
        "",
        "## Data",
        "",
        f"- Dataset: Kaggle `{DATASET}` (public domain): {len(labels)} axial head CT slices, "
        f"{int(labels['hemorrhage'].sum())} with a hemorrhage and {int((labels['hemorrhage'] == 0).sum())} without, each from a different person.",
        f"- Split: {len(train_index)} training images and {len(test_index)} test images, stratified, `random_state={RANDOM_STATE}`.",
        "  The test images were scored once, after the model was chosen.",
        "",
        "## Evidence of image processing",
        "",
        "![Processing steps](pipeline_steps.png)",
        "",
        "Every image goes through the same steps (`ml/vision/preprocess.py`):",
        "",
        "1. Read as grayscale; transparent pixels become black.",
        "2. Find the skull: the very bright ring that encloses the largest area. Small gaps in the ring are closed first.",
        f"   For {fallback_count} of {len(scans)} images the ring stayed open, and the brain was taken as the head minus its outer band.",
        "3. Crop to the skull and resize to 256 x 256, so the original image size can't be used as a clue.",
        "4. Rescale brightness so typical brain tissue is 0 and bone is 1, so scans saved with different contrast can be compared.",
        "5. Mark brain areas at 0.35 or above on that scale, in pieces of at least 0.2% of the brain. Fresh blood is brighter than brain tissue.",
        "",
        f"From each processed slice, `ml/vision/features.py` measures {len(FEATURE_NAMES)} numbers: how much of the brain is bright,",
        "the size, brightness, shape and position of the largest bright region, how brightness is spread,",
        "how different the two halves of the brain look, and edge sharpness.",
        "",
        "## Model comparison (training images only)",
        "",
        f"{FOLDS}-fold cross-validation repeated {REPEATS} times ({FOLDS * REPEATS} folds) on the {len(train_index)} training images.",
        "The candidate with the highest average validation AUC is chosen.",
        "",
        markdown_table(summary),
        "",
        "![Model comparison](model_comparison.png)",
        "",
        f"**Chosen: {chosen['name']}.**",
        "",
        "## Shortcut check",
        "",
        "The hemorrhage images in this dataset are larger files with more pixels than the normal ones,",
        "probably because the two groups came from different web pages. A model that only sees the file's width,",
        f"height, size and transparency reaches a validation AUC of {file_only['validation AUC']:.3f}, well above guessing.",
        "That's why every image is cropped to the skull and resized before anything is measured.",
        "",
        "Within each group, the chosen model's answers barely follow image width (Spearman correlation,",
        f"out-of-fold: hemorrhage {size_check['hemorrhage']:+.2f}, normal {size_check['normal']:+.2f}).",
        "",
        "## Test result (scored once)",
        "",
        markdown_table(test_table),
        "",
        f"With only {len(test_index)} test images, each one is worth {1 / len(test_index):.1%} of accuracy, so the intervals are wide.",
        "",
        "![Test images](test_images.png)",
        "",
        *reliance_lines,
        "## Limits",
        "",
        "- 200 images from web pages, not a clinical dataset. Images were chosen by the dataset author and many show large, obvious bleeds.",
        "- One slice per person. A real scan has 30 or more slices; a small bleed can be missed on the slice shown.",
        "- The preprocessing settings were chosen by looking at the masks for all 200 images, test images included",
        "  (never by looking at model scores). That could make the test score slightly optimistic.",
        "- Bright areas can also be bone at the skull base, calcifications, or the falx; the shape measurements",
        "  help, but some normal slices still get high scores (see the test images).",
        "- It answers hemorrhage yes/no only: no type, location label or volume.",
        "- For learning only, not for clinical decisions.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
