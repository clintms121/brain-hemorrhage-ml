"""Choose, test and save the outcome model.

From the project root:
    python -m ml.outcome.train

Follows the protocol from Checkpoint 2 (ml/baseline_progress.ipynb):
1. Hold out 20% of patients (1,000) as the test set, keeping the outcome mix
   the same in both parts (random_state=42, the same split as the notebook).
2. Compare models with 5-fold cross-validation on the 4,000 training
   patients only. The candidate with the highest average validation balanced
   accuracy is chosen. Candidates:
   - logistic regression on the 13 features (checkpoint 2, candidate 2)
   - random forest, min_samples_leaf=50, on the 13 features (chosen at checkpoint 2)
   - the same forest with class_weight="balanced" (the check left open at checkpoint 2)
   Guessing and the checkpoint 1 baseline are scored the same way for
   reference but can't be chosen.
3. Score the chosen model once on the 1,000 test patients.
4. Train it on all 5,000 patients and save it to ml/outcome/outcome_model.joblib for the app.

Reports go to output/outcome/.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.cleaning.clean import clean_data
from data.cleaning.import_data import load_raw_data
from data.cleaning.process import OUTCOME_CODES, process_data, split_features_target
from ml.reporting import fold_dot_plot, markdown_table, output_folder, save_figure

from .features import HEMORRHAGE_TYPES, build_features
from .predict import MODEL_PATH

FATAL_CODE = OUTCOME_CODES["Fatal"]
TEST_SHARE = 0.2
RANDOM_STATE = 42
FOLDS = 5
BOOTSTRAP_ROUNDS = 2000


def make_dummy():
    """Predicts the outcome mix of the training data for every patient."""
    return DummyClassifier(strategy="prior")


def make_logistic():
    """Scale every input, then fit logistic regression. The scaler only sees training folds."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def make_forest():
    """300 trees; every leaf must hold at least 50 training patients, which stops the trees memorizing."""
    return make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=50, random_state=RANDOM_STATE, n_jobs=-1)
    )


def make_balanced_forest():
    """The same forest, but each outcome counts equally in training however common it is."""
    return make_pipeline(
        RandomForestClassifier(
            n_estimators=300, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        )
    )


# Listed in the order they're reported. Only candidates can be chosen.
MODELS = [
    {"name": "Guessing (outcome mix)", "make": make_dummy, "inputs": "13 features", "candidate": False},
    {"name": "Baseline: logistic, 33 features", "make": make_logistic, "inputs": "33 features", "candidate": False},
    {"name": "Logistic, 13 features", "make": make_logistic, "inputs": "13 features", "candidate": True},
    {"name": "Forest, 13 features", "make": make_forest, "inputs": "13 features", "candidate": True},
    {"name": "Forest, 13 features, balanced weights", "make": make_balanced_forest, "inputs": "13 features", "candidate": True},
]

DESCRIPTIONS = {
    "Logistic, 13 features": "Logistic regression on age, hemorrhage type and year",
    "Forest, 13 features": "Random forest on age, hemorrhage type and year",
    "Forest, 13 features, balanced weights": "Random forest (balanced class weights) on age, hemorrhage type and year",
}


def death_scores(y_true, probabilities):
    """AUC and Brier score for telling Fatal apart from the other three outcomes."""
    is_fatal = (y_true == FATAL_CODE).astype(int)
    fatal_risk = probabilities[:, FATAL_CODE]
    return roc_auc_score(is_fatal, fatal_risk), brier_score_loss(is_fatal, fatal_risk)


def cross_validate_model(make, X, y, folds):
    """Fit a fresh model on each fold's training part and score it on the validation part.

    Returns (averages, fold balanced accuracies).
    """
    fold_rows = []
    for train_part, validation_part in folds.split(X, y):
        model = make()
        model.fit(X.iloc[train_part], y.iloc[train_part])
        probabilities = model.predict_proba(X.iloc[validation_part])
        # Columns are in code order (0 = Recovered ... 3 = Fatal), so a column number is an outcome code.
        predictions = probabilities.argmax(axis=1)
        train_predictions = model.predict(X.iloc[train_part])
        y_validation = y.iloc[validation_part]
        auc, brier = death_scores(y_validation, probabilities)
        recalls = recall_score(y_validation, predictions, average=None, labels=list(OUTCOME_CODES.values()))

        fold_rows.append({
            "validation balanced acc.": balanced_accuracy_score(y_validation, predictions),
            "train balanced acc.": balanced_accuracy_score(y.iloc[train_part], train_predictions),
            "AUC for death": auc,
            "log loss": log_loss(y_validation, probabilities, labels=list(OUTCOME_CODES.values())),
            "Brier for death": brier,
            "average predicted death risk": probabilities[:, FATAL_CODE].mean(),
            "Severe Disability recall": recalls[OUTCOME_CODES["Severe Disability"]],
            "Fatal recall": recalls[FATAL_CODE],
        })

    folds_table = pd.DataFrame(fold_rows)
    averages = folds_table.mean().to_dict()
    averages["fold SD"] = folds_table["validation balanced acc."].std(ddof=0)
    return averages, folds_table["validation balanced acc."].to_numpy()


def compare_models(inputs, y_train):
    """Cross-validate every model on the training patients. Returns (summary table, fold scores by model)."""
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold_scores = {}
    for model in MODELS:
        averages, folds_balanced = cross_validate_model(model["make"], inputs[model["inputs"]], y_train, folds)
        fold_scores[model["name"]] = folds_balanced
        row = {"model": model["name"]}
        if model["candidate"]:
            row["can be chosen"] = "yes"
        else:
            row["can be chosen"] = "no"
        row.update(averages)
        rows.append(row)

    columns = [
        "model", "can be chosen", "validation balanced acc.", "fold SD", "train balanced acc.",
        "AUC for death", "log loss", "Brier for death", "average predicted death risk",
        "Severe Disability recall", "Fatal recall",
    ]
    summary = pd.DataFrame(rows)[columns].set_index("model")
    return summary, fold_scores


def choose_model(summary):
    """The candidate with the highest average validation balanced accuracy."""
    best = None
    for model in MODELS:
        if not model["candidate"]:
            continue
        score = summary.loc[model["name"], "validation balanced acc."]
        if best is None or score > summary.loc[best["name"], "validation balanced acc."]:
            best = model
    return best


def test_scores(y_test, probabilities):
    predictions = probabilities.argmax(axis=1)
    auc, brier = death_scores(y_test, probabilities)
    return {
        "balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "accuracy": accuracy_score(y_test, predictions),
        "AUC for death": auc,
        "log loss": log_loss(y_test, probabilities, labels=list(OUTCOME_CODES.values())),
        "Brier for death": brier,
    }


def bootstrap_interval(y_test, probabilities, score):
    """95% interval for a test score: resample the test patients with replacement 2,000 times."""
    rng = np.random.default_rng(RANDOM_STATE)
    y_values = y_test.to_numpy()
    values = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = rng.integers(0, len(y_values), len(y_values))
        values.append(score(y_values[sample], probabilities[sample]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def balanced_accuracy_of(y_true, probabilities):
    return balanced_accuracy_score(y_true, probabilities.argmax(axis=1))


def auc_for_death_of(y_true, probabilities):
    auc, _ = death_scores(y_true, probabilities)
    return auc


def outcome_shares(y):
    """Share of patients with each outcome, e.g. {"Fatal": 0.309, ...}."""
    shares = {}
    for name, code in OUTCOME_CODES.items():
        shares[name] = float((y == code).mean())
    return shares


def hemorrhage_type_shares(clean):
    """Share of patients with each hemorrhage type."""
    shares = {}
    for hemorrhage_type in HEMORRHAGE_TYPES:
        shares[hemorrhage_type] = float((clean["hemorrhage_type"] == hemorrhage_type).mean())
    return shares


def main():
    output = output_folder("outcome")
    clean = clean_data(load_raw_data(), verbose=False)
    baseline_X, y = split_features_target(process_data(clean))
    inputs = {"33 features": baseline_X, "13 features": build_features(clean)}

    # Step 1: hold out the test patients (same split as the notebook)
    X_train, X_test, y_train, y_test = train_test_split(
        baseline_X, y, test_size=TEST_SHARE, stratify=y, random_state=RANDOM_STATE
    )
    train_inputs = {}
    test_inputs = {}
    for name, table in inputs.items():
        train_inputs[name] = table.loc[X_train.index]
        test_inputs[name] = table.loc[X_test.index]
    print(f"Training patients: {len(y_train)}. Test patients, held out until the end: {len(y_test)}.")
    print()

    # Step 2: compare models on the training patients
    summary, fold_scores = compare_models(train_inputs, y_train)
    chosen = choose_model(summary)
    print(f"{FOLDS}-fold cross-validation, training patients only")
    print("Higher is better for balanced accuracy and AUC. Lower is better for log loss and Brier.")
    print(summary.round(3).to_string())
    print(f"\nChosen (highest validation balanced accuracy): {chosen['name']}")
    print()

    # Step 3: one score on the test patients. Guessing and the baseline are
    # scored too, for context; the choice above is already made.
    test_rows = {}
    chosen_probabilities = None
    for model_info in MODELS:
        if model_info["candidate"] and model_info is not chosen:
            continue
        model = model_info["make"]()
        model.fit(train_inputs[model_info["inputs"]], y_train)
        probabilities = model.predict_proba(test_inputs[model_info["inputs"]])
        test_rows[model_info["name"]] = test_scores(y_test, probabilities)
        if model_info is chosen:
            chosen_probabilities = probabilities
    test_table = pd.DataFrame(test_rows).T
    test_table.index.name = "model"

    balanced_interval = bootstrap_interval(y_test, chosen_probabilities, balanced_accuracy_of)
    auc_interval = bootstrap_interval(y_test, chosen_probabilities, auc_for_death_of)
    chosen_predictions = chosen_probabilities.argmax(axis=1)
    recalls = recall_score(y_test, chosen_predictions, average=None, labels=list(OUTCOME_CODES.values()))
    confusion = pd.DataFrame(
        confusion_matrix(y_test, chosen_predictions, labels=list(OUTCOME_CODES.values())),
        index=[f"actual: {name}" for name in OUTCOME_CODES],
        columns=[f"predicted: {name}" for name in OUTCOME_CODES],
    )
    confusion.index.name = ""

    print(f"Test set ({len(y_test)} patients, scored once):")
    print(test_table.round(3).to_string())
    print(f"Chosen model, 95% intervals: balanced accuracy {balanced_interval[0]:.3f}-{balanced_interval[1]:.3f}, "
          f"AUC for death {auc_interval[0]:.3f}-{auc_interval[1]:.3f}")
    print()

    # Step 4: train on every patient and save for the app
    pipeline = chosen["make"]()
    X = inputs[chosen["inputs"]]
    pipeline.fit(X, y)
    # predict_outcomes() matches probability columns to outcome names by position.
    if list(pipeline.classes_) != list(OUTCOME_CODES.values()):
        raise ValueError(f"Expected outcome codes {list(OUTCOME_CODES.values())}, got {list(pipeline.classes_)}")

    chosen_test = {}
    for name, value in test_rows[chosen["name"]].items():
        chosen_test[name] = float(value)
    model = {
        "pipeline": pipeline,
        "model_name": chosen["name"],
        "description": DESCRIPTIONS[chosen["name"]],
        "outcomes": list(OUTCOME_CODES),
        "average_rates": outcome_shares(y),
        "type_shares": hemorrhage_type_shares(clean),
        "typical_patient": {
            "age": int(round(clean["age"].median())),
            "year": int(round(clean["year"].median())),
        },
        "age_range": (int(clean["age"].min()), int(clean["age"].max())),
        "year_range": (int(clean["year"].min()), int(clean["year"].max())),
        "patients": len(y),
        "test_patients": len(y_test),
        "scores": chosen_test,
    }
    joblib.dump(model, MODEL_PATH)
    print(f"Trained on all {len(y)} patients and saved to {MODEL_PATH}")
    print()

    # Reports
    summary.round(4).to_csv(output / "model_comparison.csv")
    test_table.round(4).to_csv(output / "test_results.csv")
    confusion.to_csv(output / "test_confusion_matrix.csv")
    print(f"Saved {output / 'model_comparison.csv'}, test_results.csv, test_confusion_matrix.csv")

    figure = fold_dot_plot(
        fold_scores,
        chosen["name"],
        title="Validation balanced accuracy by model (training patients only)",
        subtitle="Light dots: each of the 5 validation folds. Dark dot: the average. 0.25 is guessing with 4 outcomes.",
        axis_label="Balanced accuracy",
        guessing=0.25,
        limits=(0.22, 0.38),
    )
    save_figure(figure, output / "model_comparison.png")

    report = write_report(
        y_train, y_test, summary, chosen, test_table, balanced_interval, auc_interval, recalls, confusion
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(f"Saved {output / 'report.md'}")


def write_report(y_train, y_test, summary, chosen, test_table, balanced_interval, auc_interval, recalls, confusion):
    forest = summary.loc["Forest, 13 features"]
    balanced_forest = summary.loc["Forest, 13 features, balanced weights"]
    actual_death_rate = float((y_train == FATAL_CODE).mean())
    chosen_test = test_table.loc[chosen["name"]]

    recall_lines = []
    for name, recall in zip(OUTCOME_CODES, recalls):
        recall_lines.append(f"- {name}: {recall:.3f}")

    if chosen["name"] == "Forest, 13 features, balanced weights":
        weight_verdict = "The weighted forest scored highest, so it was chosen."
    elif balanced_forest["validation balanced acc."] < forest["validation balanced acc."]:
        weight_verdict = (
            "Weighting makes the forest predict Severe Disability sometimes, but it loses more on Fatal than it gains, "
            "so balanced accuracy goes down. It also moves the average predicted risk of death away from the real rate, "
            "and the app shows that risk as a number. The weights are not used."
        )
    else:
        weight_verdict = "Weighting didn't beat the chosen model, so the weights are not used."

    validation_score = summary.loc[chosen["name"], "validation balanced acc."]
    difference = chosen_test["balanced accuracy"] - validation_score

    lines = [
        "# Outcome model: final selection and test result",
        "",
        "Written by `python -m ml.outcome.train`. Re-running it rewrites this file.",
        "",
        "## Protocol",
        "",
        f"- Same split as `ml/baseline_progress.ipynb`: {len(y_train):,} training and {len(y_test):,} test patients, "
        f"stratified by outcome, `random_state={RANDOM_STATE}`.",
        f"- {FOLDS}-fold stratified cross-validation on the training patients only, the same folds for every model.",
        "- Primary score: balanced accuracy (each outcome counts equally). Second: AUC for telling death apart from the other outcomes.",
        "- The candidate with the highest average validation balanced accuracy is chosen. The test patients are scored once, after the choice.",
        "",
        "## Model comparison (training patients only)",
        "",
        markdown_table(summary),
        "",
        "![Model comparison](model_comparison.png)",
        "",
        f"**Chosen: {chosen['name']}.**",
        "",
        "## The class_weight=\"balanced\" check",
        "",
        "Checkpoint 2 left one check open: whether weighting each outcome equally helps the chosen forest,",
        "which never predicted Severe Disability.",
        "",
        f"- Validation balanced accuracy: {forest['validation balanced acc.']:.3f} without weights, "
        f"{balanced_forest['validation balanced acc.']:.3f} with them.",
        f"- Log loss: {forest['log loss']:.3f} without, {balanced_forest['log loss']:.3f} with (lower is better).",
        f"- Recall for Severe Disability: {forest['Severe Disability recall']:.3f} without, "
        f"{balanced_forest['Severe Disability recall']:.3f} with.",
        f"- Recall for Fatal: {forest['Fatal recall']:.3f} without, {balanced_forest['Fatal recall']:.3f} with.",
        f"- Average predicted risk of death: {forest['average predicted death risk']:.3f} without, "
        f"{balanced_forest['average predicted death risk']:.3f} with; the actual rate is {actual_death_rate:.3f}.",
        "",
        weight_verdict,
        "",
        "## Test result (scored once)",
        "",
        markdown_table(test_table),
        "",
        f"Chosen model, 95% bootstrap intervals: balanced accuracy {balanced_interval[0]:.3f} to {balanced_interval[1]:.3f}, "
        f"AUC for death {auc_interval[0]:.3f} to {auc_interval[1]:.3f}.",
        "",
        f"Test balanced accuracy {chosen_test['balanced accuracy']:.3f} vs. validation {validation_score:.3f} "
        f"(difference {difference:+.3f}; the validation folds varied by {summary.loc[chosen['name'], 'fold SD']:.3f}).",
        "",
        "Recall for each outcome on the test patients:",
        "",
        *recall_lines,
        "",
        markdown_table(confusion),
        "",
        "## Limits",
        "",
        "- The dataset is synthetic (its Kaggle title says so). Only hemorrhage type, age and year carry signal,",
        "  so no model gets far above guessing.",
        "- The early exploratory analysis (before Checkpoint 2) looked at all 5,000 patients, test patients included.",
        "  No model was fitted on them, but the choice of the 13 features was informed by patterns that included them.",
        "- The saved model is retrained on all 5,000 patients after testing, so the app's model has seen every patient;",
        "  the test numbers above describe a model trained on the 4,000 training patients.",
        "- For learning only, not for clinical decisions.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
