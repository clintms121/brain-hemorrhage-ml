# Outcome model: final selection and test result

Written by `python -m ml.outcome.train`. Re-running it rewrites this file.

## Protocol

- Same split as `ml/baseline_progress.ipynb`: 4,000 training and 1,000 test patients, stratified by outcome, `random_state=42`.
- 5-fold stratified cross-validation on the training patients only, the same folds for every model.
- Primary score: balanced accuracy (each outcome counts equally). Second: AUC for telling death apart from the other outcomes.
- The candidate with the highest average validation balanced accuracy is chosen. The test patients are scored once, after the choice.

## Model comparison (training patients only)

| model | can be chosen | validation balanced acc. | fold SD | train balanced acc. | AUC for death | log loss | Brier for death | average predicted death risk | Severe Disability recall | Fatal recall |
|---|---|---|---|---|---|---|---|---|---|---|
| Guessing (outcome mix) | no | 0.250 | 0.000 | 0.250 | 0.500 | 1.367 | 0.214 | 0.309 | 0.000 | 1.000 |
| Baseline: logistic, 33 features | no | 0.317 | 0.014 | 0.335 | 0.644 | 1.337 | 0.203 | 0.310 | 0.008 | 0.685 |
| Logistic, 13 features | yes | 0.331 | 0.010 | 0.338 | 0.665 | 1.314 | 0.197 | 0.309 | 0.000 | 0.850 |
| Forest, 13 features | yes | 0.340 | 0.008 | 0.354 | 0.668 | 1.312 | 0.196 | 0.310 | 0.000 | 0.873 |
| Forest, 13 features, balanced weights | yes | 0.333 | 0.005 | 0.382 | 0.670 | 1.331 | 0.199 | 0.254 | 0.168 | 0.674 |

![Model comparison](model_comparison.png)

**Chosen: Forest, 13 features.**

## The class_weight="balanced" check

Checkpoint 2 left one check open: whether weighting each outcome equally helps the chosen forest,
which never predicted Severe Disability.

- Validation balanced accuracy: 0.340 without weights, 0.333 with them.
- Log loss: 1.312 without, 1.331 with (lower is better).
- Recall for Severe Disability: 0.000 without, 0.168 with.
- Recall for Fatal: 0.873 without, 0.674 with.
- Average predicted risk of death: 0.310 without, 0.254 with; the actual rate is 0.309.

Weighting makes the forest predict Severe Disability sometimes, but it loses more on Fatal than it gains, so balanced accuracy goes down. It also moves the average predicted risk of death away from the real rate, and the app shows that risk as a number. The weights are not used.

## Test result (scored once)

| model | balanced accuracy | accuracy | AUC for death | log loss | Brier for death |
|---|---|---|---|---|---|
| Guessing (outcome mix) | 0.250 | 0.309 | 0.500 | 1.366 | 0.214 |
| Baseline: logistic, 33 features | 0.306 | 0.348 | 0.627 | 1.347 | 0.205 |
| Forest, 13 features | 0.337 | 0.389 | 0.638 | 1.323 | 0.200 |

Chosen model, 95% bootstrap intervals: balanced accuracy 0.315 to 0.359, AUC for death 0.604 to 0.672.

Test balanced accuracy 0.337 vs. validation 0.340 (difference -0.003; the validation folds varied by 0.008).

Recall for each outcome on the test patients:

- Recovered: 0.253
- Rehabilitation Required: 0.235
- Severe Disability: 0.000
- Fatal: 0.861

|  | predicted: Recovered | predicted: Rehabilitation Required | predicted: Severe Disability | predicted: Fatal |
|---|---|---|---|---|
| actual: Recovered | 56 | 59 | 0 | 106 |
| actual: Rehabilitation Required | 32 | 67 | 0 | 186 |
| actual: Severe Disability | 19 | 42 | 0 | 124 |
| actual: Fatal | 11 | 32 | 0 | 266 |

## Limits

- The dataset is synthetic (its Kaggle title says so). Only hemorrhage type, age and year carry signal,
  so no model gets far above guessing.
- The early exploratory analysis (before Checkpoint 2) looked at all 5,000 patients, test patients included.
  No model was fitted on them, but the choice of the 13 features was informed by patterns that included them.
- The saved model is retrained on all 5,000 patients after testing, so the app's model has seen every patient;
  the test numbers above describe a model trained on the 4,000 training patients.
- For learning only, not for clinical decisions.
