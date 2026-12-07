"""Outcome model: each patient's chance of every outcome, from age, hemorrhage type and year.

From the project root:
    python -m ml.outcome.train    # score it with cross-validation, then train and save it

    from ml.outcome import load_model, predict_outcomes, explain_fatal_risk, ich_score
"""

from .features import HEMORRHAGE_TYPES, build_features
from .ich_score import ich_score
from .predict import explain_fatal_risk, load_model, predict_outcomes
