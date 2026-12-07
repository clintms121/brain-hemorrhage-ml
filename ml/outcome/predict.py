"""Use the saved outcome model for one patient.

From the project root:
    from ml.outcome import load_model, predict_outcomes, explain_fatal_risk
    model = load_model()
    patient = {"age": 72, "hemorrhage_type": "Subdural Hematoma", "year": 2026}
    predict_outcomes(model, patient)    # {"Recovered": 0.3, ..., "Fatal": 0.2}
    explain_fatal_risk(model, patient)  # what moved the risk of death, biggest first
"""

from pathlib import Path

import joblib
import pandas as pd

from .features import build_features

MODEL_PATH = Path(__file__).resolve().parent / "outcome_model.joblib"
FATAL = "Fatal"


def load_model(path=MODEL_PATH):
    """Load what train.py saved: the fitted model plus the facts the app shows about it."""
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. From the project root, run: python -m ml.outcome.train"
        )
    return joblib.load(path)


def predict_outcomes(model, patient):
    """Return {outcome: probability} for one patient, from Recovered to Fatal.

    `patient` is a dict with age, hemorrhage_type and year.
    """
    row = pd.DataFrame([patient])
    probabilities = model["pipeline"].predict_proba(build_features(row))[0]

    outcomes = {}
    for index, outcome in enumerate(model["outcomes"]):
        outcomes[outcome] = float(probabilities[index])
    return outcomes


def fatal_risk(model, patient):
    """The patient's chance of the Fatal outcome, from 0 to 1."""
    return predict_outcomes(model, patient)[FATAL]


def explain_fatal_risk(model, patient):
    """Show how much each input moved this patient's risk of death.

    Each input is swapped for a typical value while the others stay the same,
    and the risk is measured again. A change of +0.12 for age means this
    patient's age adds 12 percentage points compared with a patient of typical
    age. Because each input is changed on its own, the changes don't add up
    exactly to the gap between this patient's risk and the average.

    Returns a list of {"input", "detail", "change"} dicts, biggest change first.
    """
    risk = fatal_risk(model, patient)
    typical = model["typical_patient"]
    changes = []

    typical_age_risk = fatal_risk(model, _replace(patient, "age", typical["age"]))
    changes.append({
        "input": "Age",
        "detail": f"{patient['age']} vs. typical {typical['age']}",
        "change": risk - typical_age_risk,
    })

    # A typical hemorrhage type is the mix of all five, weighted by how common each one is.
    mixed_type_risk = 0.0
    for hemorrhage_type, share in model["type_shares"].items():
        other_type = _replace(patient, "hemorrhage_type", hemorrhage_type)
        mixed_type_risk += share * fatal_risk(model, other_type)
    changes.append({
        "input": "Hemorrhage type",
        "detail": f"{patient['hemorrhage_type']} vs. all types",
        "change": risk - mixed_type_risk,
    })

    typical_year_risk = fatal_risk(model, _replace(patient, "year", typical["year"]))
    changes.append({
        "input": "Year",
        "detail": f"{patient['year']} vs. typical {typical['year']}",
        "change": risk - typical_year_risk,
    })

    changes.sort(key=_size_of_change, reverse=True)
    return changes


def _replace(patient, field, value):
    """A copy of `patient` with one field changed."""
    changed = dict(patient)
    changed[field] = value
    return changed


def _size_of_change(change):
    return abs(change["change"])
