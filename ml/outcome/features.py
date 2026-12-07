"""Turn patient details into the 13 numbers the outcome model uses.

Only age, hemorrhage type and year are used. In this dataset, symptoms, risk
factors, gender and region show no link to the outcome, and leaving them out
scored better in cross-validation (run `python -m ml.outcome.train` to see).
"""

import pandas as pd

from .ich_score import AGE_THRESHOLD

# The five types in data/brain_hemorrhage_dataset.csv, each with the short name
# used in column names. Listed here so a single patient still gets a column
# for every type.
HEMORRHAGE_TYPES = {
    "Epidural Hematoma": "epidural",
    "Intracerebral Hemorrhage (ICH)": "ich",
    "Intraventricular Hemorrhage": "intraventricular",
    "Subarachnoid Hemorrhage (SAH)": "sah",
    "Subdural Hematoma": "subdural",
}


def build_features(patients):
    """Return one row of model inputs per patient.

    `patients` is a DataFrame with age, year and hemorrhage_type columns, like
    the cleaned dataset. The columns returned are:
    - age, year
    - age_80_plus: 1 if age is 80 or over (the ICH score's age cut-off)
    - type_<name>: 1 for the patient's hemorrhage type, 0 for the other four
    - age_x_<name>: the patient's age in their own type's column, 0 in the
      others, so age can matter more for some types than for others
    """
    for hemorrhage_type in patients["hemorrhage_type"].unique():
        if hemorrhage_type not in HEMORRHAGE_TYPES:
            raise ValueError(f"Unknown hemorrhage type: {hemorrhage_type!r}")

    features = pd.DataFrame(index=patients.index)
    features["age"] = patients["age"]
    features["year"] = patients["year"]
    features["age_80_plus"] = (patients["age"] >= AGE_THRESHOLD).astype(int)

    for hemorrhage_type, short_name in HEMORRHAGE_TYPES.items():
        is_type = (patients["hemorrhage_type"] == hemorrhage_type).astype(int)
        features[f"type_{short_name}"] = is_type
        features[f"age_x_{short_name}"] = patients["age"] * is_type

    return features
