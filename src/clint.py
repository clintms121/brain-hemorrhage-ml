#dev file

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from data.cleaning.clean import find_quality_problems, rename_columns
from data.cleaning.import_data import load_raw_data
from data.cleaning.print_helpers import *
from data.cleaning.process import run_pipeline, split_features_target
from ml.baseline.dummy import dummy
from ml.baseline.load import X_test, y_test
from ml.baseline.train import model

clean, processed = run_pipeline()

#print_overview(clean)
#print_overview(processed)

# print first 5 rows
print_rows(clean, 0, 5)

# print dataset dimensions
print("== Dataset dimensions ==")
print(f"Clean:     {clean.shape[0]} rows x {clean.shape[1]} columns")
print(f"Processed: {processed.shape[0]} rows x {processed.shape[1]} columns")
print()

# print data types for the columns used in the project
project_columns = [
    "age",
    "gender",
    "region",
    "year",
    "hemorrhage_type",
    "risk_factors",
    "symptoms",
    "outcome",
]
print("== Data types (columns used in the project) ==")
print(clean[project_columns].dtypes.to_string())
print()

# Evidence 1: preprocessing output
raw = load_raw_data()
X, y = split_features_target(processed)

print("== Evidence 1: Preprocessing output ==")
print("Data quality checks on the raw data:")
problems = find_quality_problems(rename_columns(raw))
for name, count in problems.items():
    print(f"  {name:<36} {count}")
print()

print(f"Raw data:       {raw.shape[0]} rows x {raw.shape[1]} columns")
print(f"Model features: {X.shape[0]} rows x {X.shape[1]} numeric columns")
print("Encoded columns per feature:")
feature_groups = {
    "Age": "age",
    "Year": "year",
    "Medical history (risk factors)": "risk_",
    "Symptoms": "symptom_",
    "Gender": "gender_",
    "Region": "region_",
    "Hemorrhage type": "hemorrhage_type_",
}
for feature, prefix in feature_groups.items():
    count = 0
    for column in X.columns:
        if column.startswith(prefix):
            count += 1
    print(f"  {feature:<32} {count}")
print()

# Evidence 2: baseline performance table
print(f"== Evidence 2: Baseline performance on the {len(y_test)} test patients ==")
rows = []
for name, fitted_model in [("Always predict Fatal (dummy)", dummy), ("Logistic regression (baseline)", model)]:
    predictions = fitted_model.predict(X_test)
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "macro F1": f1_score(y_test, predictions, average="macro"),
    })
results = pd.DataFrame(rows).set_index("model").round(3)
print(results.to_string())