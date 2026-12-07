"""The ICH score: a published bedside score for intracerebral hemorrhage.

Hemphill JC, Bonovich DC, Besmertis L, Manley GT, Johnston SC.
"The ICH Score: a simple, reliable grading scale for intracerebral hemorrhage."
Stroke. 2001;32(4):891-897.

It uses details our dataset doesn't have (coma scale, bleed size and where the
bleed is), so it isn't learned from our data. The app shows it next to the
model's estimate when those details are entered.
"""

# The ICH score gives a point for age 80 or over. The outcome model uses the
# same cut-off (see features.py).
AGE_THRESHOLD = 80
VOLUME_THRESHOLD_ML = 30
MIN_GCS, MAX_GCS = 3, 15

# 30-day mortality for each total score in the original study. Nobody in the
# study scored 6; like 5, it's usually listed as 100%.
MORTALITY_BY_SCORE = {
    0: 0.00,
    1: 0.13,
    2: 0.26,
    3: 0.72,
    4: 0.97,
    5: 1.00,
    6: 1.00,
}


def ich_score(gcs, volume_ml, intraventricular, infratentorial, age):
    """Return the ICH score for one patient.

    gcs: Glasgow Coma Scale on arrival, 3-15
    volume_ml: bleed volume on the first CT scan, in mL
    intraventricular: True if blood has spread into the ventricles
    infratentorial: True if the bleed started in the brainstem or cerebellum
    age: in years

    Returns {"score": 0-6, "mortality": 0.0-1.0, "points": [(reason, points), ...]}.
    """
    if gcs < MIN_GCS or gcs > MAX_GCS:
        raise ValueError(f"GCS must be between {MIN_GCS} and {MAX_GCS}.")
    if volume_ml < 0:
        raise ValueError("Volume can't be negative.")

    points = []

    if gcs <= 4:
        points.append((f"GCS {gcs} (3-4)", 2))
    elif gcs <= 12:
        points.append((f"GCS {gcs} (5-12)", 1))
    else:
        points.append((f"GCS {gcs} (13-15)", 0))

    if volume_ml >= VOLUME_THRESHOLD_ML:
        points.append((f"Volume {volume_ml:g} mL (30 or more)", 1))
    else:
        points.append((f"Volume {volume_ml:g} mL (under 30)", 0))

    if intraventricular:
        points.append(("Blood in the ventricles", 1))
    else:
        points.append(("No blood in the ventricles", 0))

    if infratentorial:
        points.append(("Brainstem or cerebellum", 1))
    else:
        points.append(("Above the brainstem and cerebellum", 0))

    if age >= AGE_THRESHOLD:
        points.append((f"Age {age} (80 or over)", 1))
    else:
        points.append((f"Age {age} (under 80)", 0))

    score = 0
    for reason, value in points:
        score += value

    return {"score": score, "mortality": MORTALITY_BY_SCORE[score], "points": points}
