import joblib
import json
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

iso = joblib.load(
    ROOT / "models" / "isolation_forest.pkl"
)

scaler = joblib.load(
    ROOT / "models" / "isolation_scaler.pkl"
)

with open(
    ROOT / "models" / "feature_columns.json"
) as f:
    FEATURE_COLUMNS = json.load(f)

with open(
    ROOT / "models" / "anomaly_norm.json"
) as f:
    _norm = json.load(f)

MAX_DECISION = _norm["max_decision"]

MIN_DECISION = _norm["min_decision"]

# The full observed range, and the single
# definition of it.
#
# This used to divide by MAX_DECISION alone
# while the batch aggregator divided by the
# span. The two differed by 3.5x, so a
# transaction scored 45 in the queue and 100
# when its case was opened, and one in six
# transactions was pinned at the ceiling in
# the serving path only.
SPAN = MAX_DECISION - MIN_DECISION


def run_anomaly(feature_row):

    X = pd.DataFrame(
        [[feature_row[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    X_scaled = scaler.transform(X)

    score = iso.decision_function(
        X_scaled
    )[0]

    return score


def normalize_anomaly(score):

    normalized = (
        (MAX_DECISION - score)
        / SPAN
    ) * 100

    normalized = min(
        max(normalized, 0),
        100
    )

    return round(normalized, 2)
