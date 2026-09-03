import pickle
import json
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "models" / "xgboost_fraud_model.pkl",
    "rb"
) as f:
    model = pickle.load(f)


with open(
    ROOT / "models" / "feature_columns.json"
) as f:
    FEATURE_COLUMNS = json.load(f)


def run_xgboost(feature_row):

    X = pd.DataFrame(
        [[feature_row[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    # float() first: predict_proba returns
    # float32, and rounding that leaves
    # 99.98999786376953 in every case note.
    score = float(
        model.predict_proba(X)[0][1]
    ) * 100

    return round(score, 2)
