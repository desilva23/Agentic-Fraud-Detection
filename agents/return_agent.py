
# agents/return_agent.py
#
# Serving layer for the return counter.

import pandas as pd

from pathlib import Path

import pickle
import json

ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "models" / "return_model.pkl",
    "rb"
) as f:
    model = pickle.load(f)

with open(
    ROOT / "models" / "return_feature_columns.json"
) as f:
    FEATURE_COLUMNS = json.load(f)

returns_df = pd.read_csv(
    ROOT / "data" / "return_features.csv"
).set_index("return_id", drop=False)

raw_returns_df = pd.read_csv(
    ROOT / "data" / "returns.csv"
).set_index("return_id", drop=False)


def _first(row):

    if isinstance(row, pd.DataFrame):
        return row.iloc[0]

    return row


def load_return(return_id):

    if return_id not in returns_df.index:
        raise ValueError(
            f"Return {return_id} not found"
        )

    row = _first(returns_df.loc[return_id])

    features = {
        column: row[column]
        for column in FEATURE_COLUMNS
    }

    return (
        features,
        row["customer_id"],
        row["transaction_id"]
    )


def score_return(feature_row):

    X = pd.DataFrame(
        [[feature_row[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    score = (
        model.predict_proba(X)[0][1] * 100
    )

    return round(score, 2)


def load_return_context(return_id):

    if return_id not in raw_returns_df.index:
        return {}

    row = _first(raw_returns_df.loc[return_id])

    return {
        "refund_amount": float(row["refund_amount"]),
        "days_to_return": int(row["days_to_return"]),
        "return_reason": row["return_reason"]
    }
