
# agents/feature_loader_agent.py

import pandas as pd

from pathlib import Path

import json

ROOT = Path(__file__).resolve().parents[1]

features_df = pd.read_csv(
    ROOT / "data" / "training_features.csv"
)

with open(
    ROOT / "models" / "feature_columns.json"
) as f:
    FEATURE_COLUMNS = json.load(f)

# Index by transaction_id for O(1) lookup
features_df = features_df.set_index(
    "transaction_id",
    drop=False
)


def load_features(transaction_id):

    if transaction_id not in features_df.index:
        raise ValueError(
            f"Transaction {transaction_id} not found"
        )

    row = features_df.loc[transaction_id]

    # A transaction_id is unique, but guard
    # against a duplicated id returning a frame
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    features = {
        column: row[column]
        for column in FEATURE_COLUMNS
    }

    return features, row["customer_id"]


# Raw transaction row, for the
# explanation layer. The model sees
# engineered numbers; an investigator
# needs the underlying facts.

transactions_df = pd.read_csv(
    ROOT / "data" / "transactions.csv"
).set_index("transaction_id", drop=False)


def load_transaction_context(transaction_id):

    if transaction_id not in transactions_df.index:
        return {}

    row = transactions_df.loc[transaction_id]

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    return {
        "timestamp": str(row["timestamp"]),
        "amount": float(row["amount"]),
        "category": row["category"],
        "device_id": row["device_id"],
        "address_id": row["address_id"],
        "card_id": row["card_id"],
    }
