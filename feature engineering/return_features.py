
# feature engineering/return_features.py
#
# Features for the return counter.
#
# A return is a second decision point,
# and it knows things checkout could not:
# how long the item was kept, what reason
# was given, and how the customer's return
# behaviour has developed since.
#
# Everything here is point in time. A
# return is described using only what had
# already happened when it was filed, so
# the model is never shown its own future.

import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

customers = pd.read_csv(DATA / "customers.csv")
transactions = pd.read_csv(DATA / "transactions.csv")
returns = pd.read_csv(DATA / "returns.csv")

transactions["timestamp"] = pd.to_datetime(
    transactions["timestamp"]
)

LONG_GAP_SECONDS = 30 * 24 * 3600

# ---------------------------------------
# When did each return actually happen
# ---------------------------------------

df = returns.merge(
    transactions[
        ["transaction_id", "timestamp", "category"]
    ],
    on="transaction_id",
    how="left"
).rename(
    columns={"timestamp": "purchase_time"}
)

df["return_time"] = (
    df["purchase_time"]
    + pd.to_timedelta(
        df["days_to_return"],
        unit="D"
    )
)

df = df.merge(
    customers[
        [
            "customer_id",
            "membership",
            "avg_spend",
            "historical_return_rate"
        ]
    ],
    on="customer_id",
    how="left"
)

df = df.sort_values(
    ["customer_id", "return_time"]
).reset_index(drop=True)

# ---------------------------------------
# Refund size
# ---------------------------------------

df["refund_ratio"] = (
    df["refund_amount"] / df["avg_spend"]
)

# ---------------------------------------
# Point-in-time return history
#
# Counted strictly before this return, so
# a customer's first return carries no
# knowledge of the ones that follow it.
# ---------------------------------------

df["prior_returns"] = (
    df.groupby("customer_id").cumcount()
)

df["seconds_since_prev_return"] = (
    df.groupby("customer_id")["return_time"]
    .diff()
    .dt.total_seconds()
    .fillna(LONG_GAP_SECONDS)
)

windows = []

for _, group in df.groupby(
    "customer_id",
    sort=False
):

    group = group.copy()

    indexed = group.set_index("return_time")

    group["returns_last_30d"] = (
        indexed["refund_amount"]
        .rolling("30D")
        .count()
        .to_numpy()
    )

    group["refund_sum_last_30d"] = (
        indexed["refund_amount"]
        .rolling("30D")
        .sum()
        .to_numpy()
    )

    windows.append(group)

df = pd.concat(windows).reset_index(drop=True)

# ---------------------------------------
# Purchases made before this return
# ---------------------------------------

purchase_times = {
    customer_id: np.sort(
        group["timestamp"].to_numpy()
    )
    for customer_id, group
    in transactions.groupby("customer_id")
}

df["prior_purchases"] = [
    int(
        np.searchsorted(
            purchase_times.get(
                customer_id,
                np.array([], dtype="datetime64[ns]")
            ),
            np.datetime64(return_time),
            side="right"
        )
    )
    for customer_id, return_time
    in zip(df["customer_id"], df["return_time"])
]

df["running_return_rate"] = (
    df["prior_returns"]
    / df["prior_purchases"].clip(lower=1)
)

# How far the customer has drifted from
# the return rate they normally run at.
df["return_rate_delta"] = (
    df["running_return_rate"]
    - df["historical_return_rate"]
)

# ---------------------------------------
# Categorical encoding
# ---------------------------------------

df["membership_encoded"] = df["membership"].map(
    {"Bronze": 0, "Silver": 1, "Gold": 2}
)

df["return_reason_encoded"] = df["return_reason"].map(
    {
        "Damaged": 0,
        "Wrong Item": 1,
        "No Longer Needed": 2
    }
)

# ---------------------------------------
# Final columns
#
# The purchase's own fraud score is
# deliberately left out. That model was
# trained with return abuse in its labels
# and reads a whole-dataset return rate,
# so feeding its output back in here would
# leak the answer. The return counter has
# to stand on return-time evidence.
# ---------------------------------------

# return_time travels as metadata for the
# temporal split, never as a feature.
ID_COLUMNS = [
    "return_id",
    "transaction_id",
    "customer_id",
    "return_time"
]

FEATURE_COLUMNS = [
    "days_to_return",
    "refund_amount",
    "refund_ratio",
    "return_reason_encoded",
    "prior_returns",
    "prior_purchases",
    "running_return_rate",
    "historical_return_rate",
    "return_rate_delta",
    "seconds_since_prev_return",
    "returns_last_30d",
    "refund_sum_last_30d",
    "membership_encoded"
]

TARGET_COLUMN = "return_abuse"

final_df = df[
    ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]
]

final_df.to_csv(
    DATA / "return_features.csv",
    index=False
)

print(final_df.head())

print("\nReturns :", len(final_df))
print("Features :", len(FEATURE_COLUMNS))
print(
    "Abuse rate :",
    round(final_df[TARGET_COLUMN].mean() * 100, 1),
    "%"
)
print(
    "\nSaved to",
    DATA / "return_features.csv"
)
