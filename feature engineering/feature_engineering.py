import pandas as pd
import numpy as np

import json

from pathlib import Path

# ------------------
# Paths
#
# Runs AFTER graph/graph_analytics.py,
# which owns the point-in-time entity
# concentrations this module reuses.
# ------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

customers = pd.read_csv(DATA / "customers.csv")
transactions = pd.read_csv(DATA / "transactions.csv")
returns = pd.read_csv(DATA / "returns.csv")
entity_risk = pd.read_csv(
    DATA / "transaction_graph_risk.csv"
)

transactions["timestamp"] = pd.to_datetime(
    transactions["timestamp"]
)

LONG_GAP_SECONDS = 30 * 24 * 3600

# ------------------
# Merge customer data
# ------------------

df = transactions.merge(
    customers,
    on="customer_id",
    how="left"
)

# ------------------
# Amount Ratio
#
# avg_spend is a standing customer
# attribute, not an outcome, so this
# stays point-in-time safe.
# ------------------

df["amount_ratio"] = (
    df["amount"] /
    df["avg_spend"]
)

# ------------------
# Category Price Level
#
# Amount alone means nothing without
# knowing what is being bought. Measured
# only against the customer's own average,
# a ten-fold markup on a grocery run looks
# identical to somebody legitimately buying
# a laptop.
#
# The category median is a price-catalogue
# fact, not an outcome, so it carries no
# label information.
# ------------------

category_medians = (
    transactions.groupby("category")["amount"]
    .median()
    .to_dict()
)

with open(
    ROOT / "models" / "category_norm.json",
    "w"
) as f:
    json.dump(category_medians, f, indent=2)

df["category_amount_ratio"] = (
    df["amount"]
    / df["category"].map(category_medians)
)

df["category_encoded"] = (
    df["category"]
    .map(
        {
            name: index
            for index, name
            in enumerate(sorted(category_medians))
        }
    )
)

# ------------------
# Time-of-Purchase Features
#
# Known the instant the transaction
# happens, so they cost nothing at
# checkout. Legitimate shopping clusters
# in the day and at weekends; fraud does
# not care what time it is.
# ------------------

df["hour_of_day"] = df["timestamp"].dt.hour

df["is_night"] = (
    df["timestamp"].dt.hour < 6
).astype(int)

df["is_weekend"] = (
    df["timestamp"].dt.dayofweek >= 5
).astype(int)

# ------------------
# When each return happened
#
# A return lands days after the purchase
# it belongs to, so it only becomes
# knowable at purchase_time + days_to_return.
# ------------------

returns_timed = returns.merge(
    transactions[["transaction_id", "timestamp"]],
    on="transaction_id",
    how="left"
)

returns_timed["return_time"] = (
    returns_timed["timestamp"]
    + pd.to_timedelta(
        returns_timed["days_to_return"],
        unit="D"
    )
)

return_times = {
    customer_id: np.sort(
        group["return_time"].to_numpy()
    )
    for customer_id, group
    in returns_timed.groupby("customer_id")
}

# ------------------
# Point-in-Time Purchase History
#
# These used to be whole-file totals, so a
# January purchase was scored using returns
# the customer only filed in November. The
# counts are now taken strictly before the
# transaction being scored.
# ------------------

df = df.sort_values(
    ["customer_id", "timestamp"]
).reset_index(drop=True)

df["prior_purchases"] = (
    df.groupby("customer_id").cumcount()
)

empty = np.array([], dtype="datetime64[ns]")

df["prior_returns"] = [
    int(
        np.searchsorted(
            return_times.get(customer_id, empty),
            np.datetime64(timestamp),
            side="left"
        )
    )
    for customer_id, timestamp
    in zip(df["customer_id"], df["timestamp"])
]

df["running_return_rate"] = (
    df["prior_returns"]
    / df["prior_purchases"].clip(lower=1)
)

df["return_rate_delta"] = (
    df["running_return_rate"]
    - df["historical_return_rate"]
)

# ------------------
# Velocity Features
#
# Backward-looking only.
# ------------------

df["secs_since_prev_txn"] = (
    df
    .groupby("customer_id")["timestamp"]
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

    indexed = group.set_index("timestamp")

    group["txn_count_1h"] = (
        indexed["amount"].rolling("1h").count().to_numpy()
    )

    group["txn_count_24h"] = (
        indexed["amount"].rolling("24h").count().to_numpy()
    )

    group["amount_sum_1h"] = (
        indexed["amount"].rolling("1h").sum().to_numpy()
    )

    windows.append(group)

df = pd.concat(windows).reset_index(drop=True)

# ------------------
# Shared Entity Counts
#
# Point-in-time degrees computed by the
# graph module: how many distinct customers
# had touched this device / address / card
# as of this transaction.
# ------------------

df = df.merge(
    entity_risk[
        [
            "transaction_id",
            "device_concentration",
            "address_concentration",
            "card_concentration",
            "card_customers_24h",
            "device_customers_24h"
        ]
    ].rename(
        columns={
            "device_concentration": "shared_device_count",
            "address_concentration": "shared_address_count",
            "card_concentration": "shared_card_count"
        }
    ),
    on="transaction_id",
    how="left"
)

# ------------------
# Membership Encoding
# ------------------

df["membership_encoded"] = (
    df["membership"]
    .map({"Bronze": 0, "Silver": 1, "Gold": 2})
)

# ------------------
# Column Groups
# ------------------

# timestamp travels as metadata, never as
# a feature. The training scripts need it
# to split the data by time.
ID_COLUMNS = [
    "transaction_id",
    "customer_id",
    "timestamp"
]

FEATURE_COLUMNS = [
    "amount",
    "amount_ratio",
    "category_amount_ratio",
    "category_encoded",
    "historical_return_rate",
    "prior_returns",
    "prior_purchases",
    "running_return_rate",
    "return_rate_delta",
    "shared_device_count",
    "shared_address_count",
    "shared_card_count",
    "card_customers_24h",
    "device_customers_24h",
    "membership_encoded",
    "hour_of_day",
    "is_night",
    "is_weekend",
    "secs_since_prev_txn",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_1h"
]

TARGET_COLUMN = "fraud_label"

# Restore the original file order so the
# feature file lines up with transactions.csv
order = dict(
    zip(
        transactions["transaction_id"],
        range(len(transactions))
    )
)

df["_order"] = df["transaction_id"].map(order)

df = df.sort_values("_order")

final_df = df[
    ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]
]

final_df.to_csv(
    DATA / "training_features.csv",
    index=False
)

print(final_df.head())

print("\nRows :", len(final_df))
print("Features :", len(FEATURE_COLUMNS))
print(
    "\nFeature file saved to",
    DATA / "training_features.csv"
)
