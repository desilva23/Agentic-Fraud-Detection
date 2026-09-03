import pandas as pd

from pathlib import Path

import sys

# -----------------------------------
# Paths
# -----------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Share the serving weights rather than
# restating them, so batch and real time
# can never drift apart.
sys.path.insert(0, str(ROOT))

from agents.risk_agent import (
    WEIGHT_XGBOOST,
    WEIGHT_ANOMALY,
    WEIGHT_GRAPH,
    get_risk_level
)

# Same normalisation the serving agent uses,
# imported rather than re-derived from the
# data. Recomputing it here is exactly how
# the two paths drifted apart.
from agents.anomaly_agent import SPAN

DATA = ROOT / "data"

# -----------------------------------
# Load Data
# -----------------------------------

xgb = pd.read_csv(
    DATA / "xgboost_results.csv"
)

iso = pd.read_csv(
    DATA / "isolation_results.csv"
)

graph = pd.read_csv(
    DATA / "transaction_graph_risk.csv"
)

# -----------------------------------
# Build Master Table
#
# Joined on transaction_id. The old
# positional attachment silently
# assumed every file kept identical
# row order.
# -----------------------------------

risk_df = xgb[
    [
        "transaction_id",
        "customer_id",
        "fraud_label",
        "xgboost_probability"
    ]
].copy()

risk_df["xgboost_score"] = (
    risk_df["xgboost_probability"] * 100
)

risk_df = risk_df.drop(
    columns=["xgboost_probability"]
)

# -----------------------------------
# Normalize Isolation Score
# -----------------------------------

iso_scores = iso[
    ["transaction_id", "anomaly_score"]
].copy()

# anomaly_score is already max_decision minus
# the raw score, so dividing by the span
# gives the same 0-100 figure the serving
# agent produces.
iso_scores["anomaly_score"] = (
    (iso_scores["anomaly_score"] / SPAN) * 100
).clip(0, 100)

risk_df = risk_df.merge(
    iso_scores,
    on="transaction_id",
    how="left"
)

# -----------------------------------
# Graph Risk
#
# Scored on the entities each single
# transaction used, so it is joined on
# transaction_id rather than smeared
# across everything a customer bought.
# -----------------------------------

risk_df = risk_df.merge(
    graph[
        ["transaction_id", "graph_risk_score"]
    ],
    on="transaction_id",
    how="left"
)

risk_df["graph_risk_score"] = (
    risk_df["graph_risk_score"]
    .fillna(0)
)

# -----------------------------------
# Final Risk Score
# -----------------------------------

risk_df["final_risk_score"] = (

    risk_df["xgboost_score"] * WEIGHT_XGBOOST

    +

    risk_df["anomaly_score"] * WEIGHT_ANOMALY

    +

    risk_df["graph_risk_score"] * WEIGHT_GRAPH
)

risk_df["final_risk_score"] = (
    risk_df["final_risk_score"]
    .round(2)
)

# -----------------------------------
# Risk Level
# -----------------------------------

risk_df["risk_level"] = (
    risk_df["final_risk_score"]
    .apply(get_risk_level)
)

# -----------------------------------
# Save
# -----------------------------------

risk_df.to_csv(
    DATA / "final_risk_scores.csv",
    index=False
)

# -----------------------------------
# Summary
# -----------------------------------

print("\nRisk Distribution\n")

print(
    risk_df["risk_level"]
    .value_counts()
)

print("\nTop 20 Risky Transactions\n")

print(
    risk_df.sort_values(
        "final_risk_score",
        ascending=False
    )[
        [
            "transaction_id",
            "customer_id",
            "xgboost_score",
            "anomaly_score",
            "graph_risk_score",
            "final_risk_score",
            "risk_level"
        ]
    ].head(20).to_string(index=False)
)

print(
    "\nfinal_risk_scores.csv generated."
)
