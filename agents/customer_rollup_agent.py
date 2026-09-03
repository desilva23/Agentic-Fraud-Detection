
# agents/customer_rollup_agent.py
#
# Customer-level layer.
#
# The transaction layer answers "should
# this purchase go through right now".
# It structurally cannot see return
# abuse, because an abused purchase
# looks completely ordinary at checkout
# and only becomes abuse at return time.
#
# This layer rolls a customer's scored
# transactions up and adds the two
# signals that only exist at customer
# level: return behaviour and shared
# entity concentration.

import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"


# -----------------------------------
# Ring scoring lives in the graph module.
#
# This layer used to re-derive it from a
# settled concentration and its own pair of
# constants, which then had to be
# recalibrated by hand every time the data
# changed shape. The graph module already
# produces a normalised, burst-aware score;
# the worst one a customer ever touched is
# their ring exposure.
# -----------------------------------

# -----------------------------------
# Build Profile Table Once
# -----------------------------------

customers = pd.read_csv(
    DATA / "customers.csv"
)

returns = pd.read_csv(
    DATA / "returns.csv"
)

graph = pd.read_csv(
    DATA / "graph_risk_scores.csv"
)

scored = pd.read_csv(
    DATA / "final_risk_scores.csv"
)


def _build_profiles():

    # ---- transaction rollup ----

    rollup = (
        scored
        .groupby("customer_id")
        .agg(
            peak_txn_risk=(
                "final_risk_score", "max"
            ),
            mean_txn_risk=(
                "final_risk_score", "mean"
            ),
            txn_count=(
                "final_risk_score", "size"
            ),
            high_risk_txns=(
                "final_risk_score",
                lambda s: int((s >= 60).sum())
            )
        )
        .reset_index()
    )

    rollup["high_risk_share"] = (
        rollup["high_risk_txns"]
        / rollup["txn_count"]
        * 100
    )

    # ---- entity signals ----
    #
    # Taken from the graph module's customer
    # rollup rather than from the training
    # features. Those features are now
    # point-in-time, so their per-customer
    # maximum is a scoring-time view; this
    # layer is a retrospective account
    # review and wants the settled figure.

    df = (
        rollup
        .merge(
            graph[
                [
                    "customer_id",
                    "peak_graph_risk",
                    "settled_card_concentration",
                    "settled_address_concentration"
                ]
            ],
            on="customer_id",
            how="left"
        )
        .merge(
            customers[
                [
                    "customer_id",
                    "membership",
                    "historical_return_rate"
                ]
            ],
            on="customer_id",
            how="left"
        )
        .merge(
            graph[
                [
                    "customer_id",
                    "customer_cluster_size",
                    "graph_risk_score"
                ]
            ],
            on="customer_id",
            how="left"
        )
    )

    refunds = (
        returns
        .groupby("customer_id")
        .agg(
            return_count=("return_id", "size"),
            refund_total=("refund_amount", "sum")
        )
        .reset_index()
    )

    df = df.merge(
        refunds,
        on="customer_id",
        how="left"
    )

    df[["return_count", "refund_total"]] = (
        df[["return_count", "refund_total"]]
        .fillna(0)
    )

    # Settled return rate over the account's
    # whole history. Legitimate here: this
    # layer reviews a customer after the
    # fact, it does not gate a live checkout.

    df["return_rate"] = (
        df["return_count"]
        / df["txn_count"].clip(lower=1)
    )

    # ---- typology 1: transactional fraud ----

    df["txn_fraud_score"] = (
        df["peak_txn_risk"] * 0.70
        + df["high_risk_share"] * 0.30
    )

    # ---- typology 2: return abuse ----
    #
    # Measured against the customer's own
    # declared baseline, so a shopper who
    # always returns a lot is not punished
    # for being consistent.

    df["return_abuse_score"] = (
        np.clip(
            (
                df["return_rate"]
                - df["historical_return_rate"]
            )
            / (1 - df["historical_return_rate"]),
            0,
            1
        )
        * 100
    )

    # ---- typology 3: fraud ring ----

    df["entity_concentration"] = df[
        [
            "settled_card_concentration",
            "settled_address_concentration"
        ]
    ].max(axis=1)

    df["ring_score"] = df["peak_graph_risk"]

    # ---- combine ----
    #
    # Worst typology wins rather than an
    # average. Averaging buries a clean
    # single-typology signal: return abuse
    # scores 90+ on its own but washes out
    # to the mid 30s inside a blend.

    typologies = [
        "txn_fraud_score",
        "return_abuse_score",
        "ring_score"
    ]

    df["customer_risk_score"] = (
        df[typologies].max(axis=1).round(2)
    )

    driver_labels = {
        "txn_fraud_score": "TRANSACTION",
        "return_abuse_score": "RETURN_ABUSE",
        "ring_score": "RING"
    }

    df["primary_driver"] = (
        df[typologies]
        .idxmax(axis=1)
        .map(driver_labels)
    )

    for column in typologies:
        df[column] = df[column].round(2)

    return df.set_index("customer_id", drop=False)


profiles = _build_profiles()


def _level(score):

    if score >= 80:
        return "CRITICAL"

    if score >= 60:
        return "HIGH"

    if score >= 30:
        return "MEDIUM"

    return "LOW"


def get_customer_profile(customer_id):

    if customer_id not in profiles.index:
        return None

    row = profiles.loc[customer_id]

    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    profile = {
        "customer_id": customer_id,
        "membership": row["membership"],
        "txn_count": int(row["txn_count"]),
        "peak_txn_risk": round(
            float(row["peak_txn_risk"]), 2
        ),
        "mean_txn_risk": round(
            float(row["mean_txn_risk"]), 2
        ),
        "high_risk_txns": int(
            row["high_risk_txns"]
        ),
        "high_risk_share": round(
            float(row["high_risk_share"]), 1
        ),
        "return_count": int(row["return_count"]),
        "refund_total": float(row["refund_total"]),
        "return_rate": round(
            float(row["return_rate"]), 3
        ),
        "historical_return_rate": float(
            row["historical_return_rate"]
        ),
        "entity_concentration": int(
            row["entity_concentration"]
        ),
        "customer_cluster_size": int(
            row["customer_cluster_size"]
        ),
        "txn_fraud_score": float(
            row["txn_fraud_score"]
        ),
        "return_abuse_score": float(
            row["return_abuse_score"]
        ),
        "ring_score": float(row["ring_score"]),
        "primary_driver": row["primary_driver"],
        "customer_risk_score": float(
            row["customer_risk_score"]
        )
    }

    profile["customer_risk_level"] = _level(
        profile["customer_risk_score"]
    )

    return profile
