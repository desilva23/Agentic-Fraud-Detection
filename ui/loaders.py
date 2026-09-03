
# ui/loaders.py
#
# Everything the console reads, cached.
#
# Streamlit re-runs the whole script on every
# interaction, so the models and the 60k-row
# tables are loaded once per session and the
# scoring path stays pure.

import sys

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


@st.cache_resource(show_spinner="Loading models…")
def agents():

    """Imported once. They hold the pickles."""

    from agents.feature_loader_agent import (
        load_features,
        load_transaction_context
    )
    from agents.xgboost_agent import run_xgboost
    from agents.anomaly_agent import (
        run_anomaly,
        normalize_anomaly
    )
    from agents.graph_agent import (
        get_graph_risk,
        get_graph_evidence
    )
    from agents.risk_agent import (
        calculate_risk,
        WEIGHT_XGBOOST,
        WEIGHT_ANOMALY,
        WEIGHT_GRAPH
    )
    from agents.decision_agent import (
        get_decision,
        get_customer_action,
        get_return_decision
    )
    from agents.customer_rollup_agent import (
        get_customer_profile
    )
    from agents.return_agent import (
        load_return,
        score_return,
        load_return_context
    )

    return {
        "load_features": load_features,
        "load_transaction_context": load_transaction_context,
        "run_xgboost": run_xgboost,
        "run_anomaly": run_anomaly,
        "normalize_anomaly": normalize_anomaly,
        "get_graph_risk": get_graph_risk,
        "get_graph_evidence": get_graph_evidence,
        "calculate_risk": calculate_risk,
        "get_decision": get_decision,
        "get_customer_action": get_customer_action,
        "get_return_decision": get_return_decision,
        "get_customer_profile": get_customer_profile,
        "load_return": load_return,
        "score_return": score_return,
        "load_return_context": load_return_context,
        "weights": (
            WEIGHT_XGBOOST,
            WEIGHT_ANOMALY,
            WEIGHT_GRAPH
        )
    }


@st.cache_data(show_spinner="Loading case data…")
def transaction_queue():

    risk = pd.read_csv(DATA / "final_risk_scores.csv")

    tx = pd.read_csv(
        DATA / "transactions.csv",
        usecols=[
            "transaction_id",
            "timestamp",
            "amount",
            "category",
            "fraud_type"
        ]
    )

    df = risk.merge(tx, on="transaction_id", how="left")

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


@st.cache_data(show_spinner="Loading returns…")
def return_queue():

    returns = pd.read_csv(DATA / "return_results.csv")

    # return_results already carries the
    # numeric fields; only the reason text is
    # missing, and merging the rest would just
    # produce _x / _y duplicates.
    reasons = pd.read_csv(
        DATA / "returns.csv",
        usecols=["return_id", "return_reason"]
    )

    return returns.merge(
        reasons, on="return_id", how="left"
    )


@st.cache_data
def dataset_summary():

    tx = pd.read_csv(
        DATA / "transactions.csv",
        usecols=["transaction_id", "fraud_label", "fraud_type"]
    )

    customers = pd.read_csv(
        DATA / "customers.csv",
        usecols=["customer_id"]
    )

    returns = pd.read_csv(
        DATA / "returns.csv",
        usecols=["return_id", "return_abuse"]
    )

    return {
        "customers": len(customers),
        "transactions": len(tx),
        "returns": len(returns),
        "base_rate": tx["fraud_label"].mean(),
        "by_type": tx["fraud_type"].value_counts(),
        "abusive_returns": int(
            returns["return_abuse"].sum()
        )
    }


def score_transaction(transaction_id):

    """Fast path. No LLM, safe on every rerun."""

    a = agents()

    features, customer_id = a["load_features"](
        transaction_id
    )

    xgboost = a["run_xgboost"](features)

    anomaly = a["normalize_anomaly"](
        a["run_anomaly"](features)
    )

    graph = a["get_graph_risk"](transaction_id)

    final, level = a["calculate_risk"](
        xgboost, anomaly, graph
    )

    profile = a["get_customer_profile"](customer_id)

    return {
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "features": features,
        "transaction_context":
            a["load_transaction_context"](transaction_id),
        "graph_evidence":
            a["get_graph_evidence"](transaction_id),
        "xgboost_score": xgboost,
        "anomaly_score": anomaly,
        "graph_risk_score": graph,
        "final_risk_score": final,
        "risk_level": level,
        "recommendation": a["get_decision"](final),
        "customer_profile": profile,
        "customer_action":
            a["get_customer_action"](profile),
        "customer_risk_score": (
            profile or {}
        ).get("customer_risk_score"),
        "customer_risk_level": (
            profile or {}
        ).get("customer_risk_level")
    }


def score_return_case(return_id):

    """Fast path for a refund request."""

    a = agents()

    features, customer_id, transaction_id = (
        a["load_return"](return_id)
    )

    risk = a["score_return"](features)

    profile = a["get_customer_profile"](customer_id)

    return {
        "return_id": return_id,
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "return_features": features,
        "return_context":
            a["load_return_context"](return_id),
        "return_risk_score": risk,
        "return_decision":
            a["get_return_decision"](risk),
        "customer_profile": profile,
        "customer_action":
            a["get_customer_action"](profile),
        "customer_risk_score": (
            profile or {}
        ).get("customer_risk_score"),
        "customer_risk_level": (
            profile or {}
        ).get("customer_risk_level")
    }
