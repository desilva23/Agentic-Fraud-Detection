from agents.graph_agent import get_graph_risk, get_graph_evidence
from agents.customer_rollup_agent import get_customer_profile
from agents.risk_agent import calculate_risk
from agents.explainability_agent import explain
from agents.decision_agent import get_decision, get_customer_action
from agents.feature_loader_agent import load_features, load_transaction_context
from agents.xgboost_agent import run_xgboost
from agents.anomaly_agent import run_anomaly, normalize_anomaly



def feature_loader_node(state):

    features, customer_id = load_features(
        state["transaction_id"]
    )

    state["features"] = features

    state["customer_id"] = customer_id

    state["transaction_context"] = load_transaction_context(
        state["transaction_id"]
    )

    return state



def xgboost_node(state):

    score = run_xgboost(
        state["features"]
    )

    state["xgboost_score"] = score

    return state



def anomaly_node(state):

    score = run_anomaly(
        state["features"]
    )

    state["anomaly_score"] = normalize_anomaly(
        score
    )

    return state



def graph_node(state):

    transaction_id = state["transaction_id"]

    state["graph_risk_score"] = get_graph_risk(
        transaction_id
    )

    state["graph_evidence"] = get_graph_evidence(
        transaction_id
    )

    return state


def risk_node(state):

    final_score, level = (
        calculate_risk(
            state["xgboost_score"],
            state["anomaly_score"],
            state["graph_risk_score"]
        )
    )

    state["final_risk_score"] = final_score

    state["risk_level"] = level

    return state



def decision_node(state):

    state["recommendation"] = get_decision(
        state["final_risk_score"]
    )

    return state



def customer_rollup_node(state):

    profile = get_customer_profile(
        state["customer_id"]
    )

    state["customer_profile"] = profile

    if profile:

        state["customer_risk_score"] = (
            profile["customer_risk_score"]
        )

        state["customer_risk_level"] = (
            profile["customer_risk_level"]
        )

    state["customer_action"] = get_customer_action(
        profile
    )

    return state



def explain_node(state):

    state["explanation"] = explain(state)

    return state
