from agents.return_agent import (
    load_return,
    score_return,
    load_return_context
)
from agents.decision_agent import (
    get_return_decision,
    get_customer_action
)
from agents.customer_rollup_agent import get_customer_profile
from agents.explainability_agent import explain_return


def return_loader_node(state):

    features, customer_id, transaction_id = (
        load_return(state["return_id"])
    )

    state["return_features"] = features

    state["customer_id"] = customer_id

    state["transaction_id"] = transaction_id

    state["return_context"] = load_return_context(
        state["return_id"]
    )

    return state



def return_score_node(state):

    state["return_risk_score"] = score_return(
        state["return_features"]
    )

    return state



def return_decision_node(state):

    state["return_decision"] = get_return_decision(
        state["return_risk_score"]
    )

    return state



def customer_context_node(state):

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



def explain_return_node(state):

    state["explanation"] = explain_return(state)

    return state
