from typing import TypedDict

class ReturnState(TypedDict, total=False):

    # Entry point: the refund request
    return_id: str

    # Resolved from the return
    customer_id: str
    transaction_id: str

    return_features: dict
    return_context: dict

    return_risk_score: float
    return_decision: str

    # Shared customer layer
    customer_profile: dict
    customer_risk_score: float
    customer_risk_level: str
    customer_action: str

    explanation: str
