from typing import TypedDict

class FraudState(TypedDict, total=False):

    # Entry point: the unit being scored
    transaction_id: str

    # Resolved from the transaction
    customer_id: str

    features: dict
    transaction_context: dict

    # ---- transaction layer ----

    xgboost_score: float
    anomaly_score: float
    graph_risk_score: float
    graph_evidence: dict

    final_risk_score: float
    risk_level: str
    recommendation: str

    # ---- customer layer ----

    customer_profile: dict
    customer_risk_score: float
    customer_risk_level: str
    customer_action: str

    explanation: str
