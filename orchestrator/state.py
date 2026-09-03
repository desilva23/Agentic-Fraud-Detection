from typing import TypedDict


class OrchestratorState(TypedDict, total=False):

    # Entry: exactly one of these
    transaction_id: str
    return_id: str

    # Resolved by the classifier
    event_type: str          # "transaction" | "return"

    # Result of the scoring workflow
    case: dict

    # Routing outcome
    severity: str
    reasons: list
    dispatches: list
    decided_by: str
    rationale: str

    # What each channel did
    delivery_log: list

    # Short human-readable outcome
    outcome: str
