
# agents/explainability_agent.py
#
# The old prompt passed four bare
# scores and nothing else, so the model
# had no evidence to reason from and
# filled the gap by inventing account
# details and a report date. This one
# passes the underlying facts and
# forbids anything not present.

from agents.llm_client import chat_with_fallback as chat

from pathlib import Path

import json

ROOT = Path(__file__).resolve().parents[1]

with open(
    ROOT / "models" / "graph_norm.json"
) as f:
    GRAPH_NORM = json.load(f)


def _money(value):

    return f"{value:,.0f}"


def _build_evidence(state):

    features = state.get("features", {})

    context = state.get(
        "transaction_context", {}
    )

    profile = state.get("customer_profile")

    lines = []

    # ---- transaction facts ----

    lines.append("TRANSACTION UNDER REVIEW")
    lines.append(
        f"  ID: {state['transaction_id']}"
    )
    lines.append(
        f"  Customer: {state['customer_id']}"
    )

    if context:
        lines.append(
            f"  Timestamp: {context['timestamp']}"
        )
        lines.append(
            f"  Amount: {_money(context['amount'])}"
        )
        lines.append(
            f"  Category: {context['category']}"
        )

    ratio = features.get("amount_ratio")

    if ratio is not None:
        lines.append(
            f"  Amount vs this customer's own average spend: "
            f"{ratio:.2f}x"
        )

    # ---- velocity ----

    gap = features.get("secs_since_prev_txn")

    if gap is not None:

        if gap >= 24 * 3600:
            readable = f"{gap / 86400:.1f} days"
        elif gap >= 3600:
            readable = f"{gap / 3600:.1f} hours"
        else:
            readable = f"{gap / 60:.0f} minutes"

        lines.append(
            f"  Time since this customer's previous "
            f"transaction: {readable}"
        )

    count_1h = features.get("txn_count_1h")

    if count_1h is not None:
        lines.append(
            f"  Transactions by this customer in the "
            f"preceding hour: {count_1h:.0f}"
        )

    # ---- shared entities ----
    #
    # Each count is quoted next to the
    # population median for that entity
    # type, so the reader can see what
    # counts as unusual.

    evidence = state.get("graph_evidence") or {}

    lines.append("")
    lines.append("SHARED ENTITY EXPOSURE")

    entity_labels = [
        (
            "card_concentration",
            "Distinct customers on this card"
        ),
        (
            "address_concentration",
            "Distinct customers at this address"
        ),
        (
            "device_concentration",
            "Distinct customers on this device"
        )
    ]

    for key, label in entity_labels:

        observed = evidence.get(key)

        if observed is None:
            continue

        median = GRAPH_NORM[key]["baseline"]

        lines.append(
            f"  {label}: {observed} "
            f"(population median {median:.0f})"
        )

    if evidence.get("graph_risk_level"):
        lines.append(
            f"  Entity exposure level: "
            f"{evidence['graph_risk_level']}"
        )

    # ---- model output ----

    lines.append("")
    lines.append("MODEL SCORES (0-100)")
    lines.append(
        f"  Supervised fraud model (XGBoost): "
        f"{state['xgboost_score']:.1f}"
    )
    lines.append(
        f"  Unsupervised anomaly model (Isolation Forest): "
        f"{state['anomaly_score']:.1f}"
    )
    lines.append(
        f"  Entity graph risk for this transaction: "
        f"{state['graph_risk_score']:.1f}"
    )
    lines.append(
        f"  Combined transaction risk: "
        f"{state['final_risk_score']:.1f} "
        f"({state['risk_level']})"
    )
    lines.append(
        f"  Checkout decision: "
        f"{state['recommendation']}"
    )

    # ---- customer layer ----

    if profile:

        lines.append("")
        lines.append("CUSTOMER HISTORY")
        lines.append(
            f"  Membership: {profile['membership']}"
        )
        lines.append(
            f"  Total transactions: "
            f"{profile['txn_count']}"
        )
        lines.append(
            f"  Transactions already scoring high risk: "
            f"{profile['high_risk_txns']} "
            f"({profile['high_risk_share']}%)"
        )
        lines.append(
            f"  Highest transaction risk on record: "
            f"{profile['peak_txn_risk']:.1f}"
        )
        lines.append(
            f"  Returns filed: {profile['return_count']} "
            f"totalling {_money(profile['refund_total'])}"
        )
        lines.append(
            f"  Return rate: {profile['return_rate']:.0%} "
            f"against their own baseline of "
            f"{profile['historical_return_rate']:.0%}"
        )

        lines.append("")
        lines.append("CUSTOMER TYPOLOGY SCORES (0-100)")
        lines.append(
            f"  Transactional fraud: "
            f"{profile['txn_fraud_score']:.1f}"
        )
        lines.append(
            f"  Return abuse: "
            f"{profile['return_abuse_score']:.1f}"
        )
        lines.append(
            f"  Fraud ring: {profile['ring_score']:.1f}"
        )
        lines.append(
            f"  Overall customer risk: "
            f"{profile['customer_risk_score']:.1f} "
            f"({profile['customer_risk_level']})"
        )
        lines.append(
            f"  Dominant typology: "
            f"{profile['primary_driver']}"
        )
        lines.append(
            f"  Account decision: "
            f"{state.get('customer_action')}"
        )

    return "\n".join(lines)


def explain(state):

    evidence = _build_evidence(state)

    prompt = f"""You are a senior retail fraud investigator writing a case note.

Below is the complete case file. It contains every fact available to you.

{evidence}

Write the case note with these four sections:

1. Executive Summary
2. Key Risk Indicators
3. Fraud Assessment
4. Recommended Actions

Rules you must follow:

- Use ONLY the facts in the case file above. Every number you cite must appear there.
- Do NOT invent dates, names, report authors, account numbers, balances, deposits or withdrawals. If a detail is not in the case file, do not mention it.
- Cite the specific evidence behind each claim. Say WHY a score is high by pointing at the underlying fact, such as the amount multiple, the time gap between transactions, or the number of customers sharing the card.
- Distinguish the two decisions clearly. The checkout decision applies to this single transaction. The account decision applies to the customer overall. Do not merge them.
- Keep it professional and concise. Around 250 words.
"""

    response = chat(
        model="gemma2:2b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# -----------------------------------
# Return Counter Case Note
# -----------------------------------

def _build_return_evidence(state):

    features = state.get("return_features", {})

    context = state.get("return_context", {})

    profile = state.get("customer_profile")

    lines = []

    lines.append("RETURN UNDER REVIEW")
    lines.append(f"  Return ID: {state['return_id']}")
    lines.append(
        f"  Original purchase: "
        f"{state['transaction_id']}"
    )
    lines.append(f"  Customer: {state['customer_id']}")

    if context:
        lines.append(
            f"  Refund requested: "
            f"{_money(context['refund_amount'])}"
        )
        lines.append(
            f"  Item kept for {context['days_to_return']} "
            f"days before return (30 day policy)"
        )
        lines.append(
            f"  Reason given: {context['return_reason']}"
        )

    ratio = features.get("refund_ratio")

    if ratio is not None:
        lines.append(
            f"  Refund vs this customer's average "
            f"spend: {ratio:.2f}x"
        )

    lines.append("")
    lines.append(
        "RETURN HISTORY AT THE TIME OF THIS RETURN"
    )
    lines.append(
        f"  Returns filed before this one: "
        f"{features.get('prior_returns', 0):.0f}"
    )
    lines.append(
        f"  Purchases made before this one: "
        f"{features.get('prior_purchases', 0):.0f}"
    )
    lines.append(
        f"  Return rate so far: "
        f"{features.get('running_return_rate', 0):.0%}"
    )
    lines.append(
        f"  Their own declared baseline: "
        f"{features.get('historical_return_rate', 0):.0%}"
    )
    lines.append(
        f"  Returns in the last 30 days: "
        f"{features.get('returns_last_30d', 0):.0f}"
    )

    lines.append("")
    lines.append("MODEL OUTPUT")
    lines.append(
        f"  Return abuse score (0-100): "
        f"{state['return_risk_score']:.1f}"
    )
    lines.append(
        f"  Return counter decision: "
        f"{state['return_decision']}"
    )

    if profile:
        lines.append("")
        lines.append("CUSTOMER CONTEXT")
        lines.append(
            f"  Membership: {profile['membership']}"
        )
        lines.append(
            f"  Lifetime transactions: "
            f"{profile['txn_count']}"
        )
        lines.append(
            f"  Overall customer risk: "
            f"{profile['customer_risk_score']:.1f} "
            f"({profile['customer_risk_level']})"
        )
        lines.append(
            f"  Account decision: "
            f"{state.get('customer_action')}"
        )

    return "\n".join(lines)


def explain_return(state):

    evidence = _build_return_evidence(state)

    prompt = f"""You are a retail returns investigator writing a case note for a refund request that has been held for review.

Below is the complete case file. It contains every fact available to you.

{evidence}

Write the case note with these four sections:

1. Executive Summary
2. Key Risk Indicators
3. Return Abuse Assessment
4. Recommended Actions

Rules you must follow:

- Use ONLY the facts in the case file above. Every number you cite must appear there.
- Do NOT invent dates, names, report authors, account numbers, or item descriptions. If a detail is not in the case file, do not mention it.
- Cite the specific evidence behind each claim. Point at the underlying fact, such as how long the item was kept, the customer's return rate against their own baseline, or the size of the refund.
- Note clearly that this decision is about THIS refund request. The account decision is a separate matter.
- Keep it professional and concise. Around 200 words.
"""

    response = chat(
        model="gemma2:2b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]
