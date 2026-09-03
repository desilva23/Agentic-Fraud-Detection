
# orchestrator/case_builder.py
#
# Turns a scored workflow result into the
# neutral Alert every channel renders.

from integrations.alert import Alert


def _money(value):
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return str(value)


def build_transaction_alert(state, plan):

    features = state.get("features") or {}
    context = state.get("transaction_context") or {}
    evidence = state.get("graph_evidence") or {}
    profile = state.get("customer_profile") or {}

    fields = {
        "Amount": _money(context.get("amount")),
        "Category": context.get("category"),
        "Timestamp": context.get("timestamp"),
        "Vs customer average":
            f"{features.get('amount_ratio', 0):.2f}x",
        "Vs category median":
            f"{features.get('category_amount_ratio', 0):.2f}x",
        "Txns in preceding hour":
            f"{features.get('txn_count_1h', 0):.0f}",
        "Customers on this card":
            evidence.get("card_concentration"),
        "Customers on this card in 24h":
            f"{features.get('card_customers_24h', 0):.0f}",
        "XGBoost score": state.get("xgboost_score"),
        "Anomaly score": state.get("anomaly_score"),
        "Entity graph risk": state.get("graph_risk_score"),
        "Transaction risk":
            f"{state.get('final_risk_score')} "
            f"({state.get('risk_level')})"
    }

    if profile:
        fields["Customer risk"] = (
            f"{profile.get('customer_risk_score')} "
            f"({profile.get('customer_risk_level')})"
        )
        fields["Dominant typology"] = profile.get(
            "primary_driver"
        )

    return Alert(
        case_id=state["transaction_id"],
        case_type="transaction",
        customer_id=state.get("customer_id", ""),
        severity=plan.severity,
        title=(
            f"Transaction {state['transaction_id']} "
            f"- {state.get('recommendation')}"
        ),
        summary=(
            f"Customer {state.get('customer_id')} scored "
            f"{state.get('final_risk_score')} "
            f"({state.get('risk_level')}) at checkout. "
            f"Decision: {state.get('recommendation')}."
        ),
        evidence={
            k: v for k, v in fields.items()
            if v is not None
        },
        reasons=plan.reasons,
        actions={
            "Checkout": state.get("recommendation"),
            "Account": state.get("customer_action")
        },
        case_note=state.get("explanation", ""),
        routed_by=plan.decided_by
    )


def build_return_alert(state, plan):

    features = state.get("return_features") or {}
    context = state.get("return_context") or {}
    profile = state.get("customer_profile") or {}

    fields = {
        "Refund requested":
            _money(context.get("refund_amount")),
        "Days kept":
            f"{context.get('days_to_return')} "
            f"of a 30 day policy",
        "Reason given": context.get("return_reason"),
        "Return rate so far":
            f"{features.get('running_return_rate', 0):.0%}",
        "Their own baseline":
            f"{features.get('historical_return_rate', 0):.0%}",
        "Returns filed before this":
            f"{features.get('prior_returns', 0):.0f}",
        "Returns in last 30 days":
            f"{features.get('returns_last_30d', 0):.0f}",
        "Return abuse score":
            state.get("return_risk_score")
    }

    if profile:
        fields["Customer risk"] = (
            f"{profile.get('customer_risk_score')} "
            f"({profile.get('customer_risk_level')})"
        )

    return Alert(
        case_id=state["return_id"],
        case_type="return",
        customer_id=state.get("customer_id", ""),
        severity=plan.severity,
        title=(
            f"Return {state['return_id']} "
            f"- {state.get('return_decision')}"
        ),
        summary=(
            f"Customer {state.get('customer_id')} requested a "
            f"refund on {state.get('transaction_id')}. "
            f"Return abuse score "
            f"{state.get('return_risk_score')}. "
            f"Decision: {state.get('return_decision')}."
        ),
        evidence={
            k: v for k, v in fields.items()
            if v is not None
        },
        reasons=plan.reasons,
        actions={
            "Return counter": state.get("return_decision"),
            "Account": state.get("customer_action")
        },
        case_note=state.get("explanation", ""),
        routed_by=plan.decided_by
    )
