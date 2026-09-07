
# ui/app.py
#
# Fraud desk console.
#
# Run with:  streamlit run ui/app.py
#
# Scoring is instant, so it happens on every
# rerun. The two LLM calls - the case note
# and the routing agent - are slow and are
# only made when an analyst asks for them.

import sys

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On Streamlit Cloud there is no .env file at
# all - credentials live in the app's Secrets
# box instead, exposed as st.secrets. Every
# channel below reads os.environ, so cloud
# secrets are mirrored in before anything
# else runs. Locally this block does nothing:
# a fresh checkout has no .streamlit/secrets.toml,
# and st.secrets raises for that rather than
# returning empty, which is why this is guarded.
import os

try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass

import config  # noqa: F401  - pulls .env into the environment

from ui import loaders
from ui.safety import route_button_disabled

st.set_page_config(
    page_title="Fraud desk",
    page_icon="🕸️",
    layout="wide"
)

# ---------------------------------------
# Small shared bits
# ---------------------------------------

LEVEL_COLOUR = {
    "CRITICAL": "#C0342B",
    "HIGH": "#8F5B04",
    "MEDIUM": "#3C6191",
    "LOW": "#2B6B54"
}

ACTION_COLOUR = {
    "BLOCK": "#C0342B",
    "DENY_REFUND": "#C0342B",
    "SUSPEND_ACCOUNT": "#C0342B",
    "INVESTIGATE_RING": "#C0342B",
    "MANUAL_REVIEW": "#8F5B04",
    "MANUAL_INSPECTION": "#8F5B04",
    "RESTRICT_RETURNS": "#8F5B04",
    "MONITOR": "#3C6191",
    "REFUND_WITH_FLAG": "#3C6191",
    "INVESTIGATE_ACCOUNT": "#3C6191",
    "WATCHLIST": "#3C6191",
    "APPROVE": "#2B6B54",
    "APPROVE_REFUND": "#2B6B54",
    "NO_ACTION": "#2B6B54"
}


def score_bars(rows, value_label="Score", extra=None):

    """Scores on a fixed 0-100 scale.

    st.bar_chart autoscales its axis - with a
    single high value it stretched to 200 and
    every bar read as half its true length.
    A progress column is pinned to the range
    the scores actually live in.
    """

    frame = pd.DataFrame(rows)

    config = {
        value_label: st.column_config.ProgressColumn(
            value_label,
            min_value=0,
            max_value=100,
            format="%.1f"
        )
    }

    if extra:
        config[extra] = st.column_config.NumberColumn(
            extra, format="%.2f"
        )

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config=config
    )


def chip(text, colour):

    st.markdown(
        f"<span style='background:{colour}1A;color:{colour};"
        f"font-family:ui-monospace,monospace;font-size:0.78rem;"
        f"font-weight:600;padding:0.18rem 0.55rem;"
        f"border-radius:3px;white-space:nowrap'>{text}</span>",
        unsafe_allow_html=True
    )


def money(value):
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return "—"


def evidence_table(rows):

    """Label/value pairs, not tabular data.

    A dataframe brings sort, resize and scroll
    chrome that six static rows have no use
    for, and it clips the value column when
    the pane gets narrow.
    """

    body = "".join(
        f"<tr>"
        f"<td style='padding:.34rem .8rem .34rem 0;"
        f"color:var(--text-color);opacity:.72;"
        f"border-bottom:1px solid rgba(128,128,128,.18);"
        f"font-size:.82rem'>{label}</td>"
        f"<td style='padding:.34rem 0;text-align:right;"
        f"font-family:ui-monospace,SFMono-Regular,monospace;"
        f"font-size:.82rem;font-variant-numeric:tabular-nums;"
        f"border-bottom:1px solid rgba(128,128,128,.18);"
        f"white-space:nowrap'>{value}</td>"
        f"</tr>"
        for label, value in rows
    )

    st.markdown(
        f"<table style='width:100%;border-collapse:collapse'>"
        f"{body}</table>",
        unsafe_allow_html=True
    )


# ---------------------------------------
# Sidebar
# ---------------------------------------

with st.sidebar:

    st.markdown("### Fraud desk")

    summary = loaders.dataset_summary()

    st.caption(
        f"{summary['transactions']:,} transactions &middot; "
        f"{summary['returns']:,} returns &middot; "
        f"{summary['base_rate']:.2%} fraud",
        unsafe_allow_html=True
    )

    st.divider()

    from integrations import registry

    status = registry.channel_status()

    st.markdown("**Alert channels**")

    if status["dry_run"]:
        st.info(
            "Dry run — nothing is sent.",
            icon=":material/visibility_off:"
        )

    for name, state in status["channels"].items():
        if state == "configured":
            st.success(name, icon=":material/check:")
        else:
            st.caption(f"{name} — {state}")

    st.divider()

    st.caption(
        "Scores update instantly. Case notes and "
        "routing call a local model and take a "
        "few seconds."
    )


# ---------------------------------------
# Header
# ---------------------------------------

st.title("Fraud desk")

tab_txn, tab_ret, tab_perf = st.tabs(
    ["Checkout queue", "Returns counter", "Model performance"]
)


# ---------------------------------------
# Shared case rendering
# ---------------------------------------

def render_scores(case, kind):

    if kind == "transaction":
        cols = st.columns(4)
        with cols[0]:
            st.metric(
                "Transaction risk",
                f"{case['final_risk_score']:.1f}"
            )
            chip(
                case["risk_level"],
                LEVEL_COLOUR.get(case["risk_level"], "#59626F")
            )
        with cols[1]:
            st.metric(
                "Customer risk",
                f"{case['customer_risk_score']:.1f}"
                if case["customer_risk_score"] is not None
                else "—"
            )
            if case["customer_risk_level"]:
                chip(
                    case["customer_risk_level"],
                    LEVEL_COLOUR.get(
                        case["customer_risk_level"], "#59626F"
                    )
                )
        with cols[2]:
            st.caption("Checkout decision")
            chip(
                case["recommendation"],
                ACTION_COLOUR.get(case["recommendation"], "#59626F")
            )
        with cols[3]:
            st.caption("Account decision")
            chip(
                case["customer_action"],
                ACTION_COLOUR.get(case["customer_action"], "#59626F")
            )

        wx, wa, wg = loaders.agents()["weights"]

        st.caption("How the blend reached that number")

        score_bars(
            {
                "Model": [
                    "XGBoost", "Anomaly", "Entity graph"
                ],
                "Score": [
                    case["xgboost_score"],
                    case["anomaly_score"],
                    case["graph_risk_score"]
                ],
                "Weight": [wx, wa, wg]
            },
            extra="Weight"
        )

    else:
        cols = st.columns(4)
        cols[0].metric(
            "Return abuse score",
            f"{case['return_risk_score']:.1f}"
        )
        with cols[1]:
            st.metric(
                "Customer risk",
                f"{case['customer_risk_score']:.1f}"
                if case["customer_risk_score"] is not None
                else "—"
            )
            if case["customer_risk_level"]:
                chip(
                    case["customer_risk_level"],
                    LEVEL_COLOUR.get(
                        case["customer_risk_level"], "#59626F"
                    )
                )
        with cols[2]:
            st.caption("Counter decision")
            chip(
                case["return_decision"],
                ACTION_COLOUR.get(case["return_decision"], "#59626F")
            )
        with cols[3]:
            st.caption("Account decision")
            chip(
                case["customer_action"],
                ACTION_COLOUR.get(case["customer_action"], "#59626F")
            )


def render_typologies(case):

    profile = case.get("customer_profile")

    if not profile:
        return

    st.markdown("**Customer typologies**")

    st.caption(
        "The account layer scores three separately and "
        "takes the worst, not the average."
    )

    score_bars(
        {
            "Typology": [
                "Transactional fraud",
                "Return abuse",
                "Fraud ring"
            ],
            "Score": [
                profile["txn_fraud_score"],
                profile["return_abuse_score"],
                profile["ring_score"]
            ]
        }
    )

    st.caption(
        f"Dominant typology: **{profile['primary_driver']}** "
        f"&nbsp;·&nbsp; {profile['txn_count']} transactions "
        f"&nbsp;·&nbsp; {profile['return_count']} returns "
        f"&nbsp;·&nbsp; return rate {profile['return_rate']:.0%} "
        f"against a {profile['historical_return_rate']:.0%} baseline",
        unsafe_allow_html=True
    )


def render_actions(case, kind, key):

    """The two slow paths, behind explicit clicks."""

    st.markdown("**Investigate**")

    left, right = st.columns(2)

    note_key = f"note_{key}"
    route_key = f"route_{key}"

    if left.button(
        "Write case note",
        key=f"btn_note_{key}",
        width="stretch"
    ):
        with st.spinner("Local model is writing the case note…"):
            try:
                if kind == "transaction":
                    from agents.explainability_agent import explain
                    st.session_state[note_key] = explain(case)
                else:
                    from agents.explainability_agent import (
                        explain_return
                    )
                    st.session_state[note_key] = explain_return(case)
            except Exception as error:
                st.session_state[note_key] = (
                    f"Case note unavailable — {type(error).__name__}: "
                    f"{error}\n\nIs GROQ_API_KEY set?"
                )

    from integrations.base import dry_run_enabled

    live = not dry_run_enabled()

    confirm_key = f"confirm_live_{key}"

    with right:

        if live:

            st.warning(
                "**Live** — this will send a real "
                "Slack message, Jira ticket(s) and "
                "email(s). Nothing simulated here.",
                icon=":material/warning:"
            )

            confirmed = st.checkbox(
                "I understand this sends real "
                "notifications for this case",
                key=confirm_key
            )

        else:

            confirmed = True

            st.caption(
                "Dry run — shows what would be sent "
                "without sending anything."
            )

        if st.button(
            "Route this case",
            key=f"btn_route_{key}",
            width="stretch",
            disabled=route_button_disabled(
                live, confirmed
            ),
            type="primary" if live else "secondary"
        ):
            with st.spinner(
                "Routing agent is choosing channels…"
            ):
                st.session_state[route_key] = route(
                    case, kind
                )

    if st.session_state.get(route_key):
        render_routing(st.session_state[route_key])

    if st.session_state.get(note_key):
        st.markdown("**Investigator case note**")
        st.markdown(st.session_state[note_key])


def route(case, kind):

    from orchestrator.routing import (
        mandatory_floor,
        merge_with_floor,
        policy_is_silent,
        plan_notifications,
        Plan
    )
    from orchestrator.case_builder import (
        build_transaction_alert,
        build_return_alert
    )
    from integrations import registry

    if kind == "transaction":
        decisions = {
            "transaction": case["recommendation"],
            "customer": case["customer_action"]
        }
    else:
        decisions = {
            "return": case["return_decision"],
            "customer": case["customer_action"]
        }

    floor = mandatory_floor(decisions)

    if policy_is_silent(decisions):
        chosen = Plan("LOW", [], [])
        chosen.decided_by = "policy"
        chosen.rationale = "no rule fired"
    else:
        from agents import routing_agent
        chosen, _ = routing_agent.decide(
            case, kind, decisions, floor
        )

    plan = merge_with_floor(chosen, floor)

    if plan.is_empty:
        return {"plan": plan, "log": []}

    alert = (
        build_transaction_alert(case, plan)
        if kind == "transaction"
        else build_return_alert(case, plan)
    )

    log = [
        registry.build(dispatch).send(alert)
        for dispatch in plan.dispatches
    ]

    return {"plan": plan, "log": log}


def render_routing(result):

    plan = result["plan"]

    st.markdown("**Routing**")

    head = st.columns([1, 1, 3])
    with head[0]:
        st.caption("Severity")
        chip(plan.severity, LEVEL_COLOUR.get(plan.severity, "#59626F"))
    with head[1]:
        st.caption("Decided by")
        chip(plan.decided_by, "#59626F")
    with head[2]:
        st.caption("Rationale")
        st.write(plan.rationale or "—")

    if not result["log"]:
        st.success(
            "No notification required — this case is cleared.",
            icon=":material/check_circle:"
        )
        return

    rows = []

    for entry in result["log"]:
        payload = entry["payload"]

        if entry["channel"] == "jira":
            target = payload["summary"]
        elif entry["channel"] == "email":
            target = (
                f"{payload['group']} → "
                f"{', '.join(payload['to']) or 'no recipients'}"
            )
        else:
            target = payload["text"]

        rows.append(
            {
                "Channel": entry["channel"],
                "Status": entry["status"],
                "Would send": target,
                "Note": entry.get("reason", "")
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch"
    )


# ---------------------------------------
# TAB 1 — checkout queue
# ---------------------------------------

with tab_txn:

    queue = loaders.transaction_queue()

    search = st.text_input(
        "Find a transaction or customer",
        placeholder="RF00183 or C00357",
        key="txn_search"
    )

    controls = st.columns(3)

    levels = controls[0].multiselect(
        "Risk level",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH"]
    )

    min_risk = controls[1].slider(
        "Minimum risk", 0, 100, 60
    )

    only_fraud = controls[2].checkbox(
        "Labelled fraud only", value=False
    )

    view = queue[
        queue.risk_level.isin(levels)
        & (queue.final_risk_score >= min_risk)
    ]

    if only_fraud:
        view = view[view.fraud_label == 1]

    if search.strip():
        term = search.strip().upper()
        view = view[
            view.transaction_id.str.upper().str.contains(term)
            | view.customer_id.str.upper().str.contains(term)
        ]

    view = view.sort_values(
        "final_risk_score", ascending=False
    )

    st.caption(
        f"**{len(view):,}** of {len(queue):,} transactions "
        f"match. Highest risk first.",
        unsafe_allow_html=True
    )

    selection = st.dataframe(
        view[
            [
                "transaction_id",
                "customer_id",
                "timestamp",
                "amount",
                "category",
                "xgboost_score",
                "anomaly_score",
                "graph_risk_score",
                "final_risk_score",
                "risk_level"
            ]
        ].head(300),
        hide_index=True,
        width="stretch",
        height=280,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "transaction_id": "Transaction",
            "customer_id": "Customer",
            "timestamp": st.column_config.DatetimeColumn(
                "When", format="MMM D, HH:mm"
            ),
            "amount": st.column_config.NumberColumn(
                "Amount", format="%d"
            ),
            "category": "Category",
            "xgboost_score": st.column_config.NumberColumn(
                "XGB", format="%.1f"
            ),
            "anomaly_score": st.column_config.NumberColumn(
                "Anomaly", format="%.1f"
            ),
            "graph_risk_score": st.column_config.NumberColumn(
                "Graph", format="%.1f"
            ),
            "final_risk_score": st.column_config.ProgressColumn(
                "Risk", min_value=0, max_value=100, format="%.1f"
            ),
            "risk_level": "Level"
        }
    )

    rows = selection.selection.rows if selection else []

    if not rows:
        st.info(
            "Select a row to open the case.",
            icon=":material/touch_app:"
        )
    else:
        chosen_id = view.head(300).iloc[rows[0]].transaction_id

        st.divider()

        case = loaders.score_transaction(chosen_id)

        context = case["transaction_context"]
        features = case["features"]
        evidence = case["graph_evidence"]

        st.subheader(f"Transaction {chosen_id}")
        st.caption(
            f"Customer `{case['customer_id']}` &nbsp;·&nbsp; "
            f"{money(context.get('amount'))} of "
            f"{context.get('category')} &nbsp;·&nbsp; "
            f"{context.get('timestamp')}",
            unsafe_allow_html=True
        )

        render_scores(case, "transaction")

        left, right = st.columns(2)

        with left:
            st.markdown("**Why this scored**")
            evidence_table(
                [
                    ["Amount", money(context.get("amount"))],
                    [
                        "Vs this customer's average",
                        f"{features.get('amount_ratio', 0):.2f}×"
                    ],
                    [
                        "Vs the category median",
                        f"{features.get('category_amount_ratio', 0):.2f}×"
                    ],
                    [
                        "Time since previous purchase",
                        f"{features.get('secs_since_prev_txn', 0) / 3600:.1f} h"
                    ],
                    [
                        "Purchases in the preceding hour",
                        f"{features.get('txn_count_1h', 0):.0f}"
                    ],
                    [
                        "Hour of day",
                        f"{features.get('hour_of_day', 0):.0f}:00"
                    ]
                ]
            )

        with right:
            st.markdown("**Shared entity exposure**")
            evidence_table(
                [
                    [
                        "Customers on this card",
                        evidence.get("card_concentration", "—")
                    ],
                    [
                        "…in the last 24 hours",
                        f"{features.get('card_customers_24h', 0):.0f}"
                    ],
                    [
                        "Customers at this address",
                        evidence.get("address_concentration", "—")
                    ],
                    [
                        "Customers on this device",
                        evidence.get("device_concentration", "—")
                    ],
                    [
                        "Exposure level",
                        evidence.get("graph_risk_level", "—")
                    ],
                    ["Typical for one entity", "1"]
                ]
            )

        render_typologies(case)

        st.divider()

        render_actions(case, "transaction", chosen_id)


# ---------------------------------------
# TAB 2 — returns counter
# ---------------------------------------

with tab_ret:

    returns = loaders.return_queue()

    return_search = st.text_input(
        "Find a return or customer",
        placeholder="R002593 or C02921",
        key="ret_search"
    )

    controls = st.columns(2)

    min_return_risk = controls[0].slider(
        "Minimum abuse score", 0, 100, 60
    )

    only_abusive = controls[1].checkbox(
        "Labelled abuse only", value=False
    )

    rview = returns[
        returns.return_risk_score >= min_return_risk
    ]

    if only_abusive:
        rview = rview[rview.return_abuse == 1]

    if return_search.strip():
        term = return_search.strip().upper()
        rview = rview[
            rview.return_id.str.upper().str.contains(term)
            | rview.customer_id.str.upper().str.contains(term)
        ]

    rview = rview.sort_values(
        "return_risk_score", ascending=False
    )

    st.caption(
        f"**{len(rview):,}** of {len(returns):,} refund "
        f"requests match.",
        unsafe_allow_html=True
    )

    rsel = st.dataframe(
        rview[
            [
                "return_id",
                "transaction_id",
                "customer_id",
                "refund_amount",
                "days_to_return",
                "return_reason",
                "running_return_rate",
                "return_risk_score"
            ]
        ].head(300),
        hide_index=True,
        width="stretch",
        height=280,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "return_id": "Return",
            "transaction_id": "Purchase",
            "customer_id": "Customer",
            "refund_amount": st.column_config.NumberColumn(
                "Refund", format="%d"
            ),
            "days_to_return": st.column_config.NumberColumn(
                "Days kept", format="%d"
            ),
            "return_reason": "Reason",
            "running_return_rate": st.column_config.NumberColumn(
                "Return rate", format="%.0f%%"
            ),
            "return_risk_score": st.column_config.ProgressColumn(
                "Abuse score", min_value=0, max_value=100,
                format="%.1f"
            )
        }
    )

    rrows = rsel.selection.rows if rsel else []

    if not rrows:
        st.info(
            "Select a refund request to open it.",
            icon=":material/touch_app:"
        )
    else:
        chosen_return = rview.head(300).iloc[rrows[0]].return_id

        st.divider()

        case = loaders.score_return_case(chosen_return)

        context = case["return_context"]
        features = case["return_features"]

        st.subheader(f"Return {chosen_return}")
        st.caption(
            f"Customer `{case['customer_id']}` &nbsp;·&nbsp; "
            f"refund of {money(context.get('refund_amount'))} "
            f"on purchase `{case['transaction_id']}`",
            unsafe_allow_html=True
        )

        render_scores(case, "return")

        left, right = st.columns(2)

        with left:
            st.markdown("**The refund request**")
            evidence_table(
                [
                    ["Refund", money(context.get("refund_amount"))],
                    [
                        "Item kept",
                        f"{context.get('days_to_return')} days "
                        f"of a 30 day policy"
                    ],
                    ["Reason given", context.get("return_reason")],
                    [
                        "Vs their average spend",
                        f"{features.get('refund_ratio', 0):.2f}×"
                    ]
                ]
            )

        with right:
            st.markdown("**History at the time of this return**")
            evidence_table(
                [
                    [
                        "Returns filed before this",
                        f"{features.get('prior_returns', 0):.0f}"
                    ],
                    [
                        "Purchases before this",
                        f"{features.get('prior_purchases', 0):.0f}"
                    ],
                    [
                        "Return rate so far",
                        f"{features.get('running_return_rate', 0):.0%}"
                    ],
                    [
                        "Their own baseline",
                        f"{features.get('historical_return_rate', 0):.0%}"
                    ],
                    [
                        "Returns in the last 30 days",
                        f"{features.get('returns_last_30d', 0):.0f}"
                    ]
                ]
            )

        render_typologies(case)

        st.divider()

        render_actions(case, "return", chosen_return)


# ---------------------------------------
# TAB 3 — model performance
# ---------------------------------------

with tab_perf:

    summary = loaders.dataset_summary()
    queue = loaders.transaction_queue()

    cols = st.columns(4)
    cols[0].metric("Customers", f"{summary['customers']:,}")
    cols[1].metric("Transactions", f"{summary['transactions']:,}")
    cols[2].metric("Returns", f"{summary['returns']:,}")
    cols[3].metric(
        "Fraud base rate", f"{summary['base_rate']:.2%}"
    )

    st.caption(
        "A realistic base rate. Precision measured on a "
        "20%-fraud dataset would look far better than it "
        "has any right to."
    )

    st.divider()

    threshold = st.slider(
        "Decision threshold", 0, 100, 60,
        help="Where MANUAL_REVIEW begins."
    )

    flagged = queue[queue.final_risk_score >= threshold]

    fraud = queue[queue.fraud_label == 1]
    clean = queue[queue.fraud_label == 0]

    recall = (
        (fraud.final_risk_score >= threshold).mean()
        if len(fraud) else 0
    )
    fpr = (
        (clean.final_risk_score >= threshold).mean()
        if len(clean) else 0
    )
    precision = (
        flagged.fraud_label.mean() if len(flagged) else 0
    )

    m = st.columns(4)
    m[0].metric("Recall", f"{recall:.1%}")
    m[1].metric("Precision", f"{precision:.1%}")
    m[2].metric("False positive rate", f"{fpr:.3%}")
    m[3].metric("Cases flagged", f"{len(flagged):,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("**Recall by fraud typology**")

        by_type = (
            fraud.groupby("fraud_type")
            .apply(
                lambda g: (
                    g.final_risk_score >= threshold
                ).mean() * 100,
                include_groups=False
            )
            .sort_values(ascending=False)
            .rename("recall %")
        )

        st.bar_chart(by_type, horizontal=True, height=220)

        st.caption(
            "Return abuse is low here by design — an abused "
            "purchase looks ordinary at the till. The returns "
            "counter catches it later."
        )

    with right:
        st.markdown("**Where cases land**")

        counts = (
            queue.risk_level.value_counts()
            .reindex(
                ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            )
            .fillna(0)
            .rename("transactions")
        )

        st.bar_chart(counts, horizontal=True, height=220)

        st.caption(
            "Most traffic is scored and then deliberately "
            "notifies nobody."
        )
