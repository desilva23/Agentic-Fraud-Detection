
# orchestrator/nodes.py

from langgraph_workflow.workflow import graph as checkout_graph
from langgraph_workflow.return_workflow import return_graph

from orchestrator.routing import (
    plan_notifications,
    policy_is_silent,
    mandatory_floor,
    merge_with_floor,
    Dispatch,
    Plan
)

from agents import routing_agent

import os

# Pulls .env into the environment.
import config  # noqa: F401


def routing_agent_enabled():

    return os.getenv(
        "ROUTING_AGENT_ENABLED",
        "true"
    ).strip().lower() != "false"
from orchestrator.case_builder import (
    build_transaction_alert,
    build_return_alert
)

from integrations import registry


def classify_node(state):

    if state.get("return_id"):
        state["event_type"] = "return"

    elif state.get("transaction_id"):
        state["event_type"] = "transaction"

    else:
        raise ValueError(
            "Orchestrator needs a transaction_id "
            "or a return_id"
        )

    return state


def route_event(state):

    return state["event_type"]


def score_transaction_node(state):

    state["case"] = dict(
        checkout_graph.invoke(
            {"transaction_id": state["transaction_id"]}
        )
    )

    return state


def score_return_node(state):

    state["case"] = dict(
        return_graph.invoke(
            {"return_id": state["return_id"]}
        )
    )

    return state


def plan_node(state):

    case = state["case"]

    if state["event_type"] == "transaction":
        decisions = {
            "transaction": case.get("recommendation"),
            "customer": case.get("customer_action")
        }
    else:
        decisions = {
            "return": case.get("return_decision"),
            "customer": case.get("customer_action")
        }

    # The floor is committed before the model
    # is asked, so an unparseable answer can
    # never drop a critical alert.
    floor = mandatory_floor(decisions)

    if policy_is_silent(decisions):
        # Nothing fired. Don't spend a model
        # call, and don't let one invent work.
        chosen = Plan("LOW", [], [])
        chosen.decided_by = "policy"
        chosen.rationale = "no rule fired"
        note = chosen.rationale

    elif routing_agent_enabled():
        chosen, note = routing_agent.decide(
            case,
            state["event_type"],
            decisions,
            floor
        )
    else:
        chosen = plan_notifications(decisions)
        note = "routing agent disabled"

    plan = merge_with_floor(chosen, floor)

    state["severity"] = plan.severity
    state["reasons"] = plan.reasons
    state["decided_by"] = plan.decided_by
    state["rationale"] = plan.rationale or note
    state["dispatches"] = [
        {
            "channel": d.channel,
            "ticket_type": d.ticket_type,
            "email_group": d.email_group
        }
        for d in plan.dispatches
    ]

    return state


def dispatch_node(state):

    # Rebuilt from plain state rather than
    # handed over as an object. LangGraph
    # only carries declared keys between
    # nodes, and a serialisable state is
    # what makes checkpointing possible.

    plan = Plan(
        severity=state["severity"],
        reasons=state["reasons"],
        decided_by=state.get("decided_by", "policy"),
        rationale=state.get("rationale", ""),
        dispatches=[
            Dispatch(
                channel=entry["channel"],
                ticket_type=entry.get("ticket_type"),
                email_group=entry.get("email_group")
            )
            for entry in state["dispatches"]
        ]
    )

    if plan.is_empty:
        state["delivery_log"] = []
        state["outcome"] = (
            "No notification required "
            f"({state['event_type']} cleared)"
        )
        return state

    if state["event_type"] == "transaction":
        alert = build_transaction_alert(state["case"], plan)
    else:
        alert = build_return_alert(state["case"], plan)

    log = []

    for dispatch in plan.dispatches:
        notifier = registry.build(dispatch)
        log.append(notifier.send(alert))

    state["delivery_log"] = log

    statuses = {entry["status"] for entry in log}

    state["outcome"] = (
        f"{plan.severity}: "
        f"{len(log)} channel(s) -> "
        + ", ".join(sorted(statuses))
    )

    return state
