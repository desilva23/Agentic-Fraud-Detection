
# tests/test_routing.py
#
# The alerting policy, tested without a
# webhook, a mailbox or a Jira project.

import pytest

from orchestrator.routing import (
    plan_notifications,
    TRANSACTION_RULES,
    RETURN_RULES,
    CUSTOMER_RULES
)


def channels(plan):
    return {d.channel for d in plan.dispatches}


def test_a_clean_case_notifies_nobody():

    plan = plan_notifications(
        {
            "transaction": "APPROVE",
            "customer": "NO_ACTION"
        }
    )

    assert plan.is_empty


def test_monitor_and_watchlist_stay_silent():

    # Paging a human for every MONITOR is
    # how an alerting system gets muted.
    plan = plan_notifications(
        {
            "transaction": "MONITOR",
            "customer": "WATCHLIST"
        }
    )

    assert plan.is_empty


def test_block_reaches_every_channel():

    plan = plan_notifications(
        {"transaction": "BLOCK", "customer": "NO_ACTION"}
    )

    assert plan.severity == "CRITICAL"
    assert channels(plan) == {"slack", "jira", "email"}


def test_severity_takes_the_highest_not_the_last():

    plan = plan_notifications(
        {
            "transaction": "MANUAL_REVIEW",   # HIGH
            "customer": "INVESTIGATE_RING"    # CRITICAL
        }
    )

    assert plan.severity == "CRITICAL"


def test_one_slack_message_per_case():

    # Three decisions firing at once must not
    # mean three pings in the same channel.
    plan = plan_notifications(
        {
            "transaction": "BLOCK",
            "customer": "SUSPEND_ACCOUNT"
        }
    )

    slack = [
        d for d in plan.dispatches
        if d.channel == "slack"
    ]

    assert len(slack) == 1


def test_separate_ticket_per_investigation_type():

    plan = plan_notifications(
        {
            "transaction": "BLOCK",           # CARD_FRAUD
            "customer": "INVESTIGATE_RING"    # RING
        }
    )

    tickets = sorted(
        d.ticket_type for d in plan.dispatches
        if d.channel == "jira"
    )

    assert tickets == ["CARD_FRAUD", "RING_INVESTIGATION"]


def test_each_team_is_mailed_once():

    plan = plan_notifications(
        {
            "return": "DENY_REFUND",          # returns
            "customer": "RESTRICT_RETURNS"    # returns
        }
    )

    groups = [
        d.email_group for d in plan.dispatches
        if d.channel == "email"
    ]

    assert groups == ["returns"]


def test_return_abuse_routes_to_the_returns_desk():

    plan = plan_notifications(
        {
            "return": "DENY_REFUND",
            "customer": "NO_ACTION"
        }
    )

    groups = {
        d.email_group for d in plan.dispatches
        if d.channel == "email"
    }

    assert groups == {"returns"}


def test_ring_routes_to_the_ring_queue():

    plan = plan_notifications(
        {
            "transaction": "APPROVE",
            "customer": "INVESTIGATE_RING"
        }
    )

    groups = {
        d.email_group for d in plan.dispatches
        if d.channel == "email"
    }

    assert groups == {"ring_investigations"}


def test_an_unknown_decision_does_not_explode():

    plan = plan_notifications(
        {"transaction": "SOMETHING_NEW"}
    )

    assert plan.is_empty


def test_every_decision_the_agents_emit_has_a_rule():

    # A new decision string must be given a
    # rule (even an explicitly silent one)
    # rather than quietly notifying nobody.

    from agents.decision_agent import (
        get_decision,
        get_return_decision,
        get_customer_action
    )

    checkout = {
        get_decision(s) for s in range(0, 101)
    }
    assert checkout <= set(TRANSACTION_RULES)

    counter = {
        get_return_decision(s) for s in range(0, 101)
    }
    assert counter <= set(RETURN_RULES)

    accounts = set()
    for score in range(0, 101, 5):
        for ring in (0, 100):
            for abuse in (0, 100):
                accounts.add(
                    get_customer_action(
                        {
                            "customer_risk_score": score,
                            "ring_score": ring,
                            "return_abuse_score": abuse
                        }
                    )
                )
    assert accounts <= set(CUSTOMER_RULES)
