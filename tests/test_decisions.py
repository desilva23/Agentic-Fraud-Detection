
# tests/test_decisions.py

from agents.decision_agent import (
    get_decision,
    get_return_decision,
    get_customer_action,
    TYPOLOGY_TRIGGER,
    RING_TRIGGER
)


def _rank(actions, value):
    return actions.index(value)


def test_checkout_decision_is_monotonic():

    order = [
        "APPROVE",
        "MONITOR",
        "MANUAL_REVIEW",
        "BLOCK"
    ]

    previous = 0

    for score in range(0, 101):
        current = _rank(order, get_decision(score))
        assert current >= previous
        previous = current


def test_return_decision_is_monotonic():

    order = [
        "APPROVE_REFUND",
        "REFUND_WITH_FLAG",
        "MANUAL_INSPECTION",
        "DENY_REFUND"
    ]

    previous = 0

    for score in range(0, 101):
        current = _rank(order, get_return_decision(score))
        assert current >= previous
        previous = current


def _profile(**kwargs):
    base = {
        "customer_risk_score": 0,
        "ring_score": 0,
        "return_abuse_score": 0
    }
    base.update(kwargs)
    return base


def test_a_clean_customer_is_left_alone():

    assert get_customer_action(
        _profile()
    ) == "NO_ACTION"


def test_typology_fires_without_a_high_total():

    # This is the bug the gating used to
    # hide: a serial returner whose
    # purchases all look ordinary carries a
    # strong return signal and a mediocre
    # total, and was landing on a watchlist
    # instead of having returns restricted.
    assert get_customer_action(
        _profile(
            customer_risk_score=40,
            return_abuse_score=TYPOLOGY_TRIGGER
        )
    ) == "RESTRICT_RETURNS"


def test_ring_outranks_return_abuse():

    assert get_customer_action(
        _profile(
            customer_risk_score=90,
            ring_score=RING_TRIGGER,
            return_abuse_score=100
        )
    ) == "INVESTIGATE_RING"


def test_missing_profile_is_safe():

    assert get_customer_action(None) == "NO_ACTION"
