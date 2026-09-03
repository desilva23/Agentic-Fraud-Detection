
# tests/test_routing_agent.py
#
# The routing agent decides the middle band.
# These tests pin the edges it must not
# cross, with the model mocked so they stay
# fast and deterministic.

import pytest

from agents import routing_agent

from orchestrator.routing import (
    Dispatch,
    Plan,
    plan_notifications,
    mandatory_floor,
    merge_with_floor,
    policy_is_silent,
    dedupe
)


def reply(text):
    return {"message": {"content": text}}


def mock_model(monkeypatch, text):
    monkeypatch.setattr(
        routing_agent,
        "chat",
        lambda **kwargs: reply(text)
    )


CRITICAL_CASE = {
    "transaction": "BLOCK",
    "customer": "INVESTIGATE_RING"
}

MIDDLE_CASE = {
    "transaction": "MANUAL_REVIEW",
    "customer": "WATCHLIST"
}

SILENT_CASE = {
    "transaction": "APPROVE",
    "customer": "NO_ACTION"
}


# ---------- the floor ----------

def test_agent_cannot_silence_a_critical_case(monkeypatch):

    mock_model(
        monkeypatch,
        '{"severity":"LOW","channels":[],'
        '"rationale":"looks fine to me"}'
    )

    floor = mandatory_floor(CRITICAL_CASE)

    chosen, note = routing_agent.decide(
        {}, "transaction", CRITICAL_CASE, floor
    )

    plan = merge_with_floor(chosen, floor)

    assert not plan.is_empty
    assert {d.channel for d in plan.dispatches} == {
        "slack", "jira", "email"
    }


def test_agent_may_add_above_the_floor(monkeypatch):

    mock_model(
        monkeypatch,
        '{"severity":"CRITICAL","channels":['
        '{"channel":"email","email_group":"returns"}],'
        '"rationale":"returns desk too"}'
    )

    floor = mandatory_floor(CRITICAL_CASE)

    chosen, _ = routing_agent.decide(
        {}, "transaction", CRITICAL_CASE, floor
    )

    plan = merge_with_floor(chosen, floor)

    groups = {
        d.email_group for d in plan.dispatches
        if d.channel == "email"
    }

    # floor teams kept, agent's team added
    assert "returns" in groups
    assert "ring_investigations" in groups


# ---------- the ceiling ----------

def test_a_case_no_rule_fires_on_is_silent():

    assert policy_is_silent(SILENT_CASE)
    assert not policy_is_silent(MIDDLE_CASE)
    assert not policy_is_silent(CRITICAL_CASE)


# ---------- failure handling ----------

@pytest.mark.parametrize(
    "response",
    [
        "I'm sorry, I can't help with that.",
        "",
        "{ this is not json",
        '{"channels": "everything"}'
    ]
)
def test_a_bad_answer_falls_back_to_policy_not_silence(
    response, monkeypatch
):

    mock_model(monkeypatch, response)

    floor = mandatory_floor(MIDDLE_CASE)

    chosen, note = routing_agent.decide(
        {}, "transaction", MIDDLE_CASE, floor
    )

    expected = plan_notifications(MIDDLE_CASE)

    assert not chosen.is_empty
    assert {d.channel for d in chosen.dispatches} == {
        d.channel for d in expected.dispatches
    }


def test_a_model_that_raises_falls_back(monkeypatch):

    def explode(**kwargs):
        raise ConnectionError("ollama is not running")

    monkeypatch.setattr(routing_agent, "chat", explode)

    chosen, note = routing_agent.decide(
        {}, "transaction", MIDDLE_CASE,
        mandatory_floor(MIDDLE_CASE)
    )

    assert chosen.decided_by == "fallback"
    assert not chosen.is_empty
    assert "ConnectionError" in chosen.rationale


# ---------- validation ----------

def test_unknown_channels_and_teams_are_dropped(
    monkeypatch
):

    mock_model(
        monkeypatch,
        '{"severity":"HIGH","channels":['
        '{"channel":"carrier_pigeon"},'
        '{"channel":"sms"},'
        '{"channel":"jira","ticket_type":"MADE_UP"},'
        '{"channel":"email","email_group":"legal"}],'
        '"rationale":"x"}'
    )

    chosen, _ = routing_agent.decide(
        {}, "transaction", MIDDLE_CASE,
        mandatory_floor(MIDDLE_CASE)
    )

    channels = {d.channel for d in chosen.dispatches}
    assert channels == {"jira", "email"}

    # unrecognised values fall back to a safe
    # default rather than being invented
    ticket = next(
        d.ticket_type for d in chosen.dispatches
        if d.channel == "jira"
    )
    group = next(
        d.email_group for d in chosen.dispatches
        if d.channel == "email"
    )
    assert ticket == "ACCOUNT_REVIEW"
    assert group == "fraud_ops"


def test_json_is_recovered_from_fenced_prose(monkeypatch):

    mock_model(
        monkeypatch,
        'Sure! Here you go:\n```json\n'
        '{"severity":"HIGH","channels":['
        '{"channel":"slack"}],"rationale":"look now"}\n'
        '```\nHope that helps!'
    )

    chosen, _ = routing_agent.decide(
        {}, "transaction", MIDDLE_CASE,
        mandatory_floor(MIDDLE_CASE)
    )

    assert chosen.decided_by == "agent"
    assert chosen.rationale == "look now"


def test_an_invented_severity_is_ignored(monkeypatch):

    mock_model(
        monkeypatch,
        '{"severity":"APOCALYPTIC","channels":['
        '{"channel":"slack"}],"rationale":"x"}'
    )

    floor = mandatory_floor(CRITICAL_CASE)

    chosen, _ = routing_agent.decide(
        {}, "transaction", CRITICAL_CASE, floor
    )

    assert chosen.severity in (
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    )


# ---------- dedup holds for either author ----------

def test_one_slack_even_when_both_ask_for_it():

    # The agent can attach fields the policy
    # never would; two dispatches meaning the
    # same thing must still collapse.
    merged = dedupe(
        [
            Dispatch("slack"),
            Dispatch("slack", ticket_type="CARD_FRAUD"),
            Dispatch("slack", email_group="returns")
        ]
    )

    assert merged == [Dispatch("slack")]


def test_dedup_keeps_distinct_tickets_and_teams():

    merged = dedupe(
        [
            Dispatch("jira", ticket_type="CARD_FRAUD"),
            Dispatch("jira", ticket_type="CARD_FRAUD"),
            Dispatch("jira", ticket_type="RING_INVESTIGATION"),
            Dispatch("email", email_group="returns"),
            Dispatch("email", email_group="returns"),
            Dispatch("email", email_group="fraud_ops")
        ]
    )

    assert len(merged) == 4


def test_merge_never_duplicates_a_channel(monkeypatch):

    mock_model(
        monkeypatch,
        '{"severity":"CRITICAL","channels":['
        '{"channel":"slack","ticket_type":"CARD_FRAUD"},'
        '{"channel":"jira","ticket_type":"CARD_FRAUD"}],'
        '"rationale":"x"}'
    )

    floor = mandatory_floor(CRITICAL_CASE)

    plan = merge_with_floor(
        routing_agent.decide(
            {}, "transaction", CRITICAL_CASE, floor
        )[0],
        floor
    )

    slack = [
        d for d in plan.dispatches if d.channel == "slack"
    ]
    tickets = [
        d.ticket_type for d in plan.dispatches
        if d.channel == "jira"
    ]

    assert len(slack) == 1
    assert len(tickets) == len(set(tickets))
