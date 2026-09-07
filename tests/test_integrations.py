
# tests/test_integrations.py
#
# These channels reach people outside this
# machine. The tests that matter most here
# are the ones proving nothing goes out by
# accident.

import pytest

from integrations.alert import Alert, highest
from integrations.slack import SlackNotifier
from integrations.mailer import EmailNotifier
from integrations.jira import JiraNotifier
from integrations import registry

from orchestrator.routing import Dispatch


SLACK_ENV = {"SLACK_WEBHOOK_URL": "https://example.invalid/hook"}

EMAIL_ENV = {
    "SMTP_HOST": "smtp.example.invalid",
    "SMTP_PORT": "587",
    "ALERT_EMAIL_FROM": "bot@example.invalid",
    "ALERT_EMAIL_FRAUD_OPS": "ops@example.invalid"
}

JIRA_ENV = {
    "JIRA_BASE_URL": "https://example.invalid",
    "JIRA_EMAIL": "bot@example.invalid",
    "JIRA_API_TOKEN": "token",
    "JIRA_PROJECT_KEY": "FRAUD"
}


@pytest.fixture
def alert():
    return Alert(
        case_id="T000001",
        case_type="transaction",
        customer_id="C00001",
        severity="CRITICAL",
        title="Transaction T000001 - BLOCK",
        summary="Scored 97.2 at checkout.",
        evidence={"Amount": "3,469", "Vs category median": "11.3x"},
        reasons=["Checkout blocked"],
        actions={"Checkout": "BLOCK"},
        case_note="Case note body."
    )


def _explode(*args, **kwargs):
    raise AssertionError(
        "deliver() was called - an alert nearly went out"
    )


@pytest.mark.parametrize(
    "notifier",
    [SlackNotifier(), EmailNotifier(), JiraNotifier()]
)
def test_nothing_sends_when_unconfigured(
    notifier, alert, monkeypatch
):

    for key in (
        list(SLACK_ENV) + list(EMAIL_ENV) + list(JIRA_ENV)
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        type(notifier), "deliver", _explode
    )

    result = notifier.send(alert)

    assert result["status"] == "skipped"
    assert "not configured" in result["reason"]


def test_nothing_sends_in_dry_run_even_when_configured(
    alert, monkeypatch
):

    for key, value in SLACK_ENV.items():
        monkeypatch.setenv(key, value)

    monkeypatch.delenv(
        "FRAUD_ALERTS_DRY_RUN", raising=False
    )

    monkeypatch.setattr(
        SlackNotifier, "deliver", _explode
    )

    result = SlackNotifier().send(alert)

    assert result["status"] == "dry_run"


@pytest.mark.parametrize(
    "value", ["true", "TRUE", "1", "yes", "", "anything"]
)
def test_only_the_literal_false_enables_delivery(
    value, alert, monkeypatch
):

    for key, val in SLACK_ENV.items():
        monkeypatch.setenv(key, val)

    monkeypatch.setenv("FRAUD_ALERTS_DRY_RUN", value)

    monkeypatch.setattr(
        SlackNotifier, "deliver", _explode
    )

    assert SlackNotifier().send(alert)["status"] == "dry_run"


def test_delivery_happens_only_when_opted_in(
    alert, monkeypatch
):

    for key, value in SLACK_ENV.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setenv("FRAUD_ALERTS_DRY_RUN", "false")

    sent = {}

    monkeypatch.setattr(
        SlackNotifier,
        "deliver",
        lambda self, a, p: sent.setdefault("payload", p)
    )

    result = SlackNotifier().send(alert)

    assert result["status"] == "sent"
    assert sent["payload"]["blocks"]


def test_a_channel_failure_is_captured_not_raised(
    alert, monkeypatch
):

    for key, value in SLACK_ENV.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setenv("FRAUD_ALERTS_DRY_RUN", "false")

    def boom(self, a, p):
        raise TimeoutError("hook unreachable")

    monkeypatch.setattr(SlackNotifier, "deliver", boom)

    result = SlackNotifier().send(alert)

    assert result["status"] == "failed"
    assert "TimeoutError" in result["reason"]


def test_email_without_recipients_is_not_configured(
    monkeypatch
):

    for key, value in EMAIL_ENV.items():
        monkeypatch.setenv(key, value)

    monkeypatch.delenv("ALERT_EMAIL_RETURNS", raising=False)

    assert not EmailNotifier(group="returns").is_configured()
    assert EmailNotifier(group="fraud_ops").is_configured()


def test_payloads_carry_the_evidence(alert):

    slack = SlackNotifier().render(alert)
    assert "T000001" in slack["text"]
    assert any(
        "11.3x" in str(block)
        for block in slack["blocks"]
    )

    jira = JiraNotifier(
        ticket_type="RING_INVESTIGATION"
    ).render(alert)
    assert jira["summary"].startswith("Fraud ring")
    assert jira["priority"] == "Highest"
    assert "11.3x" in jira["description"]

    mail = EmailNotifier().render(alert)
    assert mail["subject"].startswith("[CRITICAL]")
    assert "Case note body." in mail["body"]


def test_registry_builds_what_the_plan_asked_for():

    jira = registry.build(
        Dispatch("jira", ticket_type="RETURN_ABUSE")
    )
    assert jira.ticket_type == "RETURN_ABUSE"

    mail = registry.build(
        Dispatch("email", email_group="returns")
    )
    assert mail.group == "returns"

    with pytest.raises(ValueError):
        registry.build(Dispatch("carrier_pigeon"))


def test_severity_ranking():

    assert highest(["LOW", "CRITICAL", "HIGH"]) == "CRITICAL"
    assert highest([]) == "LOW"
    assert highest(["nonsense"]) == "LOW"


# ---------- documentation cannot drift ----------

def test_env_example_documents_every_required_var():

    """Every variable a channel needs must be
    named in .env.example.

    Otherwise the first person to wire this up
    discovers a missing key by reading a
    traceback."""

    import pathlib

    example = (
        pathlib.Path(__file__).resolve().parents[1]
        / ".env.example"
    ).read_text()

    required = set()

    for notifier in (
        SlackNotifier(),
        EmailNotifier(),
        JiraNotifier()
    ):
        required.update(notifier.required)

    # per-team recipients too
    from integrations.mailer import GROUP_ENV
    required.update(GROUP_ENV.values())

    required.update(
        ["FRAUD_ALERTS_DRY_RUN", "ROUTING_AGENT_ENABLED"]
    )

    missing = [
        key for key in sorted(required)
        if key not in example
    ]

    assert not missing, missing


def test_env_example_holds_no_real_secrets():

    """A filled-in example is a leaked secret."""

    import pathlib
    import re

    example = (
        pathlib.Path(__file__).resolve().parents[1]
        / ".env.example"
    ).read_text()

    for line in example.splitlines():

        if line.startswith("#") or "=" not in line:
            continue

        key, _, value = line.partition("=")
        value = value.strip()

        if key.strip() in (
            "SLACK_WEBHOOK_URL",
            "SMTP_PASSWORD",
            "JIRA_API_TOKEN"
        ):
            assert value == "", (
                f"{key} has a value in .env.example"
            )

        # no token-shaped strings anywhere
        assert not re.search(
            r"(xox[baprs]-|ATATT3|AKIA)[A-Za-z0-9_-]{8,}",
            value
        ), f"{key} looks like a real credential"


# ---------- case note formatting per channel ----------

MARKDOWN_NOTE = (
    "## Case Note: RF00183\n\n"
    "**1. Executive Summary:**\n\n"
    "High risk transaction.\n\n"
    "**2. Key Risk Indicators:**\n\n"
    "* **Amount vs. Average Spend:** 5.48x\n"
    "* **Time Gap:** 21.4 hours"
)


@pytest.fixture
def markdown_alert(alert):

    alert.case_note = MARKDOWN_NOTE

    return alert


def test_email_body_has_no_raw_markdown(markdown_alert):

    """The bug report: an inbox showing literal
    ** and ## instead of formatting."""

    body = EmailNotifier().render(markdown_alert)["body"]

    assert "**" not in body
    assert "##" not in body
    assert "CASE NOTE: RF00183" in body
    assert "Amount vs. Average Spend:" in body


def test_jira_description_is_structured_not_literal(
    markdown_alert
):

    from integrations.markdown import markdown_to_adf

    raw = JiraNotifier().render(markdown_alert)[
        "description"
    ]

    adf = markdown_to_adf(raw)

    kinds = {node["type"] for node in adf["content"]}

    assert "heading" in kinds
    assert "bulletList" in kinds

    def all_text(node):
        if "text" in node:
            yield node["text"]
        for child in node.get("content", []):
            yield from all_text(child)

    flattened = "".join(all_text(adf))

    assert "#" not in flattened
    assert "*" not in flattened


def test_slack_now_includes_a_formatted_case_note(
    markdown_alert
):

    payload = SlackNotifier().render(markdown_alert)

    note_blocks = [
        b for b in payload["blocks"]
        if b.get("type") == "section"
        and "case note" in b.get("text", {}).get(
            "text", ""
        ).lower()
    ]

    assert note_blocks

    text = note_blocks[0]["text"]["text"]

    assert "**" not in text
    assert "##" not in text
    assert "*Case Note: RF00183*" in text
    assert "• *Amount vs. Average Spend:*" in text


def test_slack_case_note_is_capped_at_the_block_limit():

    from integrations.slack import (
        SlackNotifier,
        MAX_BLOCK_CHARS
    )

    huge = Alert(
        case_id="T1", case_type="transaction",
        customer_id="C1", severity="LOW",
        title="t", summary="s",
        case_note="x" * 10_000
    )

    payload = SlackNotifier().render(huge)

    note_block = [
        b for b in payload["blocks"]
        if b.get("type") == "section"
        and "case note" in b.get("text", {}).get(
            "text", ""
        ).lower()
    ][0]

    assert len(note_block["text"]["text"]) <= (
        MAX_BLOCK_CHARS + 200
    )


def test_a_missing_case_note_adds_no_extra_blocks(alert):

    alert.case_note = ""

    payload = SlackNotifier().render(alert)

    assert not any(
        b.get("type") == "divider"
        for b in payload["blocks"]
    )
