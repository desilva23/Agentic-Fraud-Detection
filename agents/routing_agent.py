
# agents/routing_agent.py
#
# The second orchestrator: given a scored
# case, it decides who hears about it.
#
# The rules table it replaces could only
# read the decision string. This agent also
# sees the amount, the hour, the customer's
# standing and how strong each typology
# actually was, which is what tells a
# borderline review at 3am on a laptop from
# the same review on a chocolate bar.
#
# It cannot lower the floor. Anything the
# policy rates CRITICAL is already committed
# before the model is asked, and a failed or
# unparseable answer falls back to the full
# rules table rather than to silence.

import json
import re

from agents.llm_client import chat_with_fallback as chat

from orchestrator.routing import (
    Dispatch,
    Plan,
    dedupe,
    plan_notifications,
    CHANNELS,
    TICKET_TYPES,
    EMAIL_GROUPS
)

MODEL = "gemma2:2b"

SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


CHANNEL_BRIEF = """
slack   - the fraud desk channel. Read within minutes.
          Use when a human should look now.
jira    - opens a tracked investigation ticket.
          Use when someone must actually complete work.
          ticket_type must be one of:
          CARD_FRAUD, RING_INVESTIGATION,
          RETURN_ABUSE, ACCOUNT_REVIEW
email   - reaches one team's queue. Slower, leaves a
          written record.
          email_group must be one of:
          fraud_ops, returns, ring_investigations
"""


def _summarise(case, event_type):

    lines = []

    if event_type == "transaction":

        context = case.get("transaction_context") or {}
        features = case.get("features") or {}

        lines += [
            f"Event: card transaction {case.get('transaction_id')}",
            f"Amount: {context.get('amount')}"
            f" ({context.get('category')})",
            f"Time: {context.get('timestamp')}",
            f"Amount vs category median: "
            f"{features.get('category_amount_ratio', 0):.1f}x",
            f"Transaction risk: {case.get('final_risk_score')}"
            f" ({case.get('risk_level')})",
            f"Checkout decision: {case.get('recommendation')}"
        ]

    else:

        context = case.get("return_context") or {}
        features = case.get("return_features") or {}

        lines += [
            f"Event: refund request {case.get('return_id')}",
            f"Refund: {context.get('refund_amount')}",
            f"Item kept {context.get('days_to_return')} days "
            f"of a 30 day policy",
            f"Return rate so far: "
            f"{features.get('running_return_rate', 0):.0%} "
            f"against their own baseline of "
            f"{features.get('historical_return_rate', 0):.0%}",
            f"Return abuse score: "
            f"{case.get('return_risk_score')}",
            f"Counter decision: {case.get('return_decision')}"
        ]

    profile = case.get("customer_profile") or {}

    if profile:
        lines += [
            "",
            f"Customer: {profile.get('customer_id')}"
            f" ({profile.get('membership')}, "
            f"{profile.get('txn_count')} transactions)",
            f"Customer risk: "
            f"{profile.get('customer_risk_score')} "
            f"({profile.get('customer_risk_level')})",
            f"Transactional fraud score: "
            f"{profile.get('txn_fraud_score')}",
            f"Return abuse score: "
            f"{profile.get('return_abuse_score')}",
            f"Fraud ring score: {profile.get('ring_score')}",
            f"Account decision: "
            f"{case.get('customer_action')}"
        ]

    return "\n".join(lines)


def _extract_json(text):

    """Small models wrap JSON in prose and fences."""

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        re.S
    )

    candidate = (
        fenced.group(1)
        if fenced
        else None
    )

    if candidate is None:
        braced = re.search(r"\{.*\}", text, re.S)
        candidate = braced.group(0) if braced else None

    if candidate is None:
        raise ValueError("no JSON object in the response")

    return json.loads(candidate)


def _validate(parsed, floor):

    """Anything unrecognised is dropped, not guessed."""

    severity = str(parsed.get("severity", "")).upper()

    if severity not in SEVERITIES:
        severity = floor.severity

    # An explicit empty list is a real answer
    # and is honoured. A missing key, or one
    # holding something other than a list, is
    # a malformed response and must fall back
    # to the standing policy rather than be
    # read as a decision to stay quiet.
    channels = parsed.get("channels")

    if not isinstance(channels, list):
        raise ValueError(
            "channels must be a list, got "
            f"{type(channels).__name__}"
        )

    dispatches = []

    for entry in channels:

        if isinstance(entry, str):
            entry = {"channel": entry}

        if not isinstance(entry, dict):
            continue

        channel = str(entry.get("channel", "")).lower()

        if channel not in CHANNELS:
            continue

        ticket = entry.get("ticket_type")
        ticket = (
            str(ticket).upper()
            if ticket and str(ticket).upper() in TICKET_TYPES
            else None
        )

        group = entry.get("email_group")
        group = (
            str(group).lower()
            if group and str(group).lower() in EMAIL_GROUPS
            else None
        )

        if channel == "jira" and ticket is None:
            ticket = "ACCOUNT_REVIEW"

        if channel == "email" and group is None:
            group = "fraud_ops"

        dispatches.append(
            Dispatch(channel, ticket, group)
        )

    rationale = str(parsed.get("rationale", "")).strip()

    return Plan(
        severity=severity,
        reasons=(
            [rationale] if rationale else []
        ),
        dispatches=dedupe(dispatches),
        decided_by="agent",
        rationale=rationale[:400]
    )


def decide(case, event_type, decisions, floor):

    """Returns (Plan, note). Never raises."""

    policy = plan_notifications(decisions)

    prompt = f"""You are the notification router for a retail fraud team.
A case has already been scored and decided. Your only job is to choose who hears about it.

{_summarise(case, event_type)}

Channels you may choose from:
{CHANNEL_BRIEF}

The standing rules table would send this to:
{[d.channel for d in policy.dispatches] or "nobody"}

Guidance:
- Notifying nobody is a valid answer for a routine case. Alert fatigue is a real cost.
- Only use slack when someone should look within the hour.
- Open a jira ticket only when there is work for a person to complete.
- Route a fraud ring to ring_investigations, a returns problem to returns,
  and card fraud to fraud_ops.
- A case can justify more than one ticket when it is genuinely two pieces of work.

Reply with ONLY a JSON object, no other text.

An empty channels list is a normal, expected answer:

{{"severity": "LOW", "channels": [], "rationale": "Routine, no action needed."}}

A case that needs people looks like this:

{{"severity": "HIGH",
  "channels": [{{"channel": "jira", "ticket_type": "RETURN_ABUSE"}},
               {{"channel": "email", "email_group": "returns"}}],
  "rationale": "Serial returner, returns desk should restrict."}}

Choose the channels this case actually needs. Do not copy either example.
"""

    try:
        response = chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}]
        )

        parsed = _extract_json(
            response["message"]["content"]
        )

        plan = _validate(parsed, floor)

        if plan.is_empty and not floor.is_empty:
            return floor, "agent chose silence, floor applied"

        if plan.is_empty:
            return plan, "agent chose silence"

        return plan, "agent"

    except Exception as error:

        # Falling back to the full rules table,
        # not to nothing.
        policy.decided_by = "fallback"
        policy.rationale = (
            f"routing agent unavailable "
            f"({type(error).__name__}); "
            f"standing policy applied"
        )
        return policy, policy.rationale
