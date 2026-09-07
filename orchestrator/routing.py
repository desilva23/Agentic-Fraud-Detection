
# orchestrator/routing.py
#
# Which decisions reach which humans.
#
# Kept as pure functions so the policy can
# be tested without a webhook, a mailbox or
# a Jira project. Nothing in this module
# performs I/O.

from dataclasses import dataclass

from integrations.alert import highest


@dataclass(frozen=True)
class Rule:

    severity: str
    channels: tuple
    reason: str
    ticket_type: str = None
    email_group: str = None


# A decision mapped to None is deliberately
# silent. Paging a human for every MONITOR
# is how an alerting system gets muted.

TRANSACTION_RULES = {
    "BLOCK": Rule(
        "CRITICAL",
        ("slack", "jira", "email"),
        "Checkout blocked",
        "CARD_FRAUD",
        "fraud_ops"
    ),
    "MANUAL_REVIEW": Rule(
        "HIGH",
        ("slack", "jira"),
        "Checkout held for review",
        "CARD_FRAUD",
        "fraud_ops"
    ),
    "MONITOR": None,
    "APPROVE": None
}

RETURN_RULES = {
    "DENY_REFUND": Rule(
        "CRITICAL",
        ("slack", "jira", "email"),
        "Refund denied at the counter",
        "RETURN_ABUSE",
        "returns"
    ),
    "MANUAL_INSPECTION": Rule(
        "HIGH",
        ("slack", "jira"),
        "Refund held for physical inspection",
        "RETURN_ABUSE",
        "returns"
    ),
    "REFUND_WITH_FLAG": None,
    "APPROVE_REFUND": None
}

CUSTOMER_RULES = {
    "SUSPEND_ACCOUNT": Rule(
        "CRITICAL",
        ("slack", "jira", "email"),
        "Account suspension recommended",
        "ACCOUNT_REVIEW",
        "fraud_ops"
    ),
    "INVESTIGATE_RING": Rule(
        "CRITICAL",
        ("slack", "jira", "email"),
        "Fraud ring exposure",
        "RING_INVESTIGATION",
        "ring_investigations"
    ),
    "RESTRICT_RETURNS": Rule(
        # CRITICAL, not HIGH: this sat inside
        # the routing agent's discretion until
        # a live test showed exactly the
        # failure mode that discretion exists
        # to risk. The checkout layer cannot
        # see return abuse by design - it always
        # reads APPROVE for these - and the
        # model reliably read that framing as
        # "nothing to do", silencing 3 of 4
        # identical runs of a case with an
        # 89% return rate against a 6%
        # baseline. return_abuse_score is
        # independently validated at ~91%
        # recall / ~0.6% false positives, so
        # it does not need a second opinion
        # from a small model to be believed.
        "CRITICAL",
        ("jira", "email"),
        "Return privileges to be restricted",
        "RETURN_ABUSE",
        "returns"
    ),
    "INVESTIGATE_ACCOUNT": Rule(
        "MEDIUM",
        ("jira",),
        "Account review",
        "ACCOUNT_REVIEW",
        "fraud_ops"
    ),
    "WATCHLIST": None,
    "NO_ACTION": None
}


@dataclass(frozen=True)
class Dispatch:

    channel: str
    ticket_type: str = None
    email_group: str = None


@dataclass
class Plan:

    severity: str
    reasons: list
    dispatches: list

    # Who chose this plan, and why. Carried
    # through so an analyst opening a ticket
    # can see whether a model or the rules
    # table put it in front of them.
    decided_by: str = "policy"
    rationale: str = ""

    @property
    def is_empty(self):
        return not self.dispatches


def collect_rules(decisions):

    """decisions: {"transaction": "BLOCK", "customer": ...}"""

    tables = {
        "transaction": TRANSACTION_RULES,
        "return": RETURN_RULES,
        "customer": CUSTOMER_RULES
    }

    matched = []

    for surface, decision in decisions.items():

        table = tables.get(surface)

        if not table or decision is None:
            continue

        rule = table.get(decision)

        if rule is not None:
            matched.append(rule)

    return matched


def plan_notifications(decisions):

    rules = collect_rules(decisions)

    if not rules:
        return Plan("LOW", [], [])

    severity = highest([rule.severity for rule in rules])

    # One Slack message per case, one Jira
    # ticket per kind of investigation, one
    # email per team. Three decisions firing
    # at once should not mean three pings in
    # the same channel.

    dispatches = []

    if any("slack" in rule.channels for rule in rules):
        dispatches.append(Dispatch("slack"))

    seen_tickets = []

    for rule in rules:
        if (
            "jira" in rule.channels
            and rule.ticket_type
            and rule.ticket_type not in seen_tickets
        ):
            seen_tickets.append(rule.ticket_type)
            dispatches.append(
                Dispatch("jira", ticket_type=rule.ticket_type)
            )

    seen_groups = []

    for rule in rules:
        if (
            "email" in rule.channels
            and rule.email_group
            and rule.email_group not in seen_groups
        ):
            seen_groups.append(rule.email_group)
            dispatches.append(
                Dispatch("email", email_group=rule.email_group)
            )

    return Plan(
        severity,
        [rule.reason for rule in rules],
        dispatches
    )


# -----------------------------------
# Mandatory floor
#
# The routing agent decides above this
# line; it cannot decide below it.
#
# A model choosing which channels to use is
# a judgement call worth having, but a
# blocked card or an active ring is not the
# place to discover that a 2B model returned
# something unparseable. Anything the policy
# rates CRITICAL is dispatched no matter
# what the agent says, or fails to say.
# -----------------------------------

FLOOR_SEVERITY = "CRITICAL"


def mandatory_floor(decisions):

    """Dispatches that go out regardless."""

    critical = {
        surface: decision
        for surface, decision in decisions.items()
        if _is_floor(surface, decision)
    }

    if not critical:
        return Plan("LOW", [], [])

    plan = plan_notifications(critical)

    plan.decided_by = "floor"

    return plan


def _is_floor(surface, decision):

    tables = {
        "transaction": TRANSACTION_RULES,
        "return": RETURN_RULES,
        "customer": CUSTOMER_RULES
    }

    rule = (tables.get(surface) or {}).get(decision)

    return (
        rule is not None
        and rule.severity == FLOOR_SEVERITY
    )


def dedupe(dispatches):

    """The one place the fan-out rule lives.

    One Slack message per case, one Jira
    ticket per kind of investigation, one
    email per team - enforced structurally
    rather than left to object equality,
    because the agent can attach fields the
    policy never would and two dispatches
    that mean the same thing would stop
    comparing equal.
    """

    out = []

    seen_slack = False
    seen_tickets = set()
    seen_groups = set()

    for dispatch in dispatches:

        if dispatch.channel == "slack":
            if seen_slack:
                continue
            seen_slack = True
            # Slack carries neither a ticket
            # type nor a team; normalise so it
            # can only ever appear once.
            dispatch = Dispatch("slack")

        elif dispatch.channel == "jira":
            if dispatch.ticket_type in seen_tickets:
                continue
            seen_tickets.add(dispatch.ticket_type)

        elif dispatch.channel == "email":
            if dispatch.email_group in seen_groups:
                continue
            seen_groups.add(dispatch.email_group)

        out.append(dispatch)

    return out


def merge_with_floor(chosen, floor):

    """Union, so the agent can add but never drop."""

    dispatches = dedupe(
        list(floor.dispatches) + list(chosen.dispatches)
    )

    reasons = list(
        dict.fromkeys(floor.reasons + chosen.reasons)
    )

    return Plan(
        severity=highest([chosen.severity, floor.severity]),
        reasons=reasons,
        dispatches=dispatches,
        decided_by=chosen.decided_by,
        rationale=chosen.rationale
    )


def policy_is_silent(decisions):

    """True when no rule fires at all.

    The ceiling, and the reason the agent is
    not consulted on every approved sale.

    These decisions were reached by the
    scoring models on real evidence. If
    checkout approved at risk 0.03 and the
    account layer found nothing, there is no
    work for a person, and a text model
    deciding otherwise produces pure noise.
    The agent decides the middle band, where
    judgement actually helps; the policy owns
    both ends.
    """

    return not collect_rules(decisions)


# What the agent is allowed to choose from.

CHANNELS = ("slack", "jira", "email")

TICKET_TYPES = (
    "CARD_FRAUD",
    "RING_INVESTIGATION",
    "RETURN_ABUSE",
    "ACCOUNT_REVIEW"
)

EMAIL_GROUPS = (
    "fraud_ops",
    "returns",
    "ring_investigations"
)
