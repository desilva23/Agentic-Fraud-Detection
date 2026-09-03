
# agents/decision_agent.py
#
# Two decision surfaces, deliberately
# kept apart. A checkout decision has
# to be made in milliseconds about one
# purchase. An account decision is made
# by an analyst about a person, and the
# useful part is *which* typology fired,
# not just how high the number is.


# -----------------------------------
# Transaction Decision
#
# Real time, at checkout.
# -----------------------------------

def get_decision(risk):

    if risk >= 80:
        return "BLOCK"

    if risk >= 60:
        return "MANUAL_REVIEW"

    if risk >= 30:
        return "MONITOR"

    return "APPROVE"


# -----------------------------------
# Customer Decision
#
# Account level, driven by typology.
# -----------------------------------

# A typology has to be strongly present,
# not merely the largest of three, before
# it dictates the action.

# Calibrated on the observed separation:
# abusers sit near 55 and everyone else at
# 0. At 35 the layer catches 87% of abusers
# and restricts 0.14% of clean accounts;
# pushing it to 45 saves six of those and
# costs eighteen points of recall.
# Restricting returns is a recoverable
# action, so the trade favours recall.
TYPOLOGY_TRIGGER = 35

RING_TRIGGER = 70


def get_customer_action(profile):

    if profile is None:
        return "NO_ACTION"

    score = profile["customer_risk_score"]

    # Typologies are checked BEFORE the
    # aggregate bands.
    #
    # Gating them behind an overall score of
    # 60 made them unreachable for exactly
    # the customers they exist to catch: a
    # serial returner whose purchases all
    # look ordinary carries a strong return
    # signal and a mediocre total, and was
    # landing on a watchlist instead of
    # having their returns restricted.
    #
    # Ring first: it is organised and
    # implicates other accounts.

    if profile["ring_score"] >= RING_TRIGGER:
        return "INVESTIGATE_RING"

    if (
        profile["return_abuse_score"]
        >= TYPOLOGY_TRIGGER
    ):
        return "RESTRICT_RETURNS"

    if score >= 80:
        return "SUSPEND_ACCOUNT"

    if score >= 60:
        return "INVESTIGATE_ACCOUNT"

    if score >= 30:
        return "WATCHLIST"

    return "NO_ACTION"

# -----------------------------------
# Return Decision
#
# The third decision surface, taken at
# the return counter. Refusing a refund
# is a customer-facing act, so the bands
# sit higher than the checkout ones and
# the middle case is a physical
# inspection rather than an auto-refuse.
# -----------------------------------

def get_return_decision(return_risk):

    if return_risk >= 85:
        return "DENY_REFUND"

    if return_risk >= 60:
        return "MANUAL_INSPECTION"

    if return_risk >= 35:
        return "REFUND_WITH_FLAG"

    return "APPROVE_REFUND"
