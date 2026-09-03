
# agents/risk_agent.py
#
# Single source of truth for the risk
# blend. The weights and bands used to
# be written out twice, once here and
# once in risk/risk_aggregator.py, so
# serving and batch could silently
# disagree.

# -----------------------------------
# Blend Weights
#
# Rebalanced when graph risk stopped
# being percentile-ranked.
#
# The old 0.50 / 0.20 / 0.30 split only
# held together because the percentile
# score handed every transaction about
# 50 points for free. Once graph risk
# became absolute it sits near zero for
# ~95% of transactions, so a 0.30 weight
# capped a clean-entity transaction at
# 70 and made BLOCK unreachable no
# matter how certain both models were.
# -----------------------------------

WEIGHT_XGBOOST = 0.65

WEIGHT_ANOMALY = 0.20

WEIGHT_GRAPH = 0.15

# -----------------------------------
# Risk Bands
# -----------------------------------

def get_risk_level(score):

    if score >= 80:
        return "CRITICAL"

    if score >= 60:
        return "HIGH"

    if score >= 30:
        return "MEDIUM"

    return "LOW"


def calculate_risk(
    xgb,
    anomaly,
    graph
):

    final_score = (

        xgb * WEIGHT_XGBOOST

        +

        anomaly * WEIGHT_ANOMALY

        +

        graph * WEIGHT_GRAPH
    )

    final_score = round(
        float(final_score),
        2
    )

    return final_score, get_risk_level(final_score)
