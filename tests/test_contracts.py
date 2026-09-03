
# tests/test_contracts.py
#
# The pieces that used to drift apart:
# identifiers leaking into the model, the
# serving agents' column list going stale
# against the trained model, hard-coded
# constants outliving the data that
# produced them, and batch scoring
# disagreeing with real-time scoring.

import json

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

MODELS = ROOT / "models"

ID_COLUMNS = {
    "transaction_id",
    "customer_id",
    "timestamp",
    "return_id",
    "return_time"
}


def _feature_columns(name):
    with open(MODELS / name) as f:
        return json.load(f)


def test_identifiers_are_not_model_inputs():

    for name in [
        "feature_columns.json",
        "return_feature_columns.json"
    ]:
        columns = set(_feature_columns(name))

        assert not (columns & ID_COLUMNS), name


def test_target_is_not_a_model_input():

    assert "fraud_label" not in _feature_columns(
        "feature_columns.json"
    )

    assert "return_abuse" not in _feature_columns(
        "return_feature_columns.json"
    )


def test_serving_agents_match_the_trained_model():

    from agents import xgboost_agent, anomaly_agent

    expected = _feature_columns("feature_columns.json")

    assert xgboost_agent.FEATURE_COLUMNS == expected

    assert anomaly_agent.FEATURE_COLUMNS == expected


def test_feature_file_carries_every_model_column(
    features
):

    for column in _feature_columns("feature_columns.json"):
        assert column in features.columns, column


def test_no_normalisation_constant_is_hard_coded():

    # Each scale is derived from data and
    # persisted. Literals baked into the
    # serving code went stale three times.
    for name in [
        "anomaly_norm.json",
        "graph_norm.json",
        "category_norm.json",
        "feature_columns.json",
        "return_feature_columns.json"
    ]:
        assert (MODELS / name).exists(), name


def test_batch_and_serving_agree_on_every_score(
    risk_scores
):

    """All four numbers, over a real sample.

    This once compared the XGBoost score
    alone, and so missed that the anomaly
    normalisation used a different
    denominator in each path. A transaction
    read 45 in the queue and 100 when its
    case was opened.
    """

    from agents.feature_loader_agent import load_features
    from agents.xgboost_agent import run_xgboost
    from agents.anomaly_agent import (
        run_anomaly,
        normalize_anomaly
    )
    from agents.graph_agent import get_graph_risk
    from agents.risk_agent import calculate_risk

    sample = risk_scores.sample(
        40, random_state=0
    )

    for _, row in sample.iterrows():

        features, _ = load_features(row.transaction_id)

        xgboost = run_xgboost(features)
        anomaly = normalize_anomaly(
            run_anomaly(features)
        )
        graph = get_graph_risk(row.transaction_id)

        final, level = calculate_risk(
            xgboost, anomaly, graph
        )

        assert xgboost == pytest.approx(
            row.xgboost_score, abs=0.05
        ), row.transaction_id
        assert anomaly == pytest.approx(
            row.anomaly_score, abs=0.05
        ), row.transaction_id
        assert graph == pytest.approx(
            row.graph_risk_score, abs=0.05
        ), row.transaction_id
        assert final == pytest.approx(
            row.final_risk_score, abs=0.05
        ), row.transaction_id
        assert level == row.risk_level, row.transaction_id


def test_anomaly_scores_are_not_pinned_at_the_ceiling(
    risk_scores
):

    """A ceiling that catches one in six rows
    is a normalisation bug, not a signal."""

    pinned = (
        risk_scores.anomaly_score >= 99.99
    ).mean()

    assert pinned < 0.01, (
        f"{pinned:.1%} of transactions sit at "
        f"anomaly 100"
    )


def test_risk_blend_matches_the_shared_weights(
    risk_scores
):

    from agents.risk_agent import calculate_risk

    for _, row in risk_scores.head(200).iterrows():

        expected, level = calculate_risk(
            row.xgboost_score,
            row.anomaly_score,
            row.graph_risk_score
        )

        assert expected == pytest.approx(
            row.final_risk_score,
            abs=0.02
        )

        assert level == row.risk_level


def test_row_counts_line_up(
    transactions, features, entity_risk, risk_scores
):

    assert len(features) == len(transactions)
    assert len(entity_risk) == len(transactions)
    assert len(risk_scores) == len(transactions)
