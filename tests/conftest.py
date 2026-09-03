
# tests/conftest.py

import sys

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

MODELS = ROOT / "models"


def _csv(name):
    return pd.read_csv(DATA / name)


@pytest.fixture(scope="session")
def transactions():
    df = _csv("transactions.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@pytest.fixture(scope="session")
def returns():
    return _csv("returns.csv")


@pytest.fixture(scope="session")
def features():
    df = _csv("training_features.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@pytest.fixture(scope="session")
def return_features():
    df = _csv("return_features.csv")
    df["return_time"] = pd.to_datetime(df["return_time"])
    return df


@pytest.fixture(scope="session")
def entity_risk():
    return _csv("transaction_graph_risk.csv")


@pytest.fixture(scope="session")
def risk_scores():
    return _csv("final_risk_scores.csv")
