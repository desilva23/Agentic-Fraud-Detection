
# agents/graph_agent.py
#
# Graph risk is scored per transaction,
# against the entities that transaction
# actually used. Scoring it per customer
# meant a ring member's ordinary
# purchases carried the same risk as
# their ring purchases.

import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

txn_graph_df = pd.read_csv(
    ROOT / "data" / "transaction_graph_risk.csv"
).set_index("transaction_id", drop=False)

customer_graph_df = pd.read_csv(
    ROOT / "data" / "graph_risk_scores.csv"
).set_index("customer_id", drop=False)


def _first(row):

    if isinstance(row, pd.DataFrame):
        return row.iloc[0]

    return row


def get_graph_risk(transaction_id):

    if transaction_id not in txn_graph_df.index:
        return 0.0

    row = _first(
        txn_graph_df.loc[transaction_id]
    )

    return float(row["graph_risk_score"])


def get_graph_evidence(transaction_id):

    if transaction_id not in txn_graph_df.index:
        return {}

    row = _first(
        txn_graph_df.loc[transaction_id]
    )

    return {
        "device_concentration": int(
            row["device_concentration"]
        ),
        "address_concentration": int(
            row["address_concentration"]
        ),
        "card_concentration": int(
            row["card_concentration"]
        ),
        "graph_risk_level": row["graph_risk_level"]
    }


def get_customer_graph_risk(customer_id):

    if customer_id not in customer_graph_df.index:
        return 0.0

    row = _first(
        customer_graph_df.loc[customer_id]
    )

    return float(row["graph_risk_score"])
