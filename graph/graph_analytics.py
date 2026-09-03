
import pandas as pd
import numpy as np
import networkx as nx

from pathlib import Path

import json

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

# ----------------------------------
# Load Transactions
# ----------------------------------

tx = pd.read_csv(DATA / "transactions.csv")

tx["timestamp"] = pd.to_datetime(tx["timestamp"])

# ----------------------------------
# Build Bipartite Graph
#
# Customers on one side, the entities
# they touch on the other.
# ----------------------------------

G = nx.Graph()

for _, row in tx.iterrows():

    customer = f"CUST_{row['customer_id']}"

    G.add_edge(customer, f"DEV_{row['device_id']}")
    G.add_edge(customer, f"ADDR_{row['address_id']}")
    G.add_edge(customer, f"CARD_{row['card_id']}")

# ----------------------------------
# Point-in-Time Entity Degree
#
# How many distinct customers had been
# seen on one device / address / card
# AS OF each transaction.
#
# Taking the degree over the whole file
# would score a January purchase using
# customers who only touched that card in
# December. A ring's card looks ordinary
# on its first use and becomes damning as
# accounts pile onto it, and the score has
# to reflect what was actually knowable at
# the time.
# ----------------------------------

from collections import defaultdict, deque

from datetime import timedelta

# How many distinct accounts hit the same
# entity inside a day. Concentration says
# an entity is shared; this says it is
# being worked. A ring campaign lights it
# up, a family car-share does not.

BURST_WINDOW = timedelta(hours=24)

tx = tx.sort_values("timestamp").reset_index(drop=True)

seen_device = defaultdict(set)
seen_address = defaultdict(set)
seen_card = defaultdict(set)

device_concentration = []
address_concentration = []
card_concentration = []

card_customers_24h = []
device_customers_24h = []

recent_card = defaultdict(deque)
recent_device = defaultdict(deque)


def _burst(window, entity_id, customer_id, now):

    events = window[entity_id]

    events.append((now, customer_id))

    while events and events[0][0] < now - BURST_WINDOW:
        events.popleft()

    return len({c for _, c in events})


for row in tx.itertuples(index=False):

    seen_device[row.device_id].add(row.customer_id)
    seen_address[row.address_id].add(row.customer_id)
    seen_card[row.card_id].add(row.customer_id)

    device_concentration.append(
        len(seen_device[row.device_id])
    )
    address_concentration.append(
        len(seen_address[row.address_id])
    )
    card_concentration.append(
        len(seen_card[row.card_id])
    )

    card_customers_24h.append(
        _burst(
            recent_card,
            row.card_id,
            row.customer_id,
            row.timestamp
        )
    )
    device_customers_24h.append(
        _burst(
            recent_device,
            row.device_id,
            row.customer_id,
            row.timestamp
        )
    )

txn = tx[
    [
        "transaction_id",
        "customer_id",
        "device_id",
        "address_id",
        "card_id"
    ]
].copy()

txn["device_concentration"] = device_concentration
txn["address_concentration"] = address_concentration
txn["card_concentration"] = card_concentration
txn["card_customers_24h"] = card_customers_24h
txn["device_customers_24h"] = device_customers_24h

# Settled degrees: the state each entity
# ended up in once every transaction is in.
#
# Never used to score a transaction, since
# it is not knowable at checkout. It is what
# the customer layer needs, because an
# analyst reviewing an account today can
# legitimately see that a card has since
# collected thirty other holders.

txn["settled_device_concentration"] = (
    txn["device_id"].map(
        lambda e: len(seen_device[e])
    )
)

txn["settled_address_concentration"] = (
    txn["address_id"].map(
        lambda e: len(seen_address[e])
    )
)

txn["settled_card_concentration"] = (
    txn["card_id"].map(
        lambda e: len(seen_card[e])
    )
)

# ----------------------------------
# Absolute Normalisation
#
# The previous version percentile-ranked
# the raw score, which forces a flat
# 0-100 spread onto the population no
# matter how clean it is: ~30% of all
# customers landed above 70 by
# construction alone.
#
# Each entity type is instead scaled
# against its own population baseline,
# so a clean transaction can genuinely
# score zero.
# ----------------------------------

COMPONENTS = [
    ("device_concentration", 0.20),
    ("address_concentration", 0.20),
    ("card_concentration", 0.30),
    ("card_customers_24h", 0.30)
]

norm_params = {}

txn["graph_risk_score"] = 0.0

for column, weight in COMPONENTS:

    baseline = float(txn[column].quantile(0.50))

    ceiling = float(txn[column].quantile(0.99))

    span = max(ceiling - baseline, 1.0)

    norm_params[column] = {
        "baseline": baseline,
        "ceiling": ceiling,
        "weight": weight
    }

    component_score = np.clip(
        (txn[column] - baseline) / span,
        0,
        1
    ) * 100

    txn[
        column.replace("_concentration", "")
        .replace("_customers_24h", "_burst")
        + "_score"
    ] = component_score.round(2)

    txn["graph_risk_score"] += (
        component_score * weight
    )

txn["graph_risk_score"] = (
    txn["graph_risk_score"].round(2)
)

with open(
    MODELS / "graph_norm.json",
    "w"
) as f:
    json.dump(norm_params, f, indent=2)

# ----------------------------------
# Risk Categories
# ----------------------------------

def risk_level(score):

    if score >= 90:
        return "CRITICAL"

    if score >= 70:
        return "HIGH"

    if score >= 40:
        return "MEDIUM"

    return "LOW"


txn["graph_risk_level"] = (
    txn["graph_risk_score"].apply(risk_level)
)

txn.to_csv(
    DATA / "transaction_graph_risk.csv",
    index=False
)

# ----------------------------------
# Customer Level Rollup
#
# Kept for the customer layer, which
# still needs a per-person view.
# ----------------------------------

customer_rows = []

for customer_id, group in txn.groupby("customer_id"):

    customer_node = f"CUST_{customer_id}"

    shared_customers = set()

    if customer_node in G:

        for entity in G.neighbors(customer_node):

            shared_customers.update(
                node
                for node in G.neighbors(entity)
                if node.startswith("CUST_")
            )

    shared_customers.discard(customer_node)

    customer_rows.append(
        {
            "customer_id": customer_id,
            "peak_graph_risk": round(
                group["graph_risk_score"].max(), 2
            ),
            "mean_graph_risk": round(
                group["graph_risk_score"].mean(), 2
            ),
            "max_device_concentration": int(
                group["device_concentration"].max()
            ),
            "max_address_concentration": int(
                group["address_concentration"].max()
            ),
            "max_card_concentration": int(
                group["card_concentration"].max()
            ),
            "settled_card_concentration": int(
                group["settled_card_concentration"].max()
            ),
            "settled_address_concentration": int(
                group["settled_address_concentration"].max()
            ),
            "customer_cluster_size": len(
                shared_customers
            )
        }
    )

graph_df = pd.DataFrame(customer_rows)

# The customer's graph risk is the worst
# entity exposure they ever transacted on.
graph_df["graph_risk_score"] = (
    graph_df["peak_graph_risk"]
)

graph_df["graph_risk_level"] = (
    graph_df["graph_risk_score"].apply(risk_level)
)

# ----------------------------------
# Settled Concentration Scale
#
# Derived here and persisted so the
# customer layer does not carry its own
# hard-coded idea of what counts as
# unusual sharing. That constant went
# stale the moment the entity pools
# changed shape.
#
# MIN_RING_SPAN stops this collapsing into
# a percentile rank on a clean population:
# without it, a three-person household
# would score 100 simply for sitting at the
# top of a distribution with no rings in it.
# ----------------------------------

MIN_RING_SPAN = 5

settled_max = graph_df[
    [
        "settled_card_concentration",
        "settled_address_concentration"
    ]
].max(axis=1)

ring_baseline = float(settled_max.quantile(0.90))

ring_ceiling = float(settled_max.quantile(0.99))

ring_span = max(
    ring_ceiling - ring_baseline,
    MIN_RING_SPAN
)

norm_params["settled_concentration"] = {
    "baseline": ring_baseline,
    "ceiling": ring_ceiling,
    "span": ring_span
}

with open(
    MODELS / "graph_norm.json",
    "w"
) as f:
    json.dump(norm_params, f, indent=2)

graph_df.to_csv(
    DATA / "graph_risk_scores.csv",
    index=False
)

# ----------------------------------
# Summary
# ----------------------------------

print("\nNormalisation parameters\n")
print(json.dumps(norm_params, indent=2))

print("\nTransaction graph risk\n")
print(txn["graph_risk_score"].describe().round(2))

print("\nTransaction risk level distribution\n")
print(txn["graph_risk_level"].value_counts())

print("\nMean graph risk by fraud type\n")
print(
    txn.merge(
        tx[["transaction_id", "fraud_type"]],
        on="transaction_id"
    )
    .groupby("fraud_type")["graph_risk_score"]
    .mean()
    .round(1)
)

print(
    "\ntransaction_graph_risk.csv and "
    "graph_risk_scores.csv saved."
)
