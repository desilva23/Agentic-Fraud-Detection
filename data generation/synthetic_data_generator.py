import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random

from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

DATA.mkdir(exist_ok=True)

# Seeded so the dataset, the trained
# models and every reported metric are
# reproducible.

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
Faker.seed(SEED)

fake = Faker()

# =====================================================
# CONFIGURATION
# =====================================================

NUM_CUSTOMERS = 5000
NUM_TRANSACTIONS = 60000

# Fraud volumes are sized for a base rate
# near 2%. Retail card fraud runs roughly
# 0.1-1% in production; anything close to
# the 20% this generator used to produce
# makes precision look far better than it
# would ever be in service.

FRAUD_HIGH_VALUE = 200
FRAUD_VELOCITY_BURSTS = 50
# Rings are discrete cells, not one blob.
NUM_RINGS = 8
RING_SIZE = 20
RING_CAMPAIGNS = (2, 3)
CAMPAIGN_SPAN_DAYS = (1, 3)
CAMPAIGN_ACTIVE_SHARE = 0.35
CAMPAIGN_TXNS_PER_MEMBER = (2, 3)

# Card testing: a small probe before the
# real purchase, to check the card lives.
CARD_TEST_AMOUNT = (5, 30)

# Not every run starts with a probe.
CARD_TEST_PROBABILITY = 0.40

# Rings buy what resells.
RING_CATEGORY_WEIGHTS = [0.02, 0.28, 0.10, 0.15, 0.45]
RING_AMOUNT_UPLIFT = 1.5
NUM_RETURN_ABUSERS = 60

# --- returns ---

RETURN_POLICY_DAYS = 30

NORMAL_RETURN_PROBABILITY = 0.08

ABUSE_RETURN_PROBABILITY = 0.55

ABUSE_HIGH_VALUE_BONUS = 0.25

# These distributions deliberately OVERLAP.
NORMAL_RETURN_DAYS_MEAN = 8
NORMAL_RETURN_DAYS_SD = 6
ABUSE_RETURN_DAYS_MEAN = 21
ABUSE_RETURN_DAYS_SD = 7

# --- categories ---
#
# Amounts are drawn per category. A weekly
# grocery run and a laptop are not the same
# purchase, and a model that cannot tell
# them apart leans far too hard on a single
# amount-versus-average ratio.

CATEGORY_AMOUNTS = {
    "Grocery":     (80, 45),
    "Fashion":     (250, 150),
    "Sports":      (200, 120),
    "Home":        (400, 280),
    "Electronics": (900, 600)
}

CATEGORIES = list(CATEGORY_AMOUNTS)

CATEGORY_WEIGHTS = [0.40, 0.22, 0.13, 0.15, 0.10]

BASELINE_BASKET = np.mean(
    [mean for mean, _ in CATEGORY_AMOUNTS.values()]
)

# --- timing ---
#
# Real shopping is not uniform across the
# clock or the week. Fraud skews to the
# hours nobody is watching.

LEGIT_HOUR_WEIGHTS = [
    1, 1, 1, 1, 1, 2, 4, 8, 14, 18, 22, 25,
    28, 28, 27, 26, 26, 25, 22, 18, 14, 10, 6, 3
]

FRAUD_HOUR_WEIGHTS = [
    9, 10, 11, 10, 9, 7, 4, 3, 2, 2, 2, 2,
    3, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 10
]

WEEKDAY_WEIGHTS = {
    0: 0.80, 1: 0.80, 2: 0.85, 3: 0.90,
    4: 1.20, 5: 1.50, 6: 1.30
}

START_DATE = datetime(2025, 1, 1)

ALL_DATES = [
    START_DATE + timedelta(days=i)
    for i in range(365)
]

DATE_WEIGHTS = [
    WEEKDAY_WEIGHTS[d.weekday()]
    for d in ALL_DATES
]


def sample_timestamp(fraudulent=False):

    date = random.choices(
        ALL_DATES,
        weights=DATE_WEIGHTS
    )[0]

    hour = random.choices(
        range(24),
        weights=(
            FRAUD_HOUR_WEIGHTS
            if fraudulent
            else LEGIT_HOUR_WEIGHTS
        )
    )[0]

    return date + timedelta(
        hours=hour,
        minutes=random.randint(0, 59)
    )


# =====================================================
# CUSTOMER GENERATION
# =====================================================

customers = []

for i in range(NUM_CUSTOMERS):

    # How heavily this customer spends
    # relative to a typical shopper.
    spend_index = round(
        random.uniform(0.6, 1.8),
        2
    )

    customers.append(
        {
            "customer_id": f"C{i+1:05}",
            "membership": random.choice(
                ["Bronze", "Silver", "Gold"]
            ),
            "city": fake.city(),
            "spend_index": spend_index,
            "avg_spend": int(
                BASELINE_BASKET * spend_index
            ),
            "historical_return_rate": round(
                random.uniform(0.05, 0.15),
                2
            )
        }
    )

customers_df = pd.DataFrame(customers)

customer_ids = list(customers_df.customer_id)

spend_index_lookup = dict(
    zip(
        customers_df.customer_id,
        customers_df.spend_index
    )
)

avg_spend_lookup = dict(
    zip(
        customers_df.customer_id,
        customers_df.avg_spend
    )
)

# =====================================================
# ENTITY OWNERSHIP
#
# Customers own their devices, addresses
# and cards rather than drawing them from
# one small shared pool.
#
# The old generator handed out 500 device
# ids across 10,900 transactions, so an
# ordinary customer already shared a device
# with about twenty strangers and a fraud
# ring barely stood out against that noise.
# Here a normal entity belongs to one
# household, which is what makes an entity
# shared by twenty accounts a real signal.
# =====================================================

customer_devices = {}
customer_addresses = {}
customer_cards = {}

address_pool = []

for index, customer_id in enumerate(customer_ids):

    customer_devices[customer_id] = [
        f"D{index+1:05}_{k}"
        for k in range(random.randint(1, 3))
    ]

    customer_cards[customer_id] = [
        f"P{index+1:05}_{k}"
        for k in range(random.randint(1, 2))
    ]

    # A small share of customers live at an
    # address someone else already uses:
    # families, flatmates, forwarding
    # services. This is the benign version
    # of address sharing.
    if address_pool and random.random() < 0.05:
        customer_addresses[customer_id] = [
            random.choice(address_pool)
        ]
    else:
        address = f"A{index+1:05}"
        address_pool.append(address)
        customer_addresses[customer_id] = [address]

# =====================================================
# FRAUD RINGS
#
# Each ring is a separate cell with its own
# members, its own small pool of devices,
# addresses and cards, and its own home city.
#
# Previously "the ring" was 200 unrelated
# customers who happened to be handed ids
# from one shared pool. Nothing about their
# behaviour was coordinated, so the graph
# layer was really only detecting id
# collision. A real ring moves together.
# =====================================================

rings = []

available = [
    c for c in customer_ids
]

random.shuffle(available)

for ring_index in range(NUM_RINGS):

    members = available[
        ring_index * RING_SIZE:
        (ring_index + 1) * RING_SIZE
    ]

    if len(members) < RING_SIZE:
        break

    ring_city = fake.city()

    for member in members:
        customers_df.loc[
            customers_df.customer_id == member,
            "city"
        ] = ring_city

    rings.append(
        {
            "ring_id": f"RING{ring_index+1}",
            "members": members,
            "devices": [
                f"FD{ring_index+1}_{k}" for k in range(2)
            ],
            "addresses": [
                f"FA{ring_index+1}_{k}" for k in range(2)
            ],
            "cards": [
                f"FC{ring_index+1}_{k}" for k in range(3)
            ]
        }
    )

# =====================================================
# TRANSACTION GENERATION
# =====================================================

transactions = []

for tx in range(NUM_TRANSACTIONS):

    customer_id = random.choice(customer_ids)

    category = random.choices(
        CATEGORIES,
        weights=CATEGORY_WEIGHTS
    )[0]

    mean, sd = CATEGORY_AMOUNTS[category]

    spend_index = spend_index_lookup[customer_id]

    amount = int(
        np.random.normal(
            mean * spend_index,
            sd * spend_index
        )
    )

    amount = max(amount, 5)

    transactions.append(
        {
            "transaction_id": f"T{tx+1:06}",
            "customer_id": customer_id,
            "timestamp": sample_timestamp(),
            "amount": amount,
            "category": category,
            "device_id": random.choice(
                customer_devices[customer_id]
            ),
            "address_id": random.choice(
                customer_addresses[customer_id]
            ),
            "card_id": random.choice(
                customer_cards[customer_id]
            ),
            "fraud_label": 0,
            "fraud_type": "NORMAL"
        }
    )

transactions_df = pd.DataFrame(transactions)

# =====================================================
# HIGH VALUE FRAUD
# =====================================================

high_value_rows = random.sample(
    list(transactions_df.index),
    FRAUD_HIGH_VALUE
)

for idx in high_value_rows:

    transactions_df.loc[idx, "amount"] *= (
        random.randint(8, 15)
    )

    transactions_df.loc[idx, "timestamp"] = (
        sample_timestamp(fraudulent=True)
    )

    transactions_df.loc[idx, "fraud_label"] = 1

    transactions_df.loc[idx, "fraud_type"] = "HIGH_VALUE"

# =====================================================
# VELOCITY FRAUD
#
# Bursts vary in size and in how tightly
# they are packed. Fixing every burst at
# three transactions exactly one minute
# apart produces a stereotype a model can
# memorise instead of a pattern.
# =====================================================

velocity_rows = []

for i in range(FRAUD_VELOCITY_BURSTS):

    customer_id = random.choice(customer_ids)

    burst_size = random.randint(2, 8)

    span_minutes = random.randint(5, 90)

    offsets = sorted(
        random.randint(0, span_minutes)
        for _ in range(burst_size)
    )

    base_time = sample_timestamp(fraudulent=True)

    spend_index = spend_index_lookup[customer_id]

    for j, offset in enumerate(offsets):

        category = random.choices(
            CATEGORIES,
            weights=[0.05, 0.20, 0.15, 0.20, 0.40]
        )[0]

        mean, sd = CATEGORY_AMOUNTS[category]

        velocity_rows.append(
            {
                "transaction_id": f"VF{i}_{j}",
                "customer_id": customer_id,
                "timestamp":
                    base_time
                    + timedelta(minutes=offset),
                "amount": max(
                    int(
                        np.random.normal(
                            mean * spend_index,
                            sd * spend_index
                        )
                    ),
                    5
                ),
                "category": category,
                "device_id": random.choice(
                    customer_devices[customer_id]
                ),
                "address_id": random.choice(
                    customer_addresses[customer_id]
                ),
                "card_id": random.choice(
                    customer_cards[customer_id]
                ),
                "fraud_label": 1,
                "fraud_type": "VELOCITY"
            }
        )

transactions_df = pd.concat(
    [
        transactions_df,
        pd.DataFrame(velocity_rows)
    ],
    ignore_index=True
)

# =====================================================
# RING CAMPAIGNS
#
# A ring works in bursts. Several members
# hit the same handful of cards inside a
# day or two, at hours nobody is watching,
# buying things that resell. That temporal
# clustering is the behaviour a graph is
# supposed to catch, and it is what makes
# an entity suspicious beyond simply being
# shared.
# =====================================================

ring_rows = []

ring_counter = 0

for ring in rings:

    campaigns = random.randint(*RING_CAMPAIGNS)

    for campaign in range(campaigns):

        start = random.choices(
            ALL_DATES,
            weights=DATE_WEIGHTS
        )[0]

        span_days = random.randint(*CAMPAIGN_SPAN_DAYS)

        active = random.sample(
            ring["members"],
            max(
                2,
                int(len(ring["members"])
                    * CAMPAIGN_ACTIVE_SHARE)
            )
        )

        for member in active:

            spend_index = spend_index_lookup[member]

            card = random.choice(ring["cards"])
            device = random.choice(ring["devices"])
            address = random.choice(ring["addresses"])

            n_txns = random.randint(
                *CAMPAIGN_TXNS_PER_MEMBER
            )

            for j in range(n_txns):

                offset_hours = random.uniform(
                    0,
                    span_days * 24
                )

                hour = random.choices(
                    range(24),
                    weights=FRAUD_HOUR_WEIGHTS
                )[0]

                timestamp = (
                    start
                    + timedelta(hours=offset_hours)
                ).replace(
                    hour=hour,
                    minute=random.randint(0, 59),
                    second=0,
                    microsecond=0
                )

                if j == 0 and random.random() < CARD_TEST_PROBABILITY:

                    # Probe the card first.
                    category = "Grocery"
                    amount = random.randint(
                        *CARD_TEST_AMOUNT
                    )

                else:

                    category = random.choices(
                        CATEGORIES,
                        weights=RING_CATEGORY_WEIGHTS
                    )[0]

                    mean, sd = CATEGORY_AMOUNTS[category]

                    amount = max(
                        int(
                            np.random.normal(
                                mean
                                * spend_index
                                * RING_AMOUNT_UPLIFT,
                                sd * spend_index
                            )
                        ),
                        5
                    )

                ring_counter += 1

                ring_rows.append(
                    {
                        "transaction_id":
                            f"RF{ring_counter:05}",
                        "customer_id": member,
                        "timestamp": timestamp,
                        "amount": amount,
                        "category": category,
                        "device_id": device,
                        "address_id": address,
                        "card_id": card,
                        "fraud_label": 1,
                        "fraud_type": "FRAUD_RING"
                    }
                )

transactions_df = pd.concat(
    [
        transactions_df,
        pd.DataFrame(ring_rows)
    ],
    ignore_index=True
)

# =====================================================
# RETURN ABUSE
#
# Returns are generated FIRST, then the
# labels are derived from them. Doing it
# the other way round left the label and
# the return record describing different
# transactions.
# =====================================================

return_abusers = set(
    random.sample(
        customer_ids,
        NUM_RETURN_ABUSERS
    )
)

# =====================================================
# RETURNS TABLE
# =====================================================

returns = []

for tx in transactions_df.itertuples(index=False):

    is_abuser = tx.customer_id in return_abusers

    if is_abuser:

        return_probability = ABUSE_RETURN_PROBABILITY

        # Abusers preferentially send back
        # the expensive purchases.
        if tx.amount > avg_spend_lookup[tx.customer_id]:
            return_probability += ABUSE_HIGH_VALUE_BONUS

    else:

        return_probability = NORMAL_RETURN_PROBABILITY

    if random.random() >= return_probability:
        continue

    if is_abuser:

        # Wardrobing: the item tends to come
        # back near the policy limit.
        days_to_return = int(
            np.clip(
                np.random.normal(
                    ABUSE_RETURN_DAYS_MEAN,
                    ABUSE_RETURN_DAYS_SD
                ),
                1,
                RETURN_POLICY_DAYS
            )
        )

        return_reason = random.choices(
            [
                "No Longer Needed",
                "Damaged",
                "Wrong Item"
            ],
            weights=[0.60, 0.30, 0.10]
        )[0]

    else:

        days_to_return = int(
            np.clip(
                np.random.normal(
                    NORMAL_RETURN_DAYS_MEAN,
                    NORMAL_RETURN_DAYS_SD
                ),
                1,
                RETURN_POLICY_DAYS
            )
        )

        return_reason = random.choice(
            [
                "Damaged",
                "Wrong Item",
                "No Longer Needed"
            ]
        )

    returns.append(
        {
            "return_id": f"R{len(returns)+1:06}",
            "transaction_id": tx.transaction_id,
            "customer_id": tx.customer_id,
            "refund_amount": tx.amount,
            "days_to_return": days_to_return,
            "return_reason": return_reason,
            "return_abuse": 1 if is_abuser else 0
        }
    )

returns_df = pd.DataFrame(returns)

# =====================================================
# LABEL FROM THE RETURNS
#
# A purchase is return abuse if, and only
# if, it came back on an abusive return.
# =====================================================

abusive_transactions = set(
    returns_df.loc[
        returns_df["return_abuse"] == 1,
        "transaction_id"
    ]
)

abuse_mask = transactions_df["transaction_id"].isin(
    abusive_transactions
)

transactions_df.loc[abuse_mask, "fraud_label"] = 1

newly_typed = abuse_mask & (
    transactions_df["fraud_type"] == "NORMAL"
)

transactions_df.loc[newly_typed, "fraud_type"] = (
    "RETURN_ABUSE"
)

# =====================================================
# SAVE FILES
# =====================================================

customers_df.to_csv(DATA / "customers.csv", index=False)
transactions_df.to_csv(DATA / "transactions.csv", index=False)
returns_df.to_csv(DATA / "returns.csv", index=False)

# =====================================================
# SUMMARY
# =====================================================

print()
print("Customers :", len(customers_df))
print("Transactions :", len(transactions_df))
print("Returns :", len(returns_df))
print()

print("Fraud Distribution")
print(transactions_df["fraud_type"].value_counts())
print()
print(
    "Fraud base rate :",
    round(
        transactions_df["fraud_label"].mean() * 100,
        2
    ),
    "%"
)
print()

print("Return Abuse Consistency Check")
print(
    "  abusive returns              :",
    int((returns_df.return_abuse == 1).sum())
)
print(
    "  transactions labelled fraud  :",
    int(abuse_mask.sum())
)
print(
    "  labelled but never returned  :",
    int(
        transactions_df.loc[
            abuse_mask, "transaction_id"
        ].isin(returns_df.transaction_id).eq(False).sum()
    )
)
print()

print("Files Created Successfully ->", DATA)
