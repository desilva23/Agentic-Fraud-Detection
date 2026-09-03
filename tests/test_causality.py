
# tests/test_causality.py
#
# Every feature must describe only what was
# already knowable when the thing it
# describes happened.
#
# The pipeline originally counted a
# customer's returns and purchases over the
# whole file, so a January transaction was
# scored using returns filed in November,
# and entity degree was taken over the full
# dataset. That inflated checkout recall by
# roughly 24 points.


def test_first_transaction_has_no_history(features):

    first = (
        features
        .sort_values("timestamp")
        .groupby("customer_id")
        .head(1)
    )

    assert first.prior_purchases.eq(0).all()

    assert first.prior_returns.eq(0).all()


def test_prior_counts_never_exceed_the_total(
    features
):

    totals = (
        features
        .groupby("customer_id")
        .size()
        .rename("total")
    )

    joined = features.join(
        totals,
        on="customer_id"
    )

    assert (
        joined.prior_purchases < joined.total
    ).all()


def test_entity_degree_only_grows(entity_risk, transactions):

    merged = entity_risk.merge(
        transactions[["transaction_id", "timestamp"]],
        on="transaction_id"
    ).sort_values("timestamp")

    for column, entity in [
        ("card_concentration", "card_id"),
        ("address_concentration", "address_id"),
        ("device_concentration", "device_id")
    ]:
        grew = (
            merged
            .groupby(entity)[column]
            .apply(lambda s: s.is_monotonic_increasing)
        )
        assert grew.all(), column


def test_causal_degree_never_exceeds_settled(
    entity_risk
):

    assert (
        entity_risk.card_concentration
        <= entity_risk.settled_card_concentration
    ).all()

    assert (
        entity_risk.address_concentration
        <= entity_risk.settled_address_concentration
    ).all()


def test_velocity_windows_are_backward_looking(
    features
):

    # A one hour window can never hold more
    # than a 24 hour one.
    assert (
        features.txn_count_1h
        <= features.txn_count_24h
    ).all()

    assert features.txn_count_1h.ge(1).all()


def test_return_history_is_point_in_time(
    return_features
):

    ordered = return_features.sort_values(
        ["customer_id", "return_time"]
    )

    expected = (
        ordered
        .groupby("customer_id")
        .cumcount()
    )

    assert ordered.prior_returns.eq(expected).all()
