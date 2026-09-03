
# tests/test_labels.py
#
# Return-abuse labels were once stamped on
# a random sample of an abuser's purchases
# before the returns were generated, so 58
# labelled transactions had no return at
# all and 980 genuine abusive returns sat
# labelled NORMAL. Identical feature
# vectors carried opposite labels and the
# class was unlearnable.


def test_every_abusive_return_is_labelled_fraud(
    transactions, returns
):

    abusive = set(
        returns.loc[
            returns.return_abuse == 1,
            "transaction_id"
        ]
    )

    labelled = transactions[
        transactions.transaction_id.isin(abusive)
    ]

    assert len(labelled) == len(abusive)

    assert labelled.fraud_label.eq(1).all()


def test_no_return_abuse_label_without_a_return(
    transactions, returns
):

    typed = transactions[
        transactions.fraud_type == "RETURN_ABUSE"
    ]

    assert typed.transaction_id.isin(
        returns.transaction_id
    ).all()


def test_fraud_type_agrees_with_fraud_label(
    transactions
):

    normal = transactions[
        transactions.fraud_type == "NORMAL"
    ]

    assert normal.fraud_label.eq(0).all()

    typed = transactions[
        transactions.fraud_type != "NORMAL"
    ]

    assert typed.fraud_label.eq(1).all()


def test_transaction_ids_are_unique(transactions):

    assert transactions.transaction_id.is_unique
