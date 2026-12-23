import pandas as pd
import pytest

from nbagent.data.generate import END, START, generate


@pytest.fixture(scope="module")
def tables():
    return generate(n_users=500, seed=3)


def test_all_tables_populated(tables):
    assert set(tables) == {"users", "monthly_activity", "transactions", "subscriptions"}
    assert all(len(df) > 0 for df in tables.values())


def test_deterministic_for_seed():
    a, b = generate(n_users=200, seed=5), generate(n_users=200, seed=5)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_referential_integrity(tables):
    ids = set(tables["users"]["user_id"])
    for name in ("monthly_activity", "transactions", "subscriptions"):
        assert set(tables[name]["user_id"]) <= ids


def test_dates_inside_window_and_after_signup(tables):
    tx = tables["transactions"].merge(tables["users"][["user_id", "signup_date"]], on="user_id")
    assert (tx["txn_date"] >= tx["signup_date"]).all()
    assert tx["txn_date"].min() >= START.strftime("%Y-%m-%d")
    assert tx["txn_date"].max() <= END.strftime("%Y-%m-%d")


def test_amounts_positive_and_categories_only_on_card(tables):
    tx = tables["transactions"]
    assert (tx["amount_eur"] > 0).all()
    card = tx["txn_type"] == "card_payment"
    assert tx.loc[card, "merchant_category"].notna().all()
    assert tx.loc[~card, "merchant_category"].isna().all()


def test_subscription_periods_never_overlap(tables):
    subs = tables["subscriptions"].sort_values(["user_id", "start_date"])
    for _, g in subs.groupby("user_id"):
        ends = g["end_date"].tolist()
        starts = g["start_date"].tolist()
        assert all(e is None or e > s for s, e in zip(starts, ends, strict=True))
        # every period except the last must be closed, and closed before the next one starts
        for i in range(len(g) - 1):
            assert ends[i] is not None and ends[i] <= starts[i + 1]


def test_behavioural_signal_exists(tables):
    """Primary-bank behaviour should be associated with paying, otherwise the dataset is useless
    for the analyses the agent is meant to support."""
    tx = tables["transactions"]
    salaried = set(
        tx.loc[(tx["txn_type"] == "direct_deposit") & (tx["amount_eur"] >= 500), "user_id"]
    )
    payers = set(tables["subscriptions"]["user_id"])
    users = set(tables["users"]["user_id"])
    rate_salaried = len(payers & salaried) / len(salaried)
    rate_other = len(payers & (users - salaried)) / len(users - salaried)
    assert rate_salaried > rate_other
