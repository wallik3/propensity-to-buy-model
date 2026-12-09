import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import TARGET_COLUMNS, build_features_from_bank, temperature_columns
from ptb.features.evaluate import trigger_lift
from ptb.features.triggers import evaluate_triggers


@pytest.fixture(scope="module")
def bank():
    return generate(GeneratorConfig(n_customers=4000, n_months=24, seed=11))


@pytest.fixture(scope="module")
def fs(bank):
    return build_features_from_bank(bank)


def test_panel_shape_and_keys(bank, fs):
    p = fs.panel
    assert len(p) == bank.config.n_customers * bank.config.n_months
    assert not p.duplicated(["customer_id", "month"]).any()
    assert not p[fs.buy_features].isna().any().any()
    assert not p[fs.claim_features].isna().any().any()
    assert "history_months" not in fs.buy_features + fs.claim_features
    assert not set(TARGET_COLUMNS) & set(fs.buy_features + fs.claim_features)


def test_buy_and_claim_rows_split_the_panel(fs):
    p = fs.panel
    assert (p.holder ^ p.eligible_buy).all()
    c = p[p.target_complete]
    assert c.loc[c.eligible_buy, "buy_next3"].notna().all()
    assert c.loc[c.holder, "buy_next3"].isna().all()
    assert c.loc[c.holder, "exposure_next3"].between(0, 3).all()
    assert p.loc[~p.target_complete, ["buy_next3", "exposure_next3"]].isna().all().all()


def test_buy_target_matches_purchases(bank, fs):
    p = fs.panel
    row = p[p.target_complete & (p.buy_next3 == 1)].iloc[0]
    pur = bank.purchases[bank.purchases.customer_id == row.customer_id]
    lo, hi = row.month + pd.DateOffset(months=1), row.month + pd.DateOffset(months=4)
    assert ((pur.purchase_date >= lo) & (pur.purchase_date < hi)).any()


def test_claim_target_matches_claims(bank, fs):
    p = fs.panel
    c = p[p.target_complete & p.holder]
    month = c.month.max()
    holders = set(c.loc[c.month == month, "customer_id"])
    window = bank.claims[(bank.claims.claim_date >= month + pd.DateOffset(months=1))
                         & (bank.claims.claim_date < month + pd.DateOffset(months=4))
                         & bank.claims.customer_id.isin(holders)]
    assert np.isclose(c.loc[c.month == month, "claim_paid_next3"].sum(), window.paid_amount.sum())


def test_features_use_only_the_past(bank):
    """Changing transactions after month t must not change features at month t."""
    cut = pd.Timestamp(bank.config.start) + pd.DateOffset(months=12)
    a = build_features_from_bank(bank).panel
    b2 = bank.transactions[bank.transactions.txn_date < cut]
    from ptb.features import build_features
    b = build_features(bank.customers, bank.holdings, bank.purchases, bank.claims, b2,
                       start=bank.config.start, n_months=bank.config.n_months).panel
    early = a.month < cut
    cols = [c for c in a.columns if c.startswith(("med_", "months_since_", "income_", "self_"))]
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])


def test_triggers_detected(fs, bank):
    ev = evaluate_triggers(fs.triggers, bank.life_events).set_index("trigger_type")
    assert ev.loc["bonus", "recall"] > 0.8
    assert ev.loc["job_change", "precision"] > 0.95
    # Bills are gamma-sized, so about a fifth of uninsured hospital stays cost less than the
    # 5,000 THB the rule needs to see; those are missed by design.
    assert ev.loc["medical_bill", "recall"] > 0.75


def test_medical_bill_is_the_strongest_trigger(fs):
    lift = trigger_lift(fs).set_index("trigger")
    assert lift.loc["medical_bill", "since_0"] > 2.5
    assert lift.loc["medical_bill", "since_0"] > lift.loc["bonus", "since_0"]


def test_temperature_rules():
    big = np.full((1, 3), 99.0)
    since = {"medical_bill": np.array([[0, 1, 2]], dtype=float), "job_change": big,
             "salary_raise": big, "bonus": np.array([[99, 99, 0]], dtype=float)}
    t = temperature_columns(since)
    assert list(t["temperature"][0]) == ["hot", "hot", "warm"]
    assert list(t["temperature_trigger"][0]) == ["medical_bill", "medical_bill", "medical_bill"]
