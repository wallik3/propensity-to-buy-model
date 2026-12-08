import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.data.products import CATALOG, tariff


@pytest.fixture(scope="module")
def bank() -> SyntheticBank:
    return generate(GeneratorConfig(n_customers=4000, n_months=24, seed=7))


def test_deterministic_for_same_seed():
    cfg = GeneratorConfig(n_customers=200, n_months=6, seed=3)
    a, b = generate(cfg), generate(cfg)
    for name in SyntheticBank.TABLES:
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))


def test_ids_unique_and_referential(bank):
    assert bank.customers.customer_id.is_unique
    assert bank.holdings.policy_id.is_unique
    assert bank.purchases.purchase_id.is_unique
    assert bank.claims.claim_id.is_unique
    assert bank.transactions.txn_id.is_unique
    known = set(bank.customers.customer_id)
    for name in ("holdings", "purchases", "claims", "transactions", "life_events", "customer_latent"):
        assert set(getattr(bank, name).customer_id) <= known, name
    assert set(bank.claims.policy_id) <= set(bank.holdings.policy_id)


def test_dates_inside_window(bank):
    start = pd.Timestamp(bank.config.start)
    end = start + pd.DateOffset(months=bank.config.n_months)
    for frame, col in ((bank.transactions, "txn_date"), (bank.purchases, "purchase_date"),
                       (bank.claims, "claim_date"), (bank.life_events, "event_date")):
        assert frame[col].min() >= start
        assert frame[col].max() < end


def test_tariff_rises_with_age_and_cover():
    assert tariff(50, 1_000_000, 0, False) > tariff(30, 1_000_000, 0, False)
    assert tariff(40, 3_000_000, 0, False) > tariff(40, 1_000_000, 0, False)
    assert tariff(40, 1_000_000, 20_000, False) < tariff(40, 1_000_000, 0, False)
    assert tariff(40, 1_000_000, 0, True) > tariff(40, 1_000_000, 0, False)
    assert len(CATALOG) == 16


def test_every_purchase_becomes_a_policy(bank):
    bought = bank.holdings[bank.holdings.source == "purchase"]
    assert len(bought) == len(bank.purchases)
    assert set(bought.policy_id) == set(bank.purchases.policy_id)


def test_claims_only_while_covered(bank):
    c = bank.claims.merge(bank.holdings[["policy_id", "cover_start", "end_date", "deductible",
                                         "coverage_limit", "opd_rider"]], on="policy_id")
    assert (c.claim_date >= c.cover_start.clip(lower=pd.Timestamp(bank.config.start))).all()
    assert (c.end_date.isna() | (c.claim_date <= c.end_date)).all()
    assert (c.paid_amount > 0).all() and (c.paid_amount <= c.billed_amount).all()
    assert c.loc[c.claim_type == "OPD", "opd_rider"].all()
    ipd = c[c.claim_type == "IPD"]
    assert (ipd.paid_amount <= ipd.coverage_limit).all()
    assert (ipd.paid_amount <= ipd.billed_amount - ipd.deductible + 0.5).all()


def test_purchase_rate_plausible(bank):
    tm = bank.truth_monthly
    rate = len(bank.purchases) / (~tm.holder).sum()
    assert 0.002 < rate < 0.01, rate


def test_adverse_selection(bank):
    h = bank.customer_latent.set_index("customer_id").health_risk
    assert h.loc[bank.purchases.customer_id].mean() > 1.05 * h.mean()


def test_triggers_raise_buying(bank):
    tm = bank.truth_monthly
    elig = tm[~tm.holder | (tm.p_buy > 0)]
    hot = elig.trigger_boost > 0.5
    assert elig.p_buy[hot].mean() > 1.8 * elig.p_buy[~hot & (elig.p_buy > 0)].mean()


def test_medical_spend_tracks_health_risk(bank):
    tx = bank.transactions
    visits = (tx[tx.counterparty_type.isin(["clinic", "hospital"])]
              .groupby("customer_id", observed=True).size().reindex(bank.customers.customer_id).fillna(0))
    h = bank.customer_latent.set_index("customer_id").health_risk
    assert visits.corr(h, method="spearman") > 0.2


def test_outside_cover_partially_visible(bank):
    tx = bank.transactions
    payers = set(tx[(tx.counterparty_type == "insurer") & (tx.direction == "out")].customer_id)
    has = bank.customer_latent.set_index("customer_id").outside_health_cover
    seen = has.index.isin(list(payers))
    # paid once a year, so a few renewals fall outside the window
    assert 0.6 < seen[has.to_numpy()].mean() < 0.9
    assert not seen[~has.to_numpy()].any()


def test_save_and_load_roundtrip(tmp_path):
    small = generate(GeneratorConfig(n_customers=300, n_months=6, seed=1))
    loaded = SyntheticBank.load(small.save(tmp_path))
    for name in SyntheticBank.TABLES:
        assert len(getattr(loaded, name)) == len(getattr(small, name)), name
    assert np.isclose(loaded.claims.paid_amount.sum(), small.claims.paid_amount.sum())
