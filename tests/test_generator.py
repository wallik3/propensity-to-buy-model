import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, SyntheticBank, generate


@pytest.fixture(scope="module")
def bank() -> SyntheticBank:
    return generate(GeneratorConfig(n_customers=3000, n_months=24, seed=7))


def _monthly_target(bank: SyntheticBank, line: str) -> pd.DataFrame:
    p = bank.purchases[bank.purchases.product_line == line]
    month = p.purchase_date.dt.to_period("M").dt.to_timestamp()
    bought = p.groupby([p.customer_id, month]).size().rename("y")
    bought.index.names = ["customer_id", "month"]
    df = bank.truth_monthly.set_index(["customer_id", "month"]).join(bought)
    df["y"] = df.y.fillna(0).gt(0).astype(int)
    return df


def test_deterministic_for_same_seed():
    cfg = GeneratorConfig(n_customers=200, n_months=6, seed=3)
    a, b = generate(cfg), generate(cfg)
    for name in SyntheticBank.TABLES:
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))


def test_ids_unique_and_referential(bank):
    assert bank.customers.customer_id.is_unique
    assert bank.holdings.holding_id.is_unique
    assert bank.purchases.purchase_id.is_unique
    assert bank.transactions.txn_id.is_unique
    known = set(bank.customers.customer_id)
    for name in ("holdings", "transactions", "purchases", "life_events", "customer_latent"):
        assert set(getattr(bank, name).customer_id) <= known, name


def test_dates_inside_window(bank):
    start = pd.Timestamp(bank.config.start)
    end = start + pd.DateOffset(months=bank.config.n_months)
    for frame, col in ((bank.transactions, "txn_date"), (bank.purchases, "purchase_date"),
                       (bank.life_events, "event_date")):
        assert frame[col].min() >= start
        assert frame[col].max() < end


def test_amounts_valid(bank):
    assert (bank.transactions.amount > 0).all()
    assert (bank.purchases.revenue > 0).all()
    ins = bank.purchases[bank.purchases.product_line == "insurance"]
    assert ins.annual_premium.notna().all() and (ins.sum_assured > 0).all()
    inv = bank.purchases[bank.purchases.product_line == "investment"]
    assert (inv.invested_amount >= 10_000).all()


def test_every_purchase_becomes_a_holding(bank):
    bought = bank.holdings[bank.holdings.source == "purchase"]
    assert len(bought) == len(bank.purchases)


def test_purchase_rates_plausible(bank):
    cust_months = len(bank.truth_monthly)
    for line in ("insurance", "investment"):
        rate = (bank.purchases.product_line == line).sum() / cust_months
        assert 0.002 < rate < 0.02, (line, rate)


@pytest.mark.parametrize("line", ["insurance", "investment"])
def test_triggers_raise_purchase_rate(bank, line):
    df = _monthly_target(bank, line)
    hot = df[f"trigger_boost_{line}"] > 0.3
    assert df.y[hot].mean() > 1.8 * df.y[~hot].mean()


def test_transaction_signals_track_hidden_traits(bank):
    tx = bank.transactions
    per_cust = pd.DataFrame({
        "self_out": tx[(tx.counterparty_type == "own_account") & (tx.direction == "out")]
        .groupby("customer_id", observed=True).size(),
        "ext_inv": tx[tx.counterparty_type.isin(["securities", "asset_management"])]
        .groupby("customer_id", observed=True).size(),
    }).reindex(bank.customers.customer_id).fillna(0)
    latent = bank.customer_latent.set_index("customer_id")
    assert 0.4 < per_cust.self_out.corr(latent.savings_propensity) < 0.9
    assert per_cust.ext_inv.corr(latent.risk_appetite) > 0.4


def test_external_cover_partially_visible(bank):
    tx = bank.transactions
    payers = set(tx[(tx.counterparty_type == "insurer") & (tx.direction == "out")].customer_id)
    latent = bank.customer_latent.set_index("customer_id")
    has_ext = latent.external_life_sum_assured > 0
    seen = has_ext.index.isin(list(payers))
    recall = seen[has_ext.to_numpy()].mean()
    assert 0.6 < recall < 0.9
    assert not seen[~has_ext.to_numpy()].any()


def test_investment_shock_visible_in_market(bank):
    trend = bank.market.trend_investment.to_numpy()
    s = bank.config.investment_shock_month
    assert trend[s] < trend[s - 1] - 0.4


def test_save_and_load_roundtrip(tmp_path):
    small = generate(GeneratorConfig(n_customers=100, n_months=4, seed=1))
    loaded = SyntheticBank.load(small.save(tmp_path))
    for name in SyntheticBank.TABLES:
        assert len(getattr(loaded, name)) == len(getattr(small, name)), name
    assert np.isclose(loaded.purchases.revenue.sum(), small.purchases.revenue.sum())
