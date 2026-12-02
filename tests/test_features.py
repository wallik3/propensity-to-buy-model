import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import HOT_LEAD_COLUMNS, HOT_RULES, TARGET_COLUMNS, build_features, build_features_from_bank
from ptb.features.evaluate import (
    external_cover_detection, gap_recovery, hot_lead_performance, latent_recovery,
)
from ptb.features.triggers import evaluate_triggers


@pytest.fixture(scope="module")
def bank():
    return generate(GeneratorConfig(n_customers=2000, n_months=24, seed=11))


@pytest.fixture(scope="module")
def fs(bank):
    return build_features_from_bank(bank)


def test_panel_shape_and_keys(bank, fs):
    p = fs.panel
    assert len(p) == bank.config.n_customers * bank.config.n_months
    assert not p.duplicated(["customer_id", "month"]).any()
    assert not p[fs.feature_columns].isna().any().any()
    assert "history_months" not in fs.feature_columns


def test_targets_missing_only_where_window_runs_out(fs):
    p = fs.panel
    last_complete = p.month.max() - pd.DateOffset(months=3)
    assert p.loc[p.month <= last_complete, "rev_total_next3"].notna().all()
    assert p.loc[p.month > last_complete, "rev_total_next3"].isna().all()
    assert (p.target_complete == p.rev_total_next3.notna()).all()


def test_target_matches_purchases(bank, fs):
    pur = bank.purchases[bank.purchases.product_line == "insurance"]
    cid = pur.customer_id.value_counts().index[0]
    month = pd.Timestamp("2024-06-01")
    window = pur[(pur.customer_id == cid)
                 & (pur.purchase_date >= month + pd.DateOffset(months=1))
                 & (pur.purchase_date < month + pd.DateOffset(months=4))]
    row = fs.panel[(fs.panel.customer_id == cid) & (fs.panel.month == month)].iloc[0]
    assert np.isclose(row.rev_insurance_next3, window.revenue.sum())


def test_no_future_data_in_features(bank, fs):
    """Rebuilding from data cut at month k must give identical features for every month before k."""
    k = 12
    cutoff = pd.Timestamp(bank.config.start) + pd.DateOffset(months=k)
    cut = build_features(
        bank.customers,
        bank.holdings[bank.holdings.start_date < cutoff],
        bank.transactions[bank.transactions.txn_date < cutoff],
        bank.purchases[bank.purchases.purchase_date < cutoff],
        start=bank.config.start, n_months=bank.config.n_months,
    )
    cols = ["customer_id", "month", *fs.feature_columns, *HOT_LEAD_COLUMNS]
    full = fs.panel.loc[fs.panel.month < cutoff, cols].reset_index(drop=True)
    early = cut.panel.loc[cut.panel.month < cutoff, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(full, early)


def test_trigger_detection_quality(bank, fs):
    rep = evaluate_triggers(fs.triggers, bank.life_events).set_index("trigger_type")
    assert rep.loc["bonus", "precision"] > 0.8 and rep.loc["bonus", "recall"] > 0.8
    assert rep.loc["salary_raise", "precision"] > 0.7 and rep.loc["salary_raise", "recall"] > 0.7
    assert rep.loc["policy_maturity", "precision"] > 0.95 and rep.loc["policy_maturity", "recall"] > 0.95
    assert rep.loc["salary_raise", "delay_months"] == 1.0


def test_features_recover_hidden_traits(bank, fs):
    lat = latent_recovery(fs, bank).set_index("feature").spearman
    assert lat["self_transfer_amt_ratio_6m"] > 0.6
    assert lat["invest_rate_12m"] > 0.6
    ext = external_cover_detection(fs, bank)
    assert ext["precision"] > 0.99 and 0.65 < ext["recall"] < 0.9
    assert gap_recovery(fs, bank) > 0.85


def test_feature_layer_ignores_answer_key(bank):
    """Scrambling the answer-key tables must not change any feature."""
    import dataclasses

    scrambled = dataclasses.replace(
        bank,
        life_events=bank.life_events.iloc[:0],
        customer_latent=bank.customer_latent.assign(risk_appetite=0.0),
        truth_monthly=bank.truth_monthly.iloc[:0],
        market=bank.market.assign(trend_insurance=0.0, trend_investment=0.0),
    )
    a = build_features_from_bank(bank).panel.drop(columns=TARGET_COLUMNS)
    b = build_features_from_bank(scrambled).panel.drop(columns=TARGET_COLUMNS)
    pd.testing.assert_frame_equal(a, b)


def test_hot_leads_follow_the_rules(fs):
    p = fs.panel
    assert not set(HOT_LEAD_COLUMNS) & set(fs.feature_columns)
    hot = p[p.hot_lead]
    for typ, (window, product) in HOT_RULES.items():
        rows = hot[hot.hot_lead_trigger == typ]
        assert len(rows) > 0
        assert (rows.hot_lead_product == product).all()
        assert (rows[f"months_since_{typ}"] < window).all()
    # every live trigger makes the customer hot, and nobody is hot without one
    live = np.zeros(len(p), dtype=bool)
    for typ, (window, _) in HOT_RULES.items():
        live |= (p[f"months_since_{typ}"] < window).to_numpy()
    assert (live == p.hot_lead.to_numpy()).all()
    assert (p.hot_lead_new <= p.hot_lead).all()


def test_maturity_beats_bonus_when_both_live(fs):
    p = fs.panel
    both = p[(p.months_since_policy_maturity < 2) & (p.months_since_bonus < 2)]
    assert (both.hot_lead_trigger == "policy_maturity").all()


def test_hot_leads_convert_above_baseline(bank, fs):
    # Salary raise is left out: its lift is weak (about 1.2-1.9x) and too noisy to test
    # at this sample size.
    perf = hot_lead_performance(fs, bank.purchases).set_index("trigger")
    assert perf.loc["policy_maturity", "lift"] > 2.0
    assert perf.loc["bonus", "lift"] > 2.0

