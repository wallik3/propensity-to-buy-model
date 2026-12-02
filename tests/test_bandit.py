import numpy as np
import pandas as pd
import pytest

from ptb.bandit import (ARMS, ResponseModel, SafeThompson, SimConfig, arm_table, build_episodes, run,
                        sensitivity, summarize)
from ptb.bandit.env import expected_outcome, sample_outcome
from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, run_backtest


@pytest.fixture(scope="module")
def setup():
    bank = generate(GeneratorConfig(n_customers=3000, seed=9))
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("none",)))
    pred = bt.predictions[bt.predictions.line == "investment"][["customer_id", "month", "pred"]]
    return bank, fs, build_episodes(fs, bank, pred)


def test_episodes_shape_and_segments(setup):
    _, fs, ep = setup
    assert ep.p.shape == ep.in_market.shape == ep.revenue.shape == (len(ep), 3)
    assert ((ep.p > 0) & (ep.p < 1)).all()
    share = ep.lead.segment.value_counts(normalize=True)
    assert 0.07 < share["high"] < 0.12 and 0.17 < share["medium"] < 0.23
    # leads that are already hot for investment are handled by the hot-lead flow, not the bandit
    hot = fs.panel[fs.panel.hot_lead & (fs.panel.hot_lead_product == "investment")]
    keys = set(zip(hot.customer_id, hot.month))
    assert not any(k in keys for k in zip(ep.lead.customer_id, ep.lead.month))


def test_trigger_arm_waits_for_a_detected_trigger(setup):
    _, fs, ep = setup
    panel = fs.panel.set_index(["customer_id", "month"])
    sample = np.flatnonzero(ep.trigger_at >= 0)[:50]
    for i in sample:
        row = ep.lead.iloc[i]
        month = row.month + pd.DateOffset(months=int(ep.trigger_at[i]) + 1)
        p = panel.loc[(row.customer_id, month)]
        assert p.months_since_bonus == 0 or p.months_since_policy_maturity == 0


def test_costs_follow_contacts(setup):
    _, _, ep = setup
    rm = ResponseModel(cost=100)
    assert (expected_outcome(ep, "none", rm)["cost"] == 0).all()
    assert (expected_outcome(ep, "immediate", rm)["cost"] == 100).all()
    trig_cost = expected_outcome(ep, "trigger", rm)["cost"]
    assert ((trig_cost == 100) == (ep.trigger_at >= 0)).all()


def test_no_effect_means_arms_differ_only_by_cost(setup):
    _, _, ep = setup
    rm = ResponseModel(lift=0, timing=0, fatigue=0, cost=50)
    conv = [expected_outcome(ep, a, rm)["conversion"] for a in ARMS]
    np.testing.assert_allclose(conv[0], conv[1])
    np.testing.assert_allclose(conv[0], conv[2])


def test_expected_outcome_matches_sampling(setup):
    _, _, ep = setup
    rm = ResponseModel()
    rng = np.random.default_rng(0)
    sub = ep.subset(np.flatnonzero(ep.lead.segment.to_numpy() == "high")[:2000])
    for arm in ARMS:
        exact = expected_outcome(sub, arm, rm)["conversion"].mean()
        sim = np.mean([sample_outcome(sub, arm, rm, rng)["bought"].mean() for _ in range(200)])
        assert sim == pytest.approx(exact, rel=0.05)


def test_default_assumptions_reproduce_the_original_finding(setup):
    _, _, ep = setup
    t = arm_table(ep, ResponseModel())
    best = t[t.best].set_index("segment").arm.astype(str)
    assert best["high"] == "trigger"
    assert best["low"] == "none"
    assert (t[t.arm == "immediate"].net < 0).all()


def test_no_timing_effect_and_costly_contact_means_do_nothing(setup):
    _, _, ep = setup
    s = sensitivity(ep, lift=(0.2,), timing=(0.0,), fatigue=(0.5,), cost=(100.0, 200.0))
    assert (s[["high", "medium", "low"]] == "none").all().all()


def test_safe_start_defaults_to_no_action_when_cold():
    pol = SafeThompson(explore=0.2, seed=1)
    arms = pol.choose(np.zeros(5000, dtype=int))
    assert (arms == ARMS.index("none")).mean() > 0.8


def test_simulation_is_reproducible_and_oracle_has_no_regret(setup):
    _, _, ep = setup
    cfg = SimConfig(n_batches=8, batch_size=500, seed=3)
    a = summarize(run(ep, ResponseModel(), cfg))
    b = summarize(run(ep, ResponseModel(), cfg))
    pd.testing.assert_frame_equal(a, b)
    s = a.set_index("policy")
    assert s.loc["oracle (knows the best arm)", "regret_share"] == 0
    assert s.loc["always immediate", "net_per_lead"] < s.loc["Thompson, safe start", "net_per_lead"]
