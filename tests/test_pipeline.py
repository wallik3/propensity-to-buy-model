import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import (Assumptions, build_inputs, choose_product, compare, journey_log, rm_worklist,
                          run_strategies, stages)
from ptb.scoring import BacktestConfig, run_backtest


@pytest.fixture(scope="module")
def setup():
    bank = generate(GeneratorConfig(n_customers=2500, seed=6))
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("seasonal",)))
    inputs = build_inputs(fs, bank, bt.predictions[["customer_id", "month", "line", "pred"]])
    return bank, fs, inputs, run_strategies(inputs)


def test_product_rule_b():
    leads = pd.DataFrame({
        "exp_insurance": [100.0, 300.0, 50.0, 80.0],
        "exp_investment": [120.0, 100.0, 10.0, 200.0],
        "hot_product": ["investment", "investment", "", "insurance"],
    })
    assert choose_product(leads, use_triggers=True).tolist() == ["investment", "both", "insurance", "both"]
    assert choose_product(leads, use_triggers=False).tolist() == ["investment", "insurance", "insurance", "investment"]


def test_baselines_do_what_they_say(setup):
    j = setup[3]
    none = j[j.strategy == "none"]
    assert not none[["ad_shown", "rm_call", "retargeted"]].any().any() and none.cost.sum() == 0
    mass = j[j.strategy == "mass_ads"]
    assert not mass.rm_call.any()
    assert (mass.ad_shown == mass.digital).all()
    assert not j[j.strategy == "score_only"].hot_trigger.astype(bool).any()


def test_warm_leads_get_ads_only(setup):
    full = setup[3][setup[3].strategy == "full"]
    warm = full[full.lead_type == "warm"]
    assert len(warm) > 0 and not warm.rm_call.any()


def test_timing_hot_now_batch_next_month(setup):
    full = setup[3][setup[3].strategy == "full"]
    assert (full[full.lead_type == "hot"].contact_month == 0).all()
    assert (full[full.lead_type != "hot"].contact_month == 1).all()


def test_rm_capacity_per_branch_month():
    bank = generate(GeneratorConfig(n_customers=1500, seed=2))
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("none",), first_month=16, last_month=17))
    j = run_strategies(build_inputs(fs, bank, bt.predictions[["customer_id", "month", "line", "pred"]]),
                       Assumptions(rm_capacity_per_branch=1, rm_lift=1.0))
    full = j[j.strategy == "full"]
    per = full[full.rm_call].groupby(["branch_id", "month"]).size()
    assert per.max() <= 1
    assert full.rm_over_capacity.any()


def test_no_lift_means_no_extra_revenue(setup):
    inputs = setup[2]
    zero = Assumptions(ad_lift=0, retarget_lift=0, rm_lift=0, rm_timing=0, rm_fatigue=0)
    c = compare(run_strategies(inputs, zero)).set_index("strategy")
    np.testing.assert_allclose(c.extra_revenue, 0, atol=1e-6)
    np.testing.assert_allclose(c.net_gain, -c.cost)


def test_triggers_add_value(setup):
    c = compare(setup[3]).set_index("strategy")
    assert c.loc["full", "extra_revenue"] > c.loc["score_only", "extra_revenue"]
    assert c.loc["full", "net_gain"] > c.loc["mass_ads", "net_gain"]


def test_journey_log_and_worklist(setup):
    bank, fs, _, j = setup
    log = journey_log(j)
    st = stages(j)
    counts = log.stage.value_counts()
    assert counts["scored"] == st["targeted"] and counts.get("rm_call", 0) == st["rm_call"]
    first = log.groupby(["customer_id", "month"]).stage.first()
    assert (first == "scored").all()
    month = j.month.max()
    wl = rm_worklist(j, month)
    assert len(wl) == int(j[(j.strategy == "full") & (j.month == month)].rm_call.sum())
    assert wl.equals(wl.sort_values(["branch_id", "priority"], kind="stable").reset_index(drop=True)) or wl.empty
