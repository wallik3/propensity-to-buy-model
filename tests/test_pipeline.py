"""Segments and the monthly pipeline on a small synthetic bank."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.data.products import CATALOG, REFERENCE_PACKAGE
from ptb.features import build_features_from_bank
from ptb.packages import package_appeal, price_position
from ptb.bandit.channel import ChannelSimConfig
from ptb.pipeline import (
    TEST_LOADINGS, PipelineConfig, before_after, campaign_value, load_models, run_pipeline, run_price_test,
    save_models,
)
from ptb.pipeline.evaluate import LEAD_FEATURES, driver_rates, lead_outcomes, rates
from ptb.scoring import score_month, with_package
from ptb.segment import fit_segments

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="module")
def bank():
    return generate(GeneratorConfig(n_customers=8000, n_months=24, seed=7))


@pytest.fixture(scope="module")
def fs(bank):
    return build_features_from_bank(bank)


@pytest.fixture(scope="module")
def pipe(bank, fs):
    return run_pipeline(fs, bank.purchases, PipelineConfig(first_month=14, last_month=15, capacity=400))


def test_segments_pick_two_plain_attributes(pipe):
    segmenter, ranking, _ = pipe
    plain = ranking[~ranking.engineered]
    assert segmenter.x in set(plain.attribute) and segmenter.y in set(plain.attribute)
    assert segmenter.x != segmenter.y
    rates = segmenter.table_.bought_rate.to_numpy()
    assert (np.diff(rates) <= 0).all()            # B1 buys most


def test_every_customer_gets_a_segment(fs, pipe):
    segmenter = pipe[0]
    T = 15
    months = np.sort(fs.panel.month.unique())
    s = score_month(fs, T)
    seg = segmenter.assign(s, fs.panel[fs.panel.month == months[T]])
    assert seg.notna().all()
    assert set(seg) <= set(segmenter.segment_names)


def test_appeal_is_scaled_per_bin(bank, fs, pipe):
    segmenter = pipe[0]
    months = np.sort(fs.panel.month.unique())
    a = package_appeal(bank.purchases, fs.panel, segmenter, months[15])
    assert list(a.columns) == [pk.code for pk in CATALOG]
    assert np.allclose(a.max(axis=1), 1.0)


def test_contact_list_rules(pipe):
    _, _, results = pipe
    for r in results:
        offered = set(r.plan.loc[r.plan.package != "none", "segment"])
        assert len(r.leads) <= 400
        assert set(r.leads.segment) <= offered
        assert (r.leads.ev_model > 0).all()
        assert r.leads.grid_rank.is_monotonic_increasing
        second = r.second.set_index("segment").package
        best = r.plan.set_index("segment").package
        assert ((second != best) | (best == "none")).all()        # the runner-up is a different package
        econ = PipelineConfig().econ
        assert (r.plan.loading.dropna().isin(econ.loadings)).all()
        assert r.plan.loss_ratio.dropna().between(econ.min_loss_ratio, econ.max_loss_ratio).all()
        assert r.leads.digital_active.notna().all()                 # app use, for the channel simulation
        for b in r.baselines.values():
            assert len(b) == 400 and set(b.package) == {"1M-C0"} and "digital_active" in b
        rules = r.baselines["rules only"].temperature.map({"hot": 0, "warm": 1, "cold": 2})
        assert rules.is_monotonic_increasing                       # hot first, then warm, then cold


def test_campaign_value_grades_every_strategy(bank, pipe):
    table, episodes = campaign_value(bank, pipe[2], PipelineConfig().econ)
    assert set(table.strategy) == {"rules only", "ML grid", "pipeline"}
    assert (table.offers > 0).all()
    assert (table.loss_ratio_true > 0).all()
    steps, history = before_after(episodes, PipelineConfig().econ, ChannelSimConfig(n_batches=6, batch_size=400, n_test=1), n_runs=2)
    assert steps.main.sum() == 4
    assert steps.bought_rate_change.iloc[0] == 0
    assert (steps.incremental_per_offer < steps.margin_per_offer).all()   # some leads would buy anyway
    assert set(history) == {"rules only", "ML grid", "pipeline"}


def test_price_test_draws_every_price_and_fits_a_response(bank, pipe):
    leads = pd.concat([r.baselines["ML grid"] for r in pipe[2]], ignore_index=True)
    test = run_price_test(bank, leads, PipelineConfig().econ)
    assert test.offers == len(leads) and test.by_loading.offers.sum() == len(leads)
    assert set(test.by_loading.loading) == set(TEST_LOADINGS)
    assert np.isfinite(test.elasticity) and test.se > 0
    assert test.apply(PipelineConfig().econ).price_response == test.elasticity


def test_saved_models_reproduce_the_last_month(fs, pipe, tmp_path):
    segmenter, _, results = pipe
    r = results[-1]
    m = load_models(save_models(tmp_path, r, segmenter))
    assert set(m) == {"buy", "claims", "segmenter", "manifest"}
    assert m["manifest"]["month"] == f"{r.month:%Y-%m}"
    pT = fs.panel[fs.panel.month == r.month].reset_index(drop=True)
    assert (pT.customer_id.to_numpy() == r.scores.customer_id.to_numpy()).all()
    elig = r.scores.eligible_buy.to_numpy()
    X = pT.loc[elig, m["manifest"]["buy_features"]]
    p_buy = m["buy"].predict(X) * m["manifest"]["seasonal_factor"]
    assert np.allclose(p_buy, r.scores.p_buy[elig])
    pp = m["claims"].predict(with_package(pT[m["manifest"]["claim_features"]], *REFERENCE_PACKAGE))
    assert np.allclose(pp, r.scores.pp_ref)
    assert (m["segmenter"].assign(r.scores, pT) == r.scores.segment).all()


def test_lead_outcomes_keep_the_window_and_match_the_grade(bank, fs, pipe):
    econ = PipelineConfig().econ
    table, episodes = campaign_value(bank, pipe[2], econ)
    ep = episodes["rules only"]
    all_leads = lead_outcomes(ep, econ)
    assert len(all_leads) == len(ep.lead)
    row = table.set_index("strategy").loc["rules only"]
    assert np.isclose(all_leads.bought_rate.mean(), row.bought_rate)        # same answer key as the grade
    last = pipe[2][-1].month
    leads = lead_outcomes(ep, econ, fs.panel, start=last, end=last)
    assert (leads.month == last).all() and len(leads) == (ep.lead.month == last).sum()
    assert set(LEAD_FEATURES) <= set(leads.columns) and leads[LEAD_FEATURES].notna().all().all()
    d = driver_rates(leads)
    assert set(d.index.get_level_values("driver")) == {"Affordability", "Cover held elsewhere", "Family",
                                                        "Life-event triggers", "Medical spending", "Age"}
    assert (d.groupby("driver").leads.sum() == len(leads)).all()           # every lead in one group per driver
    g = rates(leads, "temperature")
    assert np.isclose((g.leads * g.bought_rate).sum() / g.leads.sum(), leads.bought_rate.mean())


def test_price_position_reads_the_plan(pipe):
    r = pipe[2][-1]
    pos = price_position(r.matrix, r.plan)
    assert len(pos) == (r.plan.package != "none").sum()
    assert (pos.lowest_allowed <= pos.loading).all() and (pos.loading <= pos.highest_allowed).all()
    assert pos.at_highest.dtype == bool
