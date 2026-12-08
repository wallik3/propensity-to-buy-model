"""Segments and the monthly pipeline on a small synthetic bank."""

import warnings

import numpy as np
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.data.products import CATALOG
from ptb.features import build_features_from_bank
from ptb.packages import package_appeal
from ptb.pipeline import PipelineConfig, campaign_value, run_pipeline
from ptb.scoring import score_month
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
        assert (r.plan.loading.dropna().isin(PipelineConfig().econ.loadings)).all()
        for b in r.baselines.values():
            assert len(b) == 400 and set(b.package) == {"1M-D0"}


def test_campaign_value_grades_every_strategy(bank, pipe):
    table, episodes = campaign_value(bank, pipe[2], PipelineConfig().econ)
    assert set(table.strategy) == {"mass", "buy model only", "pipeline"}
    assert (table.offers > 0).all()
    assert (table.loss_ratio_true > 0).all()
