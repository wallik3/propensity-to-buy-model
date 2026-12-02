import numpy as np
import pandas as pd
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, TweedieModel, fit_and_score, run_backtest, score_month
from ptb.scoring.adjust import trend_factor
from ptb.scoring.metrics import capture, normalized_gini


@pytest.fixture(scope="module")
def bank():
    return generate(GeneratorConfig(n_customers=2000, seed=5))


@pytest.fixture(scope="module")
def fs(bank):
    return build_features_from_bank(bank)


def test_metrics_on_known_cases():
    actual = np.array([0, 0, 10, 0, 30, 0, 0, 0, 0, 60.0])
    assert capture(actual, actual, 0.1) == pytest.approx(0.6)
    assert normalized_gini(actual, actual) == pytest.approx(1.0)
    assert normalized_gini(actual, -actual) < 0
    assert capture(actual, np.arange(10.0), 0.1) == pytest.approx(0.6)  # last row ranks first


@pytest.mark.parametrize("kind", ["glm", "gbm"])
def test_balance_correction_matches_training_total(fs, kind):
    p = fs.panel[fs.panel.target_complete & (fs.panel.history_months >= 6)]
    y = p.rev_insurance_next3.to_numpy()
    model = TweedieModel(kind).fit(p[fs.feature_columns], y)
    assert model.predict(p[fs.feature_columns]).sum() == pytest.approx(y.sum(), rel=1e-6)


def test_scores_ignore_the_future(bank, fs):
    """Scoring at month T must not change when everything after T is altered."""
    T = 15
    months = np.sort(fs.panel.month.unique())
    base = fit_and_score(fs, bank.purchases, T)

    panel = fs.panel.copy()
    future = panel.month > months[T - 3]
    for col in ("rev_insurance_next3", "rev_investment_next3"):
        panel.loc[future, col] = np.random.default_rng(0).gamma(1.0, 500.0, future.sum())
    altered = type(fs)(panel=panel, triggers=fs.triggers)
    purchases = bank.purchases[bank.purchases.purchase_date < months[T] + pd.offsets.MonthBegin(1)]
    again = fit_and_score(altered, purchases, T)

    for line in base:
        np.testing.assert_allclose(base[line]["raw"], again[line]["raw"])
        assert base[line]["factors"] == pytest.approx(again[line]["factors"])


def test_seasonal_falls_back_before_a_year_of_history():
    rev = np.arange(1.0, 25.0) * 100
    early = dict(revenue=rev, t=10, pred_total_now=3000.0, pred_total_lag3=2500.0)
    assert trend_factor("seasonal", **early) == trend_factor("recent_ae", **early)
    late = dict(revenue=rev, t=16, pred_total_now=3000.0, pred_total_lag3=2500.0)
    assert trend_factor("seasonal", **late) != trend_factor("recent_ae", **late)


def test_backtest_ranks_better_than_chance(bank, fs):
    # 2,000 customers give only ~30 investment buyers per window, so one large purchase can
    # swing a month. Check for a clear signal (random ranking: Gini 0, top-10% capture 0.10);
    # the 5,000-customer runs in docs/SCORING.md reach Gini 0.45-0.66.
    res = run_backtest(fs, bank.purchases, BacktestConfig(first_month=14, last_month=16))
    s = res.summary().set_index(["line", "method"])
    for line in ("insurance", "investment", "total"):
        assert s.loc[(line, "none"), "gini"] > 0.1
        assert s.loc[(line, "none"), "capture_10"] > 0.13
    # adjustment rescales whole lines, so ranking within a line is unchanged
    for line in ("insurance", "investment"):
        assert s.loc[(line, "seasonal"), "gini"] == pytest.approx(s.loc[(line, "none"), "gini"])


def test_score_month_output(bank, fs):
    scores = score_month(fs, bank.purchases, 20)
    assert len(scores) == bank.config.n_customers
    assert scores["rank"].tolist() == list(range(1, len(scores) + 1))
    assert scores.exp_rev_total.is_monotonic_decreasing
    assert set(scores.decile) == set(range(1, 11))
    assert (scores.exp_rev_total >= 0).all()
    pick = np.where(scores.exp_rev_investment > scores.exp_rev_insurance, "investment", "insurance")
    assert (scores.best_product == pick).all()
    assert scores.hot_lead.notna().all()
