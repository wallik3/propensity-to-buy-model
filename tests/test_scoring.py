import warnings

import numpy as np
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, PurePremiumModel, backtest_buy, backtest_claims, score_month
from ptb.scoring.claims import TARGETS, layer_curve
from ptb.scoring.metrics import capture, normalized_gini

warnings.filterwarnings("ignore", category=UserWarning)


@pytest.fixture(scope="module")
def fs():
    return build_features_from_bank(generate(GeneratorConfig(n_customers=5000, n_months=24, seed=5)))


def test_metrics():
    actual = np.array([0, 0, 10, 0, 30])
    assert capture(actual, np.array([1, 2, 3, 4, 5]), 0.2) == pytest.approx(0.75)
    assert normalized_gini(actual, actual) == pytest.approx(1.0)


def test_buy_model_beats_random(fs):
    m, _ = backtest_buy(fs, cfg=BacktestConfig(first_month=14, last_month=16))
    assert (m.auc > 0.65).all()
    assert (m.capture_10 > 0.2).all()


def test_pure_premium_models_rank_claims(fs):
    m, _ = backtest_claims(fs, cfg=BacktestConfig(first_month=14, last_month=16))
    assert set(m.model) == {"tweedie", "poisson", "freqsev", "gbm"}
    assert (m.groupby("model").gini.mean() > 0.2).all()


def test_balance_matches_training_totals(fs):
    p = fs.panel
    rows = p.holder & p.target_complete & (p.exposure_next3 > 0)
    X, Y = p.loc[rows, fs.claim_features], p.loc[rows, TARGETS]
    for kind in ("tweedie", "freqsev"):
        model = PurePremiumModel(kind).fit(X, Y, layer_curve(fs, 23))
        pred = (model.predict(X) * Y.exposure_next3).sum()
        assert pred == pytest.approx(Y.claim_paid_next3.sum(), rel=1e-6)


def test_freqsev_parts_add_up(fs):
    p = fs.panel
    rows = p.holder & p.target_complete & (p.exposure_next3 > 0)
    model = PurePremiumModel("freqsev").fit(p.loc[rows, fs.claim_features], p.loc[rows, TARGETS],
                                            layer_curve(fs, 23))
    X = p.loc[rows, fs.claim_features].head(200)
    assert np.allclose(model.predict_parts(X).sum(axis=1), model.predict(X))
    fsv = model.frequency_severity(X)
    assert (fsv.loc[X.opd_rider == 0, "opd_claims_per_year"] == 0).all()


def test_score_month_labels(fs):
    s = score_month(fs, 20)
    e = s[s.eligible_buy]
    assert set(e.buy_tier) == {"high", "medium", "low"}
    assert (s.loc[~s.eligible_buy, "buy_tier"] == "").all()
    assert abs((e.buy_tier == "high").mean() - 0.10) < 0.01
    assert set(s.risk_level) == {"preferred", "standard", "substandard"}
    assert abs((s.risk_level == "substandard").mean() - 0.20) < 0.01
    assert set(s.temperature) <= {"hot", "warm", "cold"}
