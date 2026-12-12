import warnings

import numpy as np
import pytest

from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, PurePremiumModel, backtest_buy, backtest_claims, score_month
from ptb.scoring.claims import CLAIM_KINDS, TARGETS, tweedie_loglik
from ptb.scoring.importance import feature_groups, group_auc_loss, importance_ranking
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
    assert set(m.model) == set(CLAIM_KINDS)
    glms = m[m.model.isin(["tweedie", "poisson", "freqsev"])]
    assert (glms.groupby("model").gini.mean() > 0.2).all()


def test_balance_matches_training_totals(fs):
    p = fs.panel
    rows = p.holder & p.target_complete & (p.exposure_next3 > 0)
    X, Y = p.loc[rows, fs.claim_features], p.loc[rows, TARGETS]
    for kind in ("tweedie", "freqsev", "hurdle"):
        model = PurePremiumModel(kind).fit(X, Y)
        pred = (model.predict(X) * Y.exposure_next3).sum()
        assert pred == pytest.approx(Y.claim_paid_next3.sum(), rel=1e-6)


def test_parts_add_up(fs):
    p = fs.panel
    rows = p.holder & p.target_complete & (p.exposure_next3 > 0)
    X = p.loc[rows, fs.claim_features]
    for kind in ("freqsev", "tweedie"):
        model = PurePremiumModel(kind).fit(X, p.loc[rows, TARGETS], p.loc[rows, "month"])
        Xh = X.head(200)
        parts = model.predict_parts(Xh)
        assert np.allclose(parts.sum(axis=1), model.predict(Xh))
        assert (parts.loc[Xh.opd_rider == 0, "opd"] == 0).all()
    fsv = PurePremiumModel("freqsev").fit(X, p.loc[rows, TARGETS]).frequency_severity(Xh)
    assert (fsv.loc[Xh.opd_rider == 0, "opd_claims_per_year"] == 0).all()


def test_copay_is_an_offset(fs):
    """A 30% copay pays 70% of the same bills: the prediction scales exactly."""
    from ptb.scoring.score import with_package
    p = fs.panel
    rows = p.holder & p.target_complete & (p.exposure_next3 > 0)
    model = PurePremiumModel("tweedie").fit(p.loc[rows, fs.claim_features], p.loc[rows, TARGETS])
    X = p.loc[rows, fs.claim_features].head(50)
    a = model.predict(with_package(X, 1_000_000, 0.0, False))
    b = model.predict(with_package(X, 1_000_000, 0.3, False))
    assert np.allclose(b, 0.7 * a)


def test_tweedie_loglik_peaks_at_the_true_power():
    """Data drawn as Tweedie with power 1.6: the profile log-likelihood (best dispersion
    for each power) is highest at 1.6."""
    from scipy.optimize import minimize_scalar
    from ptb.data.generator import tweedie_parts
    rng = np.random.default_rng(0)
    mu = rng.uniform(100, 600, 20_000)
    rate, shape, scale = tweedie_parts(mu, 300.0, 0.05, 1.6)
    n = rng.poisson(rate)
    y = np.array([rng.gamma(shape, s, k).sum() if k else 0.0 for k, s in zip(n, scale)])
    ll = {pw: -minimize_scalar(lambda lp: -tweedie_loglik(y, mu, np.exp(lp), pw), bounds=(-5, 15),
                               method="bounded").fun for pw in (1.4, 1.6, 1.8)}
    assert ll[1.6] > ll[1.4] and ll[1.6] > ll[1.8]


def test_score_month_labels(fs):
    s = score_month(fs, 20)
    e = s[s.eligible_buy]
    assert set(e.buy_tier) == {"high", "medium", "low"}
    assert (s.loc[~s.eligible_buy, "buy_tier"] == "").all()
    assert abs((e.buy_tier == "high").mean() - 0.10) < 0.01
    assert set(s.risk_level) == {"preferred", "standard", "substandard"}
    assert abs((s.risk_level == "substandard").mean() - 0.20) < 0.01
    assert set(s.temperature) <= {"hot", "warm", "cold"}


def test_feature_groups_hold_every_buy_feature_once(fs):
    groups = feature_groups(fs.buy_features)
    flat = [f for cols in groups.values() for f in cols]
    assert sorted(flat) == sorted(fs.buy_features)
    assert "months_since_lapse" in groups["Past policy"]
    assert groups["Life-event triggers"] and all(f.startswith("months_since_") or f.endswith("_last3m")
                                                 for f in groups["Life-event triggers"])
    with pytest.raises(ValueError):
        feature_groups([*fs.buy_features, "not_a_feature"])


def test_group_auc_loss_finds_affordability(fs):
    groups = {k: v for k, v in feature_groups(fs.buy_features).items() if k in ("Affordability", "Region, branch, gender")}
    loss = group_auc_loss(fs, groups, BacktestConfig(first_month=18, last_month=19))
    assert len(loss) == 2 and (loss.full_auc > 0.6).all()
    rank = importance_ranking(loss)
    assert rank.index[0] == "Affordability" and rank.auc_lost.iloc[0] > 0.01
