"""Steps 2-4 on small inputs: the package LP with risk loading and runner-up, and the
package bandit (LP optimal against runner-up)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ptb.bandit import (
    ARMS, Episodes, SimConfig, TakeUpThompson, arm_table, break_even_elasticity, run, segment_arms, summarize,
    with_price_sensitivity,
)
from ptb.bandit.env import conversion, sample_outcome
from ptb.packages import Economics, offer_take_up, risk_loading, runner_up, solve

warnings.filterwarnings("ignore", category=UserWarning)
ECON = Economics()


def toy_matrix(rows):
    m = pd.DataFrame(rows, columns=["segment", "package", "value", "loss_ratio", "premium_share",
                                    "sales_premium", "sales_cost"])
    m["prospects"], m["take_up"], m["premium"], m["sales"], m["loading"] = 100, 0.05, 10_000.0, 5.0, 1.0
    m["cost"] = m.loss_ratio * m.premium
    m["feasible"] = (m.loss_ratio <= ECON.max_loss_ratio) & (m.premium_share <= ECON.max_premium_share)
    return m


def test_lp_one_package_per_segment_and_constraints():
    m = toy_matrix([
        ("A", "p1", 100, 0.50, 0.03, 50, 25),
        ("A", "p2", 300, 0.70, 0.03, 50, 35),   # best value but loss ratio above the cap
        ("A", "p3", 200, 0.40, 0.03, 50, 20),
        ("B", "p1", 500, 0.30, 0.08, 50, 15),   # unaffordable
        ("B", "p2", -10, 0.30, 0.03, 50, 15),   # loses money: better to offer nothing
    ])
    plan = solve(m, ECON).set_index("segment")
    assert plan.loc["A", "package"] == "p3"
    assert plan.loc["B", "package"] == "none"


def test_lp_portfolio_loss_ratio_binds():
    m = toy_matrix([
        ("A", "p1", 300, 0.64, 0.03, 100, 64),
        ("A", "p2", 250, 0.40, 0.03, 100, 40),
        ("B", "p1", 300, 0.64, 0.03, 100, 64),
        ("B", "p2", 250, 0.40, 0.03, 100, 40),
    ])
    free = solve(m, ECON, portfolio=False)
    assert set(free.package) == {"p1"}            # 64% on both: portfolio above 60%
    bound = solve(m, ECON)
    assert sorted(bound.package) == ["p1", "p2"]  # one switches to bring the mix to 52%


def test_runner_up_is_the_next_best_and_none_stays_none():
    m = toy_matrix([
        ("A", "p1", 100, 0.50, 0.03, 50, 25),
        ("A", "p2", 300, 0.40, 0.03, 50, 20),
        ("A", "p3", 200, 0.40, 0.03, 50, 20),
        ("B", "p1", -10, 0.30, 0.03, 50, 15),
    ])
    plan = solve(m, ECON)
    second = runner_up(m, plan, ECON).set_index("segment")
    assert plan.set_index("segment").loc["A", "package"] == "p2"
    assert second.loc["A", "package"] == "p3"
    assert second.loc["B", "package"] == "none"


def test_risk_loading_is_the_lowest_that_meets_the_cap():
    loading, covered = risk_loading(np.array([0.50, 0.70, 0.75, 0.90]), ECON)
    assert list(loading) == [1.0, 1.1, 1.2, 1.2]
    assert list(covered) == [True, True, True, False]   # 0.90 / 1.2 = 0.75 > 0.65


def test_loading_lowers_the_banks_take_up():
    p = np.full(3, 0.05)
    t = offer_take_up(p, np.ones(3), ECON, np.array([1.0, 1.1, 1.2]))
    assert all(np.diff(t) < 0)


def toy_episodes(n=6000, seed=0, cheap_appeal=0.8):
    """Two segments, each with an optimal package (12,000 a year) and a runner-up 20% cheaper
    with lower appeal. Margins: optimal 9,000 - cost, runner-up 7,200 - cost per year."""
    rng = np.random.default_rng(seed)
    seg = np.where(np.arange(n) % 2 == 0, "B1-preferred", "B1-substandard")
    cost = np.where(seg == "B1-preferred", 3_000.0, 5_000.0)
    lead = pd.DataFrame({"customer_id": np.arange(n), "month": pd.Timestamp("2025-01-01"), "segment": seg})
    two = lambda a, b: np.column_stack([np.full(n, a), np.full(n, b)])  # noqa: E731
    return Episodes(
        lead, p3=np.full(n, 0.05), price_sens=rng.lognormal(0, 0.3, n), organic=np.zeros(n),
        package=two("3M-D0", "1M-D0").astype(object), loading=np.ones((n, 2)),
        premium=two(12_000.0, 9_600.0), pred_cost=np.column_stack([cost, cost]),
        true_cost=np.column_stack([cost, cost]), appeal=two(1.0, cheap_appeal),
        has_arm=np.ones((n, 2), dtype=bool), segments=("B1-preferred", "B1-substandard"))


def test_base_response_prefers_appeal_and_draws_are_shared():
    ep = toy_episodes()
    assert conversion(ep, 0, ECON).mean() > conversion(ep, 1, ECON).mean()   # no price term between packages
    u = np.random.default_rng(1).random(len(ep.lead))
    a = sample_outcome(ep, 0, ECON, u)["bought"]
    b = sample_outcome(ep, 1, ECON, u)["bought"]
    assert (a | ~b).all()                          # same customers: whoever buys the runner-up buys the optimal


def test_runner_up_falls_back_to_optimal_where_missing():
    ep = toy_episodes()
    ep.has_arm[ep.lead.segment == "B1-substandard", 1] = False
    assert segment_arms(ep).tolist() == [[True, True], [True, False]]
    arm = ep.resolve(np.ones(len(ep.p3), dtype=int))
    assert (arm[ep.lead.segment == "B1-substandard"] == 0).all()


def test_price_sensitivity_mock_up_flips_the_best_package_by_segment():
    ep = with_price_sensitivity(toy_episodes(), {"preferred": 4.0, "substandard": 0.5})
    assert ep.elasticity[ep.lead.segment == "B1-preferred"].mean() == pytest.approx(4.0)
    assert conversion(ep, 0, ECON).mean() == pytest.approx(conversion(toy_episodes(), 0, ECON).mean())
    t = arm_table(ep, ECON)
    best = t[t.best_true].set_index("segment").arm
    assert best["B1-preferred"] == "runner-up"    # price sensitive: the cheaper package wins
    assert best["B1-substandard"] == "optimal"    # needs the cover: the dearer package keeps its margin
    with pytest.raises(ValueError):
        with_price_sensitivity(toy_episodes(), {"preferred": 4.0})


def test_break_even_elasticity_sits_between_the_levels():
    be = break_even_elasticity(toy_episodes(), ECON)
    assert 0.5 < be["B1-preferred"] < 4.0
    assert be["B1-substandard"] > 0.5


def test_thompson_finds_the_best_package_per_segment():
    ep = with_price_sensitivity(toy_episodes(), {"preferred": 4.0, "substandard": 0.5})
    h = run(ep, ECON, SimConfig(n_batches=24, batch_size=3000))
    s = summarize(h).set_index("policy")
    assert s.loc["oracle (knows the best package)", "gap_to_oracle"] == pytest.approx(0.0)
    assert s.loc["Thompson sampling", "gain_over_optimal"] > 0
    assert s.loc["Thompson sampling", "share_at_best"] > s.loc["A/B test (equal split)", "share_at_best"]


def test_thompson_never_offers_a_missing_arm():
    valid = np.array([[True, True], [True, False]])
    pol = TakeUpThompson(2, len(ARMS), valid, seed=0)
    seg = np.repeat([0, 1], 500)
    pol.see(seg, np.full((1000, 2), 10_000.0))
    assert (pol.choose(seg)[seg == 1] == 0).all()
