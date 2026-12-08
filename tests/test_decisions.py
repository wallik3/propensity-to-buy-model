"""Steps 2-4 on small inputs: segments, the package LP, the pricing bandit."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ptb.bandit import (
    ARMS, Episodes, SharedCurveThompson, SimConfig, arm_table, run, summarize,
)
from ptb.bandit.env import conversion, sample_outcome
from ptb.packages import Economics, solve

warnings.filterwarnings("ignore", category=UserWarning)
ECON = Economics()


def toy_matrix(rows):
    m = pd.DataFrame(rows, columns=["segment", "package", "value", "loss_ratio", "premium_share",
                                    "sales_premium", "sales_cost"])
    m["prospects"], m["take_up"], m["premium"], m["sales"] = 100, 0.05, 10_000.0, 5.0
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


def toy_episodes(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    seg = np.where(np.arange(n) % 2 == 0, "low-risk", "high-risk")
    premium = np.full(n, 12_000.0)
    cost = np.where(seg == "low-risk", 3_000.0, 8_500.0)
    lead = pd.DataFrame({"customer_id": np.arange(n), "month": pd.Timestamp("2025-01-01"),
                         "segment": seg, "package": "1M-D0", "premium": premium, "pred_cost": cost,
                         "p_buy": 0.05})
    return Episodes(lead, p3=np.full(n, 0.05), price_sens=rng.lognormal(0, 0.3, n), appeal=np.ones(n),
                    true_cost=cost, organic=np.zeros(n), segments=("high-risk", "low-risk"))


def test_conversion_falls_with_price_and_draws_are_shared():
    ep = toy_episodes()
    conv = [conversion(ep, a, ECON).mean() for a in range(len(ARMS))]
    assert all(np.diff(conv) < 0)
    u = np.random.default_rng(1).random(len(ep.lead))
    cheap = sample_outcome(ep, 0, ECON, u)["bought"]
    dear = sample_outcome(ep, len(ARMS) - 1, ECON, u)["bought"]
    assert (cheap | ~dear).all()                  # anyone who buys at +20% also buys at -10%


def test_best_price_depends_on_segment_risk():
    t = arm_table(toy_episodes(), ECON, price_effect=3.0)
    best = t[t.best_true].set_index("segment").arm
    assert best["low-risk"] == "-10%"
    assert best["high-risk"] == "+20%"


def test_bandit_beats_list_price_and_shared_curve_learns():
    ep = toy_episodes()
    h = run(ep, ECON, SimConfig(n_batches=24, batch_size=3000, price_effect=3.0))
    s = summarize(h).set_index("policy")
    assert s.loc["oracle (knows the best price)", "gap_to_oracle"] == pytest.approx(0.0)
    assert s.loc["Thompson, shared price curve", "gain_over_list"] > 0
    assert s.loc["Thompson, shared price curve", "share_at_best_price"] > 0.5


def test_shared_curve_recovers_price_effect():
    n_seg, rng = 2, np.random.default_rng(3)
    pol = SharedCurveThompson(n_seg, len(ARMS), np.log(ARMS))
    seg = rng.integers(0, n_seg, 200_000)
    arm = rng.integers(0, len(ARMS), seg.size)
    level = np.array([-3.0, -2.0])
    p = 1 / (1 + np.exp(-(level[seg] - 2.0 * np.log(np.array(ARMS)[arm]))))
    pol.update(seg, arm, rng.random(seg.size) < p, np.zeros(seg.size))
    assert pol.theta[:2] == pytest.approx(level, abs=0.1)
    assert pol.theta[-1] == pytest.approx(-2.0, abs=0.3)
