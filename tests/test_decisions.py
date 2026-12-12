"""Decisions on small inputs: the package and price LP with its runner-up, the price test
fit, the channel bandit per lead cell, and the package bandit (LP optimal against runner-up)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from ptb.bandit import (
    ARMS, Episodes, SimConfig, TakeUpThompson, arm_table, break_even_elasticity, run, segment_arms, summarize,
    with_price_sensitivity,
)
from ptb.bandit.channel import (
    CELLS, CHANNELS, THOMPSON_PRIOR, ChannelSimConfig, best_channels, campaign_schedule, channel_allocation,
    channel_beliefs, channel_lifts, channel_outcomes, channel_table,
    run_channels, summarize_channels,
)
from ptb.bandit.env import conversion, sample_outcome
from ptb.packages import Economics, offer_take_up, runner_up, solve
from ptb.pipeline.pricing import _logit

warnings.filterwarnings("ignore", category=UserWarning)
ECON = Economics()


def toy_matrix(rows):
    m = pd.DataFrame(rows, columns=["segment", "package", "value", "loss_ratio", "premium_share",
                                    "sales_premium", "sales_cost"])
    m["prospects"], m["take_up"], m["premium"], m["sales"], m["loading"] = 100, 0.05, 10_000.0, 5.0, 1.0
    m["list_premium"] = m.premium
    m["cost"] = m.loss_ratio * m.premium
    m["feasible"] = (m.loss_ratio.between(ECON.min_loss_ratio, ECON.max_loss_ratio)
                     & (m.premium_share <= ECON.max_premium_share))
    return m


def test_lp_one_package_per_segment_and_constraints():
    m = toy_matrix([
        ("A", "p1", 100, 0.50, 0.03, 50, 25),
        ("A", "p2", 300, 0.70, 0.03, 50, 35),   # best value but loss ratio above the cap
        ("A", "p3", 200, 0.55, 0.03, 50, 20),
        ("A", "p4", 400, 0.30, 0.03, 50, 15),   # overcharges: loss ratio below the floor
        ("B", "p1", 500, 0.50, 0.08, 50, 15),   # unaffordable
        ("B", "p2", -10, 0.50, 0.03, 50, 15),   # loses money: better to offer nothing
    ])
    plan = solve(m, ECON).set_index("segment")
    assert plan.loc["A", "package"] == "p3"
    assert plan.loc["B", "package"] == "none"


def test_lp_portfolio_loss_ratio_binds():
    m = toy_matrix([
        ("A", "p1", 300, 0.64, 0.03, 100, 64),
        ("A", "p2", 250, 0.46, 0.03, 100, 46),
        ("B", "p1", 300, 0.64, 0.03, 100, 64),
        ("B", "p2", 250, 0.46, 0.03, 100, 46),
    ])
    free = solve(m, ECON, portfolio=False)
    assert set(free.package) == {"p1"}            # 64% on both: portfolio above 60%
    bound = solve(m, ECON)
    assert sorted(bound.package) == ["p1", "p2"]  # one switches to bring the mix to 55%


def test_runner_up_is_the_next_best_and_none_stays_none():
    m = toy_matrix([
        ("A", "p1", 100, 0.50, 0.03, 50, 25),
        ("A", "p2", 300, 0.50, 0.03, 50, 20),
        ("A", "p3", 200, 0.50, 0.03, 50, 20),
        ("B", "p1", -10, 0.50, 0.03, 50, 15),
    ])
    plan = solve(m, ECON)
    second = runner_up(m, plan, ECON).set_index("segment")
    assert plan.set_index("segment").loc["A", "package"] == "p2"
    assert second.loc["A", "package"] == "p3"
    assert second.loc["B", "package"] == "none"


def test_lp_prices_follow_risk():
    """Same list price, same buyers, different expected claims. The band [0.45, 0.65] allows
    at most 0.30 / 0.45 = 0.67 x list for the low-risk segment and 0.55 / 0.45 = 1.22 x for
    the high-risk one; at e = 1.6 both want more than that, so each gets the top of its band."""
    econ = Economics(price_response=1.6)
    rows = []
    for seg, lr in (("low risk", 0.30), ("high risk", 0.55)):
        for load in econ.loadings:
            prem, cost = 10_000 * load, lr * 10_000
            take = offer_take_up(np.array([0.03]), np.ones(1), econ, load)[0]
            margin = (prem * (1 - econ.expense_ratio) - cost) * econ.policy_years
            rows.append({"segment": seg, "package": "p1", "loading": load, "prospects": 100, "take_up": take,
                         "list_premium": 10_000.0, "premium": prem, "cost": cost, "sales": 100 * take,
                         "value": 100 * (take * margin - econ.contact_cost), "loss_ratio": cost / prem,
                         "sales_premium": 100 * take * prem, "sales_cost": 100 * take * cost})
    m = pd.DataFrame(rows)
    m["feasible"] = m.loss_ratio.between(econ.min_loss_ratio, econ.max_loss_ratio)
    plan = solve(m, econ, portfolio=False).set_index("segment").loading
    assert plan["low risk"] == 0.6
    assert plan["high risk"] == 1.2


def test_price_test_fit_recovers_the_response():
    rng = np.random.default_rng(0)
    n = 200_000
    load = rng.choice([0.7, 1.0, 1.5], n)
    offset = np.log(rng.uniform(0.01, 0.08, n))
    X = np.column_stack([np.ones(n), np.log(load)])
    y = (rng.random(n) < 1 / (1 + np.exp(-(offset + 0.3 - 1.6 * np.log(load))))).astype(float)
    beta, se = _logit(X, y, offset)
    assert abs(-beta[1] - 1.6) < 3 * se[1]
    assert se[1] < 0.1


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
        package=two("3M-C0", "1M-C0").astype(object), loading=np.ones((n, 2)),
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


def toy_channel_episodes(n=9000, seed=0):
    """Leads spread over the nine grid cells, all offered the same package."""
    ep = toy_episodes(n, seed)
    cells = np.array(CELLS)[np.arange(n) % len(CELLS)]
    ep.lead["buy_tier"] = [c.split("-")[0] for c in cells]
    ep.lead["temperature"] = [c.split("-")[1] for c in cells]
    ep.has_arm[:, 1] = False
    return ep


def test_channel_lifts_follow_the_mock_up():
    ep = toy_channel_episodes()
    lifts = channel_lifts(ep.lead)
    hot_low = (ep.lead.temperature == "hot") & (ep.lead.buy_tier == "low")
    assert (lifts[hot_low.to_numpy()].argmax(axis=1) == CHANNELS.index("agent call")).all()
    cold_high = (ep.lead.temperature == "cold") & (ep.lead.buy_tier == "high")
    assert (lifts[cold_high.to_numpy()].argmax(axis=1) == CHANNELS.index("app push")).all()


def test_best_channel_per_cell_matches_the_highest_bought_rate():
    ep = toy_channel_episodes()
    t = channel_table(ep, ECON)
    best = best_channels(ep, ECON)
    for c, b in zip(CELLS, best):
        rows = t[t.cell == c]
        assert rows.loc[rows.bought_rate.idxmax(), "channel"] == CHANNELS[b]


def test_channel_bandit_beats_calling_everyone():
    ep = toy_channel_episodes()
    h = run_channels(ep, ECON, ChannelSimConfig(n_batches=24, batch_size=9000, n_test=0))
    s = summarize_channels(h, window="all").set_index("policy")
    assert s.loc["oracle (knows the best channel)", "share_at_best"] == pytest.approx(1.0)
    assert s.loc["Thompson sampling", "bought_rate"] > s.loc["always agent call", "bought_rate"]
    assert s.loc["Thompson sampling", "share_at_best"] > s.loc["A/B test (equal split)", "share_at_best"]


def test_allocation_and_beliefs_follow_the_bandit():
    ep = toy_channel_episodes()
    cfg = ChannelSimConfig(n_batches=12, batch_size=9000, n_test=0)
    h = run_channels(ep, ECON, cfg)
    h = h[h.offers > 0]                                              # stored histories drop empty rows
    a = channel_allocation(h)
    assert np.allclose(a.groupby(["batch", "cell"], observed=True).share.sum(), 1.0)
    th = h[h.policy == "Thompson sampling"]
    b = channel_beliefs(h, batch=8)                                  # results from months 0 to 5 have arrived
    seen = th[th.batch <= 8 - cfg.delay].groupby(["cell", "channel"])[["offers", "sales"]].sum()
    seen = seen.reindex(pd.MultiIndex.from_product([CELLS, CHANNELS]), fill_value=0)
    assert len(b) == len(CELLS) * len(CHANNELS)
    rate, weight = THOMPSON_PRIOR
    got = b.set_index(["cell", "channel"])
    assert np.allclose(got.a + got.b, weight + seen.loc[got.index, "offers"])
    assert np.allclose(got.a, rate * weight + seen.loc[got.index, "sales"])
    late = a[a.batch == 11].set_index(["cell", "channel"]).share   # by the end it favours the best channel
    best = best_channels(ep, ECON)
    on_best = [late.loc[(c, CHANNELS[k])] for c, k in zip(CELLS, best)]
    assert np.mean(on_best) > 0.5


def test_app_push_sells_nothing_to_leads_without_the_app():
    ep = toy_channel_episodes()
    ep.lead["digital_active"] = np.arange(len(ep.lead)) % 2 == 0
    o = channel_outcomes(ep, ECON)
    app = CHANNELS.index("app push")
    off = ~ep.lead.digital_active.to_numpy()
    assert (o["conv"][off, app] == 0).all() and (o["conv"][~off, app] > 0).all()
    assert (o["conv"][off, :app] > 0).all()                          # calls and SMS still reach them
    assert np.allclose(o["true"][off, app], -1.0)                    # the push still costs 1 THB


def test_campaign_holds_the_last_lists_out_of_learning():
    months = pd.date_range("2025-01-01", periods=10, freq="MS")
    sched = campaign_schedule(months, ChannelSimConfig(n_batches=36, n_test=3))
    assert len(sched) == 36 and sched[-3:] == list(months[-3:])
    assert set(sched[:-3]) == set(months[:-3])                       # learning never sees the test lists
    assert campaign_schedule(months, ChannelSimConfig(n_batches=12, n_test=0)) == list(months) + list(months[:2])
    with pytest.raises(ValueError):
        campaign_schedule(months[:3], ChannelSimConfig(n_test=3))

    ep = toy_channel_episodes(n=9000)
    ep.lead["month"] = months[np.arange(len(ep.lead)) % 10]
    h = run_channels(ep, ECON, ChannelSimConfig(n_batches=12, batch_size=500, n_test=3))
    assert set(h[h.test].batch) == {9, 10, 11}
    s = summarize_channels(h).set_index("policy")                    # graded on the test months only
    assert s.loc["oracle (knows the best channel)", "share_at_best"] == pytest.approx(1.0)
