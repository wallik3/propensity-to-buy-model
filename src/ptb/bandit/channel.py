"""Channel bandit: which contact channel sells best in each cell of the 3x3 lead grid.

A lead on the contact list sits in one cell of the grid: buy tier (high, medium,
low) x temperature (hot, warm, cold). The bank can reach it by agent call, SMS
with a buy link, or an app push with a quote. Per cell, a bandit learns which
channel gets the highest bought rate from the sales it sees, three months after
each offer, and moves offers to it.

The synthetic bank never contacted anyone by channel, so the channel effects are
a mock-up, set by hand (CHANNEL_LIFT): an agent call works best on hot leads,
whose need is fresh; an SMS on warm ones; an app push on cold ones and on
high-tier customers, who can afford the plan and buy by themselves. The effect
is a log-odds lift on the customer's untreated chance of buying, in the same
response as the rest of the simulator:

    P(buy within 3 months) = appeal x sigmoid(logit(p3) + lift[channel, cell] - price term)

Policies see only the cell and, later, bought or not. They are graded on the
expected bought rate and on true margin (true expected claims, minus the cost of
the contact).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ptb.bandit.env import Episodes, conversion, margins
from ptb.bandit.policies import Fixed, Oracle, Policy, TakeUpThompson, Uniform
from ptb.features import TARGET_HORIZON
from ptb.packages import Economics

CHANNELS = ("agent call", "SMS", "app push")
TIERS, TEMPERATURES = ("high", "medium", "low"), ("hot", "warm", "cold")
CELLS = tuple(f"{b}-{t}" for b in TIERS for t in TEMPERATURES)
# Mock-up, set by hand: log-odds an offer adds, per channel and temperature.
CHANNEL_LIFT = {
    "agent call": {"hot": 1.0, "warm": 0.5, "cold": 0.1},
    "SMS": {"hot": 0.5, "warm": 0.6, "cold": 0.3},
    "app push": {"hot": 0.3, "warm": 0.4, "cold": 0.4},
}
APP_HIGH_TIER = 0.3            # extra app-push lift for high-tier leads (mock-up)
CHANNEL_COST = {"agent call": 100.0, "SMS": 5.0, "app push": 1.0}   # THB per contact
STATUS_QUO = "always agent call"


def cell_of(lead: pd.DataFrame) -> np.ndarray:
    return (lead.buy_tier.astype(str) + "-" + lead.temperature.astype(str)).to_numpy()


def channel_lifts(lead: pd.DataFrame, lift: dict | None = None, app_high: float = APP_HIGH_TIER) -> np.ndarray:
    """(leads, channels): the offer effect of each channel on each lead."""
    lift = CHANNEL_LIFT if lift is None else lift
    temp = lead.temperature.to_numpy()
    out = np.column_stack([pd.Series(temp).map(lift[c]).to_numpy(dtype=float) for c in CHANNELS])
    out[:, CHANNELS.index("app push")] += app_high * (lead.buy_tier.to_numpy() == "high")
    return out


def channel_outcomes(ep: Episodes, econ: Economics, lift: dict | None = None) -> dict[str, np.ndarray]:
    """Per lead and channel: expected chance of buying, and true and booked margin net of
    the contact cost. Every lead is offered its own package (arm 0)."""
    lifts = channel_lifts(ep.lead, lift)
    conv = np.column_stack([conversion(replace(ep, lift=lifts[:, k]), 0, econ) for k in range(len(CHANNELS))])
    booked, true = margins(ep, 0, econ)
    cost = np.array([CHANNEL_COST[c] for c in CHANNELS])
    return {"conv": conv, "true": conv * true[:, None] - cost, "booked": conv * booked[:, None] - cost,
            "true_per_sale": true}


def channel_table(ep: Episodes, econ: Economics, lift: dict | None = None) -> pd.DataFrame:
    """Per cell and channel: leads, expected bought rate and true margin per offer, and the
    best channel by bought rate."""
    o = channel_outcomes(ep, econ, lift)
    cell = cell_of(ep.lead)
    rows = []
    for k, c in enumerate(CHANNELS):
        g = pd.DataFrame({"cell": cell, "conv": o["conv"][:, k], "true": o["true"][:, k]}).groupby("cell").agg(
            leads=("conv", "size"), bought_rate=("conv", "mean"), margin_per_offer=("true", "mean"))
        rows.append(g.assign(channel=c).reset_index())
    t = pd.concat(rows, ignore_index=True)
    t["best"] = t.bought_rate == t.groupby("cell").bought_rate.transform("max")
    t["cell"] = pd.Categorical(t.cell, CELLS, ordered=True)
    return t.sort_values(["cell", "channel"]).reset_index(drop=True)


@dataclass
class ChannelSimConfig:
    n_batches: int = 36
    batch_size: int = 1500
    delay: int = TARGET_HORIZON
    seed: int = 0


def best_channels(ep: Episodes, econ: Economics, lift: dict | None = None) -> np.ndarray:
    """Best channel per cell by expected bought rate (index into CHANNELS), CELLS order;
    the agent call for cells with no leads."""
    t = channel_table(ep, econ, lift)
    best = t[t.best].drop_duplicates("cell").set_index("cell").channel
    return np.array([CHANNELS.index(best[c]) if c in best.index else 0 for c in CELLS])


def channel_policies(best: np.ndarray, seed: int = 0) -> list[Policy]:
    n, k = len(CELLS), len(CHANNELS)
    pols = [Oracle(n, k, best, seed=seed), TakeUpThompson(n, k, prior_rate=0.02, seed=seed), Uniform(n, k, seed=seed)]
    pols += [Fixed(n, k, j, c, seed=seed) for j, c in enumerate(CHANNELS)]
    pols[0].name = "oracle (knows the best channel)"
    return pols


def run_channels(ep: Episodes, econ: Economics, cfg: ChannelSimConfig | None = None,
                 lift: dict | None = None) -> pd.DataFrame:
    """One row per (policy, batch, cell, channel): offers, sales, expected sales and the
    expected true and booked margin of those offers. Monthly batches come from the
    contact lists in month order, cycled; results arrive `delay` months later. One
    random draw per lead, shared across channels and policies."""
    cfg = cfg or ChannelSimConfig()
    rng = np.random.default_rng(cfg.seed)
    o = channel_outcomes(ep, econ, lift)
    cell_all = pd.Categorical(cell_of(ep.lead), CELLS).codes
    best = best_channels(ep, econ, lift)
    policies = channel_policies(best, cfg.seed)
    months = np.sort(ep.lead.month.unique())
    by_month = {m: np.flatnonzero(ep.lead.month.to_numpy() == m) for m in months}
    shape = (len(policies), cfg.n_batches, len(CELLS), len(CHANNELS))
    acc = {k: np.zeros(shape) for k in ("offers", "sales", "exp_sales", "true", "booked")}
    pending: list[tuple] = []
    for b in range(cfg.n_batches):
        pool = by_month[months[b % len(months)]]
        idx = rng.choice(pool, size=min(cfg.batch_size, len(pool)), replace=False)
        cell = cell_all[idx]
        u = rng.random(len(idx))
        for ready in [q for q in pending if q[0] == b]:
            policies[ready[1]].update(*ready[2:])
        pending = [q for q in pending if q[0] > b]
        for k, pol in enumerate(policies):
            pol.see(cell, np.ones((len(idx), len(CHANNELS))))      # reward is a sale: no margin weighting
            ch = pol.choose(cell)
            conv = o["conv"][idx, ch]
            bought = u < conv
            pending.append((b + cfg.delay, k, cell, ch, bought, bought.astype(float)))
            at = (k, b, cell, ch)
            np.add.at(acc["offers"], at, 1)
            np.add.at(acc["sales"], at, bought)
            np.add.at(acc["exp_sales"], at, conv)
            np.add.at(acc["true"], at, o["true"][idx, ch])
            np.add.at(acc["booked"], at, o["booked"][idx, ch])
    grid = np.indices(shape).reshape(4, -1)
    df = pd.DataFrame({k: v.ravel() for k, v in acc.items()})
    df.insert(0, "policy", np.array([p.name for p in policies])[grid[0]])
    df.insert(1, "batch", grid[1])
    df.insert(2, "cell", np.array(CELLS)[grid[2]])
    df.insert(3, "channel", np.array(CHANNELS)[grid[3]])
    df.insert(4, "best", grid[3] == best[grid[2]])
    df["seed"] = cfg.seed
    return df[df.offers > 0].reset_index(drop=True)


def run_channels_many(ep: Episodes, econ: Economics, cfg: ChannelSimConfig | None = None, n_runs: int = 20,
                      lift: dict | None = None) -> pd.DataFrame:
    cfg = cfg or ChannelSimConfig()
    return pd.concat([run_channels(ep, econ, replace(cfg, seed=cfg.seed + r), lift) for r in range(n_runs)],
                     ignore_index=True)


def summarize_channels(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy, averaged over runs: expected bought rate, true margin per offer, the
    share of offers on the best channel, and the change against always calling."""
    g = history.groupby("policy", sort=False).agg(offers=("offers", "sum"), exp_sales=("exp_sales", "sum"),
                                                  true=("true", "sum"), booked=("booked", "sum"))
    g["at_best"] = history[history.best].groupby("policy", sort=False).offers.sum().reindex(g.index).fillna(0)
    out = pd.DataFrame({"bought_rate": g.exp_sales / g.offers, "margin_per_offer": g.true / g.offers,
                        "booked_per_offer": g.booked / g.offers, "share_at_best": g.at_best / g.offers})
    sq = out.loc[STATUS_QUO]
    out["bought_rate_vs_call"] = out.bought_rate / sq.bought_rate - 1
    out["margin_vs_call"] = out.margin_per_offer - sq.margin_per_offer
    return out.reset_index()


def channel_choices(history: pd.DataFrame, policy: str = "Thompson sampling", last: int = 6) -> pd.DataFrame:
    """Share of offers per channel in each cell over the last `last` months."""
    h = history[(history.policy == policy) & (history.batch >= history.batch.max() - last + 1)]
    t = h.groupby(["cell", "channel"]).offers.sum().unstack("channel", fill_value=0)
    t = t.div(t.sum(axis=1), axis=0).reindex(columns=list(CHANNELS), fill_value=0)
    return t.reindex([c for c in CELLS if c in t.index])


def channel_learning_curve(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy and month: share of offers on the best channel, averaged over runs."""
    g = history.groupby(["policy", "batch"], sort=False)
    best = history[history.best].groupby(["policy", "batch"], sort=False).offers.sum()
    return (best.reindex(g.offers.sum().index).fillna(0) / g.offers.sum()).rename("share_at_best").reset_index()
