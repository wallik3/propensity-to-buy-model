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

An app push only reaches customers who use the app (digitally active): to anyone
else it sells nothing. The policies are not told who uses the app; they learn it
from sales like everything else.

The campaign runs month by month on the pipeline's contact lists. It learns on the
earlier lists, replayed in a loop, and is graded on the last months (n_test), which
use lists no policy has seen. Results arrive three months after an offer, so nothing
from the test months reaches a policy before the test ends: it chooses from what it
learned before.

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
THOMPSON_PRIOR = (0.02, 10.0)   # the bandit's prior: a 2% bought rate, worth 10 offers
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


def app_reach(lead: pd.DataFrame) -> np.ndarray:
    """Whether an app push reaches each lead: only customers who use the app. Leads without
    the digital_active column count as reachable."""
    if "digital_active" not in lead:
        return np.ones(len(lead), dtype=bool)
    return lead.digital_active.fillna(False).to_numpy(dtype=bool)


def channel_outcomes(ep: Episodes, econ: Economics, lift: dict | None = None) -> dict[str, np.ndarray]:
    """Per lead and channel: expected chance of buying, and true and booked margin net of
    the contact cost. Every lead is offered its own package (arm 0). An app push to a lead
    who does not use the app sells nothing (and still costs the push)."""
    lifts = channel_lifts(ep.lead, lift)
    conv = np.column_stack([conversion(replace(ep, lift=lifts[:, k]), 0, econ) for k in range(len(CHANNELS))])
    conv[~app_reach(ep.lead), CHANNELS.index("app push")] = 0.0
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
    n_batches: int = 36            # campaign months
    batch_size: int = 1500
    delay: int = TARGET_HORIZON
    n_test: int = 3                # last months, on contact lists held out from learning (0: none)
    seed: int = 0


def campaign_schedule(months, cfg: ChannelSimConfig) -> list:
    """The contact list (by month) used in each campaign month. The last n_test lists are
    held out: the first n_batches - n_test campaign months replay the others in a loop,
    and the last n_test months use the held-out lists in order."""
    months = list(np.sort(np.asarray(months)))
    if cfg.n_test == 0:
        return [months[b % len(months)] for b in range(cfg.n_batches)]
    if len(months) <= cfg.n_test or cfg.n_batches <= cfg.n_test:
        raise ValueError(f"need more than n_test={cfg.n_test} contact lists and campaign months")
    learn, test = months[:-cfg.n_test], months[-cfg.n_test:]
    return [learn[b % len(learn)] for b in range(cfg.n_batches - cfg.n_test)] + test


def best_channels(ep: Episodes, econ: Economics, lift: dict | None = None) -> np.ndarray:
    """Best channel per cell by expected bought rate (index into CHANNELS), CELLS order;
    the agent call for cells with no leads."""
    t = channel_table(ep, econ, lift)
    best = t[t.best].drop_duplicates("cell").set_index("cell").channel
    return np.array([CHANNELS.index(best[c]) if c in best.index else 0 for c in CELLS])


def channel_policies(best: np.ndarray, seed: int = 0) -> list[Policy]:
    n, k = len(CELLS), len(CHANNELS)
    rate, weight = THOMPSON_PRIOR
    pols = [Oracle(n, k, best, seed=seed), TakeUpThompson(n, k, prior_rate=rate, prior_weight=weight, seed=seed),
            Uniform(n, k, seed=seed)]
    pols += [Fixed(n, k, j, c, seed=seed) for j, c in enumerate(CHANNELS)]
    pols[0].name = "oracle (knows the best channel)"
    return pols


def run_channels(ep: Episodes, econ: Economics, cfg: ChannelSimConfig | None = None,
                 lift: dict | None = None) -> pd.DataFrame:
    """One row per (policy, batch, cell, channel): offers, sales, expected sales and the
    expected true and booked margin of those offers, and whether the batch is in the
    test window. Monthly batches follow campaign_schedule; results arrive `delay` months
    later. One random draw per lead, shared across channels and policies."""
    cfg = cfg or ChannelSimConfig()
    rng = np.random.default_rng(cfg.seed)
    o = channel_outcomes(ep, econ, lift)
    cell_all = pd.Categorical(cell_of(ep.lead), CELLS).codes
    best = best_channels(ep, econ, lift)
    policies = channel_policies(best, cfg.seed)
    schedule = campaign_schedule(ep.lead.month.unique(), cfg)
    by_month = {m: np.flatnonzero(ep.lead.month.to_numpy() == m) for m in set(schedule)}
    shape = (len(policies), cfg.n_batches, len(CELLS), len(CHANNELS))
    acc = {k: np.zeros(shape) for k in ("offers", "sales", "exp_sales", "true", "booked")}
    pending: list[tuple] = []
    for b in range(cfg.n_batches):
        pool = by_month[schedule[b]]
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
    df["test"] = grid[1] >= cfg.n_batches - cfg.n_test
    df["seed"] = cfg.seed
    return df[df.offers > 0].reset_index(drop=True)


def run_channels_many(ep: Episodes, econ: Economics, cfg: ChannelSimConfig | None = None, n_runs: int = 20,
                      lift: dict | None = None) -> pd.DataFrame:
    cfg = cfg or ChannelSimConfig()
    return pd.concat([run_channels(ep, econ, replace(cfg, seed=cfg.seed + r), lift) for r in range(n_runs)],
                     ignore_index=True)


def in_window(history: pd.DataFrame, window: str) -> pd.DataFrame:
    """'test': the held-out last months; 'learn': the months before; 'all': every month."""
    if window == "all":
        return history
    if window not in ("test", "learn"):
        raise ValueError("window must be 'test', 'learn' or 'all'")
    h = history[history.test == (window == "test")]
    if h.empty:
        raise ValueError(f"no {window} months in this history (n_test=0?)")
    return h


def summarize_channels(history: pd.DataFrame, window: str = "test") -> pd.DataFrame:
    """Per policy, averaged over runs, in the window (default: the test months): expected
    bought rate, true margin per offer, the share of offers on the best channel, and the
    change against always calling."""
    history = in_window(history, window)
    g = history.groupby("policy", sort=False).agg(offers=("offers", "sum"), exp_sales=("exp_sales", "sum"),
                                                  true=("true", "sum"), booked=("booked", "sum"))
    g["at_best"] = history[history.best].groupby("policy", sort=False).offers.sum().reindex(g.index).fillna(0)
    out = pd.DataFrame({"bought_rate": g.exp_sales / g.offers, "margin_per_offer": g.true / g.offers,
                        "booked_per_offer": g.booked / g.offers, "share_at_best": g.at_best / g.offers})
    sq = out.loc[STATUS_QUO]
    out["bought_rate_vs_call"] = out.bought_rate / sq.bought_rate - 1
    out["margin_vs_call"] = out.margin_per_offer - sq.margin_per_offer
    return out.reset_index()


def channel_choices(history: pd.DataFrame, policy: str = "Thompson sampling", window: str = "test") -> pd.DataFrame:
    """Share of offers per channel in each cell, in the window (default: the test months)."""
    h = in_window(history, window)
    h = h[h.policy == policy]
    t = h.groupby(["cell", "channel"]).offers.sum().unstack("channel", fill_value=0)
    t = t.div(t.sum(axis=1), axis=0).reindex(columns=list(CHANNELS), fill_value=0)
    return t.reindex([c for c in CELLS if c in t.index])


def channel_learning_curve(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy and month: share of offers on the best channel, averaged over runs."""
    g = history.groupby(["policy", "batch"], sort=False)
    best = history[history.best].groupby(["policy", "batch"], sort=False).offers.sum()
    return (best.reindex(g.offers.sum().index).fillna(0) / g.offers.sum()).rename("share_at_best").reset_index()


def channel_monthly(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy and campaign month, averaged over runs: expected bought rate and true
    margin per offer, and whether the month is in the test window."""
    g = history.groupby(["policy", "batch"], sort=False).agg(offers=("offers", "sum"), exp_sales=("exp_sales", "sum"),
                                                             true=("true", "sum"), test=("test", "first"))
    return pd.DataFrame({"bought_rate": g.exp_sales / g.offers, "margin_per_offer": g.true / g.offers,
                         "test": g.test}).reset_index()


def _by_channel(h: pd.DataFrame, keys: list[str], col: str) -> pd.DataFrame:
    """Sum of `col` per keys x channel, with a column for every channel (rows with no offers
    may be missing from a history)."""
    t = h.groupby([*keys, "channel"])[col].sum().unstack("channel", fill_value=0)
    return t.reindex(columns=list(CHANNELS), fill_value=0)


def channel_allocation(history: pd.DataFrame, policy: str = "Thompson sampling") -> pd.DataFrame:
    """Per campaign month, cell and channel: the share of the cell's offers sent by that
    channel, averaged over runs. Shows what the policy learned, cell by cell."""
    t = _by_channel(history[history.policy == policy], ["seed", "batch", "cell"], "offers")
    t = t[t.sum(axis=1) > 0]
    share = t.div(t.sum(axis=1), axis=0).groupby(["batch", "cell"]).mean()
    out = share.stack().rename("share").reset_index()
    out["cell"] = pd.Categorical(out.cell, CELLS, ordered=True)
    out["channel"] = pd.Categorical(out.channel, CHANNELS, ordered=True)
    return out.sort_values(["batch", "cell", "channel"]).reset_index(drop=True)


def channel_beliefs(history: pd.DataFrame, batch: int, policy: str = "Thompson sampling",
                    delay: int = TARGET_HORIZON, prior: tuple[float, float] = THOMPSON_PRIOR) -> pd.DataFrame:
    """The bandit's beta posterior on each channel's bought rate, per run and cell, when it
    picks channels in `batch`: the prior plus the sales of offers made up to batch - delay
    (later results have not arrived). Columns: seed, cell, channel, offers, sales, a, b, mean."""
    h = history[(history.policy == policy) & (history.batch <= batch - delay)]
    n = _by_channel(h, ["seed", "cell"], "offers")
    keep = n.sum(axis=1) > 0
    s = pd.DataFrame({"offers": n[keep].stack(), "sales": _by_channel(h, ["seed", "cell"], "sales")[keep].stack()})
    s = s.reset_index()
    rate, weight = prior
    s["a"] = rate * weight + s.sales
    s["b"] = (1 - rate) * weight + s.offers - s.sales
    s["mean"] = s.a / (s.a + s.b)
    s["cell"] = pd.Categorical(s.cell, CELLS, ordered=True)
    s["channel"] = pd.Categorical(s.channel, CHANNELS, ordered=True)
    return s[["seed", "cell", "channel", "offers", "sales", "a", "b", "mean"]].sort_values(
        ["seed", "cell", "channel"]).reset_index(drop=True)
