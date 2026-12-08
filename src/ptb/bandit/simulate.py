"""Run package policies on a stream of monthly lead batches with delayed results.

Each month a batch of leads from the pipeline's contact lists arrives and every
policy picks, per segment, the LP's optimal package or its runner-up. Whether a
lead bought is known only after the 3-month window, so a policy learns from a
batch three months after choosing for it. All policies face the same leads and
the same customer decisions (one random draw per lead, shared across arms), so
differences come from their choices alone.

Policies learn from what the bank sees: sales and booked margin. They are graded
on true value: expected margin with the customer's true expected claims, minus
the cost of the offer, from the simulator's answer key. Incremental value also
subtracts the margin from purchases the customer would have made without an
offer (an offer replaces that purchase).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ptb.bandit.env import ARMS, Episodes, arm_table, booked_margins, expected_outcome, sample_outcome, segment_arms
from ptb.bandit.policies import Fixed, Oracle, Policy, TakeUpThompson, Uniform
from ptb.features import TARGET_HORIZON
from ptb.packages import Economics

BASELINE = "always LP optimal"


@dataclass
class SimConfig:
    n_batches: int = 36                # months of the stream
    batch_size: int = 1500             # offers per month (the pipeline's capacity)
    delay: int = TARGET_HORIZON        # months before a batch's results are known
    price_effect: float | None = None  # customers' price response; None = the simulator's own
    seed: int = 0


def best_arms(ep: Episodes, econ: Economics, price_effect: float | None = None, by: str = "true") -> np.ndarray:
    """Best arm per segment (index into ARMS), in Episodes.segments order."""
    t = arm_table(ep, econ, price_effect)
    best = t[t[f"best_{by}"]].drop_duplicates("segment").set_index("segment").arm
    return np.array([ARMS.index(best[s]) for s in ep.segments])


def default_policies(n_segments: int, best: np.ndarray, valid: np.ndarray, seed: int = 0) -> list[Policy]:
    n_arms = len(ARMS)
    return [
        Oracle(n_segments, n_arms, best, valid, seed),
        TakeUpThompson(n_segments, n_arms, valid, seed=seed),
        Uniform(n_segments, n_arms, valid, seed),
        Fixed(n_segments, n_arms, 0, "LP optimal", valid, seed),
        Fixed(n_segments, n_arms, 1, "runner-up", valid, seed),
    ]


def run(ep: Episodes, econ: Economics, cfg: SimConfig | None = None,
        policies: list[Policy] | None = None) -> pd.DataFrame:
    """One row per (policy, batch, segment, arm): offers, sales, booked reward, and the
    expected booked, true and organic value of those offers."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    n_seg, n_arms = len(ep.segments), len(ARMS)
    best = best_arms(ep, econ, cfg.price_effect)
    policies = policies or default_policies(n_seg, best, segment_arms(ep), cfg.seed)

    seg_all = ep.segment_code
    outcomes = [expected_outcome(ep, a, econ, cfg.price_effect) for a in range(n_arms)]
    exp_true = np.column_stack([o["true"] for o in outcomes])
    exp_booked = np.column_stack([o["booked"] for o in outcomes])
    months = np.sort(ep.lead.month.unique())
    by_month = {m: np.flatnonzero(ep.lead.month.to_numpy() == m) for m in months}

    shape = (len(policies), cfg.n_batches, n_seg, n_arms)
    acc = {k: np.zeros(shape) for k in ("offers", "sales", "reward", "booked", "true", "organic")}
    pending: list[tuple] = []
    for b in range(cfg.n_batches):
        pool = by_month[months[b % len(months)]]
        idx = rng.choice(pool, size=min(cfg.batch_size, len(pool)), replace=False)
        batch = ep.subset(idx)
        seg = seg_all[idx]
        margin = booked_margins(batch, econ)
        u = rng.random(len(idx))
        for ready in [q for q in pending if q[0] == b]:
            policies[ready[1]].update(*ready[2:])
        pending = [q for q in pending if q[0] > b]
        for k, pol in enumerate(policies):
            pol.see(seg, margin)
            arm = batch.resolve(pol.choose(seg))
            out = sample_outcome(batch, arm, econ, u, cfg.price_effect)
            pending.append((b + cfg.delay, k, seg, arm, out["bought"], out["reward"]))
            at = (k, b, seg, arm)
            np.add.at(acc["offers"], at, 1)
            np.add.at(acc["sales"], at, out["bought"])
            np.add.at(acc["reward"], at, out["reward"])
            np.add.at(acc["booked"], at, exp_booked[idx, arm])
            np.add.at(acc["true"], at, exp_true[idx, arm])
            np.add.at(acc["organic"], at, ep.organic[idx])

    grid = np.indices(shape).reshape(4, -1)
    df = pd.DataFrame({k: v.ravel() for k, v in acc.items()})
    df.insert(0, "policy", np.array([p.name for p in policies])[grid[0]])
    df.insert(1, "batch", grid[1])
    df.insert(2, "segment", np.array(ep.segments)[grid[2]])
    df.insert(3, "arm", np.array(ARMS)[grid[3]])
    df.insert(4, "best", grid[3] == best[grid[2]])
    df["seed"] = cfg.seed
    return df[df.offers > 0].reset_index(drop=True)


def run_many(ep: Episodes, econ: Economics, cfg: SimConfig | None = None, n_runs: int = 20) -> pd.DataFrame:
    """The same stream simulated with different random draws, stacked."""
    cfg = cfg or SimConfig()
    return pd.concat([run(ep, econ, replace(cfg, seed=cfg.seed + r)) for r in range(n_runs)], ignore_index=True)


def summarize(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy, averaged over runs: true and booked value per offer, bought rate, the
    gap to the oracle, the gain over always offering the LP optimal, and the share of
    offers made with the best arm."""
    g = history.groupby("policy", sort=False).agg(
        offers=("offers", "sum"), sales=("sales", "sum"), true=("true", "sum"),
        booked=("booked", "sum"), reward=("reward", "sum"), organic=("organic", "sum"))
    g["at_best"] = history[history.best].groupby("policy", sort=False).offers.sum().reindex(g.index).fillna(0) / g.offers
    oracle = next(i for i in g.index if i.startswith("oracle"))
    out = pd.DataFrame({
        "true_per_offer": g.true / g.offers,
        "incremental_per_offer": (g.true - g.organic) / g.offers,
        "booked_per_offer": g.booked / g.offers,
        "realized_per_offer": g.reward / g.offers,
        "bought_rate": g.sales / g.offers,
        "share_at_best": g.at_best,
        "gap_to_oracle": (g.true.loc[oracle] - g.true) / g.true.loc[oracle],
        "gain_over_optimal": (g.true - g.true.loc[BASELINE]) / g.offers,
    })
    return out.reset_index()


def final_choices(history: pd.DataFrame, last: int = 6) -> pd.DataFrame:
    """Share of offers each policy made with each arm, per segment, over the last `last` months."""
    h = history[history.batch >= history.batch.max() - last + 1]
    t = h.groupby(["policy", "segment", "arm"], sort=False).offers.sum().unstack("arm", fill_value=0)
    return t.div(t.sum(axis=1), axis=0).reindex(columns=list(ARMS), fill_value=0)


def learning_curve(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy and month: share of offers made with the best arm, averaged over runs."""
    g = history.groupby(["policy", "batch"], sort=False)
    best = history[history.best].groupby(["policy", "batch"], sort=False).offers.sum()
    return (best.reindex(g.offers.sum().index).fillna(0) / g.offers.sum()).rename("share_at_best").reset_index()


def sensitivity(ep: Episodes, econ: Economics, price_effects=(1.0, 1.5, 2.0, 3.0), lifts=(0.4, 1.0)) -> pd.DataFrame:
    """Best arm per segment as customers' price response and the offer effect change
    (exact expectations). 'true' grades with true claims, 'booked' with the cost model."""
    rows = []
    for lift in lifts:
        e = replace(econ, contact_lift=lift)
        for pe in price_effects:
            for by in ("true", "booked"):
                best = best_arms(ep, e, pe, by)
                rows.append({"contact_lift": lift, "price_effect": pe, "graded_on": by,
                             **{s: ARMS[a] for s, a in zip(ep.segments, best)}})
    return pd.DataFrame(rows)
