"""Run bandit policies on a stream of monthly lead batches with delayed rewards.

Each month a batch of leads arrives and every policy picks an arm per lead.
Outcomes are known only after the 3-month horizon, so a policy learns from a
batch three months after choosing for it. All policies face the same leads and
the same random draws per arm, so their differences come from their choices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptb.bandit.env import ARMS, HORIZON, SEGMENTS, Episodes, ResponseModel, arm_table, expected_outcome, sample_outcome
from ptb.bandit.policies import EpsilonGreedy, Fixed, Oracle, Policy, SafeThompson, Thompson, UCB, Uniform


@dataclass
class SimConfig:
    n_batches: int = 36          # months of the stream
    batch_size: int = 2000       # leads per month
    delay: int = HORIZON         # months before a batch's rewards are known
    seed: int = 0


def default_policies(best: dict[str, str], seed: int = 0) -> list[Policy]:
    return [
        Oracle(best, seed), SafeThompson(seed=seed), Thompson(seed=seed), UCB(seed=seed),
        EpsilonGreedy(0.1, seed=seed),
        Uniform(seed), Fixed("immediate", seed), Fixed("trigger", seed), Fixed("none", seed),
    ]


def run(ep: Episodes, rm: ResponseModel, cfg: SimConfig | None = None,
        policies: list[Policy] | None = None) -> pd.DataFrame:
    """Returns one row per (policy, batch, segment, arm) with lead counts and rewards."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    table = arm_table(ep, rm)
    best = {s: str(table[(table.segment == s) & table.best].arm.iloc[0]) for s in SEGMENTS}
    policies = policies or default_policies(best, cfg.seed)

    seg_all = pd.Categorical(ep.lead.segment, SEGMENTS).codes
    exp_net = np.column_stack([expected_outcome(ep, a, rm)["net"] for a in ARMS])
    months = np.sort(ep.lead.month.unique())
    by_month = {m: np.flatnonzero(ep.lead.month.to_numpy() == m) for m in months}

    pending: list[tuple[int, Policy, np.ndarray, np.ndarray, np.ndarray]] = []
    rows = []
    for b in range(cfg.n_batches):
        pool = by_month[months[b % len(months)]]
        idx = rng.choice(pool, size=min(cfg.batch_size, len(pool)), replace=False)
        batch = ep.subset(idx)
        seg = seg_all[idx]
        # one draw per arm, shared by every policy
        draws = {a: sample_outcome(batch, a, rm, rng) for a in ARMS}
        for ready in [p for p in pending if p[0] == b]:
            ready[1].update(*ready[2:])
        pending = [p for p in pending if p[0] > b]
        for pol in policies:
            arm = pol.choose(seg)
            net = np.select([arm == k for k in range(len(ARMS))], [draws[a]["net"] for a in ARMS])
            bought = np.select([arm == k for k in range(len(ARMS))], [draws[a]["bought"] for a in ARMS])
            pending.append((b + cfg.delay, pol, seg, arm, net))
            df = pd.DataFrame({"segment": seg, "arm": arm, "net": net, "bought": bought,
                               "expected_net": exp_net[idx, arm]})
            g = df.groupby(["segment", "arm"]).agg(leads=("net", "size"), net=("net", "sum"),
                                                    bought=("bought", "sum"), expected_net=("expected_net", "sum"))
            g = g.reset_index().assign(policy=pol.name, batch=b)
            rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out["segment"] = np.array(SEGMENTS)[out.segment]
    out["arm"] = np.array(ARMS)[out.arm]
    return out


def summarize(history: pd.DataFrame) -> pd.DataFrame:
    """Per policy: expected net revenue per lead, regret against the oracle, conversion."""
    g = history.groupby("policy", sort=False).agg(leads=("leads", "sum"), expected_net=("expected_net", "sum"),
                                                  realized_net=("net", "sum"), bought=("bought", "sum"))
    oracle = g.loc[[i for i in g.index if i.startswith("oracle")][0], "expected_net"]
    g["net_per_lead"] = g.expected_net / g.leads
    g["regret_share"] = (oracle - g.expected_net) / abs(oracle)
    g["conversion"] = g.bought / g.leads
    return g[["leads", "net_per_lead", "regret_share", "conversion", "realized_net"]].reset_index()


def final_choices(history: pd.DataFrame, last: int = 6) -> pd.DataFrame:
    """Share of leads each policy sent to each arm, per segment, over the last `last` batches."""
    h = history[history.batch >= history.batch.max() - last + 1]
    t = h.groupby(["policy", "segment", "arm"], sort=False).leads.sum().unstack("arm", fill_value=0)
    return t.div(t.sum(axis=1), axis=0).reindex(columns=list(ARMS), fill_value=0)


def learning_curve(history: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Per policy and month: shortfall per lead against the oracle (expected THB), smoothed."""
    per = history.groupby(["policy", "batch"], sort=False).agg(e=("expected_net", "sum"), n=("leads", "sum"))
    oracle_name = [p for p in per.index.get_level_values(0).unique() if p.startswith("oracle")][0]
    orc = per.loc[oracle_name]
    rows = []
    for pol in per.index.get_level_values(0).unique():
        d = per.loc[pol]
        gap = ((orc.e - d.e) / d.n).rolling(window, min_periods=1).mean()
        rows.append(pd.DataFrame({"policy": pol, "batch": gap.index, "shortfall_per_lead": gap.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def sensitivity(ep: Episodes, lift=(0.2, 0.8, 1.5), timing=(0.0, 0.4, 0.8, 1.2), fatigue=(0.0, 0.5),
                cost=(20.0, 100.0, 200.0), fatigue_threshold: float = 0.3) -> pd.DataFrame:
    """Best arm per segment across response-model assumptions (exact expectations, no sampling)."""
    rows = []
    for li in lift:
        for tm in timing:
            for fa in fatigue:
                for co in cost:
                    rm = ResponseModel(lift=li, timing=tm, fatigue=fa,
                                       fatigue_threshold=fatigue_threshold, cost=co)
                    t = arm_table(ep, rm)
                    row = {"lift": li, "timing": tm, "fatigue": fa, "cost": co}
                    for s in SEGMENTS:
                        row[s] = str(t[(t.segment == s) & t.best].arm.iloc[0])
                    rows.append(row)
    return pd.DataFrame(rows)

