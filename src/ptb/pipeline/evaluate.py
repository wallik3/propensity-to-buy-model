"""Grade the contact lists with the simulator's answer key.

Every strategy makes the same number of offers. For each offer the answer key
gives the chance the customer buys (true buy chance, offer lift, appeal of the
offered package, price), the true expected claims on that package, and the
margin the customer would have brought anyway by buying on their own. Value is
expected margin over the policy's years minus the cost of the offers;
incremental value subtracts the purchases that would have happened anyway
(an offer replaces them).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ptb.bandit import BASELINE, Episodes, build_episodes, expected_outcome
from ptb.packages import Economics


def strategy_leads(results) -> dict[str, pd.DataFrame]:
    """The monthly contact lists of each strategy, stacked over months."""
    out = {name: pd.concat([r.baselines[name] for r in results], ignore_index=True)
           for name in results[0].baselines}
    out["pipeline"] = pd.concat([r.leads for r in results], ignore_index=True)
    return out


def grade(ep: Episodes, econ: Economics, arm: int = 0) -> dict:
    """Expected sales, loss ratios and value when every lead gets `arm` (0 = the LP optimal)."""
    o = expected_outcome(ep, arm, econ)
    a = ep.resolve(arm)
    rows = np.arange(len(a))
    prem, true_cost, pred_cost = ep.premium[rows, a], ep.true_cost[rows, a], ep.pred_cost[rows, a]
    sales = o["conv"].sum()
    return {
        "offers": len(ep.lead),
        "expected_sales": sales,
        "bought_rate": sales / len(ep.lead),
        "premium_per_sale": (o["conv"] * prem).sum() / sales,
        "loss_ratio_true": (o["conv"] * true_cost).sum() / (o["conv"] * prem).sum(),
        "loss_ratio_booked": (o["conv"] * pred_cost).sum() / (o["conv"] * prem).sum(),
        "booked_value": o["booked"].sum(),
        "true_value": o["true"].sum(),
        "incremental_value": o["true"].sum() - ep.organic.sum(),
    }


def campaign_value(bank, results, econ: Economics) -> tuple[pd.DataFrame, dict[str, Episodes]]:
    """One row per strategy, the pipeline with each segment's LP-optimal package.
    Returns (table, episodes per strategy)."""
    episodes = {name: build_episodes(bank, leads, econ) for name, leads in strategy_leads(results).items()}
    table = pd.DataFrame([{"strategy": name, **grade(ep, econ)} for name, ep in episodes.items()])
    table["incremental_per_offer"] = table.incremental_value / table.offers
    return table, episodes


def with_bandit(table: pd.DataFrame, bandit_summary: pd.DataFrame, policies: dict[str, str]) -> pd.DataFrame:
    """Append pipeline rows run by bandit policies, from their simulated value per offer
    (learning included), shifted from the LP-optimal grade and scaled to the pipeline's
    number of offers. policies: {row label: policy name in bandit_summary}."""
    base = table[table.strategy == "pipeline"].iloc[0]
    s = bandit_summary.set_index("policy")
    ref = s.loc[BASELINE]
    rows = []
    for label, pol in policies.items():
        r = s.loc[pol]
        rows.append({"strategy": label, "offers": base.offers,
                     "expected_sales": base.expected_sales * r.bought_rate / ref.bought_rate,
                     "bought_rate": base.bought_rate * r.bought_rate / ref.bought_rate,
                     "booked_value": base.booked_value + (r.booked_per_offer - ref.booked_per_offer) * base.offers,
                     "true_value": base.true_value + (r.true_per_offer - ref.true_per_offer) * base.offers,
                     "incremental_value": base.incremental_value
                     + (r.incremental_per_offer - ref.incremental_per_offer) * base.offers})
    out = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
    out["incremental_per_offer"] = out.incremental_value / out.offers
    return out


def lift_sensitivity(episodes: dict[str, Episodes], econ: Economics,
                     lifts=(0.0, 0.4, 0.7, 1.0, 1.4)) -> pd.DataFrame:
    """Incremental value per offer when an offer really moves the odds of buying by
    exp(lift). The contact lists stay as the bank built them (with its own assumed
    lift); only the answer key changes. No campaign in the synthetic data measures
    this, so treat it as the main unknown."""
    rows = []
    for lift in lifts:
        e = replace(econ, contact_lift=lift)
        for name, ep in episodes.items():
            g = grade(ep, e)
            rows.append({"contact_lift": lift, "odds_multiplier": float(np.exp(lift)), "strategy": name,
                         "bought_rate": g["bought_rate"], "incremental_per_offer": g["incremental_value"] / g["offers"]})
    return pd.DataFrame(rows)


def break_even_lift(ep: Episodes, econ: Economics, lo: float = 0.0, hi: float = 3.0) -> float:
    """The contact lift at which a strategy's incremental value is zero (bisection)."""
    f = lambda lift: grade(ep, replace(econ, contact_lift=lift))["incremental_value"]
    if f(hi) < 0:
        return float("inf")
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2
