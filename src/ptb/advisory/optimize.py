"""Bundle optimizer: a small mixed-integer linear program per customer.

Decision variables: sum assured for term life, whole life and endowment
(continuous), an on/off switch per life product so each policy is either zero
or at least the minimum size, one health tier (binary each), and z, the part
of the coverage gap that gets closed.

    maximize   w_cover * z / gap                       protection first
             + sum_k w_health * fit_k * health_k        a health plan if none held
             + w_savings * endowment premium / budget   savings, for savers
             + w_legacy * whole-life cover / legacy cap legacy cover, from age 45
             - 0.01 * total premium / budget            cheaper wins a tie
    subject to total premium <= budget
               z <= new life cover,  min_cover <= z <= gap
               at most one health tier (none if already covered)
               min size * on_i <= sum assured_i <= limit_i * on_i
               underwriting limits by age and income

Solved with HiGHS through scipy.optimize.milp, in about a millisecond.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ptb.advisory.catalog import Limits, health_plans, life_rates, suitable_health_tier

SCALE = 1e6  # life variables in millions of THB keeps the problem well conditioned


@dataclass(frozen=True)
class Customer:
    age: float
    income_monthly: float
    coverage_gap: float          # THB of life cover still needed
    has_health: bool
    saver_score: float = 0.5     # 0..1, how much the customer saves (from self-transfers)


@dataclass(frozen=True)
class Weights:
    cover: float = 1.0
    health: float = 0.6
    savings: float = 0.3
    legacy: float = 0.15
    cost: float = 0.01


@dataclass
class Bundle:
    budget: float
    items: list[dict] = field(default_factory=list)   # product, sum_assured, premium
    premium: float = 0.0
    new_life_cover: float = 0.0
    gap_closed: float = 0.0        # share of the coverage gap closed, 0..1
    cover_exact: float = 0.0       # gap closed by the solver before rounding, THB (for nesting)
    status: str = "optimal"


def solve(c: Customer, budget: float, w: Weights | None = None, limits: Limits | None = None,
          min_cover: float = 0.0) -> Bundle:
    """min_cover: life cover the bundle must add at least (capped at the gap). Used to nest bundles,
    so a bigger budget never buys less protection than a smaller one."""
    w = w or Weights()
    lim = limits or Limits()
    annual = c.income_monthly * 12
    rates = life_rates(c.age)
    plans = health_plans(c.age)
    fit_tier = suitable_health_tier(c.income_monthly)
    gap = max(c.coverage_gap, 0.0)
    nh = len(plans)

    # variable order: term, whole, endowment (millions THB), on_term, on_whole, on_endow,
    # health_1..k, z (millions THB)
    H = 6  # index of the first health variable
    prem = np.array([rates["term_life"] * SCALE, rates["whole_life"] * SCALE, rates["endowment"] * SCALE,
                     0.0, 0.0, 0.0] + [p for _, p in plans] + [0.0])
    obj = np.zeros(H + nh + 1)
    if gap > 0:
        obj[-1] = w.cover * SCALE / gap
    for k, (tier, _) in enumerate(plans):
        obj[H + k] = 0.0 if c.has_health else w.health * min(1.0, tier / fit_tier) - 0.05 * (tier > fit_tier)
    obj[2] += w.savings * c.saver_score * prem[2] / budget
    if c.age >= 45:  # permanent cover to leave to the family, valued up to the legacy cap
        obj[1] += w.legacy * SCALE / (annual * lim.whole_life_max_income_multiple)
    obj -= w.cost * prem / budget

    life_max = np.array([
        annual * lim.term_max_income_multiple / SCALE if c.age <= lim.term_max_age else 0.0,
        annual * lim.whole_life_max_income_multiple / SCALE if c.age <= lim.whole_life_max_age else 0.0,
        0.5 * budget / prem[2] if c.age <= lim.endowment_max_age else 0.0,   # savings at most half the budget
    ])
    min_size = lim.min_sum_assured / SCALE
    upper = np.concatenate([life_max, (life_max >= min_size).astype(float),
                            [0.0 if c.has_health else 1.0] * nh, [gap / SCALE]])
    integrality = np.array([0, 0, 0, 1, 1, 1] + [1] * nh + [0])

    A = np.zeros((9, H + nh + 1))
    A[0] = prem                                   # premium <= budget
    A[1, :3], A[1, -1] = -1.0, 1.0                # z - new cover <= 0
    A[2, H:H + nh] = 1.0                          # one health tier at most
    for i in range(3):
        A[3 + i, i], A[3 + i, 3 + i] = 1.0, -life_max[i]    # x_i <= limit_i * on_i
        A[6 + i, i], A[6 + i, 3 + i] = -1.0, min_size       # x_i >= min size * on_i
    cons = LinearConstraint(A, [-np.inf] * 2 + [0] + [-np.inf] * 6, [budget, 0, 1] + [0] * 6)

    lower = np.zeros_like(upper)
    lower[-1] = min(max(min_cover, 0.0), gap) / SCALE
    res = milp(-obj, constraints=cons, integrality=integrality, bounds=Bounds(lower, upper))
    if res.x is None:
        return Bundle(budget=budget, status=res.message)
    x = res.x
    names = ["term_life", "whole_life", "endowment"]
    items = []
    # Round each policy up to 10k. If that breaks the budget, round the costliest per unit of
    # cover down instead, one at a time; rounding down never exceeds the solver's premium.
    exact = {name: x[i] * SCALE for i, name in enumerate(names) if x[3 + i] > 0.5}
    cap = {n: np.floor(life_max[i] * SCALE / 10_000 + 1e-6) * 10_000 for i, n in enumerate(names)}
    sa = {n: min(max(np.ceil(v / 10_000 - 1e-6) * 10_000, lim.min_sum_assured), cap[n]) for n, v in exact.items()}
    health_cost = sum(p for k, (_, p) in enumerate(plans) if x[H + k] > 0.5)
    for n in sorted(sa, key=lambda k: -rates[k]):
        if sum(v * rates[k] for k, v in sa.items()) + health_cost <= budget + 1e-6:
            break
        sa[n] = max(np.floor(exact[n] / 10_000 + 1e-6) * 10_000, lim.min_sum_assured)
    for name in names:
        if name in sa:
            items.append({"product": name, "sum_assured": float(sa[name]), "premium": round(sa[name] * rates[name], 2)})
    for k, (tier, p) in enumerate(plans):
        if x[H + k] > 0.5:
            items.append({"product": "health", "sum_assured": tier, "premium": round(p, 2)})
    new_cover = sum(i["sum_assured"] for i in items if i["product"] != "health")
    return Bundle(
        budget=budget, items=items, premium=round(sum(i["premium"] for i in items), 2),
        new_life_cover=new_cover, gap_closed=min(1.0, new_cover / gap) if gap > 0 else 1.0,
        cover_exact=float(x[-1] * SCALE),
    )
