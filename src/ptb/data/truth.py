"""Answer-key helpers: true expected costs and buy chances from the simulator.

Use these to grade decisions (the pipeline's money summary, the bandit's oracle),
never to make them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.data.generator import REGION_SEVERITY, GeneratorConfig, ipd_mean, opd_mean
from ptb.data.products import plan_factor


def true_annual_cost(cfg: GeneratorConfig, age, region, retired, health, limit, copay, opd,
                     claim_season: float = 1.0) -> np.ndarray:
    """Expected claims paid in a year on a package, from the simulator's own formulas.
    The annual limit is left out: with gamma-sized bills it almost never binds."""
    rs = pd.Series(np.asarray(region)).map(REGION_SEVERITY).to_numpy()
    ipd = (ipd_mean(cfg, np.asarray(age, dtype=float), health, retired, rs) * claim_season
           * plan_factor(limit) * (1 - np.asarray(copay, dtype=float)))
    opd_cost = np.asarray(opd, dtype=float) * opd_mean(cfg, np.asarray(age, dtype=float), health, rs) * claim_season
    return ipd + opd_cost


def true_buy_chance_next3(bank, month: pd.Timestamp, customer_ids: np.ndarray) -> np.ndarray:
    """Untreated chance of buying in the three months after `month` (answer key)."""
    tm = bank.truth_monthly
    window = tm[(tm.month > month) & (tm.month <= month + pd.DateOffset(months=3))]
    q = (1 - window.p_buy).groupby(window.customer_id).prod()
    return 1 - q.reindex(customer_ids).fillna(1.0).to_numpy()


def true_package_choice(income, price_sens, health, dependents) -> np.ndarray:
    """Probability a buyer picks each catalog package (rows: customers, columns: CATALOG
    order), from the simulator's choose_package rule."""
    from ptb.data.products import CATALOG, LIMITS

    income = np.asarray(income, dtype=float)
    k = len(income)
    base = np.searchsorted([25_000, 50_000, 100_000], income)
    lim_p = np.zeros((k, len(LIMITS)))
    for shift, w in ((-1, 0.2), (0, 0.6), (1, 0.2)):
        idx = np.clip(base + shift, 0, len(LIMITS) - 1)
        np.add.at(lim_p, (np.arange(k), idx), w)
    p_ded = np.clip(0.25 * np.asarray(price_sens), 0.05, 0.7)
    p_opd = 1 / (1 + np.exp(-(-0.8 + 0.6 * (np.asarray(dependents) > 0) + 0.8 * np.log(health))))
    out = np.zeros((k, len(CATALOG)))
    for j, pk in enumerate(CATALOG):
        out[:, j] = (lim_p[:, LIMITS.index(pk.limit)] * np.where(pk.copay > 0, p_ded, 1 - p_ded)
                     * np.where(pk.opd, p_opd, 1 - p_opd))
    return out
