"""Answer-key helpers: true expected costs and buy chances from the simulator.

Use these to grade decisions (the pipeline's money summary, the bandit's oracle),
never to make them.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ptb.data.generator import (
    REGION_SEVERITY, GeneratorConfig, ipd_rate, ipd_typical_bill, opd_rate,
)

MAJOR_MULT = 10.0


@lru_cache(maxsize=4)
def _stop_loss_curve(major_share: float, n: int = 400_000, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """g(a) = E[max(Z - a, 0)] for the simulator's bill shape Z, scaled so a typical
    (non-major) bill has mean 1. Bills are typical * Z."""
    rng = np.random.default_rng(seed)
    major = rng.random(n) < major_share
    z = np.where(major, MAJOR_MULT * rng.lognormal(-0.32, 0.8, n), rng.gamma(1.8, 1 / 1.8, n))
    z = np.sort(z)
    grid = np.concatenate([[0.0], np.geomspace(1e-3, 2_000, 600)])
    tail = np.cumsum(z[::-1])[::-1]  # sum of z[k:]
    k = np.searchsorted(z, grid)
    g = np.where(k < n, (tail[np.minimum(k, n - 1)] - grid * (n - k)) / n, 0.0)
    return grid, g


def true_annual_cost(cfg: GeneratorConfig, age, region, retired, health, limit, deductible, opd,
                     claim_season: float = 1.0) -> np.ndarray:
    """Expected claims paid in a year on a package, from the simulator's own formulas.
    The limit is applied per bill, a close approximation to the annual limit."""
    age = np.asarray(age, dtype=float)
    rs = pd.Series(np.asarray(region)).map(REGION_SEVERITY).to_numpy()
    typ = ipd_typical_bill(cfg, age, rs, health)
    grid, g = _stop_loss_curve(cfg.major_share)
    d = np.asarray(deductible, dtype=float) / typ
    lim = np.asarray(limit, dtype=float) / typ
    layer = typ * (np.interp(d, grid, g) - np.interp(d + lim, grid, g))
    ipd = ipd_rate(cfg, age, health, retired) * claim_season * layer
    opd_cost = np.asarray(opd, dtype=float) * opd_rate(cfg, age, health) * cfg.opd_severity * np.sqrt(rs)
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
        out[:, j] = (lim_p[:, LIMITS.index(pk.limit)] * np.where(pk.deductible > 0, p_ded, 1 - p_ded)
                     * np.where(pk.opd, p_opd, 1 - p_opd))
    return out
