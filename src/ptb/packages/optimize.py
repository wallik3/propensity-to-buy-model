"""Best package per segment: a small mixed-integer linear program.

For every segment s and catalog package j the bank estimates, from its own
models, what offering j to every prospect in s would bring:

    take-up   chance an offered prospect buys within 3 months:
              sigmoid(logit(p_buy) + contact lift) * appeal of j in the prospect's bin
              (appeal from what similar customers bought, see preferences.py; prices
              are list prices here, the pricing bandit tests other prices later)
    premium   list price of j at the prospect's age
    cost      expected claims a year on j, from the frequency x severity model
    margin    (premium * (1 - expense ratio) - cost) * policy years
    value     sum over prospects of take-up * margin, minus the cost of the offers

Decision x[s, j] in {0, 1}: offer package j to segment s.

    maximise    sum value[s, j] * x[s, j]
    subject to  sum_j x[s, j] <= 1                     one package per segment (or none)
                x[s, j] = 0 where cost / premium > max loss ratio
                x[s, j] = 0 where premium > max share of the segment's income
                sum (claims[s, j] - target * premium[s, j]) * x[s, j] <= 0
                                                       portfolio loss ratio on expected sales

Solved with HiGHS through scipy.optimize.milp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from ptb.data.products import CATALOG, tariff
from ptb.packages.assumptions import Economics
from ptb.scoring.score import with_package


def offer_take_up(p_buy: np.ndarray, appeal: np.ndarray, econ: Economics) -> np.ndarray:
    """The bank's estimate of the chance an offered prospect buys within 3 months."""
    p = np.clip(p_buy, 1e-6, 1 - 1e-6)
    return appeal / (1 + np.exp(-(np.log(p / (1 - p)) + econ.contact_lift)))


def package_matrix(leads: pd.DataFrame, X_claims: pd.DataFrame, claims_model, appeal: pd.DataFrame,
                   econ: Economics) -> pd.DataFrame:
    """One row per (segment, package) with the LP inputs.

    leads: customer_id, segment, bin, p_buy, income_est (same row order as X_claims);
    appeal: package_appeal() table (bins x packages).
    """
    age = X_claims.age.to_numpy(dtype=float)
    income = leads.income_est.to_numpy(dtype=float)
    rows = []
    for pk in CATALOG:
        prem = tariff(age, pk.limit, pk.deductible, pk.opd)
        cost = 12 * claims_model.predict(with_package(X_claims, pk.limit, pk.deductible, pk.opd))
        take = offer_take_up(leads.p_buy.to_numpy(), appeal.loc[leads["bin"], pk.code].to_numpy(), econ)
        margin = (prem * (1 - econ.expense_ratio) - cost) * econ.policy_years
        df = pd.DataFrame({
            "segment": leads.segment.to_numpy(), "take_up": take, "premium": prem, "cost": cost,
            "sales_premium": take * prem, "sales_cost": take * cost, "value": take * margin - econ.contact_cost,
            "income": income,
        })
        g = df.groupby("segment").agg(
            prospects=("take_up", "size"), take_up=("take_up", "mean"), premium=("premium", "mean"),
            cost=("cost", "mean"), sales=("take_up", "sum"), sales_premium=("sales_premium", "sum"),
            sales_cost=("sales_cost", "sum"), value=("value", "sum"), income=("income", "median"))
        g["package"] = pk.code
        rows.append(g.reset_index())
    m = pd.concat(rows, ignore_index=True)
    m["loss_ratio"] = m.cost / m.premium
    m["premium_share"] = m.premium / (12 * m.income)
    m["feasible"] = (m.loss_ratio <= econ.max_loss_ratio) & (m.premium_share <= econ.max_premium_share)
    return m


def solve(matrix: pd.DataFrame, econ: Economics, portfolio: bool = True) -> pd.DataFrame:
    """Choose at most one package per segment. Returns one row per segment with the chosen
    package ("none" if nothing is worth offering) and its expected numbers."""
    m = matrix.reset_index(drop=True)
    segs = list(dict.fromkeys(m.segment))
    k = len(m)
    obj = -m.value.to_numpy()
    rows_seg = np.zeros((len(segs), k))
    for i, s in enumerate(segs):
        rows_seg[i, (m.segment == s).to_numpy()] = 1
    cons = [LinearConstraint(rows_seg, -np.inf, 1)]
    if portfolio:
        cons.append(LinearConstraint(
            (m.sales_cost - econ.portfolio_loss_ratio * m.sales_premium).to_numpy()[None, :], -np.inf, 0))
    upper = np.where(m.feasible, 1.0, 0.0)
    res = milp(obj, constraints=cons, integrality=np.ones(k), bounds=Bounds(np.zeros(k), upper))
    if not res.success:
        raise RuntimeError(res.message)
    x = np.round(res.x).astype(bool)
    chosen = m[x].set_index("segment")
    out = []
    for s in segs:
        if s in chosen.index:
            r = chosen.loc[s]
            out.append({"segment": s, "package": r.package, "prospects": int(r.prospects),
                        "take_up": r.take_up, "premium": r.premium, "cost": r.cost,
                        "loss_ratio": r.loss_ratio, "expected_sales": r.sales, "value": r.value})
        else:
            n = int(m.loc[m.segment == s, "prospects"].iloc[0])
            out.append({"segment": s, "package": "none", "prospects": n, "take_up": 0.0,
                        "premium": np.nan, "cost": np.nan, "loss_ratio": np.nan,
                        "expected_sales": 0.0, "value": 0.0})
    return pd.DataFrame(out)


def best_unconstrained(matrix: pd.DataFrame) -> pd.DataFrame:
    """For comparison: the highest-value package per segment ignoring every constraint."""
    m = matrix.loc[matrix.groupby("segment").value.idxmax()]
    return m[["segment", "package", "value", "loss_ratio"]].reset_index(drop=True)
