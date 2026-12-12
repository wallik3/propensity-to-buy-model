"""Package and price per segment, and a runner-up: a small mixed-integer linear program.

For every segment s, catalog package j and price loading l (a multiple of the list
price, from econ.loadings) the bank estimates, from its own models, what offering j
at l to every prospect in s would bring:

    take-up   chance an offered prospect buys within 3 months:
              sigmoid(logit(p_buy) + contact lift - e * log(l)) * appeal of j in the
              prospect's bin (from what similar customers bought, see preferences.py),
              where e is the price response measured by the price test
              (ptb.pipeline.pricing)
    premium   list price of j at the prospect's age, times l
    cost      expected claims a year on j, from the Tweedie pure premium model
    margin    (premium * (1 - expense ratio) - cost) * policy years
    value     sum over prospects of take-up * margin, minus the cost of the offers

Decision x[s, j, l] in {0, 1}: offer package j at loading l to segment s.

    maximise    sum value[s, j, l] * x[s, j, l]
    subject to  sum_{j, l} x[s, j, l] <= 1             one offer per segment (or none)
                x[s, j, l] = 0 where cost / premium is outside [min, max] loss ratio
                x[s, j, l] = 0 where premium > max share of the segment's income
                sum (claims - target * premium)[s, j, l] * x[s, j, l] <= 0
                                                       portfolio loss ratio on expected sales

Risk-based pricing comes from the loss ratio band: every segment's price must sit
between cost / max and cost / min loss ratio, so it follows the segment's pure
premium. The list tariff prices by age alone, which overcharges healthy segments and
undercharges risky ones; the band discounts the first and loads the second. Inside
the band the LP trades take-up against margin: a higher price loses some buyers and
earns more on each one that stays (at low take-up the best price is about
e / (e - 1) * cost / (1 - expense ratio)).

The runner-up is the same program solved again with each segment's chosen package
taken out. Solved with HiGHS through scipy.optimize.milp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from ptb.data.products import CATALOG, tariff
from ptb.packages.assumptions import Economics
from ptb.scoring.score import with_package

def offer_take_up(p_buy: np.ndarray, appeal: np.ndarray, econ: Economics, loading=1.0) -> np.ndarray:
    """The bank's estimate of the chance an offered prospect buys within 3 months."""
    p = np.clip(p_buy, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) + econ.contact_lift - econ.price_response * np.log(loading)
    return appeal / (1 + np.exp(-logit))


def package_matrix(leads: pd.DataFrame, X_claims: pd.DataFrame, claims_model, appeal: pd.DataFrame,
                   econ: Economics) -> pd.DataFrame:
    """One row per (segment, package, loading) with the LP inputs.

    leads: customer_id, segment, bin, p_buy, income_est (same row order as X_claims);
    appeal: package_appeal() table (bins x packages).
    """
    age = X_claims.age.to_numpy(dtype=float)
    income = leads.income_est.to_numpy(dtype=float)
    seg = leads.segment.to_numpy()
    p_buy = leads.p_buy.to_numpy()
    rows = []
    for pk in CATALOG:
        list_prem = tariff(age, pk.limit, pk.copay, pk.opd)
        cost = 12 * claims_model.predict(with_package(X_claims, pk.limit, pk.copay, pk.opd))
        app = appeal.loc[leads["bin"], pk.code].to_numpy()
        for load in econ.loadings:
            prem = list_prem * load
            take = offer_take_up(p_buy, app, econ, load)
            margin = (prem * (1 - econ.expense_ratio) - cost) * econ.policy_years
            df = pd.DataFrame({
                "segment": seg, "take_up": take, "premium": prem, "list_premium": list_prem, "cost": cost,
                "sales_premium": take * prem, "sales_cost": take * cost, "value": take * margin - econ.contact_cost,
                "income": income,
            })
            g = df.groupby("segment").agg(
                prospects=("take_up", "size"), take_up=("take_up", "mean"), premium=("premium", "mean"),
                list_premium=("list_premium", "mean"), cost=("cost", "mean"), sales=("take_up", "sum"),
                sales_premium=("sales_premium", "sum"), sales_cost=("sales_cost", "sum"), value=("value", "sum"),
                income=("income", "median"))
            g["package"] = pk.code
            g["loading"] = load
            rows.append(g.reset_index())
    m = pd.concat(rows, ignore_index=True)
    m["loss_ratio"] = m.cost / m.premium
    m["premium_share"] = m.premium / (12 * m.income)
    m["feasible"] = (m.loss_ratio.between(econ.min_loss_ratio, econ.max_loss_ratio)
                     & (m.premium_share <= econ.max_premium_share))
    return m


def solve(matrix: pd.DataFrame, econ: Economics, portfolio: bool = True,
          exclude: dict[str, str] | None = None) -> pd.DataFrame:
    """Choose at most one (package, loading) per segment. Returns one row per segment with
    the chosen package ("none" if nothing is worth offering), its loading and its expected
    numbers. exclude: {segment: package} pairs that may not be chosen at any loading."""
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
    allowed = m.feasible.to_numpy().copy()
    if exclude:
        allowed &= ~np.array([exclude.get(s) == pk for s, pk in zip(m.segment, m.package)])
    res = milp(obj, constraints=cons, integrality=np.ones(k), bounds=Bounds(np.zeros(k), allowed.astype(float)))
    if not res.success:
        raise RuntimeError(res.message)
    x = np.round(res.x).astype(bool)
    chosen = m[x].set_index("segment")
    out = []
    for s in segs:
        if s in chosen.index:
            r = chosen.loc[s]
            out.append({"segment": s, "package": r.package, "loading": r.loading, "prospects": int(r.prospects),
                        "take_up": r.take_up, "list_premium": r.list_premium, "premium": r.premium, "cost": r.cost,
                        "loss_ratio": r.loss_ratio, "expected_sales": r.sales, "value": r.value})
        else:
            n = int(m.loc[m.segment == s, "prospects"].iloc[0])
            out.append({"segment": s, "package": "none", "loading": np.nan, "prospects": n, "take_up": 0.0,
                        "list_premium": np.nan, "premium": np.nan, "cost": np.nan, "loss_ratio": np.nan,
                        "expected_sales": 0.0, "value": 0.0})
    return pd.DataFrame(out)


def runner_up(matrix: pd.DataFrame, plan: pd.DataFrame, econ: Economics, portfolio: bool = True) -> pd.DataFrame:
    """The second-best package per segment: the program solved again with each segment's
    chosen package taken out. Segments with no package keep none."""
    best = plan.set_index("segment").package
    second = solve(matrix, econ, portfolio, exclude={s: p for s, p in best.items() if p != "none"})
    drop = second.segment.map(best).eq("none").to_numpy()
    second.loc[drop, ["loading", "list_premium", "premium", "cost", "loss_ratio"]] = np.nan
    second.loc[drop, ["take_up", "expected_sales", "value"]] = 0.0
    second.loc[drop, "package"] = "none"
    return second


def best_unconstrained(matrix: pd.DataFrame) -> pd.DataFrame:
    """For comparison: the highest-value offer per segment ignoring every constraint."""
    m = matrix.loc[matrix.groupby("segment").value.idxmax()]
    return m[["segment", "package", "loading", "value", "loss_ratio"]].reset_index(drop=True)


def price_position(matrix: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Where the LP's price sits, per segment with an offer: the lowest and highest
    loading its limits allow for the chosen package, whether the LP took the highest,
    and whether that package's value rises with every step up in price (constraints
    ignored)."""
    out = []
    for r in plan[plan.package != "none"].itertuples():
        g = matrix[(matrix.segment == r.segment) & (matrix.package == r.package)].sort_values("loading")
        ok = g[g.feasible]
        out.append({"segment": r.segment, "package": r.package, "loading": r.loading,
                    "lowest_allowed": ok.loading.min(), "highest_allowed": ok.loading.max(),
                    "at_highest": bool(np.isclose(r.loading, ok.loading.max())),
                    "value_rises_with_price": bool((np.diff(g.value.to_numpy()) > 0).all())})
    return pd.DataFrame(out)
