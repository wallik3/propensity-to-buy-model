"""Run the lead journey month by month and compare strategies on the same customers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.features import FeatureSet
from ptb.pipeline.assumptions import Assumptions
from ptb.pipeline.journey import STRATEGIES, expected_outcome, plan_month

WINDOW = 4  # months T..T+3: the trigger month plus the 3 months the score covers


def build_inputs(fs: FeatureSet, bank, scores: pd.DataFrame) -> dict:
    """scores: customer_id, month, line, pred (expected revenue over 3 months, from ptb.scoring)."""
    panel = fs.panel
    months = pd.DatetimeIndex(np.sort(panel.month.unique()))
    ids = panel.customer_id.unique()
    n, m = len(ids), len(months)
    truth = bank.truth_monthly.set_index(["customer_id", "month"]).loc[
        pd.MultiIndex.from_arrays([panel.customer_id, panel.month])]
    mat = lambda col: truth[col].to_numpy().reshape(n, m)  # noqa: E731
    p = {"insurance": mat("p_insurance"), "investment": mat("p_investment")}
    in_market = {"insurance": mat("trigger_boost_insurance"), "investment": mat("trigger_boost_investment")}
    income, deposit = mat("income_monthly"), mat("deposit_balance")
    ins = bank.purchases[bank.purchases.product_line == "insurance"]
    rev_per_income = ins.revenue.mean() / bank.customers.income_monthly.mean()
    revenue = {"insurance": rev_per_income * income,                      # typical commission scales with income
               "investment": 0.02 * np.maximum(10_000, 0.175 * deposit)}  # fee on a typical fund purchase
    wide = scores.pivot_table(index=["customer_id", "month"], columns="line", values="pred").reset_index()
    cust = bank.customers.set_index("customer_id")
    hot = panel[["customer_id", "month", "hot_lead_trigger", "hot_lead_product"]]
    return {"months": months, "ids": ids, "p": p, "in_market": in_market, "revenue": revenue,
            "scores": wide, "cust": cust, "hot": hot}


def run_strategies(inputs: dict, a: Assumptions | None = None, strategies=STRATEGIES, seed: int = 0) -> pd.DataFrame:
    """One row per (strategy, month, customer) with the journey and expected outcome."""
    a = a or Assumptions()
    months, ids = inputs["months"], inputs["ids"]
    rows = []
    for month, s in inputs["scores"].groupby("month"):
        t = months.get_loc(month)
        if t + WINDOW > len(months):
            continue
        L = s.rename(columns={"insurance": "exp_insurance", "investment": "exp_investment"}).merge(
            inputs["hot"], on=["customer_id", "month"], how="left")
        L["hot_trigger"] = L.hot_lead_trigger.fillna("")
        L["hot_product"] = L.hot_lead_product.fillna("")
        L["digital"] = inputs["cust"].loc[L.customer_id, "digital_active"].to_numpy().astype(bool)
        L["branch_id"] = inputs["cust"].loc[L.customer_id, "branch_id"].to_numpy()
        ci = pd.Categorical(L.customer_id, categories=ids).codes
        win = t + np.arange(WINDOW)
        truth = {line: {"p": inputs["p"][line][ci][:, win], "in_market": inputs["in_market"][line][ci][:, win],
                        "revenue": inputs["revenue"][line][ci][:, win]} for line in ("insurance", "investment")}
        p3 = {line: 1 - np.prod(1 - truth[line]["p"][:, 1:], axis=1) for line in truth}
        for k, strat in enumerate(strategies):
            rng = np.random.default_rng([seed, t, 7])  # same clicks draw for every strategy
            planned = plan_month(L, strat, a, rng, p3)
            rows.append(expected_outcome(planned, truth, a).assign(strategy=strat))
    return pd.concat(rows, ignore_index=True)


def compare(journeys: pd.DataFrame) -> pd.DataFrame:
    """Per strategy: actions, cost, expected revenue, and the gain over doing nothing."""
    g = journeys.groupby("strategy", sort=False).agg(
        targeted=("targeted", "sum"), ads=("ad_shown", "sum"), clicks=("clicked", "sum"),
        rm_calls=("rm_call", "sum"), retargeted=("retargeted", "sum"), cost=("cost", "sum"),
        exp_revenue=("exp_revenue", "sum"), exp_buyers=("exp_buyers", "sum"))
    base = g.loc["none"] if "none" in g.index else None
    if base is not None:
        g["extra_revenue"] = g.exp_revenue - base.exp_revenue
        g["extra_buyers"] = g.exp_buyers - base.exp_buyers
        g["net_gain"] = g.extra_revenue - g.cost
        g["roi"] = np.where(g.cost > 0, g.net_gain / g.cost, np.nan)
    return g.reset_index()


def funnel(journeys: pd.DataFrame, strategy: str = "full") -> pd.DataFrame:
    """Stage counts and the expected extra buyers and revenue each route brings, for one strategy."""
    j = journeys[journeys.strategy == strategy]
    base = journeys[journeys.strategy == "none"].set_index(["customer_id", "month"])
    j = j.join(base[["exp_revenue", "exp_buyers"]], on=["customer_id", "month"], rsuffix="_base")
    j["extra_rev"] = j.exp_revenue - j.exp_revenue_base
    j["extra_buy"] = j.exp_buyers - j.exp_buyers_base
    route = np.select(
        [j.rm_call & (j.rm_reason == "hot"), j.rm_call & (j.rm_reason == "clicked"), j.rm_call & (j.rm_reason == "high value"),
         j.retargeted, j.ad_shown & j.clicked, j.ad_shown],
        ["RM call: hot lead", "RM call: clicked an ad", "RM call: high value", "Retargeted after a click",
         "Ad, clicked", "Ad, no click"],
        "No action")
    j["route"] = route
    out = j.groupby("route").agg(leads=("customer_id", "size"), cost=("cost", "sum"), extra_buyers=("extra_buy", "sum"),
                                 extra_revenue=("extra_rev", "sum"))
    out["net"] = out.extra_revenue - out.cost
    out["net_per_lead"] = out.net / out.leads
    return out.sort_values("leads").reset_index()


def stages(journeys: pd.DataFrame, strategy: str = "full") -> dict:
    j = journeys[journeys.strategy == strategy]
    return {"customers": len(j), "targeted": int(j.targeted.sum()), "ad_shown": int(j.ad_shown.sum()),
            "clicked": int(j.clicked.sum()), "rm_call": int(j.rm_call.sum()), "rm_over_capacity": int(j.rm_over_capacity.sum()),
            "retargeted": int(j.retargeted.sum()), "exp_buyers": float(j.exp_buyers.sum())}


def journey_log(journeys: pd.DataFrame, strategy: str = "full") -> pd.DataFrame:
    """One row per journey event: scored, ad shown, clicked, RM call, retargeted, over capacity."""
    j = journeys[(journeys.strategy == strategy) & journeys.targeted]
    month = pd.to_datetime(j.month)
    contact = (month.dt.to_period("M") + j.contact_month.astype(int)).dt.to_timestamp()
    events = [("scored", j.index, month)]
    for stage in ("ad_shown", "clicked", "rm_call", "rm_over_capacity"):
        sel = j[stage].to_numpy()
        events.append((stage, j.index[sel], contact[sel]))
    sel = j.retargeted.to_numpy()
    events.append(("retargeted", j.index[sel], (contact[sel].dt.to_period("M") + 1).dt.to_timestamp()))
    rows = [pd.DataFrame({"lead": idx, "stage": name, "month_of": pd.DatetimeIndex(when).to_period("M").to_timestamp()})
            for name, idx, when in events]
    log = pd.concat(rows, ignore_index=True).merge(
        j[["customer_id", "month", "lead_type", "product", "rm_reason"]], left_on="lead", right_index=True)
    order = {s: i for i, s in enumerate(["scored", "ad_shown", "clicked", "rm_call", "rm_over_capacity", "retargeted"])}
    return log.assign(_o=log.stage.map(order)).sort_values(["lead", "_o"]).drop(columns=["_o", "lead"]).reset_index(drop=True)


def rm_worklist(journeys: pd.DataFrame, month, advisor=None, strategy: str = "full") -> pd.DataFrame:
    """The RM call list for one month, by branch and priority, with a bundle for insurance offers.

    advisor: a ptb.advisory.Advisor built for that month; if given, insurance and "both" offers
    get the Balanced bundle and the first talking point attached.
    """
    month = pd.Timestamp(month)
    j = journeys[(journeys.strategy == strategy) & (journeys.month == month) & journeys.rm_call].copy()
    j["priority"] = j.rm_reason.map({"hot": 1, "clicked": 2, "high value": 3})
    j = j.sort_values(["branch_id", "priority", "exp_total"], ascending=[True, True, False])
    cols = ["branch_id", "priority", "customer_id", "rm_reason", "hot_trigger", "product", "exp_insurance", "exp_investment"]
    out = j[cols].reset_index(drop=True)
    if advisor is not None:
        bundles, points = [], []
        for cid, prod in zip(out.customer_id, out["product"]):
            if prod in ("insurance", "both") and cid in advisor.rows.index:
                a = advisor.advise(cid)
                b = next(x for x in a["bundles"] if x["name"] == "Balanced")
                bundles.append(" + ".join(f"{i['label']} {i['sum_assured'] / 1e3:.0f}k" for i in b["items"]) or "none")
                points.append(a["talking_points"][0])
            else:
                bundles.append(""); points.append("")
        out["suggested_bundle"], out["talking_point"] = bundles, points
    return out
