"""Monthly lead journey: choose product and channel by expected value, simulate engagement, route.

Timeline for a scoring month T (expected revenue is counted over months T..T+3):
    month T     hot leads are acted on as their trigger is detected (event-driven)
    month T+1   the monthly batch: ads and RM calls for scored leads; clicks route to an RM or retargeting
    month T+2   retargeting ads

Routing by expected value. For each lead the pipeline estimates the extra revenue an
ad or an RM call would bring, using only what the bank knows: the lead score, the
trigger type (with the lift measured in ptb.features), and whether the lead clicked.
It picks the channel whose gain beats its cost, or nothing. RM time is capped per branch.

Strategies:
    full        score + triggers (hot leads acted on in the trigger month)
    score_only  score alone; triggers are ignored
    mass_ads    an ad for every digitally active customer, no RM calls
    none        no action (the baseline for extra revenue)

Product rule (decision B): a triggered lead is offered its trigger's product, unless
the score expects at least 2x more revenue from the other product; then both.
Salary-raise leads are "warm": ads only, no RM call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.pipeline.assumptions import Assumptions

STRATEGIES = ("full", "score_only", "mass_ads", "none")
BOTH_PRODUCTS_RATIO = 2.0
HOT_MONTH, BATCH_MONTH, RETARGET_MONTH = 0, 1, 2
# Log of the lift each trigger had on buying in its month, measured from observable data
# (docs/FEATURES.md): e.g. a bonus made investment purchases 4.1x more likely.
TRIGGER_LOG_LIFT = {
    ("bonus", "investment"): np.log(4.1), ("bonus", "insurance"): np.log(1.45),
    ("policy_maturity", "investment"): np.log(8.2), ("policy_maturity", "insurance"): np.log(1.37),
    ("salary_raise", "insurance"): np.log(1.94), ("salary_raise", "investment"): np.log(1.90),
}


def choose_product(leads: pd.DataFrame, use_triggers: bool) -> pd.Series:
    best = np.where(leads.exp_investment > leads.exp_insurance, "investment", "insurance")
    if not use_triggers:
        return pd.Series(best, index=leads.index)
    trig = leads.hot_product.fillna("").to_numpy()
    has = trig != ""
    other = np.where(trig == "investment", leads.exp_insurance, leads.exp_investment)
    mine = np.where(trig == "investment", leads.exp_investment, leads.exp_insurance)
    both = has & (other >= BOTH_PRODUCTS_RATIO * np.maximum(mine, 1e-9))
    return pd.Series(np.where(has, np.where(both, "both", trig), best), index=leads.index)


def _estimated_gains(L: pd.DataFrame, a: Assumptions, use_triggers: bool, clicked: np.ndarray | None = None):
    """Estimated extra revenue from an ad and from an RM call, per lead, in the contact month.

    The score gives one month of expected revenue (a third of its 3-month value). A call adds
    rm_lift, plus rm_timing times how in-market the lead is, estimated from the trigger's
    measured lift. A click multiplies the estimate by click_multiplier.
    """
    prod = L["product"].to_numpy()
    exp = np.select([prod == "investment", prod == "insurance"],
                    [L.exp_investment, L.exp_insurance], L.exp_investment + L.exp_insurance)
    month = exp / 3                                             # one month of the 3-month score
    lift = np.zeros(len(L))
    if use_triggers:
        trig = L.hot_trigger.to_numpy()
        for (t, line), v in TRIGGER_LOG_LIFT.items():
            lift = np.where((trig == t) & ((prod == line) | (prod == "both")), np.maximum(lift, v), lift)
    # No extra multiplier for the trigger itself: the lead score already includes the trigger
    # features, so multiplying by the trigger's lift again would double-count it.
    if clicked is not None:
        month = month * np.where(clicked, a.click_multiplier, 1.0)
    ad_gain = month * (np.exp(a.ad_lift) - 1)
    rm_gain = month * (np.exp(a.rm_lift + a.rm_timing * lift) - 1)
    return ad_gain, rm_gain


def plan_month(leads: pd.DataFrame, strategy: str, a: Assumptions, rng: np.random.Generator,
               p_click: dict[str, np.ndarray]) -> pd.DataFrame:
    """Decide and simulate one month's journeys.

    p_click: true chance of buying each product within 3 months without action (answer key),
    used only to simulate whether a lead clicks an ad.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    L = leads.copy()
    n = len(L)
    L["exp_total"] = L.exp_insurance + L.exp_investment
    L["decile"] = np.ceil(L.exp_total.rank(ascending=False, method="first", pct=True) * 10).astype(int)
    use_trig = strategy == "full"
    trig = L.hot_trigger.fillna("").to_numpy() if use_trig else np.full(n, "")
    L["hot_trigger"] = trig
    L["lead_type"] = np.where(trig == "salary_raise", "warm", np.where(trig != "", "hot", "scored"))
    L["product"] = choose_product(L, use_trig).to_numpy()
    for col in ("targeted", "ad_shown", "clicked", "rm_call", "rm_over_capacity", "retargeted"):
        L[col] = False
    L["contact_month"] = np.where(L.lead_type == "hot", HOT_MONTH, BATCH_MONTH)
    L["rm_reason"] = ""
    if strategy == "none":
        return L

    digital = L.digital.to_numpy()
    if strategy == "mass_ads":
        L["ad_shown"] = digital
        L["contact_month"] = BATCH_MONTH
    else:
        ad_gain, rm_gain = _estimated_gains(L, a, use_trig)
        ad_net = np.where(digital, ad_gain - a.ad_cost, -np.inf)
        rm_net = np.where(L.lead_type == "warm", -np.inf, rm_gain - a.rm_cost)
        L["want_rm"] = (rm_net > 0) & (rm_net >= ad_net)
        L["ad_shown"] = ~L.want_rm & (ad_net > 0)
        L["rm_reason"] = np.where(L.want_rm, np.where(L.lead_type == "hot", "hot", "high value"), "")

    # engagement
    prod = L["product"].to_numpy()
    p3 = np.select([prod == "investment", prod == "insurance"], [p_click["investment"], p_click["insurance"]],
                   1 - (1 - p_click["investment"]) * (1 - p_click["insurance"]))
    ctr = np.clip(a.ctr_base + a.ctr_slope * p3, 0, a.ctr_max)
    L["clicked"] = L.ad_shown & (rng.random(n) < ctr)

    if strategy != "mass_ads":
        # clicks raise the estimate; re-route to an RM if a call is now worth it
        _, rm_gain2 = _estimated_gains(L, a, use_trig, clicked=L.clicked.to_numpy())
        up = L.clicked & (L.lead_type != "warm") & (rm_gain2 - a.rm_cost > 0)
        L.loc[up, "want_rm"] = True
        L.loc[up, "rm_reason"] = "clicked"
        want = L.want_rm.to_numpy()
        prio = L.rm_reason.map({"hot": 0, "clicked": 1, "high value": 2}).fillna(9)
        cand = L[want].assign(_p=prio[want]).sort_values(["branch_id", "_p", "exp_total"], ascending=[True, True, False])
        keep = cand.groupby("branch_id").cumcount() < a.rm_capacity_per_branch
        L.loc[cand.index[keep.to_numpy()], "rm_call"] = True
        L["rm_over_capacity"] = L.want_rm & ~L.rm_call
        L = L.drop(columns="want_rm")
    L["retargeted"] = (L.clicked & ~L.rm_call) | (L.rm_over_capacity & L.digital)
    L["targeted"] = L.ad_shown | L.rm_call | L.retargeted | L.rm_over_capacity
    return L


def expected_outcome(L: pd.DataFrame, truth: dict, a: Assumptions) -> pd.DataFrame:
    """Exact expected purchases and revenue over months T..T+3, given each lead's actions.

    truth[line]: dict of arrays (n, 4) for p, in_market and revenue (answer key).
    """
    out = L.copy()
    k = np.arange(4)[None, :]
    cm = L.contact_month.to_numpy()[:, None]
    total_rev = np.zeros(len(L)); total_buy = np.zeros(len(L))
    prod = L["product"].to_numpy()
    for line in ("insurance", "investment"):
        t = truth[line]
        treat = ((prod == line) | (prod == "both"))[:, None]
        logit = np.log(t["p"] / (1 - t["p"]))
        ad = L.ad_shown.to_numpy()[:, None] & treat
        rt = L.retargeted.to_numpy()[:, None] & treat
        rm = L.rm_call.to_numpy()[:, None] & treat
        im_contact = np.take_along_axis(t["in_market"], np.clip(cm, 0, 3), axis=1)
        logit = logit + ad * (k == cm) * a.ad_lift + rt * (k == cm + 1) * a.retarget_lift
        logit = logit + rm * (k == cm) * (a.rm_lift + a.rm_timing * t["in_market"])
        bad = rm & (im_contact < a.fatigue_threshold)
        logit = logit - (bad & (k > cm) & (k <= cm + 2)) * a.rm_fatigue
        q = 1 / (1 + np.exp(-logit))
        survive = np.cumprod(np.hstack([np.ones((len(L), 1)), 1 - q[:, :-1]]), axis=1)
        first = survive * q
        out[f"exp_buy_{line}"] = first.sum(axis=1)
        out[f"exp_rev_{line}"] = (first * t["revenue"]).sum(axis=1)
        total_rev += out[f"exp_rev_{line}"].to_numpy(); total_buy += out[f"exp_buy_{line}"].to_numpy()
    out["exp_revenue"], out["exp_buyers"] = total_rev, total_buy
    out["cost"] = (L.ad_shown * a.ad_cost + L.retargeted * a.retarget_cost + L.rm_call * a.rm_cost).astype(float)
    return out
