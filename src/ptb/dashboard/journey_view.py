"""Journey-first view of the pipeline: segment -> first action -> response -> follow-up -> money.

Every lead-month ends in exactly one journey path, so paths add up to the whole
customer base and their net gains add up to the pipeline's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENTS = ["Hot lead", "Warm lead", "Scored: top 10%", "Scored: 10-30%", "Scored: rest"]
SEGMENT_HELP = {
    "Hot lead": "Bonus or policy maturity detected this month",
    "Warm lead": "Salary raise detected (ads only, by decision)",
    "Scored: top 10%": "No trigger; expected revenue in the top 10%",
    "Scored: 10-30%": "No trigger; expected revenue in the next 20%",
    "Scored: rest": "No trigger; the remaining 70%",
}
FIRST_ACTIONS = ["RM call", "Ad", "No action"]
PATHS = [
    "RM call",
    "RM wanted, over capacity",
    "Ad, no click",
    "Ad, clicked, RM call",
    "Ad, clicked, retargeted",
    "No action",
]
PATH_STEPS = {
    "RM call": ["RM call"],
    "RM wanted, over capacity": ["RM call wanted", "Over capacity", "Retargeted if digital"],
    "Ad, no click": ["Ad", "No click"],
    "Ad, clicked, RM call": ["Ad", "Clicked", "RM call"],
    "Ad, clicked, retargeted": ["Ad", "Clicked", "Retargeted"],
    "No action": ["No action"],
}


def segment(j: pd.DataFrame) -> pd.Series:
    seg = np.select(
        [j.lead_type == "hot", j.lead_type == "warm", j.decile <= 1, j.decile <= 3],
        SEGMENTS[:4], SEGMENTS[4])
    return pd.Series(pd.Categorical(seg, SEGMENTS, ordered=True), index=j.index)


def first_action(j: pd.DataFrame) -> pd.Series:
    direct_rm = (j.rm_call & j.rm_reason.isin(["hot", "high value"])) | (j.rm_over_capacity & ~j.ad_shown)
    out = np.select([direct_rm, j.ad_shown], ["RM call", "Ad"], "No action")
    return pd.Series(pd.Categorical(out, FIRST_ACTIONS, ordered=True), index=j.index)


def path(j: pd.DataFrame) -> pd.Series:
    fa = first_action(j)
    out = np.select(
        [(fa == "RM call") & j.rm_call, (fa == "RM call") & ~j.rm_call,
         (fa == "Ad") & ~j.clicked, (fa == "Ad") & j.clicked & j.rm_call, (fa == "Ad") & j.clicked],
        PATHS[:5], "No action")
    return pd.Series(pd.Categorical(out, PATHS, ordered=True), index=j.index)


def annotate(j: pd.DataFrame, assumptions: dict) -> pd.DataFrame:
    """Add segment, first action, path, and the cost of each action type."""
    j = j.copy()
    j["segment"], j["first_action"], j["path"] = segment(j), first_action(j), path(j)
    j["cost_ads"] = j.ad_shown * assumptions["ad_cost"]
    j["cost_retarget"] = j.retargeted * assumptions["retarget_cost"]
    j["cost_rm"] = j.rm_call * assumptions["rm_cost"]
    return j


def segment_table(j: pd.DataFrame) -> pd.DataFrame:
    g = j.groupby("segment", observed=False).agg(
        lead_months=("customer_id", "size"), customers=("customer_id", "nunique"),
        acted_on=("targeted", "sum"), digital=("digital", "mean"),
        exp_revenue_score=("exp_total", "mean"), net=("net", "sum"))
    g["acted_share"] = g.acted_on / g.lead_months.where(g.lead_months > 0)
    return g.reset_index()


def action_mix(j: pd.DataFrame) -> pd.DataFrame:
    """Share of each segment's lead-months by first action."""
    t = j.groupby(["segment", "first_action"], observed=False).size().rename("leads").reset_index()
    t["share"] = t.leads / t.groupby("segment", observed=False).leads.transform("sum").replace(0, np.nan)
    return t


def path_table(j: pd.DataFrame) -> pd.DataFrame:
    """Money per segment and path, in journey order."""
    g = j.groupby(["segment", "path"], observed=True).agg(
        leads=("customer_id", "size"), cost_ads=("cost_ads", "sum"), cost_retarget=("cost_retarget", "sum"),
        cost_rm=("cost_rm", "sum"), cost=("cost", "sum"), extra_revenue=("extra_revenue", "sum"),
        extra_buyers=("extra_buyers", "sum"), net=("net", "sum")).reset_index()
    g["cost_per_lead"] = g.cost / g.leads
    g["net_per_lead"] = g.net / g.leads
    return g.sort_values(["segment", "path"]).reset_index(drop=True)


def retarget_table(j: pd.DataFrame) -> pd.DataFrame:
    """What happened after a click or a missed RM slot: RM call, retargeting, or nothing."""
    clicked = j[j.clicked]
    over = j[j.rm_over_capacity]
    rows = [
        {"trigger": "Clicked an ad", "leads": len(clicked), "rm_call": int(clicked.rm_call.sum()),
         "retargeted": int((clicked.retargeted & ~clicked.rm_call).sum())},
        {"trigger": "RM call wanted, over capacity", "leads": len(over), "rm_call": 0,
         "retargeted": int(over.retargeted.sum())},
    ]
    t = pd.DataFrame(rows)
    t["nothing"] = t.leads - t.rm_call - t.retargeted
    return t


def sankey_links(j: pd.DataFrame, include_no_action: bool = False) -> tuple[list[str], pd.DataFrame]:
    """Nodes and links for segment -> first action -> response -> follow-up."""
    d = j if include_no_action else j[j.first_action != "No action"]
    response = np.select([d.first_action == "Ad", d.first_action == "RM call"],
                         [np.where(d.clicked, "Clicked", "No click"), "Called"], "No action")
    follow = np.select(
        [(d.first_action == "Ad") & d.clicked & d.rm_call, d.retargeted,
         (d.first_action == "RM call") & d.rm_call],
        ["RM call after click", "Retargeted", "Called in trigger month or batch"], "Journey ends")
    stages = pd.DataFrame({"s0": d.segment.astype(str), "s1": d.first_action.astype(str),
                           "s2": pd.Series(response, index=d.index), "s3": pd.Series(follow, index=d.index)})
    stages.loc[stages.s1 == "RM call", "s2"] = np.where(d.loc[stages.s1 == "RM call", "rm_call"], "Called", "Over capacity")
    names = {"s1": {"RM call": "First action: RM call", "Ad": "First action: ad", "No action": "No action"},
             "s2": {"Called": "Called", "Clicked": "Clicked the ad", "No click": "Didn't click", "Over capacity": "Over RM capacity",
                    "No action": "No action "}}
    stages["s1"] = stages.s1.map(names["s1"])
    stages["s2"] = stages.s2.map(names["s2"])
    links = []
    for a, b in (("s0", "s1"), ("s1", "s2"), ("s2", "s3")):
        g = stages.groupby([a, b]).size().rename("value").reset_index().rename(columns={a: "source", b: "target"})
        if b == "s3":   # a called lead's journey ends at the call: don't repeat it
            g = g[~((g.source == "Called") & (g.target == "Called in trigger month or batch"))]
        links.append(g)
    links = pd.concat(links, ignore_index=True)
    nodes = list(dict.fromkeys(list(links.source) + list(links.target)))
    return nodes, links
