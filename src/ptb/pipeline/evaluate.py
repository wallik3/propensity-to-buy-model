"""Grade the contact lists with the simulator's answer key, and measure before against after.

For each offer the answer key gives the chance the customer buys (true buy chance,
the contact channel's effect, appeal of the offered package, price), the true
expected claims on that package, and the margin the customer would have brought
anyway by buying on their own. Margin is expected premium net of expenses minus
true expected claims over the policy's years, minus the cost of the contact.

Before: the temperature rules pick the leads, an agent calls every one of them and
offers the standard plan at list price. After: the ML grid orders the leads (topic
1), the channel bandit picks the channel per grid cell (topic 1), and the LP gives
each segment its package and price (topic 2). The bandit rows come from the
channel simulation: the policies learn on the earlier contact lists and are graded
on the last three campaign months, which use lists held out from learning. An app
push sells nothing to a lead who does not use the app.

Margin per offer counts every sale, including customers who would have bought on
their own. The incremental margin subtracts what those customers would have brought
anyway: an offer replaces that purchase.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ptb.bandit import CHANNEL_COST, CHANNELS, Episodes, build_episodes, channel_lifts, expected_outcome
from ptb.bandit.channel import ChannelSimConfig, campaign_schedule, run_channels_many, summarize_channels
from ptb.bandit.env import conversion
from ptb.packages import Economics

CALL = CHANNELS.index("agent call")


def strategy_leads(results) -> dict[str, pd.DataFrame]:
    """The monthly contact lists of each strategy, stacked over months."""
    out = {name: pd.concat([r.baselines[name] for r in results], ignore_index=True)
           for name in results[0].baselines}
    out["pipeline"] = pd.concat([r.leads for r in results], ignore_index=True)
    return out


def by_call(ep: Episodes) -> Episodes:
    """The episodes with every lead reached by agent call (the channel's simulated effect)."""
    return replace(ep, lift=channel_lifts(ep.lead)[:, CALL])


def grade(ep: Episodes, econ: Economics, arm: int = 0) -> dict:
    """Expected sales, loss ratios and margin when every lead gets `arm` (0 = its own
    package) through the channel effect set on the episodes."""
    o = expected_outcome(ep, arm, replace(econ, contact_cost=CHANNEL_COST["agent call"]))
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
    """One row per strategy's contact lists, every lead called and offered its own package.
    Returns (table, episodes per strategy, with the call's effect set)."""
    episodes = {name: by_call(build_episodes(bank, leads, econ)) for name, leads in strategy_leads(results).items()}
    table = pd.DataFrame([{"strategy": name, **grade(ep, econ)} for name, ep in episodes.items()])
    table["incremental_per_offer"] = table.incremental_value / table.offers
    return table, episodes


LEAD_COLUMNS = ["customer_id", "month", "segment", "buy_tier", "temperature", "temperature_trigger", "risk_level"]
LEAD_FEATURES = ["premium_to_income", "ext_cover_flag", "n_dependents", "medical_bill_last3m", "med_opd_n_12m", "age"]


def lead_outcomes(ep: Episodes, econ: Economics, panel: pd.DataFrame | None = None, start=None, end=None,
                  features=LEAD_FEATURES) -> pd.DataFrame:
    """One row per lead: its month, segment, tier, temperature and the trigger behind it, risk
    level, and its expected chance of buying within 3 months (answer key), offered its own
    package through the channel effect set on the episodes (an agent call, from
    campaign_value). Keeps lead months from start to end (inclusive) when given. With the
    feature panel, adds the lead's features in its lead month."""
    out = ep.lead[LEAD_COLUMNS].copy()
    out["bought_rate"] = conversion(ep, 0, econ)
    if start is not None:
        out = out[out.month >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.month <= pd.Timestamp(end)]
    if panel is not None:
        cols = [c for c in features if c in panel.columns]
        out = out.merge(panel[["customer_id", "month", *cols]], on=["customer_id", "month"], how="left",
                        validate="one_to_one")
    return out.reset_index(drop=True)


def rates(leads: pd.DataFrame, by) -> pd.DataFrame:
    """Leads and expected bought rate per group (`by`: column name(s) or an array)."""
    return leads.groupby(by, observed=True).bought_rate.agg(leads="size", bought_rate="mean")


def driver_groups(leads: pd.DataFrame) -> dict[str, pd.Series]:
    """The leads split by each driver the ML scorecard names (needs the LEAD_FEATURES columns)."""
    yes_no = lambda flag, yes, no: pd.Series(np.where(flag, yes, no), index=leads.index)  # noqa: E731
    return {
        "Affordability": pd.cut(leads.premium_to_income, [0, .03, .06, .09, np.inf], right=False,
                                labels=["premium under 3% of income", "3 to 6%", "6 to 9%", "9% or more"]),
        "Cover held elsewhere": yes_no(leads.ext_cover_flag > 0, "pays premiums to another insurer", "does not"),
        "Family": yes_no(leads.n_dependents > 0, "has dependents", "no dependents"),
        "Life-event triggers": yes_no(leads.medical_bill_last3m > 0, "hospital bill in the last 3 months", "none"),
        "Medical spending": yes_no(leads.med_opd_n_12m > 0, "clinic visit in the last 12 months", "none"),
        "Age": pd.cut(leads.age, [0, 25, 35, 45, 55, np.inf], right=False,
                      labels=["under 25", "25 to 34", "35 to 44", "45 to 54", "55 and over"]),
    }


def driver_rates(leads: pd.DataFrame) -> pd.DataFrame:
    """Leads and expected bought rate for each group of each scorecard driver."""
    return pd.concat({name: rates(leads, g.rename("group")) for name, g in driver_groups(leads).items()},
                     names=["driver"])


STEPS = [
    ("Before: temperature rules, agent call, standard plan", "rules only", "always agent call"),
    ("+ ML score: leads in 3x3 grid order", "ML grid", "always agent call"),
    ("+ channel bandit", "ML grid", "Thompson sampling"),
    ("+ LP risk-based pricing (after)", "pipeline", "Thompson sampling"),
]
EXTRA = [
    ("LP pricing, agent call only", "pipeline", "always agent call"),
    ("After, best channel known up front", "pipeline", "oracle (knows the best channel)"),
]


def organic_per_offer(ep: Episodes, cfg: ChannelSimConfig, window: str = "test") -> float:
    """True margin per offer the simulated leads would have brought by buying on their own,
    weighted as the channel simulation draws them in the window ('test': the held-out last
    months; 'all': every campaign month): each month's list once per campaign month that
    uses it, up to the batch size."""
    month = ep.lead.month.to_numpy()
    schedule = campaign_schedule(np.unique(month), cfg)
    if window == "test" and cfg.n_test:
        schedule = schedule[-cfg.n_test:]
    elif window != "all":
        raise ValueError("window must be 'test' (with n_test > 0) or 'all'")
    months, times = np.unique(np.asarray(schedule), return_counts=True)
    per_month = np.array([ep.organic[month == m].mean() for m in months])
    size = np.array([min(cfg.batch_size, int((month == m).sum())) for m in months])
    w = size * times
    return float((per_month * w).sum() / w.sum())


def before_after(episodes: dict[str, Episodes], econ: Economics, cfg: ChannelSimConfig | None = None,
                 n_runs: int = 20) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Bought rate, margin per offer and incremental margin per offer at each step, from the
    channel simulation on the strategy's monthly contact lists, graded on the test months
    (the last cfg.n_test, on lists held out from learning) and averaged over runs. Returns
    (table, channel history per strategy)."""
    cfg = cfg or ChannelSimConfig()
    names = ("rules only", "ML grid", "pipeline")
    history = {name: run_channels_many(episodes[name], econ, cfg, n_runs) for name in names}
    window = "test" if cfg.n_test else "all"
    summary = {name: summarize_channels(h, window).set_index("policy") for name, h in history.items()}
    organic = {name: organic_per_offer(episodes[name], cfg, window) for name in names}
    rows = []
    for label, strategy, policy in STEPS + EXTRA:
        r = summary[strategy].loc[policy]
        rows.append({"step": label, "strategy": strategy, "channel_policy": policy, "main": (label, strategy, policy) in STEPS,
                     "bought_rate": r.bought_rate, "margin_per_offer": r.margin_per_offer,
                     "incremental_per_offer": r.margin_per_offer - organic[strategy]})
    t = pd.DataFrame(rows)
    base = t.iloc[0]
    t["bought_rate_change"] = t.bought_rate / base.bought_rate - 1
    t["margin_change_per_offer"] = t.margin_per_offer - base.margin_per_offer
    return t, history
