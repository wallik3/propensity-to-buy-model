"""Price-test simulator for the package offers.

The synthetic bank never ran price tests, so this module adds an offer response
on top of its answer key. Each episode is one lead from the pipeline's contact
list: a prospect in a segment, offered that segment's LP package. The bandit
picks the price, as a multiple of the list price, per segment (not per person).

True response (answer key, never shown to the bandit):

    P(buy within 3 months) = appeal * sigmoid(logit(p3) + lift - price_effect * s * log(price multiple))

p3 is the customer's untreated chance of buying in the next three months, s
their hidden price sensitivity, appeal how much they want the offered package
compared with their favourite (from the simulator's own package choice rule),
lift the effect of an offer and price_effect the simulator's price coefficient.
Price-sensitive customers tend to be healthier, so a higher price also changes
who buys: adverse selection.

What the bank sees for each offer: bought or not, and, if bought, the margin
it books with its own cost estimate (the pure premium model). The true margin
uses the customer's true expected claims. Arms whose booked and true margins
disagree show where the cost model misses adverse selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptb.data.generator import GeneratorConfig
from ptb.data.products import CATALOG, tariff
from ptb.data.truth import true_annual_cost, true_buy_chance_next3, true_package_choice
from ptb.packages import Economics

ARMS = (0.90, 1.00, 1.10, 1.20)
ARM_NAMES = ("-10%", "list", "+10%", "+20%")
LIST_ARM = 1
PACKAGE_INDEX = {pk.code: j for j, pk in enumerate(CATALOG)}


@dataclass
class Episodes:
    """One row per lead."""

    lead: pd.DataFrame        # customer_id, month, segment, package, premium, pred_cost, p_buy
    p3: np.ndarray            # untreated chance of buying in 3 months (answer key)
    price_sens: np.ndarray    # hidden price sensitivity (answer key)
    appeal: np.ndarray        # true appeal of the offered package, 0..1 (answer key)
    true_cost: np.ndarray     # true expected claims a year on the offered package (answer key)
    organic: np.ndarray       # true expected margin from buying on their own, if not offered
    segments: tuple[str, ...]

    def subset(self, idx: np.ndarray) -> "Episodes":
        return Episodes(self.lead.iloc[idx].reset_index(drop=True), self.p3[idx], self.price_sens[idx],
                        self.appeal[idx], self.true_cost[idx], self.organic[idx], self.segments)

    @property
    def segment_code(self) -> np.ndarray:
        return pd.Categorical(self.lead.segment, self.segments).codes


def build_episodes(bank, leads: pd.DataFrame, econ: Economics) -> Episodes:
    """leads: the pipeline's contact lists stacked over months."""
    cfg = GeneratorConfig()
    lat = bank.customer_latent.set_index("customer_id")
    cust = bank.customers.set_index("customer_id")
    tm = bank.truth_monthly.set_index(["customer_id", "month"])
    key = pd.MultiIndex.from_arrays([leads.customer_id, leads.month])
    state = tm.loc[key]
    cid = leads.customer_id.to_numpy()
    age = cust.loc[cid, "age"].to_numpy() + (leads.month.dt.year - 2024).to_numpy() + (leads.month.dt.month - 1).to_numpy() / 12
    region = cust.loc[cid, "region"].to_numpy()
    retired = (cust.loc[cid, "occupation"] == "retired").to_numpy()
    health = lat.loc[cid, "health_risk"].to_numpy()
    ps = lat.loc[cid, "price_sensitivity"].to_numpy()

    p3 = np.zeros(len(leads))
    for m in leads.month.unique():
        sel = (leads.month == m).to_numpy()
        p3[sel] = true_buy_chance_next3(bank, pd.Timestamp(m), cid[sel])

    choice = true_package_choice(state.income_monthly.to_numpy(), ps, health, state.n_dependents.to_numpy())
    j = leads.package.map(PACKAGE_INDEX).to_numpy()
    appeal = choice[np.arange(len(leads)), j] / choice.max(axis=1)

    true_cost = np.zeros(len(leads))
    organic_margin = np.zeros(len(leads))
    for k, pk in enumerate(CATALOG):
        cost_k = true_annual_cost(cfg, age, region, retired, health, pk.limit, pk.deductible, pk.opd)
        prem_k = tariff(age, pk.limit, pk.deductible, pk.opd)
        organic_margin += choice[:, k] * (prem_k * (1 - econ.expense_ratio) - cost_k) * econ.policy_years
        true_cost = np.where(j == k, cost_k, true_cost)
    segments = tuple(sorted(leads.segment.unique()))
    return Episodes(leads.reset_index(drop=True), p3, ps, appeal, true_cost, p3 * organic_margin, segments)


def conversion(ep: Episodes, arm: int, econ: Economics, price_effect: float | None = None) -> np.ndarray:
    pe = GeneratorConfig().price_effect if price_effect is None else price_effect
    p = np.clip(ep.p3, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) + econ.contact_lift - pe * ep.price_sens * np.log(ARMS[arm])
    return ep.appeal / (1 + np.exp(-logit))


def margins(ep: Episodes, arm: int, econ: Economics) -> tuple[np.ndarray, np.ndarray]:
    """(booked margin, true margin) per sale over the policy's expected years."""
    prem = ARMS[arm] * ep.lead.premium.to_numpy() * (1 - econ.expense_ratio)
    return ((prem - ep.lead.pred_cost.to_numpy()) * econ.policy_years,
            (prem - ep.true_cost) * econ.policy_years)


def expected_outcome(ep: Episodes, arm: int, econ: Economics, price_effect: float | None = None) -> dict:
    conv = conversion(ep, arm, econ, price_effect)
    booked, true = margins(ep, arm, econ)
    return {"conv": conv, "booked": conv * booked - econ.contact_cost, "true": conv * true - econ.contact_cost}


def booked_margins(ep: Episodes, econ: Economics) -> np.ndarray:
    """Booked margin per sale at every arm, shape (leads, arms). The bank knows these
    before it makes the offer: its own price and its own cost estimate."""
    return np.column_stack([margins(ep, a, econ)[0] for a in range(len(ARMS))])


def sample_outcome(ep: Episodes, arm: np.ndarray | int, econ: Economics, u: np.ndarray,
                   price_effect: float | None = None) -> dict:
    """Did each lead buy at the price it was offered, and the reward the bank books.
    `u` is one uniform draw per lead, shared across arms so that every policy faces
    the same customers deciding the same way (a lower price never loses a sale)."""
    arm = np.broadcast_to(np.asarray(arm), u.shape)
    conv = np.column_stack([conversion(ep, a, econ, price_effect) for a in range(len(ARMS))])
    bought = u < conv[np.arange(len(u)), arm]
    booked = booked_margins(ep, econ)[np.arange(len(u)), arm]
    return {"bought": bought, "reward": np.where(bought, booked, 0.0) - econ.contact_cost}


def arm_table(ep: Episodes, econ: Economics, price_effect: float | None = None) -> pd.DataFrame:
    """Per segment and price: leads, conversion, booked and true value per offer, best arms."""
    seg = ep.segment_code
    rows = []
    for a in range(len(ARMS)):
        o = expected_outcome(ep, a, econ, price_effect)
        df = pd.DataFrame({"seg": seg, "conv": o["conv"], "booked": o["booked"], "true": o["true"],
                           "true_cost": ep.true_cost * o["conv"], "pred_cost": ep.lead.pred_cost.to_numpy() * o["conv"]})
        g = df.groupby("seg").agg(leads=("conv", "size"), conv=("conv", "mean"), booked=("booked", "mean"),
                                  true=("true", "mean"), true_cost=("true_cost", "sum"),
                                  pred_cost=("pred_cost", "sum"), sales=("conv", "sum"))
        g["true_cost_per_sale"] = g.true_cost / g.sales
        g["pred_cost_per_sale"] = g.pred_cost / g.sales
        g["arm"] = ARM_NAMES[a]
        rows.append(g.drop(columns=["true_cost", "pred_cost", "sales"]).reset_index())
    t = pd.concat(rows, ignore_index=True)
    t["segment"] = np.array(ep.segments)[t.seg]
    t["best_true"] = t.true == t.groupby("seg").true.transform("max")
    t["best_booked"] = t.booked == t.groupby("seg").booked.transform("max")
    return t.drop(columns="seg")[["segment", "arm", "leads", "conv", "booked", "true", "true_cost_per_sale",
                                  "pred_cost_per_sale", "best_true", "best_booked"]]
