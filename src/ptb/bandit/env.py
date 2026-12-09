"""Package-test simulator: the LP's optimal package against its runner-up.

The synthetic bank never ran offer tests, so this module adds an offer response
on top of its answer key. Each episode is one lead from the pipeline's contact
list: a prospect in a segment, who can be offered that segment's LP package
(arm 0, "optimal") or the runner-up (arm 1), each at its own risk loading. The
bandit picks the arm per segment, not per person.

True response (answer key, never shown to the bandit):

    P(buy within 3 months) = appeal * sigmoid(logit(p3) + lift - price_effect * s * log(loading))

p3 is the customer's untreated chance of buying in the next three months, s
their hidden price sensitivity, appeal how much they want the offered package
compared with their favourite (from the simulator's own package choice rule),
lift the effect of an offer and price_effect the simulator's price coefficient.

What the bank sees for each offer: bought or not, and, if bought, the margin
it books with its own cost estimate (the pure premium model). The true margin
uses the customer's true expected claims on the package they bought.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ptb.data.generator import GeneratorConfig
from ptb.data.products import CATALOG, tariff
from ptb.data.truth import true_annual_cost, true_buy_chance_next3, true_package_choice
from ptb.packages import Economics

ARMS = ("optimal", "runner-up")
PACKAGE_INDEX = {pk.code: j for j, pk in enumerate(CATALOG)}
ARM_PREFIX = ("", "ru_")


@dataclass
class Episodes:
    """One row per lead; per-arm arrays have shape (leads, 2)."""

    lead: pd.DataFrame        # customer_id, month, segment, package / ru_package, ...
    p3: np.ndarray            # untreated chance of buying in 3 months (answer key)
    price_sens: np.ndarray    # hidden price sensitivity (answer key)
    organic: np.ndarray       # true expected margin from buying on their own, if not offered
    package: np.ndarray       # package code per arm
    loading: np.ndarray       # premium loading per arm
    premium: np.ndarray       # annual premium per arm, loading included
    pred_cost: np.ndarray     # the bank's expected claims a year per arm
    true_cost: np.ndarray     # true expected claims a year per arm (answer key)
    appeal: np.ndarray        # true appeal per arm, 0..1 (answer key)
    has_arm: np.ndarray       # whether the lead's segment had that arm this month
    segments: tuple[str, ...]
    elasticity: np.ndarray | None = None   # mock-up only: price elasticity of take-up per lead
    lift: np.ndarray | None = None         # offer effect per lead (log-odds); None = econ.contact_lift

    def subset(self, idx: np.ndarray) -> "Episodes":
        cut = lambda x: None if x is None else x[idx]  # noqa: E731
        return Episodes(self.lead.iloc[idx].reset_index(drop=True), self.p3[idx], self.price_sens[idx],
                        self.organic[idx], self.package[idx], self.loading[idx], self.premium[idx],
                        self.pred_cost[idx], self.true_cost[idx], self.appeal[idx], self.has_arm[idx],
                        self.segments, cut(self.elasticity), cut(self.lift))

    @property
    def segment_code(self) -> np.ndarray:
        return pd.Categorical(self.lead.segment, self.segments).codes

    def resolve(self, arm) -> np.ndarray:
        """Arm per lead, falling back to the optimal package where there is no runner-up."""
        arm = np.broadcast_to(np.asarray(arm), (len(self.p3),))
        return np.where(self.has_arm[np.arange(len(arm)), arm], arm, 0)


def build_episodes(bank, leads: pd.DataFrame, econ: Economics) -> Episodes:
    """leads: contact lists stacked over months, with package, loading, premium and
    pred_cost columns, and the same with an ru_ prefix for the runner-up if any."""
    cfg = GeneratorConfig()
    lat = bank.customer_latent.set_index("customer_id")
    cust = bank.customers.set_index("customer_id")
    tm = bank.truth_monthly.set_index(["customer_id", "month"])
    state = tm.loc[pd.MultiIndex.from_arrays([leads.customer_id, leads.month])]
    cid = leads.customer_id.to_numpy()
    n = len(leads)
    age = cust.loc[cid, "age"].to_numpy() + (leads.month.dt.year - 2024).to_numpy() + (leads.month.dt.month - 1).to_numpy() / 12
    region = cust.loc[cid, "region"].to_numpy()
    retired = (cust.loc[cid, "occupation"] == "retired").to_numpy()
    health = lat.loc[cid, "health_risk"].to_numpy()
    ps = lat.loc[cid, "price_sensitivity"].to_numpy()

    p3 = np.zeros(n)
    for m in leads.month.unique():
        sel = (leads.month == m).to_numpy()
        p3[sel] = true_buy_chance_next3(bank, pd.Timestamp(m), cid[sel])

    choice = true_package_choice(state.income_monthly.to_numpy(), ps, health, state.n_dependents.to_numpy())
    cost_by_pkg = np.column_stack([true_annual_cost(cfg, age, region, retired, health, pk.limit, pk.copay, pk.opd)
                                   for pk in CATALOG])
    prem_by_pkg = np.column_stack([tariff(age, pk.limit, pk.copay, pk.opd) for pk in CATALOG])
    organic = p3 * ((prem_by_pkg * (1 - econ.expense_ratio) - cost_by_pkg) * econ.policy_years * choice).sum(axis=1)

    shape = (n, len(ARMS))
    package = np.full(shape, "none", dtype=object)
    loading, premium, pred_cost = np.ones(shape), np.zeros(shape), np.zeros(shape)
    true_cost, appeal, has_arm = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=bool)
    rows = np.arange(n)
    for a, pre in enumerate(ARM_PREFIX):
        if f"{pre}package" not in leads:
            continue
        pk = leads[f"{pre}package"].fillna("none").to_numpy()
        ok = pk != "none"
        j = np.array([PACKAGE_INDEX.get(x, 0) for x in pk])
        package[:, a] = pk
        has_arm[:, a] = ok
        loading[:, a] = leads[f"{pre}loading"].fillna(1.0).to_numpy()
        premium[:, a] = leads[f"{pre}premium"].fillna(0.0).to_numpy()
        pred_cost[:, a] = leads[f"{pre}pred_cost"].fillna(0.0).to_numpy()
        true_cost[:, a] = np.where(ok, cost_by_pkg[rows, j], 0.0)
        appeal[:, a] = np.where(ok, choice[rows, j] / choice.max(axis=1), 0.0)
    segments = tuple(sorted(leads.segment.unique()))
    return Episodes(leads.reset_index(drop=True), p3, ps, organic, package, loading, premium, pred_cost,
                    true_cost, appeal, has_arm, segments)


PRICE_LEVELS = {"preferred": 4.0, "standard": 2.0, "substandard": 0.5}


def with_price_sensitivity(ep: Episodes, levels: dict[str, float] | None = None) -> Episodes:
    """Mock-up: give each segment its own price elasticity of take-up.

    `levels` maps a segment name, or a risk level that applies to every segment with
    it, to an elasticity: the percentage take-up falls for a 1% higher premium, at low
    take-up. The default makes preferred segments the most price sensitive (healthy
    customers can shop around or go without) and substandard the least (they need the
    cover). Within a segment, each customer's elasticity scales with their hidden
    price sensitivity, so the segment average is the level given. The bank's models
    know none of this; only the answer key changes.
    """
    levels = PRICE_LEVELS if levels is None else levels
    seg = ep.lead.segment.to_numpy()
    level = np.array([levels.get(s, levels.get(s.split("-", 1)[-1], np.nan)) for s in seg])
    if np.isnan(level).any():
        missing = sorted(set(seg[np.isnan(level)]))
        raise ValueError(f"no price sensitivity level for {missing}")
    rel = ep.price_sens / pd.Series(ep.price_sens).groupby(seg).transform("mean").to_numpy()
    return replace(ep, elasticity=level * rel)


def break_even_elasticity(ep: Episodes, econ: Economics, grid: np.ndarray | None = None) -> pd.Series:
    """Per segment with a runner-up: the smallest segment elasticity at which the runner-up
    brings more true value per offer than the optimal package (NaN if none on the grid)."""
    grid = np.round(np.arange(0, 12.01, 0.1), 2) if grid is None else grid
    valid = segment_arms(ep)
    out = {}
    for s, name in enumerate(ep.segments):
        if not valid[s, 1]:
            continue
        sub = ep.subset(np.flatnonzero(ep.segment_code == s))
        hit = np.nan
        for e in grid:
            t = with_price_sensitivity(sub, {name: float(e)})
            if expected_outcome(t, 1, econ)["true"].mean() > expected_outcome(t, 0, econ)["true"].mean():
                hit = float(e)
                break
        out[name] = hit
    return pd.Series(out, name="break_even_elasticity")


def _pick(x: np.ndarray, arm: np.ndarray) -> np.ndarray:
    return x[np.arange(len(arm)), arm]


def conversion(ep: Episodes, arm, econ: Economics, price_effect: float | None = None) -> np.ndarray:
    arm = ep.resolve(arm)
    p = np.clip(ep.p3, 1e-6, 1 - 1e-6)
    if ep.elasticity is None:
        pe = GeneratorConfig().price_effect if price_effect is None else price_effect
        price_term = pe * ep.price_sens * np.log(_pick(ep.loading, arm))
    else:   # mock-up: take-up moves with the premium relative to the optimal package at list
        price_term = ep.elasticity * np.log(_pick(ep.premium, arm) / (ep.premium[:, 0] / ep.loading[:, 0]))
    lift = econ.contact_lift if ep.lift is None else ep.lift
    logit = np.log(p / (1 - p)) + lift - price_term
    return _pick(ep.appeal, arm) / (1 + np.exp(-logit))


def margins(ep: Episodes, arm, econ: Economics) -> tuple[np.ndarray, np.ndarray]:
    """(booked margin, true margin) per sale over the policy's expected years."""
    arm = ep.resolve(arm)
    prem = _pick(ep.premium, arm) * (1 - econ.expense_ratio)
    return ((prem - _pick(ep.pred_cost, arm)) * econ.policy_years, (prem - _pick(ep.true_cost, arm)) * econ.policy_years)


def booked_margins(ep: Episodes, econ: Economics) -> np.ndarray:
    """Booked margin per sale for each arm, shape (leads, arms). The bank knows these
    before it makes the offer: its own price and its own cost estimate."""
    return np.column_stack([margins(ep, a, econ)[0] for a in range(len(ARMS))])


def expected_outcome(ep: Episodes, arm, econ: Economics, price_effect: float | None = None) -> dict:
    conv = conversion(ep, arm, econ, price_effect)
    booked, true = margins(ep, arm, econ)
    return {"conv": conv, "booked": conv * booked - econ.contact_cost, "true": conv * true - econ.contact_cost}


def sample_outcome(ep: Episodes, arm, econ: Economics, u: np.ndarray, price_effect: float | None = None) -> dict:
    """Did each lead buy the arm it was offered, and the reward the bank books. `u` is one
    uniform draw per lead, shared across arms, so every policy faces the same customers."""
    bought = u < conversion(ep, arm, econ, price_effect)
    booked, _ = margins(ep, arm, econ)
    return {"bought": bought, "reward": np.where(bought, booked, 0.0) - econ.contact_cost}


def segment_arms(ep: Episodes) -> np.ndarray:
    """(segments, arms): whether a segment ever had each arm."""
    out = np.zeros((len(ep.segments), len(ARMS)), dtype=bool)
    np.logical_or.at(out, ep.segment_code, ep.has_arm)
    return out


def arm_table(ep: Episodes, econ: Economics, price_effect: float | None = None) -> pd.DataFrame:
    """Per segment and arm: the package, leads, conversion, booked and true value per offer,
    and the best arm by true and by booked value."""
    seg = ep.segment_code
    valid = segment_arms(ep)
    rows = []
    for a in range(len(ARMS)):
        o = expected_outcome(ep, a, econ, price_effect)
        arm = ep.resolve(a)
        df = pd.DataFrame({"seg": seg, "conv": o["conv"], "booked": o["booked"], "true": o["true"],
                           "true_cost": _pick(ep.true_cost, arm) * o["conv"],
                           "pred_cost": _pick(ep.pred_cost, arm) * o["conv"],
                           "package": _pick(ep.package, arm), "loading": _pick(ep.loading, arm)})
        g = df.groupby("seg").agg(leads=("conv", "size"), package=("package", lambda s: s.mode().iloc[0]),
                                  loading=("loading", "mean"), conv=("conv", "mean"), booked=("booked", "mean"),
                                  true=("true", "mean"), true_cost=("true_cost", "sum"),
                                  pred_cost=("pred_cost", "sum"), sales=("conv", "sum"))
        g["true_cost_per_sale"] = g.true_cost / g.sales
        g["pred_cost_per_sale"] = g.pred_cost / g.sales
        g["arm"] = ARMS[a]
        g = g[valid[g.index, a]]
        rows.append(g.drop(columns=["true_cost", "pred_cost", "sales"]).reset_index())
    t = pd.concat(rows, ignore_index=True)
    t["segment"] = np.array(ep.segments)[t.seg]
    t["best_true"] = t.true == t.groupby("seg").true.transform("max")
    t["best_booked"] = t.booked == t.groupby("seg").booked.transform("max")
    return t.drop(columns="seg").sort_values(["segment", "arm"])[
        ["segment", "arm", "package", "loading", "leads", "conv", "booked", "true", "true_cost_per_sale",
         "pred_cost_per_sale", "best_true", "best_booked"]].reset_index(drop=True)
