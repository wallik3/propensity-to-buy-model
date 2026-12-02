"""Follow-up simulator for investment leads.

The synthetic bank has no marketing actions, so this module adds a response
model on top of its ground truth. Each episode is one lead entering in month T
and followed for HORIZON months. The customer's untreated monthly chance of
buying comes from the answer key (truth_monthly.p_investment). A contact
changes it:

    logit(p) in the contact month   += lift + timing * in_market
    logit(p) in the next 2 months   -= fatigue, if contacted while not in market

where in_market is the customer's true trigger boost (0 when nothing is going
on, about 1-1.6 right after a bonus or maturity payout). Every contact costs
`cost`. These parameters are assumptions; `docs/BANDIT.md` shows how the best
arm changes with them.

Arms
    immediate   contact in the first month of the horizon
    trigger     contact in the first month a bonus or maturity is detected
                (observable, from ptb.features); no contact if none comes
    none        no contact

The bandit never sees the answer key. It sees the lead's tier and, after the
horizon, the revenue that came in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptb.features import FeatureSet

ARMS = ("immediate", "trigger", "none")
SEGMENTS = ("high", "medium", "low")
HORIZON = 3
INVESTMENT_TRIGGERS = ("bonus", "policy_maturity")
FEE_RATE = 0.02


@dataclass(frozen=True)
class ResponseModel:
    lift: float = 0.2              # log-odds gain from any contact
    timing: float = 0.8            # extra log-odds gain per unit of in-market boost
    fatigue: float = 0.5           # log-odds loss for 2 months after a badly timed contact
    fatigue_threshold: float = 0.3 # in-market boost below which a contact is badly timed
    cost: float = 100.0            # THB per contact


@dataclass
class Episodes:
    """One row per lead. Arrays of shape (n, HORIZON) cover months T+1..T+3."""

    lead: pd.DataFrame          # customer_id, month, segment, pred_investment
    p: np.ndarray               # untreated monthly chance of buying (answer key)
    in_market: np.ndarray       # true trigger boost (answer key)
    revenue: np.ndarray         # revenue if the customer buys that month
    trigger_at: np.ndarray      # first month offset with a detected trigger, -1 if none

    def __len__(self) -> int:
        return len(self.lead)

    def subset(self, idx: np.ndarray) -> "Episodes":
        return Episodes(self.lead.iloc[idx].reset_index(drop=True), self.p[idx],
                        self.in_market[idx], self.revenue[idx], self.trigger_at[idx])


def build_episodes(fs: FeatureSet, bank, predictions: pd.DataFrame) -> Episodes:
    """predictions: customer_id, month, pred (expected investment revenue from ptb.scoring)."""
    panel = fs.panel
    months = pd.DatetimeIndex(np.sort(panel.month.unique()))
    ids = panel.customer_id.unique()
    n, m = len(ids), len(months)

    truth = bank.truth_monthly.set_index(["customer_id", "month"]).loc[
        pd.MultiIndex.from_arrays([panel.customer_id, panel.month])]
    p = truth.p_investment.to_numpy().reshape(n, m)
    boost = truth.trigger_boost_investment.to_numpy().reshape(n, m)
    deposit = truth.deposit_balance.to_numpy().reshape(n, m)
    revenue = FEE_RATE * np.maximum(10_000, 0.175 * deposit)  # the simulator's average purchase size
    trig = np.zeros((n, m), dtype=bool)
    for typ in INVESTMENT_TRIGGERS:
        trig |= (panel[f"months_since_{typ}"].to_numpy() == 0).reshape(n, m)
    hot_inv = ((panel.hot_lead & (panel.hot_lead_product == "investment")).to_numpy()).reshape(n, m)

    pred = predictions.copy()
    pred["month_idx"] = months.get_indexer(pred.month)
    pred["cust_idx"] = pd.Categorical(pred.customer_id, categories=ids).codes
    pred = pred[(pred.month_idx >= 0) & (pred.month_idx + HORIZON < m)]
    pct = pred.groupby("month_idx").pred.rank(ascending=False, pct=True)
    pred["segment"] = np.select([pct <= 0.10, pct <= 0.30], ["high", "medium"], "low")
    pred = pred[~hot_inv[pred.cust_idx, pred.month_idx]].reset_index(drop=True)

    c = pred.cust_idx.to_numpy()
    window = pred.month_idx.to_numpy()[:, None] + np.arange(1, HORIZON + 1)[None, :]
    t_hit = trig[c[:, None], window]
    trigger_at = np.where(t_hit.any(axis=1), t_hit.argmax(axis=1), -1)
    lead = pred[["customer_id", "month", "segment", "pred"]].rename(columns={"pred": "pred_investment"})
    return Episodes(lead, p[c[:, None], window], boost[c[:, None], window],
                    revenue[c[:, None], window], trigger_at)


def _contact_offset(ep: Episodes, arm: str) -> np.ndarray:
    if arm == "immediate":
        return np.zeros(len(ep), dtype=int)
    if arm == "trigger":
        return ep.trigger_at.copy()
    if arm == "none":
        return np.full(len(ep), -1)
    raise ValueError(f"unknown arm {arm!r}")


def _treated_probs(ep: Episodes, arm: str, rm: ResponseModel) -> tuple[np.ndarray, np.ndarray]:
    at = _contact_offset(ep, arm)
    k = np.arange(HORIZON)[None, :]
    logit = np.log(ep.p / (1 - ep.p))
    contacted = at >= 0
    rows = np.arange(len(ep))
    im_at = np.where(contacted, ep.in_market[rows, np.clip(at, 0, None)], 0.0)
    logit = logit + (k == at[:, None]) * (rm.lift + rm.timing * ep.in_market)
    badly_timed = contacted & (im_at < rm.fatigue_threshold)
    after = (k > at[:, None]) & (k <= at[:, None] + 2)
    logit = logit - (badly_timed[:, None] & after) * rm.fatigue
    return 1 / (1 + np.exp(-logit)), contacted


def expected_outcome(ep: Episodes, arm: str, rm: ResponseModel) -> dict[str, np.ndarray]:
    """Exact expected conversion and net revenue per episode (at most one purchase)."""
    q, contacted = _treated_probs(ep, arm, rm)
    survive = np.cumprod(np.hstack([np.ones((len(ep), 1)), 1 - q[:, :-1]]), axis=1)
    first = survive * q
    revenue = (first * ep.revenue).sum(axis=1)
    return {"conversion": first.sum(axis=1), "revenue": revenue,
            "cost": contacted * rm.cost, "net": revenue - contacted * rm.cost}


def sample_outcome(ep: Episodes, arm: str, rm: ResponseModel, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One random draw of what happens: did the lead buy, and the net revenue."""
    q, contacted = _treated_probs(ep, arm, rm)
    buys = rng.random(q.shape) < q
    bought = buys.any(axis=1)
    month = buys.argmax(axis=1)
    revenue = np.where(bought, ep.revenue[np.arange(len(ep)), month], 0.0)
    return {"bought": bought, "revenue": revenue, "net": revenue - contacted * rm.cost}


def arm_table(ep: Episodes, rm: ResponseModel) -> pd.DataFrame:
    """Expected results of each arm by segment: the ground truth a bandit should discover."""
    rows = []
    for arm in ARMS:
        out = expected_outcome(ep, arm, rm)
        df = pd.DataFrame({"segment": ep.lead.segment, **out})
        g = df.groupby("segment")
        for seg, s in g:
            rows.append({"segment": seg, "arm": arm, "leads": len(s),
                         "conversion": s.conversion.mean(), "revenue": s.revenue.mean(),
                         "cost": s.cost.mean(), "net": s.net.mean()})
    t = pd.DataFrame(rows)
    t["segment"] = pd.Categorical(t.segment, SEGMENTS, ordered=True)
    t["arm"] = pd.Categorical(t.arm, ARMS, ordered=True)
    t = t.sort_values(["segment", "arm"], ignore_index=True)
    t["best"] = t.groupby("segment", observed=True).net.transform("max") == t.net
    return t
