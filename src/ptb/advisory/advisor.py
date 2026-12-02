"""RM advisory: peer benchmark, coverage gap and three budget-fit bundles for one customer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.advisory.catalog import PRODUCT_NAMES
from ptb.advisory.optimize import Customer, Weights, solve
from ptb.advisory.peers import PeerModel
from ptb.features import FeatureSet

# name: (share of annual income to spend, priorities). Solved in this order and nested:
# each bundle keeps at least the life cover of the one before it.
BUNDLE_LEVELS = {
    "Essential": (0.05, Weights(savings=0.0, legacy=0.0)),          # protection, health if affordable
    "Balanced": (0.10, Weights(legacy=0.0)),                         # + health and savings
    "Comprehensive": (0.15, Weights(savings=0.5, legacy=0.25)),     # + legacy cover from age 45
}


def _thb(v: float) -> str:
    return f"{v / 1e6:.1f}M" if abs(v) >= 1e6 else f"{v / 1e3:.0f}k" if abs(v) >= 1e3 else f"{v:.0f}"


class Advisor:
    """Built once from the feature panel at month-end; advise() then answers per customer."""

    def __init__(self, fs: FeatureSet, month: pd.Timestamp | None = None, k: int = 8, seed: int = 0):
        panel = fs.panel
        self.month = pd.Timestamp(month) if month is not None else panel.month.max()
        rows = panel[panel.month == self.month].set_index("customer_id")
        if rows.empty:
            raise ValueError(f"no panel rows for {self.month:%Y-%m}")
        self.rows = rows
        self.peers = PeerModel(k, seed).fit(rows)
        self.bench = self.peers.benchmark(rows)
        self.saver_score = rows.self_transfer_amt_ratio_6m.rank(pct=True)

    def customer(self, customer_id: str) -> tuple[pd.Series, Customer]:
        r = self.rows.loc[customer_id]
        current = r.life_sa_inhouse + r.ext_cover_est
        return r, Customer(
            age=float(r.age), income_monthly=float(r.income_est),
            coverage_gap=float(max(0.0, r.coverage_need_est - current)),
            has_health=bool(r.has_health), saver_score=float(self.saver_score.loc[customer_id]),
        )

    def advise(self, customer_id: str, budget: float | None = None) -> dict:
        """Advice for one customer. `budget` (THB a year) adds a custom bundle at that budget."""
        r, c = self.customer(customer_id)
        b = self.bench.loc[customer_id]
        annual = c.income_monthly * 12
        current = float(r.life_sa_inhouse + r.ext_cover_est)
        bundles = []
        levels = dict(BUNDLE_LEVELS)
        if budget is not None:
            levels["Custom"] = (budget / annual, Weights())
        floor = 0.0
        for name, (share, w) in levels.items():
            # bundles are nested: each step up keeps at least the cover of the step below
            res = solve(c, budget=share * annual, w=w, min_cover=0.0 if name == "Custom" else floor)
            if not res.items and res.status != "optimal":   # nesting made it infeasible: drop it
                res = solve(c, budget=share * annual, w=w)
            if name != "Custom":
                floor = res.cover_exact
            bundles.append({
                "name": name, "budget": round(share * annual, 2), "annual_premium": res.premium,
                "monthly_premium": round(res.premium / 12, 2), "new_life_cover": res.new_life_cover,
                "gap_closed": round(res.gap_closed, 3), "status": res.status,
                "items": [{**i, "label": PRODUCT_NAMES[i["product"]]} for i in res.items],
            })
        return {
            "customer_id": customer_id,
            "as_of": f"{self.month:%Y-%m}",
            "profile": {"age": round(c.age, 1), "occupation": r.occupation, "income_monthly": round(c.income_monthly, 2),
                        "married": bool(r.married), "dependents": int(r.n_dependents), "has_mortgage": bool(r.has_mortgage)},
            "peers": {"group": int(b.group), "name": b.group_name, "size": int(b.group_size),
                      "cover_ratio": round(float(b.cover_ratio), 2), "peer_median_ratio": round(float(b.peer_median), 2),
                      "peer_p75_ratio": round(float(b.peer_p75), 2), "percentile": round(float(b.peer_percentile), 3)},
            "coverage": {"current": current, "inhouse": float(r.life_sa_inhouse), "elsewhere_est": float(r.ext_cover_est),
                         "need": float(r.coverage_need_est), "gap": c.coverage_gap, "has_health": c.has_health},
            "bundles": bundles,
            "talking_points": self._talking_points(r, c, b, current),
        }

    def _talking_points(self, r, c: Customer, b, current: float) -> list[str]:
        annual = c.income_monthly * 12
        pts = [f"Holds {b.cover_ratio:.1f}x annual income in life cover. People in the group "
               f"\"{b.group_name}\" hold a median {b.peer_median:.1f}x; this customer is at the "
               f"{b.peer_percentile * 100:.0f}th percentile."]
        if c.coverage_gap > 0:
            pts.append(f"Needs about {_thb(c.coverage_gap)} THB more life cover to replace income for the family"
                       + (" and clear the mortgage." if r.has_mortgage else "."))
        else:
            pts.append("Life cover already meets the estimated need.")
        if r.ext_cover_est > 0:
            pts.append(f"Pays premiums to another insurer: about {_thb(r.ext_cover_est)} THB of cover held elsewhere.")
        if not c.has_health:
            pts.append("No health plan on record.")
        if c.saver_score >= 0.7:
            pts.append("Saves regularly (top 30% for transfers to own accounts), so savings products fit.")
        if r.hot_lead:
            pts.append(f"Hot lead right now: {str(r.hot_lead_trigger).replace('_', ' ')} detected.")
        return pts
