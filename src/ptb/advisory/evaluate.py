"""Grade the advisor against what customers later did and the simulator's answer key."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ptb.advisory.advisor import Advisor


def peer_benchmark_check(adv: Advisor, bank) -> float:
    """Spearman correlation between peer percentile and the true coverage gap (expect negative)."""
    truth = bank.truth_monthly[bank.truth_monthly.month == adv.month].set_index("customer_id").coverage_gap
    return float(adv.bench.peer_percentile.corr(truth.loc[adv.bench.index], method="spearman"))


def recommendation_check(adv: Advisor, purchases: pd.DataFrame, months_ahead: int = 6,
                         level: str = "Balanced") -> dict:
    """For customers who bought insurance in the following months: did the bundle include what they bought,
    and does the recommended term cover track the term cover they bought?"""
    start = adv.month + pd.offsets.MonthBegin(1)
    end = start + pd.DateOffset(months=months_ahead)
    bought = purchases[(purchases.product_line == "insurance") & (purchases.purchase_date >= start)
                       & (purchases.purchase_date < end)].drop_duplicates("customer_id")
    hits, pairs, sizes = [], [], []
    for row in bought.itertuples():
        advice = adv.advise(row.customer_id)
        bundle = next(b for b in advice["bundles"] if b["name"] == level)
        products = {i["product"] for i in bundle["items"]}
        hits.append(row.product_type in products)
        sizes.append(len(products))
        term = next((i["sum_assured"] for i in bundle["items"] if i["product"] == "term_life"), 0.0)
        if row.product_type == "term_life":
            pairs.append((term, row.sum_assured))
    # baseline: a fixed bundle of the two most bought products
    top2 = set(bought.product_type.value_counts().index[:2])
    base = bought.product_type.isin(top2).mean()
    p = pd.DataFrame(pairs, columns=["recommended", "bought"])
    return {
        "buyers": len(bought), "hit_rate": float(np.mean(hits)), "avg_products": float(np.mean(sizes)),
        "baseline_hit_rate": float(base), "baseline_products": sorted(top2),
        "term_buyers": len(p), "term_sa_spearman": float(p.recommended.corr(p.bought, method="spearman")) if len(p) > 2 else np.nan,
    }


def latency(adv: Advisor, n: int = 300, seed: int = 0) -> dict:
    ids = np.random.default_rng(seed).choice(adv.rows.index.to_numpy(), size=min(n, len(adv.rows)), replace=False)
    times = []
    for cid in ids:
        t0 = time.perf_counter()
        adv.advise(cid)
        times.append(time.perf_counter() - t0)
    t = np.array(times) * 1000
    return {"n": len(t), "p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "max_ms": float(t.max())}


def budget_check(adv: Advisor, n: int = 500, seed: int = 0) -> dict:
    ids = np.random.default_rng(seed).choice(adv.rows.index.to_numpy(), size=min(n, len(adv.rows)), replace=False)
    over, closed = 0, {k: [] for k in ("Essential", "Balanced", "Comprehensive")}
    for cid in ids:
        a = adv.advise(cid)
        for b in a["bundles"]:
            over += b["annual_premium"] > b["budget"] + 1e-6
            if a["coverage"]["gap"] > 0:
                closed[b["name"]].append(b["gap_closed"])
    return {"over_budget": int(over), "median_gap_closed": {k: float(np.median(v)) for k, v in closed.items()}}
