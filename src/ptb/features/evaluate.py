"""Grade the feature layer against the simulator's answer key.

This module reads ground-truth tables. Use it to check features, never to build them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.features.panel import FeatureSet
from ptb.features.triggers import TRIGGER_TYPES, evaluate_triggers


def _rows(fs: FeatureSet, which: str) -> pd.DataFrame:
    p = fs.panel
    sel = p.target_complete & (p.history_months >= 6)
    sel &= p.eligible_buy if which == "buy" else p.holder & (p.exposure_next3 > 0)
    return p[sel]


def trigger_lift(fs: FeatureSet, max_since: int = 3) -> pd.DataFrame:
    """Buy rate in the next 3 months by months since each trigger was reported, as a
    multiple of the overall rate (customers without a policy)."""
    p = _rows(fs, "buy")
    base = p.buy_next3.mean()
    rows = []
    for typ in TRIGGER_TYPES:
        row = {"trigger": typ}
        for k in range(max_since + 1):
            sel = p[f"months_since_{typ}"] == k
            row[f"since_{k}"] = p.loc[sel, "buy_next3"].mean() / base
            row[f"n_{k}"] = int(sel.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def temperature_table(fs: FeatureSet) -> pd.DataFrame:
    p = _rows(fs, "buy")
    t = p.groupby("temperature").agg(rows=("buy_next3", "size"), buy_rate=("buy_next3", "mean"))
    t["lift"] = t.buy_rate / p.buy_next3.mean()
    return t.reindex(["hot", "warm", "cold"]).reset_index()


def health_signal(fs: FeatureSet, bank) -> pd.DataFrame:
    """Do medical-activity features track hidden health risk? Spearman, latest month."""
    last = fs.panel[fs.panel.month == fs.panel.month.max()].set_index("customer_id")
    h = bank.customer_latent.set_index("customer_id").loc[last.index, "health_risk"]
    cols = ["med_ipd_n_12m", "med_ipd_amt_12m", "med_opd_n_12m", "med_opd_amt_12m"]
    return pd.DataFrame([{"feature": c, "spearman_vs_health_risk": last[c].corr(h, method="spearman")}
                         for c in cols])


def adverse_selection(fs: FeatureSet, bank) -> dict:
    """Average hidden health risk: everyone, policyholders, and new buyers."""
    lat = bank.customer_latent.set_index("customer_id").health_risk
    return {
        "all_customers": float(lat.mean()),
        "policyholders_at_start": float(lat.loc[bank.holdings.loc[bank.holdings.source == "initial",
                                                                    "customer_id"]].mean()),
        "new_buyers": float(lat.loc[bank.purchases.customer_id].mean()),
    }


def feature_power(fs: FeatureSet, top: int = 12) -> pd.DataFrame:
    """Rank buy features by AUC on "bought in the next 3 months"; 0.5 means no signal.
    Direction-free: a feature that lowers the odds scores 1 - AUC, shown with a minus sign."""
    p = _rows(fs, "buy")
    y = p.buy_next3.astype(bool).to_numpy()
    n_pos, n_neg = y.sum(), (~y).sum()
    rows = []
    for c in fs.buy_features:
        if p[c].dtype.kind not in "fbi":
            continue
        r = p[c].rank().to_numpy()
        auc = (r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        rows.append({"feature": c, "auc": max(auc, 1 - auc), "direction": "+" if auc >= 0.5 else "-"})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).head(top).reset_index(drop=True)


def feature_report(fs: FeatureSet, bank) -> dict:
    return {
        "triggers": evaluate_triggers(fs.triggers, bank.life_events),
        "trigger_lift": trigger_lift(fs),
        "temperature": temperature_table(fs),
        "health_signal": health_signal(fs, bank),
        "adverse_selection": adverse_selection(fs, bank),
        "top_features": feature_power(fs),
    }
