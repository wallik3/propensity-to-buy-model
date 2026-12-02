"""Grade the feature layer against the simulator's answer key.

This module reads ground-truth tables. Use it to check features, never to build them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.features.hot_leads import HOT_RULES
from ptb.features.panel import FeatureSet
from ptb.features.triggers import TRIGGER_TYPES, evaluate_triggers


def latent_recovery(fs: FeatureSet, bank) -> pd.DataFrame:
    """Do behaviour features track the hidden traits they are meant to proxy?"""
    last = fs.panel[fs.panel.month == fs.panel.month.max()].set_index("customer_id")
    lat = bank.customer_latent.set_index("customer_id").loc[last.index]
    pairs = [
        ("self_transfer_rate_12m", "savings_propensity"),
        ("self_transfer_amt_ratio_6m", "savings_propensity"),
        ("invest_rate_12m", "risk_appetite"),
        ("invest_active_share_12m", "risk_appetite"),
        ("ext_cover_est", "external_life_sum_assured"),
    ]
    return pd.DataFrame([
        {"feature": f, "hidden_trait": h, "spearman": last[f].corr(lat[h], method="spearman")}
        for f, h in pairs
    ])


def external_cover_detection(fs: FeatureSet, bank) -> dict:
    last = fs.panel[fs.panel.month == fs.panel.month.max()].set_index("customer_id")
    truth = bank.customer_latent.set_index("customer_id").loc[last.index, "external_life_sum_assured"] > 0
    flag = last.ext_cover_flag > 0
    tp = (flag & truth).sum()
    return {"precision": tp / max(flag.sum(), 1), "recall": tp / max(truth.sum(), 1),
            "true_holders": int(truth.sum()), "flagged": int(flag.sum())}


def gap_recovery(fs: FeatureSet, bank) -> float:
    """Spearman correlation between the estimated and the true coverage gap, all customer-months."""
    truth = bank.truth_monthly.set_index(["customer_id", "month"]).coverage_gap
    est = fs.panel.set_index(["customer_id", "month"]).coverage_gap_est
    return float(est.corr(truth.loc[est.index], method="spearman"))


def target_association(fs: FeatureSet, top: int = 15) -> pd.DataFrame:
    """Rank features by how well they order customers on next-3-month revenue, per product line.

    Uses AUC for "bought in the next 3 months", computed from ranks; 0.5 means no signal.
    Direction-free: features that lower the odds score as 1 - AUC with sign shown.
    """
    p = fs.panel[fs.panel.target_complete & (fs.panel.history_months >= 6)]
    numeric = [c for c in fs.feature_columns if p[c].dtype.kind in "fb"]
    rows = []
    for line in ("insurance", "investment"):
        y = p[f"buy_{line}_next3"].astype(bool).to_numpy()
        n_pos, n_neg = y.sum(), (~y).sum()
        for c in numeric:
            r = p[c].rank().to_numpy()
            auc = (r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
            rows.append({"target": line, "feature": c, "auc": auc, "strength": abs(auc - 0.5)})
    df = pd.DataFrame(rows)
    return (df.sort_values(["target", "strength"], ascending=[True, False])
              .groupby("target").head(top).drop(columns="strength").reset_index(drop=True))


def trigger_lift(fs: FeatureSet) -> pd.DataFrame:
    """Share buying in the next 3 months, with and without a trigger in the last 3 months."""
    p = fs.panel[fs.panel.target_complete]
    rows = []
    for typ in TRIGGER_TYPES:
        flag = p[f"{typ}_last3m"] > 0
        for line in ("insurance", "investment"):
            y = p[f"buy_{line}_next3"].astype(float)
            with_t, without = y[flag].mean(), y[~flag].mean()
            rows.append({"trigger": typ, "target": line, "months_flagged": int(flag.sum()),
                         "rate_with": with_t, "rate_without": without, "lift": with_t / without})
    return pd.DataFrame(rows)


def hot_lead_performance(fs: FeatureSet, purchases: pd.DataFrame) -> pd.DataFrame:
    """For each trigger, the share of new hot leads who buy the offered product while hot,
    against the rate for customers who are not hot over a window of the same length."""
    p = fs.panel
    months = np.sort(p.month.unique())
    m = len(months)
    ids = p.customer_id.unique()
    cidx = pd.Categorical(purchases.customer_id, categories=ids).codes
    midx = np.searchsorted(months, purchases.purchase_date.dt.to_period("M").dt.to_timestamp().to_numpy())
    hot = p.hot_lead.to_numpy().reshape(len(ids), m)
    new = p.hot_lead_new.to_numpy().reshape(len(ids), m)
    trig = p.hot_lead_trigger.to_numpy().reshape(len(ids), m)
    rows = []
    for typ, (window, product) in HOT_RULES.items():
        sel = (purchases.product_line == product).to_numpy()
        buy = np.zeros((len(ids), m), dtype=bool)
        buy[cidx[sel], midx[sel]] = True
        # bought at any point in [t, t + window), for every start month that has a full window
        ahead = np.zeros((len(ids), m - window + 1), dtype=bool)
        for k in range(window):
            ahead |= buy[:, k:m - window + 1 + k]
        lead = (new & (trig == typ))[:, :ahead.shape[1]]
        cold = ~hot[:, :ahead.shape[1]]
        rate, base = ahead[lead].mean(), ahead[cold].mean()
        rows.append({"trigger": typ, "product": product, "window_months": window,
                     "new_hot_leads": int(lead.sum()), "conversion": rate,
                     "baseline": base, "lift": rate / base})
    return pd.DataFrame(rows)


def feature_report(fs: FeatureSet, bank) -> dict:
    return {
        "triggers": evaluate_triggers(fs.triggers, bank.life_events),
        "latent": latent_recovery(fs, bank),
        "external_cover": external_cover_detection(fs, bank),
        "gap_spearman": gap_recovery(fs, bank),
        "trigger_lift": trigger_lift(fs),
        "hot_leads": hot_lead_performance(fs, bank.purchases),
        "top_features": target_association(fs),
    }
