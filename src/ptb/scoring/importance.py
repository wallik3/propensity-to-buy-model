"""Which groups of features the buy model needs: out-of-time AUC lost without each group.

For every scoring month of the backtest, the logit is fitted on the same training rows
with all features, then once more without each group, and graded on that month's
prospects. A group's importance is the AUC the model loses without it, averaged over
the months. Dropping a group also drops whatever it shares with the others, so a group
that duplicates another loses little.

The ridge strength is chosen once per month on the full model (as in the backtest) and
kept for the refits, so the comparison changes only the features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ptb.features import FeatureSet
from ptb.scoring.backtest import BacktestConfig, month_index, scoring_months, train_mask
from ptb.scoring.buy import BuyModel

TRIGGERS = "Life-event triggers"
FEATURE_GROUPS: dict[str, list[str]] = {
    "Affordability": ["income_declared", "income_est", "premium_to_income", "ref_premium"],
    "Occupation": ["occupation"],
    "Age": ["age"],
    "Cover held elsewhere": ["ext_premium_annual_est", "ext_cover_flag"],
    "Family": ["married", "n_dependents"],
    "Medical spending": ["med_ipd_n_12m", "med_ipd_amt_12m", "med_opd_n_3m", "med_opd_n_12m", "med_opd_amt_12m"],
    TRIGGERS: [],   # every months_since_* (lapse aside) and *_last3m feature, filled in by feature_groups
    "Bank relationship": ["tenure_months", "has_payroll", "digital_active", "deposit_start", "self_transfer_rate_3m",
                          "self_transfer_rate_12m", "self_transfer_amt_ratio_6m", "spend_ratio_3m",
                          "net_inflow_ratio_3m", "loan_payment_3m", "income_cv_6m", "income_growth",
                          "has_mortgage", "mortgage_balance"],
    "Past policy": ["ever_held", "months_since_lapse"],
    "Region, branch, gender": ["region", "branch_id", "gender"],
}


def feature_groups(features) -> dict[str, list[str]]:
    """FEATURE_GROUPS restricted to `features`, with the trigger group filled in. Raises if
    a feature is in no group or in two."""
    features = list(features)
    trig = [f for f in features if (f.startswith("months_since_") and f != "months_since_lapse")
            or f.endswith("_last3m")]
    groups = {g: [f for f in (trig if g == TRIGGERS else cols) if f in features] for g, cols in FEATURE_GROUPS.items()}
    seen = [f for cols in groups.values() for f in cols]
    missing, twice = set(features) - set(seen), {f for f in seen if seen.count(f) > 1}
    if missing or twice:
        raise ValueError(f"features in no group: {sorted(missing)}; in two groups: {sorted(twice)}")
    return {g: cols for g, cols in groups.items() if cols}


def group_auc_loss(fs: FeatureSet, groups: dict[str, list[str]] | None = None,
                   cfg: BacktestConfig | None = None) -> pd.DataFrame:
    """Per scoring month: the full model's out-of-time AUC and the AUC lost without each
    group. Average the rows for the ranking. Takes about 2 minutes on the default bank."""
    cfg = cfg or BacktestConfig()
    feats = list(fs.buy_features)
    groups = groups or feature_groups(feats)
    p = fs.panel
    months, t_idx = month_index(p)
    rows = fs.buy_rows.to_numpy()
    out = []
    for T in scoring_months(p, cfg):
        tr = rows & train_mask(t_idx, T, cfg.min_history)
        te = rows & (t_idx == T)
        y_tr, y_te = p.loc[tr, "buy_next3"].to_numpy(), p.loc[te, "buy_next3"].to_numpy()
        full = BuyModel("logit").fit(p.loc[tr, feats], y_tr, p.loc[tr, "month"])
        auc = roc_auc_score(y_te, full.predict(p.loc[te, feats]))
        r = {"month": months[T], "C": full.C_, "full_auc": auc}
        for name, cols in groups.items():
            keep = [f for f in feats if f not in cols]
            m = BuyModel("logit", C=full.C_).fit(p.loc[tr, keep], y_tr)
            r[name] = auc - roc_auc_score(y_te, m.predict(p.loc[te, keep]))
        out.append(r)
    return pd.DataFrame(out)


def importance_ranking(loss: pd.DataFrame) -> pd.DataFrame:
    """Mean AUC lost per group over the months, with the number of months it lost any."""
    g = loss.drop(columns=["month", "C", "full_auc"])
    return pd.DataFrame({"auc_lost": g.mean(), "months_lost": (g > 0).sum()}).sort_values("auc_lost", ascending=False)
