"""Month-end lead scores: what the bank would run at the end of month T."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.features import FeatureSet
from ptb.scoring.backtest import LINES, fit_and_score

DEFAULT_METHOD = "seasonal"
DEFAULT_SHRINK = 0.5


def score_month(fs: FeatureSet, purchases: pd.DataFrame, T: int, *, kind: str = "glm",
                method: str = DEFAULT_METHOD, shrink: float = DEFAULT_SHRINK) -> pd.DataFrame:
    """Expected revenue over the next 3 months for every customer, from data known at the end of T.

    Columns: customer_id, month, exp_rev_insurance, exp_rev_investment, exp_rev_total,
    best_product, rank (1 = highest total), decile (1 = top 10%), trend factors, and the
    hot-lead flags from the feature panel.
    """
    scored = fit_and_score(fs, purchases, T, kind=kind, methods=(method,), shrink=shrink)
    month = np.sort(fs.panel.month.unique())[T]
    out = pd.DataFrame({"customer_id": scored[LINES[0]]["customer_id"], "month": month})
    for line in LINES:
        s = scored[line]
        out[f"exp_rev_{line}"] = s["raw"] * s["factors"][method]
        out[f"trend_factor_{line}"] = s["factors"][method]
    out["exp_rev_total"] = out.exp_rev_insurance + out.exp_rev_investment
    out["best_product"] = np.where(out.exp_rev_investment > out.exp_rev_insurance, "investment", "insurance")
    out["rank"] = out.exp_rev_total.rank(ascending=False, method="first").astype(int)
    out["decile"] = np.ceil(out["rank"] / len(out) * 10).astype(int)
    hot = fs.panel.loc[fs.panel.month == month,
                       ["customer_id", "hot_lead", "hot_lead_trigger", "hot_lead_product"]]
    return out.merge(hot, on="customer_id", how="left").sort_values("rank", ignore_index=True)
