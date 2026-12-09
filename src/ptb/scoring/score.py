"""Month-end scoring: what the bank runs at the end of month T."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ptb.data.products import REFERENCE_PACKAGE
from ptb.features import FeatureSet
from ptb.scoring.backtest import month_index, seasonal_factor, train_mask
from ptb.scoring.buy import BuyModel
from ptb.scoring.claims import TARGETS, PurePremiumModel
from ptb.scoring.tiers import buy_tier, risk_cut_points, risk_level

DEFAULT_BUY_KIND = "logit"
DEFAULT_CLAIM_KIND = "tweedie"


def with_package(X: pd.DataFrame, limit: int, copay: float, opd: bool) -> pd.DataFrame:
    """Claim features with the package columns set to one plan, to price any customer on it."""
    X = X.copy()
    X["coverage_limit"], X["copay"], X["opd_rider"] = float(limit), float(copay), float(opd)
    return X


def fit_models(fs: FeatureSet, T: int, *, buy_kind: str = DEFAULT_BUY_KIND,
               claim_kind: str = DEFAULT_CLAIM_KIND, min_history: int = 6) -> tuple[BuyModel, PurePremiumModel]:
    """Train both models on everything known at the end of month T."""
    p = fs.panel
    _, t_idx = month_index(p)
    tr = train_mask(t_idx, T, min_history)
    br = fs.buy_rows.to_numpy() & tr
    cr = fs.claim_rows.to_numpy() & tr & (p.exposure_next3.fillna(0).to_numpy() > 0)
    buy = BuyModel(buy_kind).fit(p.loc[br, fs.buy_features], p.loc[br, "buy_next3"].to_numpy(),
                               p.loc[br, "month"])
    claims = PurePremiumModel(claim_kind).fit(p.loc[cr, fs.claim_features], p.loc[cr, TARGETS],
                                              p.loc[cr, "month"])
    return buy, claims


def score_month(fs: FeatureSet, T: int, *, buy_kind: str = DEFAULT_BUY_KIND,
                claim_kind: str = DEFAULT_CLAIM_KIND, models=None) -> pd.DataFrame:
    """Score every customer at month T.

    Columns: customer_id, month, holder, p_buy (seasonally corrected, see seasonal_factor)
    and buy_tier (customers without a policy),
    temperature and its trigger, pure premium per month on the reference plan (pp_ref),
    its inpatient and outpatient parts, and the risk level.
    """
    p = fs.panel
    months, t_idx = month_index(p)
    buy, claims = models or fit_models(fs, T, buy_kind=buy_kind, claim_kind=claim_kind)
    d = p.loc[t_idx == T].reset_index(drop=True)
    out = d[["customer_id", "month", "holder", "eligible_buy", "temperature", "temperature_trigger"]].copy()
    elig = d.eligible_buy.to_numpy()
    out["p_buy"] = np.nan
    factor = seasonal_factor(fs, buy, T)
    out.loc[elig, "p_buy"] = buy.predict(d.loc[elig, fs.buy_features]) * factor
    out["seasonal_factor"] = factor
    out["buy_tier"] = ""
    out.loc[elig, "buy_tier"] = buy_tier(out.loc[elig, "p_buy"].to_numpy())
    X_ref = with_package(d[fs.claim_features], *REFERENCE_PACKAGE)
    out["pp_ref"] = claims.predict(X_ref)
    if claim_kind in ("tweedie", "poisson", "freqsev"):
        out = out.join(claims.predict_parts(X_ref).add_prefix("pp_ref_").reset_index(drop=True))
    out["risk_level"] = risk_level(out.pp_ref.to_numpy(), risk_cut_points(out.pp_ref.to_numpy()))
    return out
