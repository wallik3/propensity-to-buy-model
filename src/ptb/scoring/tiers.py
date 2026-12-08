"""Turn the two scores into labels.

buy tier     high / medium / low by buy propensity: top 10%, next 20%, the rest
             of the customers without a policy that month
risk level   preferred / standard / substandard by pure premium on the reference
             plan (1M limit, no deductible, no OPD): bottom 40%, next 40%, top 20%
             of all customers that month. Underwriting terms, so the two labels
             never share words.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BUY_TIERS = ("high", "medium", "low")
BUY_TIER_CUTS = (0.10, 0.30)
RISK_LEVELS = ("preferred", "standard", "substandard")
RISK_CUTS = (0.40, 0.80)


def buy_tier(p_buy: np.ndarray) -> np.ndarray:
    rank = pd.Series(p_buy).rank(ascending=False, pct=True, method="first").to_numpy()
    return np.select([rank <= BUY_TIER_CUTS[0], rank <= BUY_TIER_CUTS[1]], ["high", "medium"], "low")


def risk_cut_points(pp_ref: np.ndarray) -> tuple[float, float]:
    return tuple(float(q) for q in np.quantile(pp_ref, RISK_CUTS))


def risk_level(pp_ref: np.ndarray, cuts: tuple[float, float]) -> np.ndarray:
    pp_ref = np.asarray(pp_ref)
    return np.select([pp_ref <= cuts[0], pp_ref <= cuts[1]], ["preferred", "standard"], "substandard")
