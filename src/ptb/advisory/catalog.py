"""Product catalog: what the bank's partner insurer sells and what it costs.

Prices match the simulator's (ptb.data.generator), as a bank would know its
partner's price list. Eligibility limits are typical underwriting rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptb.data.generator import (ENDOWMENT_PREMIUM_RATE, HEALTH_TIERS, health_premium,
                                term_premium_rate, whole_life_premium_rate)

LIFE_PRODUCTS = ("term_life", "whole_life", "endowment")
PRODUCT_NAMES = {
    "term_life": "Term life", "whole_life": "Whole life", "endowment": "Endowment (savings)",
    "health": "Health",
}


@dataclass(frozen=True)
class Limits:
    term_max_age: float = 60
    endowment_max_age: float = 60
    whole_life_max_age: float = 70
    term_max_income_multiple: float = 20   # sum assured cap, in years of income
    whole_life_max_income_multiple: float = 2   # legacy cover cap, in years of income
    min_sum_assured: float = 100_000       # smaller amounts are dropped from a bundle


def life_rates(age: float) -> dict[str, float]:
    """Annual premium per 1 THB of sum assured."""
    return {
        "term_life": float(term_premium_rate(age)),
        "whole_life": float(whole_life_premium_rate(age)),
        "endowment": ENDOWMENT_PREMIUM_RATE,
    }


def health_plans(age: float) -> list[tuple[float, float]]:
    """(annual limit, annual premium) for each health tier."""
    return [(float(t), float(health_premium(age, t))) for t in HEALTH_TIERS]


def suitable_health_tier(income_monthly: float) -> float:
    """The tier a customer of this income usually buys (the simulator's rule)."""
    return float(HEALTH_TIERS[int(np.clip(np.searchsorted([30_000, 60_000, 120_000], income_monthly), 0, 3))])
