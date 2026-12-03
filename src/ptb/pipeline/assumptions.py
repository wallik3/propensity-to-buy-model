"""Stated assumptions for actions the synthetic bank never recorded: ads, clicks, RM calls.

Contact response matches ptb.bandit.ResponseModel, so the bandit and the pipeline agree.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Assumptions:
    # engagement: chance a lead clicks an ad, rising with their true chance of buying in 3 months
    ctr_base: float = 0.01
    ctr_slope: float = 1.0
    ctr_max: float = 0.30
    # response, in log-odds of buying the offered product in that month
    ad_lift: float = 0.10          # an ad shown in the first month
    retarget_lift: float = 0.10    # a retargeting ad in the second month
    rm_lift: float = 0.20          # an RM call ...
    rm_timing: float = 0.80        # ... plus this times how in-market the customer is
    rm_fatigue: float = 0.50       # an RM call while not in market lowers the next 2 months
    fatigue_threshold: float = 0.30
    # costs, THB
    ad_cost: float = 5.0
    retarget_cost: float = 5.0
    rm_cost: float = 100.0
    # operations
    rm_capacity_per_branch: int = 12   # RM follow-ups per branch per month
    click_multiplier: float = 2.0      # how much a click raises the pipeline's estimate of a lead's value
