"""Business assumptions shared by the package LP, the package bandit and the pipeline.

None of these come from the data, except the price response, which a price test
measures (ptb.pipeline.pricing). They are stated here once, and the notebooks show
how the answers move when they change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Economics:
    expense_ratio: float = 0.25       # commission and admin, as a share of premium
    policy_years: float = 3.0         # years a new policy is expected to stay on the books
    contact_cost: float = 100.0       # THB per offer (one telesales call)
    contact_lift: float = 0.4         # log-odds an offer adds to the buy chance (about 1.5x)
    max_loss_ratio: float = 0.65      # per segment and package: expected claims / premium at most this,
    min_loss_ratio: float = 0.45      # and at least this: each segment pays in line with its risk
                                      # (25% either side of the target, capped at 0.65)
    portfolio_loss_ratio: float = 0.60  # across all expected sales
    max_premium_share: float = 0.05   # premium at most 5% of the segment's annual income
    price_response: float = 1.0       # take-up log-odds lost per log of price: a guess until
                                      # a price test measures it
    loadings: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)  # prices the LP can set, x list
