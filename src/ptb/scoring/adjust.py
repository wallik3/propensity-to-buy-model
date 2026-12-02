"""Time-series adjustment: rescale a product line's scores to the recent market level.

The customer model learns the average level of its training months. When the
market moves (the April 2025 investment drop, the year-end tax rush), it keeps
predicting the old level. Each method returns one factor per product line that
multiplies every customer's prediction, so it fixes the total without changing
the ranking within the line. It does change the ranking across lines.

Methods, all using only data known at the end of the scoring month T:

none        factor 1
recent_ae   actual / predicted revenue for the latest complete target window
            (customers scored at month T-3, revenue in months T-2..T)
ets         damped-trend exponential smoothing on monthly revenue, forecast for
            T+1..T+3, divided by the model's predicted total at T
seasonal    revenue in the same three months last year, scaled by year-over-year
            growth over the last three months, divided by the model's predicted
            total at T. Needs 14 months of history; falls back to recent_ae before that
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

METHODS = ("none", "recent_ae", "ets", "seasonal")
SEASONAL_MIN_MONTH = 14  # month index from which last year's months are all observed
FACTOR_BOUNDS = (1 / 3, 3.0)


def monthly_revenue(purchases: pd.DataFrame, months: pd.DatetimeIndex, line: str) -> np.ndarray:
    p = purchases[purchases.product_line == line]
    by_month = p.groupby(p.purchase_date.dt.to_period("M").dt.to_timestamp()).revenue.sum()
    return by_month.reindex(months, fill_value=0.0).to_numpy(dtype=float)


def ets_forecast(series: np.ndarray, horizon: int = 3) -> float:
    """Sum of a damped-trend exponential smoothing forecast over the next `horizon` months."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(series, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
    return float(np.clip(fit.forecast(horizon), 0, None).sum())


def trend_factor(method: str, *, revenue: np.ndarray, t: int, pred_total_now: float,
                 pred_total_lag3: float | None) -> float:
    """revenue: monthly revenue for the line, valid up to and including month t."""
    if method == "none":
        factor = 1.0
    elif method == "recent_ae":
        actual = revenue[t - 2:t + 1].sum()
        factor = actual / pred_total_lag3 if pred_total_lag3 else 1.0
    elif method == "ets":
        factor = ets_forecast(revenue[:t + 1]) / pred_total_now
    elif method == "seasonal":
        if t < SEASONAL_MIN_MONTH:
            return trend_factor("recent_ae", revenue=revenue, t=t, pred_total_now=pred_total_now,
                                pred_total_lag3=pred_total_lag3)
        last_year_ahead = revenue[t - 11:t - 8].sum()            # months T+1..T+3, a year earlier
        growth = revenue[t - 2:t + 1].sum() / max(revenue[t - 14:t - 11].sum(), 1e-9)
        factor = last_year_ahead * growth / pred_total_now
    else:
        raise ValueError(f"unknown method {method!r}")
    return float(np.clip(factor, *FACTOR_BOUNDS))
