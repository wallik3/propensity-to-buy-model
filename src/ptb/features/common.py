"""Shared helpers: month indexing and customer x month matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NO_EVENT = 99  # "months since" value when something has never happened


@dataclass(frozen=True)
class Calendar:
    """Months of the observation window and customer positions."""

    months: pd.DatetimeIndex
    customer_ids: np.ndarray

    @classmethod
    def from_customers(cls, customers: pd.DataFrame, start: str | pd.Timestamp, n_months: int) -> "Calendar":
        return cls(
            months=pd.date_range(pd.Timestamp(start), periods=n_months, freq="MS"),
            customer_ids=customers.customer_id.to_numpy(),
        )

    @property
    def n(self) -> int:
        return len(self.customer_ids)

    @property
    def m(self) -> int:
        return len(self.months)

    def month_end(self, t: int) -> pd.Timestamp:
        """Exclusive end of month t (the first day of the next month)."""
        return self.months[t] + pd.offsets.MonthBegin(1)

    def customer_index(self, ids: pd.Series) -> np.ndarray:
        idx = pd.Categorical(ids, categories=self.customer_ids).codes
        if (idx < 0).any():
            raise ValueError("unknown customer_id in input")
        return idx.astype(np.int64)

    def month_index(self, dates: pd.Series) -> np.ndarray:
        start = self.months[0]
        return ((dates.dt.year - start.year) * 12 + (dates.dt.month - start.month)).to_numpy()


def to_matrix(cidx: np.ndarray, midx: np.ndarray, values: np.ndarray | float, n: int, m: int) -> np.ndarray:
    """Sum values into an (n customers x m months) matrix. Rows outside the window are dropped."""
    keep = (midx >= 0) & (midx < m)
    weights = np.broadcast_to(np.asarray(values, dtype=float), cidx.shape)[keep]
    flat = cidx[keep] * m + midx[keep]
    return np.bincount(flat, weights=weights, minlength=n * m).reshape(n, m)


def rolling_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Trailing sum over the last w months, including the current one."""
    c = np.cumsum(a, axis=1)
    out = c.copy()
    out[:, w:] = c[:, w:] - c[:, :-w]
    return out


def rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean over the months available so far (at most w)."""
    denom = np.minimum(np.arange(1, a.shape[1] + 1), w)
    return rolling_sum(a, w) / denom


def rolling_count_positive(a: np.ndarray, w: int) -> np.ndarray:
    return rolling_sum((a > 0).astype(float), w)


def months_since(event: np.ndarray) -> np.ndarray:
    """For a boolean (n x m) event matrix, months since the latest event up to each month."""
    n, m = event.shape
    out = np.full((n, m), NO_EVENT, dtype=float)
    last = np.full(n, -10_000)
    for t in range(m):
        last = np.where(event[:, t], t, last)
        out[:, t] = np.where(last >= 0, t - last, NO_EVENT)
    return np.minimum(out, NO_EVENT)


def safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, dtype=float)), where=np.asarray(b) > 0)
