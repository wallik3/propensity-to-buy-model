"""Trigger detection from raw transactions.

Each detector only looks at data up to the month it reports in, so its output
can be used as an as-of feature. Detectors:

bonus         a payroll or business credit far above the customer's usual
              monthly income from that source
salary_raise  base payroll steps up and stays up the next month; reported
              one month after it starts (the confirmation month)
job_change    payroll starts arriving from a different employer
medical_bill  a hospital card payment of at least 5,000 THB

Marriage and a new child leave no trace in transactions, so they are not
detected. Banks miss them too.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ptb.features.common import Calendar, to_matrix

TRIGGER_TYPES = ("bonus", "salary_raise", "job_change", "medical_bill")
UNDETECTABLE = ("marriage", "new_child")

BONUS_MULTIPLE = 1.5     # credit > 1.5x usual monthly income from that source
RAISE_THRESHOLD = 1.05   # base payroll > 105% of the recent median, two months running
RAISE_LOOKBACK = 6       # months of payroll used as the reference
MEDICAL_MIN_AMOUNT = 5_000
INCOME_WINDOW = 6        # months of history for the usual-income reference


def _nanmedian(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=1)


def _reference(base: np.ndarray, t: int, window: int, fallback: np.ndarray) -> np.ndarray:
    """Median of positive monthly values in the `window` months before t, else the fallback."""
    if t == 0:
        return fallback.astype(float)
    hist = base[:, max(0, t - window):t]
    ref = _nanmedian(np.where(hist > 0, hist, np.nan))
    return np.where(np.isnan(ref), fallback, ref)


def detect_income_spikes(
    cidx: np.ndarray, midx: np.ndarray, amount: np.ndarray, n: int, m: int,
    fallback: np.ndarray, multiple: float = BONUS_MULTIPLE, window: int = INCOME_WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flag credits far above the customer's usual monthly total from one income source.

    Returns (flag per row, reference per row, base monthly matrix of unflagged credits).
    """
    flag = np.zeros(len(amount), dtype=bool)
    ref_row = np.zeros(len(amount))
    base = np.zeros((n, m))
    order = np.argsort(midx, kind="stable")
    bounds = np.searchsorted(midx[order], np.arange(m + 1))
    for t in range(m):
        rows = order[bounds[t]:bounds[t + 1]]
        ref = _reference(base, t, window, fallback)
        r = ref[cidx[rows]]
        f = amount[rows] > multiple * r
        flag[rows], ref_row[rows] = f, r
        keep = rows[~f]
        base[:, t] = np.bincount(cidx[keep], weights=amount[keep], minlength=n)
    return flag, ref_row, base


def detect_raises(
    base_payroll: np.ndarray, fallback: np.ndarray,
    threshold: float = RAISE_THRESHOLD, lookback: int = RAISE_LOOKBACK,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (event matrix by start month, ratio matrix). A raise starting in month t is
    confirmed, and therefore reported, in month t + 1."""
    n, m = base_payroll.shape
    event = np.zeros((n, m), dtype=bool)
    ratio = np.zeros((n, m))
    last = np.full(n, -100)
    for t in range(m - 1):
        ref = _reference(base_payroll, t, lookback, fallback)
        cur, nxt = base_payroll[:, t], base_payroll[:, t + 1]
        up = (cur > 0) & (nxt > 0) & (cur > threshold * ref) & (nxt > threshold * ref)
        up &= (t - last) > lookback
        event[:, t] = up
        ratio[:, t] = np.where(up, cur / np.where(ref > 0, ref, 1), 0)
        last = np.where(up, t, last)
    return event, ratio


def detect_employer_change(cidx: np.ndarray, midx: np.ndarray, employer: np.ndarray,
                           n: int, m: int) -> np.ndarray:
    """True in month t when payroll comes from an employer other than last month's."""
    codes = pd.Categorical(employer).codes.astype(float)
    last = np.full((n, m), np.nan)
    last[cidx, midx] = codes  # one employer per customer-month
    prev = np.full(n, np.nan)
    out = np.zeros((n, m), dtype=bool)
    for t in range(m):
        cur = last[:, t]
        out[:, t] = ~np.isnan(cur) & ~np.isnan(prev) & (cur != prev)
        prev = np.where(np.isnan(cur), prev, cur)
    return out


def detect_triggers(customers: pd.DataFrame, transactions: pd.DataFrame, cal: Calendar) -> dict:
    """Run all detectors. Returns a dict with:

    events      DataFrame: customer_id, trigger_type, event_month, detected_month, amount, ratio
    detected    {type: bool (n x m) matrix, True in the month the trigger is reported}
    amount      {type: (n x m) matrix of trigger amounts in the reported month}
    base_payroll, base_business   monthly income matrices with bonuses removed
    """
    n, m = cal.n, cal.m
    tx = transactions
    cidx = cal.customer_index(tx.customer_id)
    midx = cal.month_index(tx.txn_date)
    amt = tx.amount.to_numpy(dtype=float)
    code = tx.txn_code.astype(str).to_numpy()
    cpt = tx.counterparty_type.astype(str).to_numpy()
    in_window = (midx >= 0) & (midx < m)
    declared = customers.income_monthly.to_numpy(dtype=float)

    events: list[pd.DataFrame] = []
    detected = {k: np.zeros((n, m), dtype=bool) for k in TRIGGER_TYPES}
    amount = {k: np.zeros((n, m)) for k in TRIGGER_TYPES}

    bases = {}
    for name, mask in (
        ("payroll", in_window & (code == "PAYROLL")),
        ("business", in_window & (code == "TRANSFER_IN") & (cpt == "business")),
    ):
        c, t, a = cidx[mask], midx[mask], amt[mask]
        flag, ref, base = detect_income_spikes(c, t, a, n, m, fallback=declared)
        bases[name] = base
        detected["bonus"] |= to_matrix(c[flag], t[flag], 1.0, n, m) > 0
        amount["bonus"] += to_matrix(c[flag], t[flag], a[flag], n, m)
        events.append(pd.DataFrame({
            "customer_idx": c[flag], "trigger_type": "bonus", "event_t": t[flag],
            "detected_t": t[flag], "amount": a[flag], "ratio": a[flag] / ref[flag],
        }))

    raise_event, raise_ratio = detect_raises(bases["payroll"], fallback=declared)
    c, t = np.nonzero(raise_event)
    detected["salary_raise"][c, t + 1] = True
    amount["salary_raise"][c, t + 1] = bases["payroll"][c, t]
    events.append(pd.DataFrame({
        "customer_idx": c, "trigger_type": "salary_raise", "event_t": t, "detected_t": t + 1,
        "amount": bases["payroll"][c, t], "ratio": raise_ratio[c, t],
    }))

    pay = in_window & (code == "PAYROLL")
    change = detect_employer_change(cidx[pay], midx[pay], tx.counterparty_name.astype(str).to_numpy()[pay], n, m)
    detected["job_change"] = change
    c, t = np.nonzero(change)
    amount["job_change"][c, t] = bases["payroll"][c, t]
    events.append(pd.DataFrame({
        "customer_idx": c, "trigger_type": "job_change", "event_t": t, "detected_t": t,
        "amount": bases["payroll"][c, t], "ratio": np.nan,
    }))

    hosp = in_window & (cpt == "hospital")
    hosp_amt = to_matrix(cidx[hosp], midx[hosp], amt[hosp], n, m)
    detected["medical_bill"] = hosp_amt >= MEDICAL_MIN_AMOUNT
    amount["medical_bill"] = np.where(detected["medical_bill"], hosp_amt, 0.0)
    c, t = np.nonzero(detected["medical_bill"])
    events.append(pd.DataFrame({
        "customer_idx": c, "trigger_type": "medical_bill", "event_t": t, "detected_t": t,
        "amount": hosp_amt[c, t], "ratio": np.nan,
    }))

    ev = pd.concat(events, ignore_index=True)
    ev = ev.assign(
        customer_id=cal.customer_ids[ev.customer_idx.to_numpy()],
        event_month=cal.months[ev.event_t.to_numpy()],
        detected_month=cal.months[ev.detected_t.to_numpy()],
        amount=ev.amount.round(2),
        ratio=ev.ratio.round(3),
    )[["customer_id", "trigger_type", "event_month", "detected_month", "amount", "ratio"]]
    ev = ev.sort_values(["detected_month", "customer_id", "trigger_type"], ignore_index=True)

    return {
        "events": ev, "detected": detected, "amount": amount,
        "base_payroll": bases["payroll"], "base_business": bases["business"],
    }


def evaluate_triggers(events: pd.DataFrame, life_events: pd.DataFrame) -> pd.DataFrame:
    """Compare detected triggers with the true life events, matched by customer, type and month.

    Uses the answer key, so call it only for grading. A medical bill in the answer key is
    a hospital stay paid by an uninsured customer; policyholders paying a deductible also
    leave hospital payments, which count against precision here.
    """
    truth = life_events.assign(event_month=life_events.event_date.dt.to_period("M").dt.to_timestamp())
    rows = []
    for typ in TRIGGER_TYPES:
        true_keys = set(zip(truth.loc[truth.event_type == typ, "customer_id"],
                            truth.loc[truth.event_type == typ, "event_month"]))
        det = events[events.trigger_type == typ]
        det_keys = set(zip(det.customer_id, det.event_month))
        hits = len(true_keys & det_keys)
        delay = ((det.detected_month.dt.year - det.event_month.dt.year) * 12
                 + det.detected_month.dt.month - det.event_month.dt.month)
        rows.append({
            "trigger_type": typ, "true_events": len(true_keys), "detected": len(det_keys),
            "matched": hits,
            "precision": hits / len(det_keys) if det_keys else np.nan,
            "recall": hits / len(true_keys) if true_keys else np.nan,
            "delay_months": float(delay.mean()) if len(delay) else np.nan,
        })
    for typ in UNDETECTABLE:
        rows.append({
            "trigger_type": typ, "true_events": int((truth.event_type == typ).sum()),
            "detected": 0, "matched": 0, "precision": np.nan, "recall": 0.0, "delay_months": np.nan,
        })
    return pd.DataFrame(rows)
