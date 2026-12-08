"""Customer x month feature table for the two scoring models.

One row per customer per month. Every feature uses only data up to the end of
that month, and the targets cover the following three months, so a model
trained on it never sees the future. Inputs are the observable tables only;
the answer-key tables are never read here.

Two targets live in the same table, on different rows:

buy model           rows where the customer holds no policy at month end
                    (eligible_buy); target: bought a policy in the next 3 months
pure premium model  rows where the customer holds a policy (holder); target:
                    claims paid in the next 3 months, with the months of cover
                    in that window as exposure
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptb.data.products import REFERENCE_PACKAGE, tariff
from ptb.features.common import (
    NO_EVENT, Calendar, months_since, rolling_count_positive, rolling_mean, rolling_sum,
    safe_div, to_matrix,
)
from ptb.features.temperature import temperature_columns
from ptb.features.triggers import INCOME_WINDOW, TRIGGER_TYPES, detect_triggers

TARGET_HORIZON = 3  # months ahead

CATEGORICAL_COLUMNS = ["occupation", "region", "branch_id", "gender"]
# Kept for filtering, not for modelling: history_months grows with calendar time.
META_COLUMNS = ["history_months", "holder", "eligible_buy"]
TEMPERATURE_COLUMNS = ["temperature", "temperature_trigger"]
TARGET_COLUMNS = [
    "buy_next3", "exposure_next3", "claim_count_next3", "claim_paid_next3",
    "ipd_count_next3", "ipd_paid_next3", "opd_count_next3", "opd_paid_next3", "target_complete",
]

MEDICAL_FEATURES = ["med_ipd_n_12m", "med_ipd_amt_12m", "med_opd_n_3m", "med_opd_n_12m", "med_opd_amt_12m"]
PACKAGE_FEATURES = ["coverage_limit", "deductible", "opd_rider"]

BUY_FEATURES = [
    "age", "tenure_months", "digital_active", "married", "n_dependents", "has_mortgage",
    "mortgage_balance", "income_declared", "deposit_start", "income_est", "income_cv_6m",
    "income_growth", "has_payroll", "self_transfer_rate_3m", "self_transfer_rate_12m",
    "self_transfer_amt_ratio_6m", "ext_premium_annual_est", "ext_cover_flag", "spend_ratio_3m",
    "net_inflow_ratio_3m", "loan_payment_3m", *MEDICAL_FEATURES, "ref_premium", "premium_to_income",
    "ever_held", "months_since_lapse",
    *[f"months_since_{t}" for t in TRIGGER_TYPES], *[f"{t}_last3m" for t in TRIGGER_TYPES],
    "bonus_ratio_last3m", "medical_bill_amt_last3m",
    "occupation", "region", "branch_id", "gender",
]
CLAIM_FEATURES = [
    "age", "n_dependents", "married", "income_est", *MEDICAL_FEATURES, *PACKAGE_FEATURES,
    "occupation", "region", "gender",
]


@dataclass
class FeatureSet:
    panel: pd.DataFrame
    triggers: pd.DataFrame
    ipd_bills: pd.DataFrame  # inpatient claims: month, billed amount, policy deductible and limit

    buy_features = BUY_FEATURES
    claim_features = CLAIM_FEATURES

    @property
    def buy_rows(self) -> pd.Series:
        return self.panel.eligible_buy.astype(bool)

    @property
    def claim_rows(self) -> pd.Series:
        return self.panel.holder.astype(bool)


def _transaction_matrices(tx: pd.DataFrame, cal: Calendar) -> dict[str, np.ndarray]:
    n, m = cal.n, cal.m
    cidx = cal.customer_index(tx.customer_id)
    midx = cal.month_index(tx.txn_date)
    amt = tx.amount.to_numpy(dtype=float)
    code = tx.txn_code.astype(str).to_numpy()
    cpt = tx.counterparty_type.astype(str).to_numpy()
    out_ = tx.direction.astype(str).to_numpy() == "out"

    masks = {
        "pension": (cpt == "government") & ~out_,
        "self_out": (cpt == "own_account") & out_,
        "ext_premium": (cpt == "insurer") & out_,
        "card": (code == "CARD") & (cpt == "merchant"),
        "hospital": cpt == "hospital",
        "clinic": cpt == "clinic",
        "bill": code == "BILL_PAY",
        "loan": cpt == "lender",
        "total_in": ~out_,
        "total_out": out_,
    }
    mats = {}
    for name, mask in masks.items():
        mats[f"{name}_amt"] = to_matrix(cidx[mask], midx[mask], amt[mask], n, m)
        mats[f"{name}_n"] = to_matrix(cidx[mask], midx[mask], 1.0, n, m)
    return mats


def _rolling_median_positive(a: np.ndarray, w: int, fallback: np.ndarray) -> np.ndarray:
    n, m = a.shape
    out = np.zeros((n, m))
    for t in range(m):
        win = a[:, max(0, t - w + 1):t + 1]
        win = np.where(win > 0, win, np.nan)
        cnt = (~np.isnan(win)).sum(axis=1)
        med = np.nanmedian(np.where(cnt[:, None] > 0, win, 0.0), axis=1)
        out[:, t] = np.where(cnt > 0, med, fallback)
    return out


def _rolling_cv(a: np.ndarray, w: int) -> np.ndarray:
    n, m = a.shape
    out = np.zeros((n, m))
    for t in range(m):
        win = a[:, max(0, t - w + 1):t + 1]
        out[:, t] = safe_div(win.std(axis=1), win.mean(axis=1))
    return out


def _policy_matrices(holdings: pd.DataFrame, cal: Calendar) -> dict[str, np.ndarray]:
    """Policy state at each month end. A policy bought in month s covers months s+1..e,
    where e is the month it lapsed (open-ended if it is still in force)."""
    n, m = cal.n, cal.m
    h = holdings
    cidx = cal.customer_index(h.customer_id)
    s = cal.month_index(h.start_date)
    e = np.where(h.end_date.notna(), cal.month_index(h.end_date.fillna(cal.months[0])), 10 ** 6)
    keys = ["holder", "coverage_limit", "deductible", "opd_rider", "annual_premium", "end_month",
            "ever_held", "months_since_lapse"]
    out = {k: np.zeros((n, m)) for k in keys}
    out["months_since_lapse"][:] = NO_EVENT
    lim = h.coverage_limit.to_numpy(dtype=float)
    ded = h.deductible.to_numpy(dtype=float)
    opd = h.opd_rider.to_numpy(dtype=float)
    prem = h.annual_premium.to_numpy(dtype=float)
    for t in range(m):
        act = (s <= t) & (e > t)
        c = cidx[act]
        out["holder"][c, t] = 1
        out["coverage_limit"][c, t] = lim[act]
        out["deductible"][c, t] = ded[act]
        out["opd_rider"][c, t] = opd[act]
        out["annual_premium"][c, t] = prem[act]
        out["end_month"][c, t] = e[act]
        out["ever_held"][cidx[s <= t], t] = 1
        ended = e <= t
        last = np.full(n, -np.inf)
        np.maximum.at(last, cidx[ended], e[ended])
        out["months_since_lapse"][:, t] = np.minimum(t - last, NO_EVENT)
    return out


def build_features(
    customers: pd.DataFrame, holdings: pd.DataFrame, purchases: pd.DataFrame, claims: pd.DataFrame,
    transactions: pd.DataFrame, start: str | pd.Timestamp, n_months: int,
) -> FeatureSet:
    cal = Calendar.from_customers(customers, start, n_months)
    n, m = cal.n, cal.m
    t_idx = np.arange(m)[None, :]
    col = lambda s: np.broadcast_to(np.asarray(s)[:, None], (n, m))  # noqa: E731

    declared = customers.income_monthly.to_numpy(dtype=float)
    trig = detect_triggers(customers, transactions, cal)
    tx = _transaction_matrices(transactions, cal)
    pol = _policy_matrices(holdings, cal)

    ccidx = cal.customer_index(claims.customer_id)
    cmidx = cal.month_index(claims.claim_date)
    ipd = (claims.claim_type == "IPD").to_numpy()
    paid = claims.paid_amount.to_numpy(dtype=float)
    billed = claims.billed_amount.to_numpy(dtype=float)
    ipd_n = to_matrix(ccidx[ipd], cmidx[ipd], 1.0, n, m)
    ipd_billed = to_matrix(ccidx[ipd], cmidx[ipd], billed[ipd], n, m)
    opd_n = to_matrix(ccidx[~ipd], cmidx[~ipd], 1.0, n, m)
    opd_billed = to_matrix(ccidx[~ipd], cmidx[~ipd], billed[~ipd], n, m)
    ipd_paid = to_matrix(ccidx[ipd], cmidx[ipd], paid[ipd], n, m)
    opd_paid = to_matrix(ccidx[~ipd], cmidx[~ipd], paid[~ipd], n, m)

    # income
    core = trig["base_payroll"] + trig["base_business"] + tx["pension_amt"]
    income = _rolling_median_positive(core, INCOME_WINDOW, declared)
    age = col(customers.age.to_numpy(dtype=float)) + t_idx / 12

    f: dict[str, np.ndarray] = {
        "age": age,
        "tenure_months": col(customers.tenure_months.to_numpy(dtype=float)) + t_idx,
        "digital_active": col(customers.digital_active.to_numpy(dtype=float)),
        "married": col((customers.marital_status == "married").to_numpy(dtype=float)),
        "n_dependents": col(customers.n_dependents.to_numpy(dtype=float)),
        "has_mortgage": col(customers.has_mortgage.to_numpy(dtype=float)),
        "mortgage_balance": col(customers.mortgage_balance.to_numpy(dtype=float)),
        "income_declared": col(declared),
        "deposit_start": col(customers.deposit_balance.to_numpy(dtype=float)),
        "history_months": np.broadcast_to(np.minimum(t_idx + 1, 12), (n, m)).astype(float),
        "income_est": income,
        "income_cv_6m": _rolling_cv(core, 6),
        "income_growth": safe_div(income, col(declared)),
        "has_payroll": (rolling_count_positive(trig["base_payroll"], 3) > 0).astype(float),
    }

    # saving, spending and cash flow
    f["self_transfer_rate_3m"] = rolling_mean(tx["self_out_n"], 3)
    f["self_transfer_rate_12m"] = rolling_mean(tx["self_out_n"], 12)
    f["self_transfer_amt_ratio_6m"] = safe_div(rolling_mean(tx["self_out_amt"], 6), income)
    f["spend_ratio_3m"] = safe_div(rolling_mean(tx["card_amt"] + tx["bill_amt"], 3), income)
    f["net_inflow_ratio_3m"] = safe_div(rolling_mean(tx["total_in_amt"] - tx["total_out_amt"], 3), income)
    f["loan_payment_3m"] = rolling_mean(tx["loan_amt"], 3)

    # health cover at other insurers, seen through premiums paid from this bank
    f["ext_premium_annual_est"] = rolling_sum(tx["ext_premium_amt"], 12)
    f["ext_cover_flag"] = (f["ext_premium_annual_est"] > 0).astype(float)

    # medical activity, whoever paid: claims for policyholders, card payments otherwise.
    # A policyholder's deductible shows as both a claim and a card payment, so take the max.
    adm_n = np.maximum(ipd_n, tx["hospital_n"])
    adm_amt = np.maximum(ipd_billed, tx["hospital_amt"])
    visits = opd_n + tx["clinic_n"]
    f["med_ipd_n_12m"] = rolling_sum(adm_n, 12)
    f["med_ipd_amt_12m"] = rolling_sum(adm_amt, 12)
    f["med_opd_n_3m"] = rolling_sum(visits, 3)
    f["med_opd_n_12m"] = rolling_sum(visits, 12)
    f["med_opd_amt_12m"] = rolling_sum(opd_billed + tx["clinic_amt"], 12)

    # price of the reference plan at this age, against income
    f["ref_premium"] = tariff(age, *REFERENCE_PACKAGE)
    f["premium_to_income"] = safe_div(f["ref_premium"], 12 * income)

    # policy state
    for k in ("holder", "ever_held", "months_since_lapse", *PACKAGE_FEATURES, "annual_premium"):
        f[k] = pol[k]

    # triggers, as of the month they are reported
    since_by_type = {}
    for typ in TRIGGER_TYPES:
        since = months_since(trig["detected"][typ])
        since_by_type[typ] = since
        f[f"months_since_{typ}"] = since
        f[f"{typ}_last3m"] = (since <= 2).astype(float)
    f["bonus_ratio_last3m"] = safe_div(rolling_sum(trig["amount"]["bonus"], 3), income)
    f["medical_bill_amt_last3m"] = rolling_sum(trig["amount"]["medical_bill"], 3)

    # targets over months t+1 .. t+3
    complete = np.broadcast_to(t_idx + TARGET_HORIZON <= m - 1, (n, m))
    pcidx = cal.customer_index(purchases.customer_id)
    pmidx = cal.month_index(purchases.purchase_date)
    bought = to_matrix(pcidx, pmidx, 1.0, n, m)

    def ahead(a: np.ndarray) -> np.ndarray:
        out = np.zeros((n, m))
        for t in range(m):
            out[:, t] = a[:, t + 1:t + 1 + TARGET_HORIZON].sum(axis=1)
        return out

    holder = pol["holder"] > 0
    eligible = ~holder
    exposure = np.where(holder, np.clip(np.minimum(pol["end_month"], t_idx + TARGET_HORIZON) - t_idx, 0,
                                        TARGET_HORIZON), 0.0)
    targets = {
        "buy_next3": np.where(eligible & complete, (ahead(bought) > 0).astype(float), np.nan),
        "exposure_next3": np.where(holder & complete, exposure, np.nan),
        "claim_count_next3": np.where(holder & complete, ahead(ipd_n + opd_n), np.nan),
        "claim_paid_next3": np.where(holder & complete, ahead(ipd_paid + opd_paid), np.nan),
        "ipd_count_next3": np.where(holder & complete, ahead(ipd_n), np.nan),
        "ipd_paid_next3": np.where(holder & complete, ahead(ipd_paid), np.nan),
        "opd_count_next3": np.where(holder & complete, ahead(opd_n), np.nan),
        "opd_paid_next3": np.where(holder & complete, ahead(opd_paid), np.nan),
    }

    panel = pd.DataFrame({
        "customer_id": np.repeat(cal.customer_ids, m),
        "month": np.tile(cal.months, n),
    })
    for name in CATEGORICAL_COLUMNS:
        panel[name] = np.repeat(customers[name].to_numpy(), m)
    for name, arr in f.items():
        panel[name] = np.asarray(arr, dtype=float).ravel()
    panel["holder"] = holder.ravel()
    panel["eligible_buy"] = eligible.ravel()
    for name, arr in temperature_columns(since_by_type).items():
        panel[name] = arr.ravel()
    for name, arr in targets.items():
        panel[name] = arr.ravel()
    panel["target_complete"] = complete.ravel()
    pol_terms = holdings.set_index("policy_id")[["deductible", "coverage_limit"]]
    bills = claims.loc[ipd, ["policy_id", "claim_date", "billed_amount"]].join(pol_terms, on="policy_id")
    bills = pd.DataFrame({
        "month": cal.months[np.clip(cmidx[ipd], 0, m - 1)],
        "billed": bills.billed_amount.to_numpy(dtype=float),
        "deductible": bills.deductible.to_numpy(dtype=float),
        "coverage_limit": bills.coverage_limit.to_numpy(dtype=float),
    })
    return FeatureSet(panel=panel, triggers=trig["events"], ipd_bills=bills)


def build_features_from_bank(bank) -> FeatureSet:
    return build_features(
        bank.customers, bank.holdings, bank.purchases, bank.claims, bank.transactions,
        start=bank.truth_monthly.month.min(), n_months=bank.truth_monthly.month.nunique(),
    )
