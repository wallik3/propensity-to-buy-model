"""Customer x month feature table for lead scoring.

One row per customer per month. Every feature uses only data up to the end of
that month, and the targets cover the following three months, so a model
trained on it never sees the future. Inputs are the four observable tables
only; the answer-key tables are never read here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptb.features.common import (
    NO_EVENT, Calendar, months_since, rolling_count_positive, rolling_mean, rolling_sum,
    safe_div, to_matrix,
)
from ptb.features.hot_leads import hot_lead_columns
from ptb.features.triggers import INCOME_WINDOW, TRIGGER_TYPES, detect_triggers

LIFE_PRODUCTS = ("term_life", "whole_life", "endowment")
TARGET_HORIZON = 3  # months ahead

CATEGORICAL_COLUMNS = ["occupation", "region", "branch_id"]
# Kept in the panel for filtering, not for modelling: it grows with calendar time in a
# 24-month window, so a model could use it to learn the market trend.
META_COLUMNS = ["history_months"]
# Routing flags for immediate follow-up (see hot_leads.py), not model features.
HOT_LEAD_COLUMNS = ["hot_lead", "hot_lead_trigger", "hot_lead_product", "hot_lead_new"]
TARGET_COLUMNS = [
    "rev_insurance_next3", "rev_investment_next3", "rev_total_next3",
    "buy_insurance_next3", "buy_investment_next3", "target_complete",
]


def market_term_rate(age: np.ndarray) -> np.ndarray:
    """Rough market price of term cover per unit sum assured per year, used to turn
    premiums paid to other insurers into an estimate of their cover."""
    return 0.002 * np.exp(0.04 * (np.asarray(age, dtype=float) - 30))


@dataclass
class FeatureSet:
    panel: pd.DataFrame
    triggers: pd.DataFrame

    @property
    def feature_columns(self) -> list[str]:
        skip = {"customer_id", "month", *META_COLUMNS, *HOT_LEAD_COLUMNS, *TARGET_COLUMNS}
        return [c for c in self.panel.columns if c not in skip]

    @property
    def hot_leads(self) -> pd.DataFrame:
        """One row per customer-month flagged as a hot lead."""
        cols = ["customer_id", "month", "hot_lead_trigger", "hot_lead_product", "hot_lead_new"]
        return self.panel.loc[self.panel.hot_lead, cols].reset_index(drop=True)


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
        "invest": np.isin(cpt, ["securities", "asset_management"]) & out_,
        "ext_premium_monthly": (cpt == "insurer") & out_ & (code == "DIRECT_DEBIT"),
        "ext_premium_yearly": (cpt == "insurer") & out_ & (code != "DIRECT_DEBIT"),
        "card": code == "CARD",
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
        mean = win.mean(axis=1)
        out[:, t] = safe_div(win.std(axis=1), mean)
    return out


def _holding_matrices(holdings: pd.DataFrame, cal: Calendar) -> dict[str, np.ndarray]:
    n, m = cal.n, cal.m
    h = holdings
    cidx = cal.customer_index(h.customer_id)
    start_m = cal.month_index(h.start_date)
    mat_m = np.where(h.maturity_date.notna(), cal.month_index(h.maturity_date.fillna(cal.months[0])), np.inf)
    ptype = h.product_type.to_numpy()
    sa = h.sum_assured.fillna(0).to_numpy(dtype=float)
    prem = h.annual_premium.fillna(0).to_numpy(dtype=float)
    inv = h.invested_amount.fillna(0).to_numpy(dtype=float)
    is_life = np.isin(ptype, LIFE_PRODUCTS)
    is_ins = h.product_line.to_numpy() == "insurance"
    is_fund = ptype == "mutual_fund"
    is_endow = ptype == "endowment"

    keys = ["life_sa_inhouse", "annual_premium_inhouse", "n_policies", "fund_invested",
            "has_term_life", "has_whole_life", "has_endowment", "has_health", "has_fund",
            "months_to_next_maturity", "months_since_insurance_policy", "months_since_fund"]
    out = {k: np.zeros((n, m)) for k in keys}
    for t in range(m):
        started = start_m <= t
        active = started & (mat_m > t)
        out["life_sa_inhouse"][:, t] = np.bincount(cidx[active & is_life], sa[active & is_life], n)
        out["annual_premium_inhouse"][:, t] = np.bincount(cidx[active & is_ins], prem[active & is_ins], n)
        out["n_policies"][:, t] = np.bincount(cidx[active & is_ins], minlength=n)
        out["fund_invested"][:, t] = np.bincount(cidx[active & is_fund], inv[active & is_fund], n)
        for p in ("term_life", "whole_life", "endowment", "health"):
            sel = active & (ptype == p)
            out[f"has_{p}"][:, t] = np.bincount(cidx[sel], minlength=n) > 0
        out["has_fund"][:, t] = out["fund_invested"][:, t] > 0

        to_mat = np.full(n, float(NO_EVENT))
        sel = active & is_endow
        np.minimum.at(to_mat, cidx[sel], np.minimum(mat_m[sel] - t, NO_EVENT))
        out["months_to_next_maturity"][:, t] = to_mat

        for key, sel in (("months_since_insurance_policy", started & is_ins),
                         ("months_since_fund", started & is_fund)):
            last = np.full(n, -np.inf)
            np.maximum.at(last, cidx[sel], start_m[sel])
            out[key][:, t] = np.minimum(t - last, NO_EVENT)
    return out


def build_features(
    customers: pd.DataFrame, holdings: pd.DataFrame, transactions: pd.DataFrame,
    purchases: pd.DataFrame, start: str | pd.Timestamp, n_months: int,
) -> FeatureSet:
    cal = Calendar.from_customers(customers, start, n_months)
    n, m = cal.n, cal.m
    t_idx = np.arange(m)[None, :]
    col = lambda s: np.broadcast_to(np.asarray(s)[:, None], (n, m))  # noqa: E731

    declared = customers.income_monthly.to_numpy(dtype=float)
    trig = detect_triggers(customers, transactions, cal)
    tx = _transaction_matrices(transactions, cal)
    hold = _holding_matrices(holdings, cal)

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

    # saving and investing behaviour
    f["self_transfer_rate_3m"] = rolling_mean(tx["self_out_n"], 3)
    f["self_transfer_rate_12m"] = rolling_mean(tx["self_out_n"], 12)
    f["self_transfer_amt_ratio_6m"] = safe_div(rolling_mean(tx["self_out_amt"], 6), income)
    f["invest_rate_3m"] = rolling_mean(tx["invest_n"], 3)
    f["invest_rate_12m"] = rolling_mean(tx["invest_n"], 12)
    f["invest_amt_ratio_6m"] = safe_div(rolling_mean(tx["invest_amt"], 6), income)
    f["invest_active_share_12m"] = rolling_count_positive(tx["invest_n"], 12) / f["history_months"]
    f["invest_spike"] = f["invest_rate_3m"] / (f["invest_rate_12m"] + 0.1)

    # cover held at other insurers, seen through premiums paid from this bank
    ext_annual = rolling_mean(tx["ext_premium_monthly_amt"], 12) * 12 + rolling_sum(tx["ext_premium_yearly_amt"], 12)
    f["ext_premium_annual_est"] = ext_annual
    f["ext_cover_flag"] = (ext_annual > 0).astype(float)
    f["ext_cover_est"] = ext_annual / market_term_rate(age)

    # spending and cash flow
    f["spend_ratio_3m"] = safe_div(rolling_mean(tx["card_amt"] + tx["bill_amt"], 3), income)
    f["net_inflow_ratio_3m"] = safe_div(rolling_mean(tx["total_in_amt"] - tx["total_out_amt"], 3), income)
    f["loan_payment_3m"] = rolling_mean(tx["loan_amt"], 3)

    # holdings
    f.update(hold)

    # coverage need: a common rule of thumb, deliberately not the simulator's formula
    need = income * 12 * (5 + 2 * f["n_dependents"]) + f["mortgage_balance"]
    f["coverage_need_est"] = need
    f["coverage_gap_est"] = np.clip(1 - safe_div(f["life_sa_inhouse"] + f["ext_cover_est"], need), 0, 1)

    # triggers, as of the month they are reported
    since_by_type = {}
    for typ in TRIGGER_TYPES:
        since = months_since(trig["detected"][typ])
        since_by_type[typ] = since
        f[f"months_since_{typ}"] = since
        f[f"{typ}_last3m"] = (since <= 2).astype(float)
    f["bonus_ratio_last3m"] = safe_div(rolling_sum(trig["amount"]["bonus"], 3), income)
    f["maturity_amt_last3m"] = rolling_sum(trig["amount"]["policy_maturity"], 3)

    # targets: revenue in months t+1 .. t+3
    pcidx = cal.customer_index(purchases.customer_id)
    pmidx = cal.month_index(purchases.purchase_date)
    targets = {}
    for line in ("insurance", "investment"):
        sel = (purchases.product_line == line).to_numpy()
        rev = to_matrix(pcidx[sel], pmidx[sel], purchases.revenue.to_numpy(dtype=float)[sel], n, m)
        ahead = np.zeros((n, m))
        for t in range(m):
            ahead[:, t] = rev[:, t + 1:t + 1 + TARGET_HORIZON].sum(axis=1)
        targets[f"rev_{line}_next3"] = ahead
    complete = np.broadcast_to(t_idx + TARGET_HORIZON <= m - 1, (n, m))

    panel = pd.DataFrame({
        "customer_id": np.repeat(cal.customer_ids, m),
        "month": np.tile(cal.months, n),
    })
    for name in CATEGORICAL_COLUMNS:
        panel[name] = np.repeat(customers[name].to_numpy(), m)
    for name, arr in f.items():
        panel[name] = np.asarray(arr, dtype=float).ravel()
    for name, arr in hot_lead_columns(since_by_type).items():
        panel[name] = arr.ravel()
    for name, arr in targets.items():
        panel[name] = np.where(complete, arr, np.nan).ravel()
    panel["rev_total_next3"] = panel.rev_insurance_next3 + panel.rev_investment_next3
    panel["buy_insurance_next3"] = (panel.rev_insurance_next3 > 0).where(complete.ravel())
    panel["buy_investment_next3"] = (panel.rev_investment_next3 > 0).where(complete.ravel())
    panel["target_complete"] = complete.ravel()
    return FeatureSet(panel=panel, triggers=trig["events"])


def build_features_from_bank(bank) -> FeatureSet:
    """Convenience wrapper. Passes only the observable tables."""
    return build_features(
        bank.customers, bank.holdings, bank.transactions, bank.purchases,
        start=bank.config.start, n_months=bank.config.n_months,
    )
