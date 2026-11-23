"""Synthetic retail-bank data for the propensity-to-buy stack.

The simulation runs month by month over a customer base. Each month, customers
may have life events (bonus, salary raise, marriage, new child, endowment
maturity), which shift their state and briefly raise their propensity to buy.
Purchase probabilities for insurance and investment products depend on
observable traits, hidden traits, the life-cover gap, recent triggers and a
market-level trend. Transactions are then emitted from the monthly state, so
the signals a model should find (self-transfers, transfers to brokers, premiums
paid to other insurers, bonus-sized payroll credits, maturity payouts) are only
visible in the raw transaction stream.

Tables split into what a model may use and what is ground truth:

observable: customers, holdings, transactions, purchases
ground truth: life_events, customer_latent, truth_monthly, market
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = np.array(["Bangkok", "Central", "North", "Northeast", "South"])
REGION_P = np.array([0.35, 0.20, 0.15, 0.20, 0.10])

INSURANCE_PRODUCTS = ("term_life", "whole_life", "endowment", "health")
LIFE_PRODUCTS = ("term_life", "whole_life", "endowment")
COMMISSION_RATE = {"term_life": 0.35, "whole_life": 0.30, "endowment": 0.15, "health": 0.25}
INVESTMENT_FEE_RATE = 0.02
ENDOWMENT_PREMIUM_RATE = 0.11
HEALTH_TIERS = np.array([500_000, 1_000_000, 3_000_000, 5_000_000])

LIFE_EVENTS = ("bonus", "salary_raise", "marriage", "new_child", "policy_maturity")
# Added to the monthly purchase logit in the event month, then decays.
TRIGGER_EFFECT = {
    #                 insurance, investment
    "bonus": (0.3, 1.3),
    "salary_raise": (0.4, 0.4),
    "marriage": (1.0, 0.2),
    "new_child": (1.5, 0.0),
    "policy_maturity": (0.4, 1.6),
}
TRIGGER_DECAY = 0.55

COUNTERPARTY_POOLS = {
    "own_account": ["OWN ACC - BANK A", "OWN ACC - BANK B", "OWN ACC - BANK C"],
    "securities": ["Northstar Securities", "Meridian Securities", "Harbor Capital Securities"],
    "asset_management": ["Bluewave Asset Mgmt", "Evergreen Fund Mgmt"],
    "insurer": ["Lotus Life Assurance", "Summit Insurance", "Oakline Life"],
    "biller": ["ELECTRICITY AUTHORITY", "WATER WORKS", "MOBILE TELCO", "INTERNET ISP"],
    "merchant": ["MERCHANT"],
    "lender": ["HOME LOAN"],
    "government": ["PENSION FUND"],
    "individual": ["INDIVIDUAL"],
    "business": ["BUSINESS CLIENT"],
}


@dataclass
class GeneratorConfig:
    n_customers: int = 5000
    n_months: int = 24
    start: str = "2024-01-01"
    n_branches: int = 40
    seed: int = 42
    life_event_scale: float = 1.0
    base_logit_insurance: float = -6.2
    base_logit_investment: float = -6.7
    # Month index where the investment market takes a hit (None to disable).
    investment_shock_month: int | None = 15
    investment_shock_size: float = -0.7


@dataclass
class SyntheticBank:
    customers: pd.DataFrame
    holdings: pd.DataFrame
    transactions: pd.DataFrame
    purchases: pd.DataFrame
    life_events: pd.DataFrame
    customer_latent: pd.DataFrame
    truth_monthly: pd.DataFrame
    market: pd.DataFrame
    config: GeneratorConfig = field(repr=False)

    TABLES = (
        "customers", "holdings", "transactions", "purchases",
        "life_events", "customer_latent", "truth_monthly", "market",
    )

    def tables(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in self.TABLES}

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in self.tables().items():
            df.to_csv(out / f"{name}.csv.gz", index=False)
        return out

    @classmethod
    def load(cls, in_dir: str | Path) -> "SyntheticBank":
        src = Path(in_dir)
        dates = {
            "holdings": ["start_date", "maturity_date"],
            "transactions": ["txn_date"],
            "purchases": ["purchase_date"],
            "life_events": ["event_date"],
            "truth_monthly": ["month"],
            "market": ["month"],
        }
        frames = {
            name: pd.read_csv(src / f"{name}.csv.gz", parse_dates=dates.get(name, []))
            for name in cls.TABLES
        }
        return cls(**frames, config=GeneratorConfig())


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ids(prefix: str, n: int, start: int = 1) -> np.ndarray:
    return np.array([f"{prefix}{i:07d}" for i in range(start, start + n)])


def term_premium_rate(age: np.ndarray) -> np.ndarray:
    """Annual term-life premium per unit of sum assured."""
    return 0.0015 * np.exp(0.045 * (np.asarray(age, dtype=float) - 30))


def whole_life_premium_rate(age: np.ndarray) -> np.ndarray:
    return 0.018 * np.exp(0.02 * (np.asarray(age, dtype=float) - 30))


def health_premium(age: np.ndarray, tier: np.ndarray) -> np.ndarray:
    tier_mult = 0.6 + 0.4 * np.log2(np.asarray(tier) / 500_000 + 1)
    return 9_000 * np.exp(0.035 * (np.asarray(age, dtype=float) - 30)) * tier_mult


def _round_to(x: np.ndarray, step: float) -> np.ndarray:
    return np.round(np.asarray(x) / step) * step


def generate(config: GeneratorConfig | None = None) -> SyntheticBank:
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    n, m = cfg.n_customers, cfg.n_months
    months = pd.date_range(cfg.start, periods=m, freq="MS")
    month_of_year = months.month.to_numpy()
    days_in_month = months.days_in_month.to_numpy()

    # ---------------------------------------------------------------- customers
    customer_id = _ids("C", n)
    age0 = np.clip(rng.normal(42, 12, n), 21, 75).round().astype(int)
    gender = rng.choice(np.array(["F", "M"]), n)
    retired = rng.random(n) < np.where(age0 >= 60, 0.65, 0.0)
    occupation = rng.choice(
        np.array(["salaried", "self_employed", "business_owner"]), n, p=[0.68, 0.22, 0.10]
    )
    occupation = np.where(retired, "retired", occupation)
    occ_mult = pd.Series(occupation).map(
        {"salaried": 1.0, "self_employed": 1.1, "business_owner": 1.8, "retired": 0.55}
    ).to_numpy()
    age_curve = np.exp(-(((age0 - 47) / 18) ** 2))
    income = _round_to(
        18_000 * (0.6 + 0.8 * age_curve) * occ_mult * rng.lognormal(0, 0.55, n), 100
    ).clip(9_000, None)

    married = rng.random(n) < _sigmoid((age0 - 30) / 5) * 0.75
    dependents = np.where(married, rng.poisson(1.2, n), rng.poisson(0.15, n))
    dependents = np.where(age0 > 58, rng.binomial(dependents, 0.3), dependents).clip(0, 4)
    tenure_months = np.minimum(rng.integers(1, 241, n), (age0 - 20) * 12).clip(1, None)

    branch_region = rng.choice(REGIONS, cfg.n_branches, p=REGION_P)
    branch_region[: len(REGIONS)] = REGIONS
    branch_idx = rng.integers(0, cfg.n_branches, n)
    branch_id = np.array([f"B{b:03d}" for b in range(cfg.n_branches)])[branch_idx]
    region = branch_region[branch_idx]

    risk_appetite = np.clip(rng.beta(2, 3, n) - 0.004 * (age0 - 40), 0.01, 0.99)
    savings_propensity = rng.beta(2, 2, n)
    digital_active = rng.random(n) < _sigmoid(2.0 - 0.06 * (age0 - 35))
    deposit0 = _round_to(
        income * rng.lognormal(np.log(3) + 1.5 * savings_propensity + 0.02 * (age0 - 40), 0.7), 100
    )
    has_mortgage = rng.random(n) < np.where(
        (age0 >= 28) & (age0 <= 55), 0.2 + 0.2 * (income > 25_000), 0.08
    )
    mortgage_balance = np.where(has_mortgage, income * 12 * rng.uniform(2, 6, n), 0.0)

    has_external = rng.random(n) < 0.2
    external_sa = np.where(has_external, _round_to(income * 12 * rng.uniform(2, 6, n), 100_000), 0.0)
    external_premium_m = external_sa * term_premium_rate(age0) / 12
    re_ins = rng.normal(0, 0.6, n)
    re_inv = rng.normal(0, 0.6, n)
    cp_pref = rng.integers(0, 1_000, n)
    employer_name = np.array([f"EMPLOYER-{e:04d}" for e in rng.integers(1, 800, n)])

    customers = pd.DataFrame({
        "customer_id": customer_id,
        "age": age0,
        "gender": gender,
        "occupation": occupation,
        "income_monthly": income,
        "marital_status": np.where(married, "married", "single"),
        "n_dependents": dependents,
        "tenure_months": tenure_months,
        "region": region,
        "branch_id": branch_id,
        "digital_active": digital_active,
        "deposit_balance": deposit0,
        "has_mortgage": has_mortgage,
        "mortgage_balance": _round_to(mortgage_balance, 1_000),
    })

    # --------------------------------------------------------- initial holdings
    holding_rows = []
    window_start = months[0]

    def _start_dates(idx: np.ndarray) -> pd.DatetimeIndex:
        back_days = rng.integers(30, np.maximum(tenure_months[idx] * 30, 31) + 1)
        return window_start - pd.to_timedelta(back_days, unit="D")

    has_term = rng.random(n) < _sigmoid(
        -1.8 + 0.6 * np.minimum(dependents, 2) + 0.5 * np.log(income / 30_000) + 0.5 * has_mortgage
    )
    idx = np.flatnonzero(has_term)
    sa = _round_to(income[idx] * 12 * rng.uniform(3, 10, len(idx)), 100_000)
    holding_rows.append(pd.DataFrame({
        "customer_idx": idx, "product_line": "insurance", "product_type": "term_life",
        "sum_assured": sa, "annual_premium": sa * term_premium_rate(age0[idx]),
        "invested_amount": np.nan, "start_date": _start_dates(idx), "maturity_date": pd.NaT,
    }))

    has_whole = rng.random(n) < 0.08 + 0.10 * (age0 > 45)
    idx = np.flatnonzero(has_whole)
    sa = _round_to(income[idx] * 12 * rng.uniform(1, 3, len(idx)), 100_000)
    holding_rows.append(pd.DataFrame({
        "customer_idx": idx, "product_line": "insurance", "product_type": "whole_life",
        "sum_assured": sa, "annual_premium": sa * whole_life_premium_rate(age0[idx]),
        "invested_amount": np.nan, "start_date": _start_dates(idx), "maturity_date": pd.NaT,
    }))

    has_endow = rng.random(n) < 0.10 + 0.35 * savings_propensity
    idx = np.flatnonzero(has_endow)
    premium = _round_to(income[idx] * 12 * rng.uniform(0.05, 0.15, len(idx)), 100)
    sa = _round_to(premium / ENDOWMENT_PREMIUM_RATE, 10_000)
    # A quarter of existing endowments mature inside the simulation window.
    matures_in_window = rng.random(len(idx)) < 0.25
    maturity_month = np.where(matures_in_window, rng.integers(0, m, len(idx)), -1)
    maturity_date = np.where(
        matures_in_window,
        months[np.clip(maturity_month, 0, m - 1)] + pd.to_timedelta(rng.integers(0, 28, len(idx)), unit="D"),
        months[-1] + pd.to_timedelta(rng.integers(60, 3_650, len(idx)), unit="D"),
    )
    holding_rows.append(pd.DataFrame({
        "customer_idx": idx, "product_line": "insurance", "product_type": "endowment",
        "sum_assured": sa, "annual_premium": premium,
        "invested_amount": np.nan, "start_date": _start_dates(idx),
        "maturity_date": pd.to_datetime(maturity_date),
    }))
    maturing_month = np.full(n, -1)
    maturing_sa = np.zeros(n)
    maturing_month[idx[matures_in_window]] = maturity_month[matures_in_window]
    maturing_sa[idx[matures_in_window]] = sa[matures_in_window]

    has_health = rng.random(n) < 0.25 + 0.15 * (income > 40_000)
    idx = np.flatnonzero(has_health)
    tier = HEALTH_TIERS[np.clip(np.searchsorted([30_000, 60_000, 120_000], income[idx]), 0, 3)]
    holding_rows.append(pd.DataFrame({
        "customer_idx": idx, "product_line": "insurance", "product_type": "health",
        "sum_assured": tier.astype(float), "annual_premium": health_premium(age0[idx], tier),
        "invested_amount": np.nan, "start_date": _start_dates(idx), "maturity_date": pd.NaT,
    }))

    has_fund = rng.random(n) < 0.05 + 0.4 * risk_appetite
    idx = np.flatnonzero(has_fund)
    holding_rows.append(pd.DataFrame({
        "customer_idx": idx, "product_line": "investment", "product_type": "mutual_fund",
        "sum_assured": np.nan, "annual_premium": np.nan,
        "invested_amount": _round_to(deposit0[idx] * rng.uniform(0.1, 0.6, len(idx)), 1_000),
        "start_date": _start_dates(idx), "maturity_date": pd.NaT,
    }))

    initial = pd.concat(holding_rows, ignore_index=True)
    initial["source"] = "initial"
    life_sa = np.bincount(
        initial.loc[initial.product_type.isin(LIFE_PRODUCTS), "customer_idx"],
        weights=initial.loc[initial.product_type.isin(LIFE_PRODUCTS), "sum_assured"],
        minlength=n,
    )

    # ------------------------------------------------------------- market trend
    t_idx = np.arange(m)
    seasonal = 0.3 * np.cos(2 * np.pi * (month_of_year - 12) / 12)  # year-end tax season
    trend_ins = seasonal + np.cumsum(rng.normal(0, 0.06, m))
    trend_inv = seasonal + np.cumsum(rng.normal(0, 0.08, m))
    if cfg.investment_shock_month is not None and cfg.investment_shock_month < m:
        after = t_idx >= cfg.investment_shock_month
        trend_inv = trend_inv + np.where(
            after, cfg.investment_shock_size * np.exp(-(t_idx - cfg.investment_shock_month) / 8), 0.0
        )
    trend_ins -= trend_ins.mean()
    trend_inv -= trend_inv.mean()

    # --------------------------------------------------------- monthly simulation
    income_cur = income.astype(float).copy()
    married_cur = married.copy()
    dep_cur = dependents.astype(int).copy()
    deposit_cur = deposit0.astype(float).copy()
    boost_ins = np.zeros(n)
    boost_inv = np.zeros(n)
    last_ins = np.full(n, -99)
    last_inv = np.full(n, -99)
    can_bonus = occupation != "retired"
    is_salaried = occupation == "salaried"

    shape = (n, m)
    rec = {k: np.zeros(shape) for k in (
        "income", "bonus", "payout", "p_ins", "p_inv", "need", "gap", "boost_ins", "boost_inv",
        "married", "dependents", "deposit",
    )}
    event_rows: list[pd.DataFrame] = []
    purchase_rows: list[pd.DataFrame] = []

    for t in range(m):
        age_t = age0 + t / 12
        r = cfg.life_event_scale
        bonus_season = 3.0 if month_of_year[t] in (12, 1, 2) else 0.6
        raise_season = 3.0 if month_of_year[t] in (1, 4) else 0.5
        events = {
            "bonus": can_bonus & (rng.random(n) < 0.02 * bonus_season * r),
            "salary_raise": is_salaried & (rng.random(n) < 0.01 * raise_season * r),
            "marriage": ~married_cur & (age_t >= 24) & (age_t <= 45) & (rng.random(n) < 0.008 * r),
            "new_child": married_cur & (age_t <= 45) & (rng.random(n) < 0.012 * r),
            "policy_maturity": maturing_month == t,
        }

        income_cur[events["salary_raise"]] *= rng.uniform(1.05, 1.2, events["salary_raise"].sum())
        married_cur = married_cur | events["marriage"]
        dep_cur = np.where(events["new_child"], np.minimum(dep_cur + 1, 6), dep_cur)
        bonus = np.where(events["bonus"], _round_to(income_cur * rng.uniform(1, 5, n), 100), 0.0)
        payout = np.where(events["policy_maturity"], maturing_sa, 0.0)
        life_sa -= payout
        deposit_cur += income_cur * 0.1 * savings_propensity + 0.6 * bonus + 0.9 * payout

        day = rng.integers(0, days_in_month[t], n)
        for name, mask in events.items():
            if mask.any():
                amount = {"bonus": bonus, "policy_maturity": payout}.get(name)
                event_rows.append(pd.DataFrame({
                    "customer_idx": np.flatnonzero(mask),
                    "event_date": months[t] + pd.to_timedelta(day[mask], unit="D"),
                    "event_type": name,
                    "amount": amount[mask] if amount is not None else np.nan,
                }))

        boost_ins *= TRIGGER_DECAY
        boost_inv *= TRIGGER_DECAY
        for name, mask in events.items():
            e_ins, e_inv = TRIGGER_EFFECT[name]
            boost_ins += e_ins * mask
            boost_inv += e_inv * mask

        need = income_cur * 12 * (4 + 2.5 * dep_cur + 2 * married_cur) + mortgage_balance
        gap = np.clip(1 - (life_sa + external_sa) / need, 0, 1)

        logit_ins = (
            cfg.base_logit_insurance
            + 1.3 * gap
            + 0.35 * (dep_cur > 0)
            + 0.45 * np.log(income_cur / 30_000)
            - np.minimum(0.9 * ((age_t - 38) / 15) ** 2, 2.0)
            + 0.5 * savings_propensity
            + 0.3 * has_mortgage
            + trend_ins[t] + boost_ins + re_ins
            - 2.5 * ((t - last_ins) < 6)
        )
        logit_inv = (
            cfg.base_logit_investment
            + 2.2 * risk_appetite
            + 0.5 * np.log(np.clip(deposit_cur / (income_cur * 6), 0.05, None))
            + 0.35 * np.log(income_cur / 30_000)
            + trend_inv[t] + boost_inv + re_inv
            - 2.5 * ((t - last_inv) < 4)
        )
        p_ins, p_inv = _sigmoid(logit_ins), _sigmoid(logit_inv)

        for key, val in (
            ("income", income_cur), ("bonus", bonus), ("payout", payout), ("p_ins", p_ins),
            ("p_inv", p_inv), ("need", need), ("gap", gap), ("boost_ins", boost_ins),
            ("boost_inv", boost_inv), ("married", married_cur), ("dependents", dep_cur),
            ("deposit", deposit_cur),
        ):
            rec[key][:, t] = val

        # insurance purchases
        buyers = np.flatnonzero(rng.random(n) < p_ins)
        if len(buyers):
            a = age_t[buyers]
            w = np.column_stack([
                (1 + 2 * gap[buyers] + 0.5 * (dep_cur[buyers] > 0)) * (a < 60),
                0.3 + 0.02 * np.clip(a - 35, 0, None),
                0.5 + 2 * savings_propensity[buyers],
                0.8 + 0.03 * np.clip(a - 30, 0, None),
            ])
            w /= w.sum(axis=1, keepdims=True)
            choice = (rng.random(len(buyers))[:, None] > np.cumsum(w, axis=1)).sum(axis=1)
            choice = np.minimum(choice, len(INSURANCE_PRODUCTS) - 1)
            inc = income_cur[buyers]
            term_sa = _round_to(np.maximum(
                need[buyers] * gap[buyers] * rng.uniform(0.4, 1.0, len(buyers)) + inc * 24, 500_000
            ), 100_000)
            whole_sa = _round_to(inc * 12 * rng.uniform(1, 3, len(buyers)), 100_000)
            endow_prem = _round_to(inc * 12 * rng.uniform(0.05, 0.15, len(buyers)), 100)
            tier = HEALTH_TIERS[np.clip(np.searchsorted([30_000, 60_000, 120_000], inc), 0, 3)]
            sa = np.select(
                [choice == 0, choice == 1, choice == 2],
                [term_sa, whole_sa, _round_to(endow_prem / ENDOWMENT_PREMIUM_RATE, 10_000)],
                tier.astype(float),
            )
            premium = np.select(
                [choice == 0, choice == 1, choice == 2],
                [term_sa * term_premium_rate(a), whole_sa * whole_life_premium_rate(a), endow_prem],
                health_premium(a, tier),
            )
            ptype = np.array(INSURANCE_PRODUCTS)[choice]
            commission = pd.Series(ptype).map(COMMISSION_RATE).to_numpy()
            purchase_rows.append(pd.DataFrame({
                "customer_idx": buyers,
                "month_idx": t,
                "product_line": "insurance",
                "product_type": ptype,
                "sum_assured": sa,
                "annual_premium": np.round(premium, 2),
                "invested_amount": np.nan,
                "revenue": np.round(premium * commission, 2),
            }))
            is_life = choice < 3
            np.add.at(life_sa, buyers[is_life], sa[is_life])
            last_ins[buyers] = t

        # investment purchases
        buyers = np.flatnonzero(rng.random(n) < p_inv)
        if len(buyers):
            amount = _round_to(np.maximum(
                deposit_cur[buyers] * rng.uniform(0.05, 0.3, len(buyers))
                + 0.4 * bonus[buyers] + 0.5 * payout[buyers],
                10_000,
            ), 1_000)
            deposit_cur[buyers] = np.maximum(deposit_cur[buyers] - amount, 0)
            purchase_rows.append(pd.DataFrame({
                "customer_idx": buyers,
                "month_idx": t,
                "product_line": "investment",
                "product_type": "mutual_fund",
                "sum_assured": np.nan,
                "annual_premium": np.nan,
                "invested_amount": amount,
                "revenue": np.round(amount * INVESTMENT_FEE_RATE, 2),
            }))
            last_inv[buyers] = t

    # ---------------------------------------------------------------- purchases
    purchases = pd.concat(purchase_rows, ignore_index=True)
    purchases["purchase_date"] = months[purchases.month_idx.to_numpy()] + pd.to_timedelta(
        rng.integers(0, days_in_month[purchases.month_idx.to_numpy()]), unit="D"
    )
    purchases = purchases.sort_values(["purchase_date", "customer_idx"], ignore_index=True)
    purchases.insert(0, "purchase_id", _ids("P", len(purchases)))
    purchases.insert(1, "customer_id", customer_id[purchases.customer_idx.to_numpy()])

    bought = purchases.assign(
        start_date=purchases.purchase_date,
        maturity_date=pd.NaT,
        source="purchase",
    )
    endow = bought.product_type == "endowment"
    bought.loc[endow, "maturity_date"] = bought.loc[endow, "purchase_date"] + pd.DateOffset(years=15)
    holdings = pd.concat([initial, bought[initial.columns]], ignore_index=True)
    holdings.insert(0, "holding_id", _ids("H", len(holdings)))
    holdings.insert(1, "customer_id", customer_id[holdings.customer_idx.to_numpy()])
    holdings["annual_premium"] = holdings.annual_premium.round(2)
    holdings = holdings.drop(columns="customer_idx")

    purchases = purchases[[
        "purchase_id", "customer_id", "purchase_date", "product_line", "product_type",
        "sum_assured", "annual_premium", "invested_amount", "revenue",
    ]]

    # -------------------------------------------------------------- life events
    life_events = pd.concat(event_rows, ignore_index=True).sort_values(
        ["event_date", "customer_idx"], ignore_index=True
    )
    life_events.insert(0, "customer_id", customer_id[life_events.customer_idx.to_numpy()])
    life_events = life_events.drop(columns="customer_idx")

    # ------------------------------------------------------------- transactions
    transactions = _emit_transactions(
        rng=rng, months=months, days_in_month=days_in_month, rec=rec,
        occupation=occupation, savings_propensity=savings_propensity,
        risk_appetite=risk_appetite, digital_active=digital_active,
        has_mortgage=has_mortgage, mortgage_balance=mortgage_balance,
        external_premium_m=external_premium_m, cp_pref=cp_pref,
        employer_name=employer_name, customer_id=customer_id,
    )

    # ------------------------------------------------------------- ground truth
    customer_latent = pd.DataFrame({
        "customer_id": customer_id,
        "risk_appetite": risk_appetite.round(4),
        "savings_propensity": savings_propensity.round(4),
        "external_life_sum_assured": external_sa,
        "random_effect_insurance": re_ins.round(4),
        "random_effect_investment": re_inv.round(4),
    })
    truth_monthly = pd.DataFrame({
        "customer_id": np.repeat(customer_id, m),
        "month": np.tile(months, n),
        "income_monthly": rec["income"].ravel().round(2),
        "married": rec["married"].ravel().astype(bool),
        "n_dependents": rec["dependents"].ravel().astype(int),
        "deposit_balance": rec["deposit"].ravel().round(2),
        "coverage_need": rec["need"].ravel().round(2),
        "coverage_gap": rec["gap"].ravel().round(4),
        "trigger_boost_insurance": rec["boost_ins"].ravel().round(4),
        "trigger_boost_investment": rec["boost_inv"].ravel().round(4),
        "p_insurance": rec["p_ins"].ravel().round(6),
        "p_investment": rec["p_inv"].ravel().round(6),
    })
    market = pd.DataFrame({
        "month": months,
        "trend_insurance": trend_ins.round(4),
        "trend_investment": trend_inv.round(4),
    })

    return SyntheticBank(
        customers=customers,
        holdings=holdings,
        transactions=transactions,
        purchases=purchases,
        life_events=life_events,
        customer_latent=customer_latent,
        truth_monthly=truth_monthly,
        market=market,
        config=cfg,
    )


def _emit_transactions(
    *, rng, months, days_in_month, rec, occupation, savings_propensity, risk_appetite,
    digital_active, has_mortgage, mortgage_balance, external_premium_m, cp_pref,
    employer_name, customer_id,
) -> pd.DataFrame:
    n, m = rec["income"].shape
    income_m = rec["income"]
    pieces: list[dict] = []

    def emit(counts, amount_mean, *, txn_code, direction, cp_type, sigma=0.3, day_range=None,
             names=None):
        counts = np.asarray(counts).astype(int)
        if counts.ndim == 1:
            counts = np.broadcast_to(counts[:, None], (n, m))
        c_idx, m_idx = np.nonzero(counts)
        reps = counts[c_idx, m_idx]
        c = np.repeat(c_idx, reps)
        t = np.repeat(m_idx, reps)
        if len(c) == 0:
            return
        mean = np.broadcast_to(np.asarray(amount_mean, dtype=float), (n, m))[c, t]
        amount = mean * rng.lognormal(-(sigma ** 2) / 2, sigma, len(c))
        if day_range is None:
            day = (rng.random(len(c)) * days_in_month[t]).astype(int)
        else:
            day = rng.integers(day_range[0], day_range[1] + 1, len(c))
        if names is None:
            pool = np.array(COUNTERPARTY_POOLS[cp_type])
            names = pool[cp_pref[c] % len(pool)]
        else:
            names = names[c]
        pieces.append({
            "customer_idx": c, "month_idx": t, "day": day, "amount": np.round(amount, 2),
            "txn_code": txn_code, "direction": direction, "counterparty_type": cp_type,
            "counterparty_name": names,
        })

    salaried = occupation == "salaried"
    business = np.isin(occupation, ["self_employed", "business_owner"])
    retired = occupation == "retired"
    bonus, payout = rec["bonus"], rec["payout"]

    # inflows
    emit(salaried, income_m, txn_code="PAYROLL", direction="in", cp_type="employer",
         sigma=0.02, day_range=(24, 27), names=employer_name)
    emit(salaried[:, None] & (bonus > 0), bonus, txn_code="PAYROLL", direction="in",
         cp_type="employer", sigma=0.01, day_range=(24, 27), names=employer_name)
    biz_counts = np.where(business[:, None], rng.poisson(5, (n, m)), 0)
    emit(biz_counts, income_m / np.maximum(biz_counts, 1), txn_code="TRANSFER_IN",
         direction="in", cp_type="business", sigma=0.5)
    emit(business[:, None] & (bonus > 0), bonus, txn_code="TRANSFER_IN", direction="in",
         cp_type="business", sigma=0.1)
    emit(retired, income_m, txn_code="TRANSFER_IN", direction="in", cp_type="government",
         sigma=0.01, day_range=(1, 3))
    emit(payout > 0, payout, txn_code="TRANSFER_IN", direction="in", cp_type="insurer", sigma=0.001)
    emit(rng.poisson(0.3, (n, m)), income_m * 0.1, txn_code="TRANSFER_IN", direction="in",
         cp_type="own_account", sigma=0.6)
    emit(rng.poisson(1.0, (n, m)), np.full((n, m), 1_500.0), txn_code="TRANSFER_IN",
         direction="in", cp_type="individual", sigma=0.8)

    # saving and investing behaviour
    # Habit noise: some people move money between their own accounts for other reasons.
    st_rate = (0.2 + 2.5 * savings_propensity) * rng.lognormal(0, 0.6, n)
    st_counts = rng.poisson(np.broadcast_to(st_rate[:, None], (n, m)))
    st_total = income_m * (0.05 + 0.35 * savings_propensity[:, None]) + 0.3 * bonus
    emit(st_counts, st_total / np.maximum(st_counts, 1), txn_code="TRANSFER_OUT",
         direction="out", cp_type="own_account", sigma=0.4)

    wealth = np.clip(rec["deposit"] / (income_m * 6), 0.2, 5)
    inv_rate = (0.02 + 1.2 * risk_appetite[:, None] ** 2 * wealth) * np.where(bonus + payout > 0, 2.5, 1.0)
    inv_counts = rng.poisson(inv_rate)
    is_sec = (cp_pref % 3) != 0
    inv_amount = rec["deposit"] * 0.03 + 0.2 * (bonus + payout)
    emit(np.where(is_sec[:, None], inv_counts, 0), inv_amount, txn_code="TRANSFER_OUT",
         direction="out", cp_type="securities", sigma=0.6)
    emit(np.where(~is_sec[:, None], inv_counts, 0), inv_amount, txn_code="TRANSFER_OUT",
         direction="out", cp_type="asset_management", sigma=0.6)

    # External policies: half paid monthly from this bank, a quarter annually, and a
    # quarter from another bank (invisible here).
    pay_mode = rng.choice(np.array(["monthly", "annual", "elsewhere"]), n, p=[0.5, 0.25, 0.25])
    has_ext = external_premium_m > 0
    emit(has_ext & (pay_mode == "monthly"), external_premium_m[:, None], txn_code="DIRECT_DEBIT",
         direction="out", cp_type="insurer", sigma=0.001, day_range=(1, 5))
    renewal_month = rng.integers(1, 13, n)
    annual_counts = (has_ext & (pay_mode == "annual"))[:, None] & (
        months.month.to_numpy()[None, :] == renewal_month[:, None]
    )
    emit(annual_counts, 12 * external_premium_m[:, None], txn_code="TRANSFER_OUT",
         direction="out", cp_type="insurer", sigma=0.001)
    emit(has_mortgage, (mortgage_balance / 240)[:, None], txn_code="DIRECT_DEBIT",
         direction="out", cp_type="lender", sigma=0.001, day_range=(1, 5))

    # everyday spending
    card_counts = rng.poisson(np.where(digital_active, 6, 3)[:, None] * np.ones((1, m)))
    emit(card_counts, income_m * 0.3 / np.maximum(card_counts, 1), txn_code="CARD",
         direction="out", cp_type="merchant", sigma=0.8)
    emit(rng.poisson(2.5, (n, m)), np.full((n, m), 1_200.0), txn_code="BILL_PAY",
         direction="out", cp_type="biller", sigma=0.6)
    emit(rng.poisson(1.5, (n, m)), np.full((n, m), 2_000.0), txn_code="TRANSFER_OUT",
         direction="out", cp_type="individual", sigma=0.9)

    cols = {k: np.concatenate([np.broadcast_to(p[k], p["customer_idx"].shape) for p in pieces])
            for k in pieces[0]}
    txn = pd.DataFrame({
        "customer_idx": cols["customer_idx"],
        "txn_date": months[cols["month_idx"]] + pd.to_timedelta(cols["day"], unit="D"),
        "amount": cols["amount"],
        "direction": cols["direction"],
        "txn_code": cols["txn_code"],
        "counterparty_type": cols["counterparty_type"],
        "counterparty_name": cols["counterparty_name"],
    })
    txn = txn[txn.amount > 0].sort_values(["customer_idx", "txn_date"], kind="stable", ignore_index=True)
    txn.insert(0, "txn_id", np.char.add("T", np.char.zfill(np.arange(1, len(txn) + 1).astype(str), 9)))
    txn.insert(1, "customer_id", customer_id[txn.customer_idx.to_numpy()])
    txn = txn.drop(columns="customer_idx")
    for col in ("direction", "txn_code", "counterparty_type", "counterparty_name"):
        txn[col] = txn[col].astype("category")
    return txn
