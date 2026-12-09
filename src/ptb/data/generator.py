"""Synthetic bank data for selling health insurance.

The simulation runs month by month over a customer base. One hidden trait,
health risk, drives hospital admissions and outpatient visits for everybody.
Each month's hospital bills, and each month's outpatient bills, are a Tweedie
variable: a Poisson number of visits, each a gamma bill, with a fixed power and
dispersion, so the visit rate and the bill size both rise with the expected cost.
What a visit leaves behind depends on cover: a policyholder files a claim, an
uninsured customer pays the hospital by card (visible in transactions), and a
customer with employer group cover leaves no trace.

Each month, customers without a policy may buy one. The chance depends on
observable traits, price relative to income, recent life events (bonus, salary
raise, marriage, new child, job change, a hospital bill), a tax-season trend
and, through hidden health risk, adverse selection: people who expect to claim
are more likely to buy. Policyholders may lapse.

Tables split into what a model may use and what is ground truth:

observable: customers, holdings, purchases, claims, transactions
ground truth: life_events, customer_latent, truth_monthly, market
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ptb.data.products import COPAYS, LIMITS, REFERENCE_PACKAGE, Package, plan_factor, tariff

REGIONS = np.array(["Bangkok", "Central", "North", "Northeast", "South"])
REGION_P = np.array([0.35, 0.20, 0.15, 0.20, 0.10])
# Hospital bills are higher where private hospitals dominate.
REGION_SEVERITY = {"Bangkok": 1.35, "Central": 1.05, "North": 0.90, "Northeast": 0.85, "South": 0.95}

LIFE_EVENTS = ("bonus", "salary_raise", "marriage", "new_child", "job_change", "medical_bill")
# Added to the monthly buy logit from the month after the event, then decays.
TRIGGER_EFFECT = {
    "bonus": 0.7,
    "salary_raise": 0.9,
    "marriage": 1.3,
    "new_child": 1.7,
    "job_change": 0.7,
    "medical_bill": 2.0,
}
LOST_GROUP_COVER_EFFECT = 1.0  # extra, when a job change ends employer group cover
TRIGGER_DECAY = 0.6

COUNTERPARTY_POOLS = {
    "own_account": ["OWN ACC - BANK A", "OWN ACC - BANK B", "OWN ACC - BANK C"],
    "insurer": ["Lotus Life Assurance", "Summit Insurance", "Oakline Health"],
    "hospital": ["BANGKOK GENERAL HOSPITAL", "CITY CARE HOSPITAL", "RIVERSIDE MEDICAL CENTER",
                 "SIAM HEALTH HOSPITAL"],
    "clinic": ["NEIGHBOURHOOD CLINIC", "GOOD HEALTH PHARMACY", "CARE PLUS PHARMACY"],
    "biller": ["ELECTRICITY AUTHORITY", "WATER WORKS", "MOBILE TELCO", "INTERNET ISP"],
    "merchant": ["MERCHANT"],
    "lender": ["HOME LOAN"],
    "government": ["PENSION FUND"],
    "individual": ["INDIVIDUAL"],
    "business": ["BUSINESS CLIENT"],
}


@dataclass
class GeneratorConfig:
    n_customers: int = 20_000
    n_months: int = 24
    start: str = "2024-01-01"
    n_branches: int = 40
    seed: int = 42
    life_event_scale: float = 1.0
    base_logit_buy: float = -5.6
    adverse_selection: float = 0.6   # buy log-odds per unit of log health risk
    price_effect: float = 1.5        # buy log-odds per log of premium-to-income against 3%
    ipd_frequency: float = 0.11      # admissions per year at age 40, average health, 1M plan
    ipd_mean_bill: float = 46_000.0  # mean hospital bill at age 40, average health, 1M plan
    ipd_power: float = 1.6           # Tweedie power of a month's hospital bills
    opd_frequency: float = 3.0       # outpatient visits per year at age 40, average health
    opd_mean_visit: float = 1_300.0
    opd_power: float = 1.3
    lapse_rate: float = 0.004        # monthly, for an average price sensitivity


@dataclass
class SyntheticBank:
    customers: pd.DataFrame
    holdings: pd.DataFrame
    purchases: pd.DataFrame
    claims: pd.DataFrame
    transactions: pd.DataFrame
    life_events: pd.DataFrame
    customer_latent: pd.DataFrame
    truth_monthly: pd.DataFrame
    market: pd.DataFrame
    config: GeneratorConfig = field(repr=False)

    TABLES = (
        "customers", "holdings", "purchases", "claims", "transactions",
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
            "holdings": ["start_date", "cover_start", "end_date"],
            "purchases": ["purchase_date"],
            "claims": ["claim_date"],
            "transactions": ["txn_date"],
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


def _round_to(x: np.ndarray, step: float) -> np.ndarray:
    return np.round(np.asarray(x) / step) * step


def ipd_mean(cfg: GeneratorConfig, age, health, retired, region_sev) -> np.ndarray:
    """Expected hospital bills per year on the 1M plan."""
    return (cfg.ipd_frequency * cfg.ipd_mean_bill * np.asarray(health) ** 1.3
            * np.exp(0.047 * (np.asarray(age) - 40)) * region_sev * np.where(retired, 1.15, 1.0))


def opd_mean(cfg: GeneratorConfig, age, health, region_sev) -> np.ndarray:
    """Expected outpatient bills per year."""
    return (cfg.opd_frequency * cfg.opd_mean_visit * np.asarray(health) ** 0.7
            * np.exp(0.01 * (np.asarray(age) - 40)) * np.sqrt(region_sev))


def tweedie_parts(mu, mu0: float, rate0: float, power: float):
    """Poisson rate, gamma shape and gamma scale of a Tweedie variable with mean mu.

    Power and dispersion are fixed, so the rate grows as mu ** (2 - power) and the mean
    bill as mu ** (power - 1). mu0 and rate0 pin the dispersion: at mean mu0 the rate is
    rate0 and the mean bill mu0 / rate0."""
    shape = (2 - power) / (power - 1)
    rate = rate0 * (np.asarray(mu) / mu0) ** (2 - power)
    return rate, shape, np.asarray(mu) / (rate * shape)


def choose_package(rng, income, price_sens, health, dependents) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Package a buyer picks: limit by income, copay by price sensitivity, OPD rider
    more often with children and, through adverse selection, with poor health."""
    k = len(income)
    tier = np.searchsorted([25_000, 50_000, 100_000], income) + rng.choice([-1, 0, 1], k, p=[0.2, 0.6, 0.2])
    limit = np.array(LIMITS)[np.clip(tier, 0, len(LIMITS) - 1)]
    copay = np.where(rng.random(k) < np.clip(0.25 * price_sens, 0.05, 0.7), COPAYS[1], 0.0)
    opd = rng.random(k) < _sigmoid(-0.8 + 0.6 * (dependents > 0) + 0.8 * np.log(health))
    return limit, copay, opd


def generate(config: GeneratorConfig | None = None) -> SyntheticBank:
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    n, m = cfg.n_customers, cfg.n_months
    months = pd.date_range(cfg.start, periods=m, freq="MS")
    month_of_year = months.month.to_numpy()
    days_in_month = months.days_in_month.to_numpy()

    # ---------------------------------------------------------------- customers
    customer_id = _ids("C", n)
    age0 = np.clip(rng.normal(41, 12, n), 21, 75).round().astype(int)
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
    region_sev = pd.Series(region).map(REGION_SEVERITY).to_numpy()

    savings_propensity = rng.beta(2, 2, n)
    digital_active = rng.random(n) < _sigmoid(2.0 - 0.06 * (age0 - 35))
    deposit0 = _round_to(
        income * rng.lognormal(np.log(3) + 1.5 * savings_propensity + 0.02 * (age0 - 40), 0.7), 100
    )
    has_mortgage = rng.random(n) < np.where(
        (age0 >= 28) & (age0 <= 55), 0.2 + 0.2 * (income > 25_000), 0.08
    )
    mortgage_balance = np.where(has_mortgage, income * 12 * rng.uniform(2, 6, n), 0.0)

    # hidden traits
    health = rng.lognormal(-0.18, 0.6, n)                 # mean 1; drives claims and buying
    price_sens = rng.lognormal(-0.08, 0.4, n) * (30_000 / income) ** 0.3 * health ** -0.3
    group_cover = (occupation == "salaried") & (rng.random(n) < 0.5)
    has_outside = rng.random(n) < 0.10 + 0.08 * (income > 50_000)
    outside_premium = np.where(
        has_outside, _round_to(tariff(age0, *REFERENCE_PACKAGE) * rng.uniform(0.8, 1.3, n), 100), 0.0
    )
    re_buy = rng.normal(0, 0.5, n)
    cp_pref = rng.integers(0, 1_000, n)
    employer0 = rng.integers(1, 800, n)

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

    # ------------------------------------------------------------ initial book
    pol: dict[str, list] = {k: [] for k in (
        "customer_idx", "limit", "copay", "opd", "premium", "start_t", "start_day", "end_t", "source")}

    def add_policies(idx, limit, copay, opd, age, start_t, start_day, source):
        first = len(pol["customer_idx"])
        pol["customer_idx"].extend(idx)
        pol["limit"].extend(limit)
        pol["copay"].extend(copay)
        pol["opd"].extend(opd)
        pol["premium"].extend(tariff(age, limit, copay, opd))
        pol["start_t"].extend(start_t)
        pol["start_day"].extend(start_day)
        pol["end_t"].extend([10 ** 6] * len(idx))
        pol["source"].extend([source] * len(idx))
        return np.arange(first, first + len(idx))

    holder0 = rng.random(n) < _sigmoid(
        -0.6 + 0.5 * np.log(income / 30_000) + 0.4 * (age0 > 40) + cfg.adverse_selection * np.log(health)
        - 1.0 * group_cover - 1.5 * has_outside
    )
    idx = np.flatnonzero(holder0)
    lim, ded, opd = choose_package(rng, income[idx], price_sens[idx], health[idx], dependents[idx])
    months_back = rng.integers(1, np.maximum(np.minimum(tenure_months[idx], 120), 2))
    # premiums are re-rated on attained age at each renewal, so the book is priced at today's age
    pids = add_policies(idx, lim, ded, opd, age0[idx], -months_back, rng.integers(0, 28, len(idx)), "initial")

    cur_pol = np.full(n, -1)
    cur_pol[idx] = pids
    cover_from = np.full(n, 10 ** 6)
    cover_from[idx] = -months_back + 1
    cur_limit = np.zeros(n)
    cur_cp = np.zeros(n)
    cur_opd = np.zeros(n, dtype=bool)
    cur_limit[idx], cur_cp[idx], cur_opd[idx] = lim, ded, opd
    used_limit = np.zeros(n)
    last_end = np.full(n, -99)

    # ------------------------------------------------------------- market trend
    seasonal = 0.35 * np.cos(2 * np.pi * (month_of_year - 11.5) / 12)   # tax season: health premiums deductible
    trend_buy = seasonal + np.cumsum(rng.normal(0, 0.05, m))
    trend_buy -= trend_buy.mean()
    claim_season = 1 + 0.15 * np.cos(2 * np.pi * (month_of_year - 8.5) / 12)  # rainy season peak

    # --------------------------------------------------------- monthly simulation
    income_cur = income.astype(float).copy()
    married_cur = married.copy()
    dep_cur = dependents.astype(int).copy()
    group_cur = group_cover.copy()
    employer = np.tile(employer0[:, None], (1, m))
    boost = np.zeros(n)
    can_bonus = occupation != "retired"
    is_salaried = occupation == "salaried"
    ipd0 = cfg.ipd_frequency * cfg.ipd_mean_bill / 12     # monthly mean at the reference point
    opd0 = cfg.opd_frequency * cfg.opd_mean_visit / 12

    shape = (n, m)
    rec = {k: np.zeros(shape) for k in (
        "income", "bonus", "p_buy", "boost", "married", "dependents", "group_cover", "holder",
        "hospital_amt", "hospital_n", "clinic_amt", "clinic_n", "true_pp_ref",
    )}
    event_rows: list[pd.DataFrame] = []
    claim_rows: list[pd.DataFrame] = []

    for t in range(m):
        age_t = age0 + t / 12
        r = cfg.life_event_scale
        if month_of_year[t] == 1:
            used_limit[:] = 0
        covered = (cur_pol >= 0) & (cover_from <= t)

        # hospital admissions, for everyone: a Tweedie month of bills
        plan = np.where(covered, plan_factor(np.where(covered, cur_limit, 1_000_000)), 1.0)
        mu_ipd = ipd_mean(cfg, age_t, health, retired, region_sev) / 12 * claim_season[t] * plan
        rate, shape, scale = tweedie_parts(mu_ipd, ipd0, cfg.ipd_frequency / 12, cfg.ipd_power)
        n_adm = rng.poisson(rate)
        oop = np.zeros(n)      # out of pocket, paid by card at the hospital
        uninsured_bill = np.zeros(n, dtype=bool)
        for k in range(int(n_adm.max())):
            who = np.flatnonzero(n_adm > k)
            bill = rng.gamma(shape, scale[who]).round(0)
            cov = covered[who]
            paid = np.where(
                cov,
                np.minimum((1 - cur_cp[who]) * bill, np.maximum(cur_limit[who] - used_limit[who], 0)),
                0.0,
            )
            used_limit[who] += paid
            if (paid > 0).any():
                sel = paid > 0
                claim_rows.append(pd.DataFrame({
                    "policy_idx": cur_pol[who[sel]], "customer_idx": who[sel], "month_idx": t,
                    "claim_type": "IPD", "billed_amount": bill[sel], "paid_amount": paid[sel].round(0),
                }))
            self_pay = np.where(cov, bill - paid, np.where(group_cur[who], 0.0, bill))
            oop[who] += self_pay
            uninsured_bill[who] |= ~cov & ~group_cur[who]
        rec["hospital_amt"][:, t] = oop
        rec["hospital_n"][:, t] = (oop > 0) * np.maximum(n_adm, 1)

        # outpatient visits: a claim with the OPD rider, otherwise paid at a clinic or pharmacy
        mu_opd = opd_mean(cfg, age_t, health, region_sev) / 12 * claim_season[t]
        rate, shape, scale = tweedie_parts(mu_opd, opd0, cfg.opd_frequency / 12, cfg.opd_power)
        n_opd = rng.poisson(rate)
        opd_cov = covered & cur_opd
        clinic_amt = np.zeros(n)
        for k in range(int(n_opd.max())):
            who = np.flatnonzero(n_opd > k)
            amt = rng.gamma(shape, scale[who]).round(0)
            cov = opd_cov[who]
            if cov.any():
                claim_rows.append(pd.DataFrame({
                    "policy_idx": cur_pol[who[cov]], "customer_idx": who[cov], "month_idx": t,
                    "claim_type": "OPD", "billed_amount": amt[cov], "paid_amount": amt[cov],
                }))
            clinic_amt[who[~cov]] += amt[~cov]
        rec["clinic_amt"][:, t] = clinic_amt
        rec["clinic_n"][:, t] = np.where(opd_cov, 0, n_opd)

        # life events
        bonus_season = 3.0 if month_of_year[t] in (12, 1, 2) else 0.6
        raise_season = 3.0 if month_of_year[t] in (1, 4) else 0.5
        events = {
            "bonus": can_bonus & (rng.random(n) < 0.02 * bonus_season * r),
            "salary_raise": is_salaried & (rng.random(n) < 0.01 * raise_season * r),
            "marriage": ~married_cur & (age_t >= 24) & (age_t <= 45) & (rng.random(n) < 0.008 * r),
            "new_child": married_cur & (age_t <= 45) & (rng.random(n) < 0.012 * r),
            "job_change": is_salaried & (age_t < 58) & (rng.random(n) < 0.006 * r),
            "medical_bill": uninsured_bill,
        }
        income_cur[events["salary_raise"]] *= rng.uniform(1.05, 1.2, events["salary_raise"].sum())
        jc = events["job_change"]
        income_cur[jc] *= rng.uniform(0.95, 1.25, jc.sum())
        employer[jc, t:] = rng.integers(800, 2_000, jc.sum())[:, None]
        lost_group = jc & group_cur & (rng.random(n) < 0.6)
        gained_group = jc & ~group_cur & (rng.random(n) < 0.3)
        group_cur = (group_cur & ~lost_group) | gained_group
        married_cur = married_cur | events["marriage"]
        dep_cur = np.where(events["new_child"], np.minimum(dep_cur + 1, 6), dep_cur)
        bonus = np.where(events["bonus"], _round_to(income_cur * rng.uniform(1, 5, n), 100), 0.0)

        day = rng.integers(0, days_in_month[t], n)
        for name, mask in events.items():
            if mask.any():
                amount = {"bonus": bonus, "medical_bill": oop}.get(name)
                event_rows.append(pd.DataFrame({
                    "customer_idx": np.flatnonzero(mask),
                    "event_date": months[t] + pd.to_timedelta(day[mask], unit="D"),
                    "event_type": name,
                    "amount": amount[mask] if amount is not None else np.nan,
                }))

        # buying, for customers without a policy
        ref_prem = tariff(age_t, *REFERENCE_PACKAGE)
        afford = np.clip(ref_prem / (12 * income_cur), 0.015, None)
        logit = (
            cfg.base_logit_buy
            - cfg.price_effect * price_sens * np.log(afford / 0.03)
            - np.minimum(0.8 * ((age_t - 40) / 14) ** 2, 2.0)
            + 0.35 * (dep_cur > 0) + 0.25 * married_cur
            + 0.8 * ~group_cur
            - 1.5 * has_outside
            + cfg.adverse_selection * np.log(health)
            + trend_buy[t] + boost + re_buy
        )
        eligible = (cur_pol < 0) & (t - last_end >= 3)
        p_buy = np.where(eligible, _sigmoid(logit), 0.0)
        buyers = np.flatnonzero(rng.random(n) < p_buy)
        if len(buyers):
            lim, ded, opd = choose_package(rng, income_cur[buyers], price_sens[buyers], health[buyers],
                                           dep_cur[buyers])
            pids = add_policies(buyers, lim, ded, opd, age_t[buyers], [t] * len(buyers),
                                rng.integers(0, days_in_month[t], len(buyers)), "purchase")
            cur_pol[buyers] = pids
            cover_from[buyers] = t + 1
            cur_limit[buyers], cur_cp[buyers], cur_opd[buyers] = lim, ded, opd
            used_limit[buyers] = 0

        # Life events act from the next month on: buying cover takes a few weeks.
        boost *= TRIGGER_DECAY
        for name, mask in events.items():
            boost += TRIGGER_EFFECT[name] * mask
        boost += LOST_GROUP_COVER_EFFECT * lost_group

        # lapses, for policies already in force
        lapse = covered & (rng.random(n) < cfg.lapse_rate * price_sens)
        for i in np.flatnonzero(lapse):
            pol["end_t"][cur_pol[i]] = t
        cur_pol[lapse] = -1
        cover_from[lapse] = 10 ** 6
        last_end[lapse] = t

        # expected claim cost per year on the reference package (answer key)
        true_pp = ipd_mean(cfg, age_t, health, retired, region_sev)

        for key, val in (
            ("income", income_cur), ("bonus", bonus), ("p_buy", p_buy), ("boost", boost),
            ("married", married_cur), ("dependents", dep_cur), ("group_cover", group_cur),
            ("holder", cur_pol >= 0), ("true_pp_ref", true_pp),
        ):
            rec[key][:, t] = val

    # ------------------------------------------------------------ policies
    P = pd.DataFrame(pol)
    P["policy_id"] = _ids("H", len(P))
    start_month = pd.DatetimeIndex([months[0] + pd.DateOffset(months=int(s)) for s in P.start_t])
    P["start_date"] = start_month + pd.to_timedelta(P.start_day, unit="D")
    P["cover_start"] = start_month + pd.DateOffset(months=1)
    ended = P.end_t < 10 ** 6
    P["end_date"] = pd.NaT
    P.loc[ended, "end_date"] = (
        pd.DatetimeIndex(months[P.loc[ended, "end_t"].to_numpy()]) + pd.offsets.MonthEnd(0)
    ).to_numpy()
    P["end_date"] = pd.to_datetime(P.end_date)
    P["package"] = [Package(int(a), float(b), bool(c)).code for a, b, c in zip(P.limit, P.copay, P.opd)]
    P["customer_id"] = customer_id[P.customer_idx.to_numpy()]
    holdings = P.rename(columns={"limit": "coverage_limit", "opd": "opd_rider", "premium": "annual_premium"})[[
        "policy_id", "customer_id", "package", "coverage_limit", "copay", "opd_rider",
        "annual_premium", "start_date", "cover_start", "end_date", "source",
    ]]
    bought = P[P.source == "purchase"].sort_values(["start_date", "customer_idx"], ignore_index=True)
    purchases = pd.DataFrame({
        "purchase_id": _ids("P", len(bought)),
        "customer_id": bought.customer_id,
        "policy_id": bought.policy_id,
        "purchase_date": bought.start_date,
        "package": bought.package,
        "coverage_limit": bought.limit,
        "copay": bought.copay,
        "opd_rider": bought.opd,
        "annual_premium": bought.premium,
    })

    # ------------------------------------------------------------- claims
    C = pd.concat(claim_rows, ignore_index=True)
    C["claim_date"] = months[C.month_idx.to_numpy()] + pd.to_timedelta(
        rng.integers(0, days_in_month[C.month_idx.to_numpy()]), unit="D")
    C = C.sort_values(["claim_date", "customer_idx"], ignore_index=True)
    claims = pd.DataFrame({
        "claim_id": _ids("K", len(C)),
        "policy_id": P.policy_id.to_numpy()[C.policy_idx.to_numpy()],
        "customer_id": customer_id[C.customer_idx.to_numpy()],
        "claim_date": C.claim_date,
        "claim_type": C.claim_type,
        "billed_amount": C.billed_amount,
        "paid_amount": C.paid_amount,
    })

    # -------------------------------------------------------------- life events
    life_events = pd.concat(event_rows, ignore_index=True).sort_values(
        ["event_date", "customer_idx"], ignore_index=True
    )
    life_events.insert(0, "customer_id", customer_id[life_events.customer_idx.to_numpy()])
    life_events = life_events.drop(columns="customer_idx")

    # ------------------------------------------------------------- transactions
    transactions = _emit_transactions(
        rng=rng, months=months, days_in_month=days_in_month, rec=rec, occupation=occupation,
        savings_propensity=savings_propensity, digital_active=digital_active,
        has_mortgage=has_mortgage, mortgage_balance=mortgage_balance,
        outside_premium=outside_premium, cp_pref=cp_pref, employer=employer, customer_id=customer_id,
    )

    # ------------------------------------------------------------- ground truth
    customer_latent = pd.DataFrame({
        "customer_id": customer_id,
        "health_risk": health.round(4),
        "price_sensitivity": price_sens.round(4),
        "group_cover_start": group_cover,
        "outside_health_cover": has_outside,
        "random_effect_buy": re_buy.round(4),
    })
    truth_monthly = pd.DataFrame({
        "customer_id": np.repeat(customer_id, m),
        "month": np.tile(months, n),
        "income_monthly": rec["income"].ravel().round(2),
        "married": rec["married"].ravel().astype(bool),
        "n_dependents": rec["dependents"].ravel().astype(int),
        "group_cover": rec["group_cover"].ravel().astype(bool),
        "holder": rec["holder"].ravel().astype(bool),
        "trigger_boost": rec["boost"].ravel().round(4),
        "p_buy": rec["p_buy"].ravel().round(6),
        "true_pure_premium_ref": rec["true_pp_ref"].ravel().round(2),
    })
    market = pd.DataFrame({
        "month": months,
        "trend_buy": trend_buy.round(4),
        "claim_season": claim_season.round(4),
    })

    return SyntheticBank(
        customers=customers, holdings=holdings, purchases=purchases, claims=claims,
        transactions=transactions, life_events=life_events, customer_latent=customer_latent,
        truth_monthly=truth_monthly, market=market, config=cfg,
    )


def _emit_transactions(
    *, rng, months, days_in_month, rec, occupation, savings_propensity, digital_active,
    has_mortgage, mortgage_balance, outside_premium, cp_pref, employer, customer_id,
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
            names = names[c, t]
        pieces.append({
            "customer_idx": c, "month_idx": t, "day": day, "amount": np.round(amount, 2),
            "txn_code": txn_code, "direction": direction, "counterparty_type": cp_type,
            "counterparty_name": names,
        })

    salaried = occupation == "salaried"
    business = np.isin(occupation, ["self_employed", "business_owner"])
    retired = occupation == "retired"
    bonus = rec["bonus"]
    employer_name = np.char.add("EMPLOYER-", np.char.zfill(employer.astype(str), 4))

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
    emit(rng.poisson(0.3, (n, m)), income_m * 0.1, txn_code="TRANSFER_IN", direction="in",
         cp_type="own_account", sigma=0.6)
    emit(rng.poisson(1.0, (n, m)), np.full((n, m), 1_500.0), txn_code="TRANSFER_IN",
         direction="in", cp_type="individual", sigma=0.8)

    # saving
    st_rate = (0.2 + 2.5 * savings_propensity) * rng.lognormal(0, 0.6, n)
    st_counts = rng.poisson(np.broadcast_to(st_rate[:, None], (n, m)))
    st_total = income_m * (0.05 + 0.35 * savings_propensity[:, None]) + 0.3 * bonus
    emit(st_counts, st_total / np.maximum(st_counts, 1), txn_code="TRANSFER_OUT",
         direction="out", cp_type="own_account", sigma=0.4)

    # Health cover at other insurers, paid once a year. A quarter is paid from another
    # bank, so it is invisible here.
    visible = (outside_premium > 0) & (rng.random(n) < 0.75)
    renewal_month = rng.integers(1, 13, n)
    annual_counts = visible[:, None] & (months.month.to_numpy()[None, :] == renewal_month[:, None])
    emit(annual_counts, outside_premium[:, None], txn_code="TRANSFER_OUT",
         direction="out", cp_type="insurer", sigma=0.001)
    emit(has_mortgage, (mortgage_balance / 240)[:, None], txn_code="DIRECT_DEBIT",
         direction="out", cp_type="lender", sigma=0.001, day_range=(1, 5))

    # medical spending paid by the customer
    hosp_n = rec["hospital_n"].astype(int)
    emit(hosp_n, rec["hospital_amt"] / np.maximum(hosp_n, 1), txn_code="CARD", direction="out",
         cp_type="hospital", sigma=0.05)
    clinic_n = rec["clinic_n"].astype(int)
    emit(clinic_n, rec["clinic_amt"] / np.maximum(clinic_n, 1), txn_code="CARD", direction="out",
         cp_type="clinic", sigma=0.3)

    # everyday spending
    card_counts = rng.poisson(np.where(digital_active, 4, 2)[:, None] * np.ones((1, m)))
    emit(card_counts, income_m * 0.3 / np.maximum(card_counts, 1), txn_code="CARD",
         direction="out", cp_type="merchant", sigma=0.8)
    emit(rng.poisson(2.0, (n, m)), np.full((n, m), 1_200.0), txn_code="BILL_PAY",
         direction="out", cp_type="biller", sigma=0.6)
    emit(rng.poisson(1.0, (n, m)), np.full((n, m), 2_000.0), txn_code="TRANSFER_OUT",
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
