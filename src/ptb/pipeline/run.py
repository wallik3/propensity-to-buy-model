"""The monthly flow: score -> grid -> segments -> package LP -> contact list.

At the end of each month T, using only data known by then:

1. Score every customer (buy chance, buy tier, temperature, pure premium, risk level).
2. Assign segments (behaviour bins x risk level). The bins are fitted once, at the
   first month, and kept, so a segment means the same thing all year.
3. Solve the package LP: one package and price (a loading on the list price) per
   segment, or none, and the runner-up package. The price response comes from the
   price test (ptb.pipeline.pricing), passed in through the economics.
4. Build the contact list: prospects in segments with a package, in order of the
   3x3 grid (buy tier, then temperature, by measured buy rate), keeping only leads
   whose expected value is positive, up to the monthly capacity.

The channel bandit (ptb.bandit.channel) then learns, per cell of the grid, which
contact channel sells best.

For the before/after comparison each month also gets two contact lists of the same
size that offer the bank's standard plan (1M, no copay, no OPD) at list price:
the temperature rules alone (hot, then warm, then cold, in random order within
each), and the ML grid (buy tier, then temperature) without the LP.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ptb.data.products import CATALOG, REFERENCE_PACKAGE, Package, tariff
from ptb.features import FeatureSet
from ptb.packages import Economics, package_appeal, package_matrix, runner_up, solve
from ptb.packages.optimize import offer_take_up
from ptb.scoring import fit_models, score_month, with_package
from ptb.segment import Segmenter, fit_segments

# Contact order on the 3x3 grid, by measured buy rate (notebook 03): tier first, then temperature.
GRID_ORDER = [(t, b) for b in ("high", "medium", "low") for t in ("hot", "warm", "cold")]
PACKAGES = {pk.code: pk for pk in CATALOG}


@dataclass
class PipelineConfig:
    first_month: int = 11            # Dec 2024
    last_month: int | None = None    # default: last month with a complete target
    capacity: int = 1_500            # offers per month
    econ: Economics = field(default_factory=Economics)


@dataclass
class MonthResult:
    month: pd.Timestamp
    scores: pd.DataFrame       # every customer
    matrix: pd.DataFrame       # LP inputs per (segment, package)
    plan: pd.DataFrame         # LP answer per segment
    second: pd.DataFrame       # runner-up per segment
    leads: pd.DataFrame        # the contact list
    baselines: dict[str, pd.DataFrame] = field(default_factory=dict)  # simpler lists to compare with
    models: tuple | None = field(default=None, repr=False)  # (BuyModel, PurePremiumModel) fit at this month


def grid_rank(temperature: pd.Series, tier: pd.Series) -> np.ndarray:
    order = {cell: i for i, cell in enumerate(GRID_ORDER)}
    return np.array([order.get((t, b), len(order)) for t, b in zip(temperature, tier)])


def run_month(fs: FeatureSet, purchases: pd.DataFrame, T: int, segmenter: Segmenter,
              cfg: PipelineConfig) -> MonthResult:
    p = fs.panel
    months = np.sort(p.month.unique())
    econ = cfg.econ
    buy, claims = fit_models(fs, T)
    scores = score_month(fs, T, models=(buy, claims))
    pT = p[p.month == months[T]]
    scores["segment"] = segmenter.assign(scores, pT)
    scores["bin"] = scores.segment.str.split("-").str[0]

    pros = scores[scores.eligible_buy].merge(pT[["customer_id", "digital_active", *fs.claim_features]], on="customer_id")
    X = pros[fs.claim_features]
    appeal = package_appeal(purchases, p, segmenter, months[T])
    matrix = package_matrix(pros, X, claims, appeal, econ)
    plan = solve(matrix, econ)
    second = runner_up(matrix, plan, econ)

    best = plan.set_index("segment")
    offered = (pros.segment.map(best.package) != "none").to_numpy()
    leads = pros.loc[offered, ["customer_id", "month", "segment", "bin", "temperature", "temperature_trigger",
                               "buy_tier", "risk_level", "p_buy", "pp_ref", "income_est", "digital_active"]].copy()
    ru = second.set_index("segment")
    for pre, table in (("", best), ("ru_", ru)):
        leads[f"{pre}package"] = leads.segment.map(table.package).to_numpy()
        leads[f"{pre}loading"] = leads.segment.map(table.loading).to_numpy()
        leads = _price_leads(leads, X.loc[offered], claims, appeal, econ, pre)
    leads["grid_rank"] = grid_rank(leads.temperature, leads.buy_tier)
    leads = leads[leads.ev_model > 0].sort_values(["grid_rank", "ev_model"], ascending=[True, False])
    leads = leads.head(cfg.capacity).reset_index(drop=True)

    n = min(cfg.capacity, len(pros))
    ref = Package(*REFERENCE_PACKAGE).code
    cols = ["customer_id", "month", "segment", "bin", "temperature", "temperature_trigger",
            "buy_tier", "risk_level", "p_buy", "pp_ref", "income_est", "digital_active"]
    temp_rank = pros.temperature.map({"hot": 0, "warm": 1, "cold": 2}).to_numpy()
    shuffle = np.random.default_rng(T).random(len(pros))
    pick = {"rules only": np.lexsort((shuffle, temp_rank))[:n],
            "ML grid": np.lexsort((-pros.p_buy.to_numpy(), grid_rank(pros.temperature, pros.buy_tier)))[:n]}
    baselines = {}
    for name, idx in pick.items():
        b = pros.iloc[idx][cols].assign(package=ref, loading=1.0)
        baselines[name] = _price_leads(b, X.iloc[idx], claims, appeal, econ).reset_index(drop=True)
    return MonthResult(month=pd.Timestamp(months[T]), scores=scores, matrix=matrix, plan=plan, second=second,
                       leads=leads, baselines=baselines, models=(buy, claims))


def _price_leads(leads: pd.DataFrame, X: pd.DataFrame, claims, appeal: pd.DataFrame, econ: Economics,
                 prefix: str = "") -> pd.DataFrame:
    """Add premium (loading included), predicted annual cost, appeal and the model's expected
    value per lead, for the package in `{prefix}package` at `{prefix}loading`."""
    leads = leads.copy()
    n = len(leads)
    prem, cost, app = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    codes = leads[f"{prefix}package"].fillna("none").to_numpy()
    load = leads[f"{prefix}loading"].fillna(1.0).to_numpy(dtype=float)
    for code in set(codes) - {"none"}:
        pk, sel = PACKAGES[code], codes == code
        prem[sel] = tariff(X.age.to_numpy()[sel], pk.limit, pk.copay, pk.opd) * load[sel]
        cost[sel] = 12 * claims.predict(with_package(X[sel], pk.limit, pk.copay, pk.opd))
        app[sel] = appeal.loc[leads.bin.to_numpy()[sel], code].to_numpy()
    leads[f"{prefix}premium"], leads[f"{prefix}pred_cost"], leads[f"{prefix}appeal"] = prem, cost, app
    take = offer_take_up(leads.p_buy.to_numpy(), np.nan_to_num(app), econ, load)
    ev = take * (prem * (1 - econ.expense_ratio) - cost) * econ.policy_years - econ.contact_cost
    leads[f"{prefix}ev_model"] = ev
    return leads


def run_pipeline(fs: FeatureSet, purchases: pd.DataFrame, cfg: PipelineConfig | None = None
                 ) -> tuple[Segmenter, pd.DataFrame, list[MonthResult]]:
    """Run every month from first_month on. Returns (segmenter, attribute ranking, months)."""
    cfg = cfg or PipelineConfig()
    months = np.sort(fs.panel.month.unique())
    last = cfg.last_month if cfg.last_month is not None else len(months) - 4
    segmenter, ranking = fit_segments(fs, cfg.first_month)
    results = [run_month(fs, purchases, T, segmenter, cfg) for T in range(cfg.first_month, last + 1)]
    return segmenter, ranking, results
