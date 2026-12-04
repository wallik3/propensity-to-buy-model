"""The dashboard's data layer: one DuckDB file the pipeline fills and the app reads.

Tables
    meta              when it was built, the data's months, the stated assumptions
    strategy_summary  full pipeline vs score only vs mass ads vs nothing
    route_value       the full pipeline's net gain by route
    monthly           per month: leads, ads, clicks, calls, cost, extra revenue, net gain
    branch_month      RM calls per branch per month, against capacity
    journeys          the full pipeline, one row per customer per month, with extra revenue
    journey_log       one row per journey event
    worklist          RM calls per month with the suggested bundle and talking point
    customers         profiles for the RM drill-down
    rm_actions        what RMs recorded (written by the app; kept across rebuilds)

In production the same tables would live in the bank's warehouse; only the
connection would change.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ptb.advisory import Advisor
from ptb.features import build_features_from_bank
from ptb.pipeline import Assumptions, build_inputs, compare, funnel, journey_log, rm_worklist, run_strategies
from ptb.scoring import BacktestConfig, run_backtest

DEFAULT_DB = "data/dashboard.duckdb"
RM_ACTIONS_DDL = """
CREATE TABLE IF NOT EXISTS rm_actions (
    customer_id VARCHAR, month DATE, outcome VARCHAR, note VARCHAR, recorded_by VARCHAR, recorded_at TIMESTAMP
)"""


def build_tables(bank, assumptions: Assumptions | None = None, with_advice: bool = True) -> dict[str, pd.DataFrame]:
    a = assumptions or Assumptions()
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("seasonal",)))
    j = run_strategies(build_inputs(fs, bank, bt.predictions[["customer_id", "month", "line", "pred"]]), a)

    base = j[j.strategy == "none"].set_index(["customer_id", "month"])[["exp_revenue", "exp_buyers"]]
    full = j[j.strategy == "full"].join(base, on=["customer_id", "month"], rsuffix="_base")
    full["extra_revenue"] = full.exp_revenue - full.exp_revenue_base
    full["extra_buyers"] = full.exp_buyers - full.exp_buyers_base
    full["net"] = full.extra_revenue - full.cost

    monthly = full.groupby("month").agg(
        targeted=("targeted", "sum"), hot_leads=("lead_type", lambda s: int((s == "hot").sum())),
        warm_leads=("lead_type", lambda s: int((s == "warm").sum())), ads=("ad_shown", "sum"), clicks=("clicked", "sum"),
        rm_calls=("rm_call", "sum"), retargeted=("retargeted", "sum"), cost=("cost", "sum"),
        extra_revenue=("extra_revenue", "sum"), extra_buyers=("extra_buyers", "sum"), net=("net", "sum")).reset_index()

    branch = full[full.rm_call].groupby(["branch_id", "month"]).size().rename("rm_calls").reset_index()
    branch["capacity"] = a.rm_capacity_per_branch

    worklists = []
    for month in sorted(full.month.unique()):
        adv = Advisor(fs, month=month) if with_advice else None
        wl = rm_worklist(j, month, advisor=adv)
        worklists.append(wl.assign(month=month))
    worklist = pd.concat(worklists, ignore_index=True)

    keep = ["customer_id", "month", "branch_id", "digital", "lead_type", "hot_trigger", "product", "decile",
            "exp_insurance", "exp_investment", "exp_total", "targeted", "ad_shown", "clicked", "rm_call",
            "rm_reason", "rm_over_capacity", "retargeted", "contact_month", "cost", "exp_revenue", "exp_buyers",
            "extra_revenue", "extra_buyers", "net"]
    cust = bank.customers[["customer_id", "age", "gender", "occupation", "income_monthly", "marital_status",
                           "n_dependents", "region", "branch_id", "digital_active", "has_mortgage"]]
    months = sorted(full.month.unique())
    meta = pd.DataFrame([{
        "built_at": pd.Timestamp.now().floor("s"), "first_month": months[0], "last_month": months[-1],
        "customers": int(full.customer_id.nunique()), "assumptions": json.dumps(asdict(a)),
    }])
    return {
        "meta": meta, "strategy_summary": compare(j), "route_value": funnel(j), "monthly": monthly,
        "branch_month": branch, "journeys": full[keep].reset_index(drop=True), "journey_log": journey_log(j),
        "worklist": worklist, "customers": cust,
    }


def write_store(tables: dict[str, pd.DataFrame], db_path: str | Path = DEFAULT_DB) -> Path:
    """Replace every table except rm_actions, which keeps what RMs recorded."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        for name, df in tables.items():
            con.register("_df", df)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df")
            con.unregister("_df")
        con.execute(RM_ACTIONS_DDL)
    return db_path


def build_store(bank, db_path: str | Path = DEFAULT_DB, assumptions: Assumptions | None = None,
                with_advice: bool = True) -> Path:
    t0 = time.perf_counter()
    path = write_store(build_tables(bank, assumptions, with_advice), db_path)
    print(f"dashboard store written to {path} in {time.perf_counter() - t0:.0f}s")
    return path


def record_action(db_path: str | Path, customer_id: str, month, outcome: str, note: str = "",
                  recorded_by: str = "") -> None:
    with duckdb.connect(str(db_path)) as con:
        con.execute(RM_ACTIONS_DDL)
        con.execute("INSERT INTO rm_actions VALUES (?, ?, ?, ?, ?, ?)",
                    [customer_id, pd.Timestamp(month).date(), outcome, note, recorded_by, pd.Timestamp.now().floor("s")])
