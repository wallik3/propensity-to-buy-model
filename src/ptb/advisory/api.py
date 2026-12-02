"""HTTP API for RMs: uvicorn ptb.advisory.api:app

GET /advice/{customer_id}?budget=...   advice for one customer
GET /peer-groups                        the peer groups and their cover benchmarks
GET /health                             readiness
"""

from __future__ import annotations

import os
from functools import lru_cache

from ptb.advisory.advisor import Advisor


@lru_cache(maxsize=1)
def get_advisor() -> Advisor:
    from ptb.data import GeneratorConfig, SyntheticBank, generate
    from ptb.features import build_features_from_bank

    data = os.environ.get("PTB_DATA", "data/synthetic")
    try:
        bank = SyntheticBank.load(data)
    except FileNotFoundError:
        bank = generate(GeneratorConfig())
    return Advisor(build_features_from_bank(bank))


def create_app(advisor: Advisor | None = None):
    from fastapi import FastAPI, HTTPException, Query

    app = FastAPI(title="RM advisory", version="0.1.0")
    adv = advisor

    def current() -> Advisor:
        return adv if adv is not None else get_advisor()

    @app.get("/health")
    def health():
        return {"status": "ok", "as_of": f"{current().month:%Y-%m}"}

    @app.get("/peer-groups")
    def peer_groups():
        g = current().peers.groups_.reset_index()
        return g.round(2).to_dict(orient="records")

    @app.get("/advice/{customer_id}")
    def advice(customer_id: str, budget: float | None = Query(None, gt=0, description="THB a year")):
        a = current()
        if customer_id not in a.rows.index:
            raise HTTPException(404, f"Customer {customer_id} not found")
        return a.advise(customer_id, budget=budget)

    return app


try:
    app = create_app()
except ImportError:  # fastapi not installed
    app = None
