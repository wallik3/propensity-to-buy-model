import os

import duckdb
import numpy as np
import pandas as pd
import pytest

from ptb.dashboard.store import build_tables, record_action, write_store
from ptb.data import GeneratorConfig, generate

TABLES = {"meta", "strategy_summary", "route_value", "monthly", "branch_month", "journeys", "journey_log",
          "worklist", "customers", "rm_actions"}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("dash")
    bank = generate(GeneratorConfig(n_customers=1500, seed=8))
    bank.save(d / "data")
    tables = build_tables(bank)
    db = write_store(tables, d / "dashboard.duckdb")
    os.environ["PTB_DASHBOARD_DB"] = str(db)
    os.environ["PTB_DATA"] = str(d / "data")
    return db, tables


def test_store_has_every_table(store):
    db, _ = store
    with duckdb.connect(str(db), read_only=True) as con:
        names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert TABLES <= names


def test_monthly_totals_match_journeys(store):
    _, t = store
    j, m = t["journeys"], t["monthly"]
    assert np.isclose(m.net.sum(), j.net.sum())
    assert m.rm_calls.sum() == j.rm_call.sum() == len(t["worklist"])
    full = t["strategy_summary"].set_index("strategy").loc["full"]
    assert np.isclose(full.net_gain, j.net.sum())


def test_rm_actions_survive_a_rebuild(store):
    db, t = store
    row = t["worklist"].iloc[0]
    record_action(db, row.customer_id, row.month, "No answer", "test", "tester")
    write_store(t, db)
    with duckdb.connect(str(db), read_only=True) as con:
        acts = con.execute("SELECT * FROM rm_actions").df()
    assert len(acts) == 1 and acts.outcome.iloc[0] == "No answer"


def test_journey_paths_partition_the_customer_base(store):
    import json

    from ptb.dashboard import journey_view as jv

    _, t = store
    j = jv.annotate(t["journeys"], json.loads(t["meta"].assumptions.iloc[0]))
    assert j.path.notna().all() and j.segment.notna().all()
    paths = jv.path_table(j)
    assert paths.leads.sum() == len(j)
    assert np.isclose(paths.net.sum(), j.net.sum())
    assert np.isclose(paths.cost.sum(), (paths.cost_ads + paths.cost_retarget + paths.cost_rm).sum())
    # no-action journeys cost nothing; every RM call is either direct or after a click
    assert paths[paths.path == "No action"].cost.sum() == 0
    assert (j.first_action == "RM call").sum() + (j.path == "Ad, clicked, RM call").sum() == j.rm_call.sum() + j.rm_over_capacity.sum()
    nodes, links = jv.sankey_links(j)
    seg_out = links[links.source.isin(jv.SEGMENTS)].value.sum()
    assert seg_out == (j.first_action != "No action").sum()


@pytest.mark.parametrize("page", ["overview", "journey_page", "campaigns", "rm_page"])
def test_pages_render_without_errors(store, page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(f"from ptb.dashboard.app import {page}\n{page}()").run(timeout=120)
    assert not at.exception, at.exception
    assert len(at.title) == 1
