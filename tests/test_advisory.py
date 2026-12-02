import numpy as np
import pandas as pd
import pytest

from ptb.advisory import Advisor, Customer, Weights, solve
from ptb.advisory.evaluate import latency, peer_benchmark_check
from ptb.data import GeneratorConfig, generate
from ptb.features import build_features_from_bank

MONTH = pd.Timestamp("2025-06-01")


@pytest.fixture(scope="module")
def bank():
    return generate(GeneratorConfig(n_customers=2000, seed=4))


@pytest.fixture(scope="module")
def adv(bank):
    return Advisor(build_features_from_bank(bank), month=MONTH)


@pytest.fixture(scope="module")
def sample(adv):
    ids = adv.rows.sample(300, random_state=0).index
    return {cid: adv.advise(cid) for cid in ids}


def test_optimizer_respects_budget_and_eligibility():
    young = Customer(age=30, income_monthly=30_000, coverage_gap=3_000_000, has_health=False)
    b = solve(young, budget=18_000)
    assert b.premium <= 18_000 + 1e-6
    assert {i["product"] for i in b.items} >= {"term_life"}
    old = Customer(age=64, income_monthly=30_000, coverage_gap=1_000_000, has_health=True)
    products = {i["product"] for i in solve(old, budget=40_000).items}
    assert "term_life" not in products and "endowment" not in products and "health" not in products


def test_policies_meet_minimum_size():
    c = Customer(age=35, income_monthly=20_000, coverage_gap=150_000, has_health=True, saver_score=0.9)
    for budget in (2_000, 12_000, 30_000):
        for item in solve(c, budget, Weights()).items:
            assert item["sum_assured"] >= 100_000


def test_tiny_budget_still_returns_a_valid_bundle():
    c = Customer(age=40, income_monthly=25_000, coverage_gap=2_000_000, has_health=False)
    b = solve(c, budget=50)
    assert b.status == "optimal" and b.items == [] and b.premium == 0


def test_bundles_fit_their_budgets_and_nest(sample):
    for a in sample.values():
        covers = []
        for b in a["bundles"]:
            assert b["annual_premium"] <= b["budget"] + 1e-6
            assert b["status"] == "optimal"
            covers.append(min(b["new_life_cover"], a["coverage"]["gap"]))
        # a bigger budget never buys meaningfully less protection (two 10k roundings at most)
        assert covers[1] >= covers[0] - 20_000 and covers[2] >= covers[1] - 20_000


def test_no_health_plan_for_customers_who_have_one(sample):
    for a in sample.values():
        if a["coverage"]["has_health"]:
            assert all(i["product"] != "health" for b in a["bundles"] for i in b["items"])


def test_peer_groups(adv):
    g = adv.peers.groups_
    assert len(g) == adv.peers.k and g["size"].sum() == len(adv.rows)
    assert g.name.is_unique
    assert adv.bench.peer_percentile.between(0, 1).all()


def test_peer_percentile_tracks_true_gap(adv, bank):
    assert peer_benchmark_check(adv, bank) < -0.6


def test_advice_shape_and_custom_budget(adv):
    cid = adv.rows.index[0]
    a = adv.advise(cid, budget=25_000)
    assert [b["name"] for b in a["bundles"]] == ["Essential", "Balanced", "Comprehensive", "Custom"]
    assert a["bundles"][-1]["budget"] == pytest.approx(25_000)
    assert a["talking_points"] and a["peers"]["name"]
    assert a["coverage"]["gap"] == pytest.approx(max(0.0, a["coverage"]["need"] - a["coverage"]["current"]))


def test_responds_well_under_a_second(adv):
    t = latency(adv, n=50)
    assert t["p95_ms"] < 300


def test_api(adv):
    from fastapi.testclient import TestClient

    from ptb.advisory.api import create_app

    client = TestClient(create_app(adv))
    cid = adv.rows.index[3]
    r = client.get(f"/advice/{cid}", params={"budget": 15000})
    assert r.status_code == 200 and r.json()["customer_id"] == cid
    assert len(r.json()["bundles"]) == 4
    assert client.get("/advice/NOPE").status_code == 404
    assert len(client.get("/peer-groups").json()) == adv.peers.k
