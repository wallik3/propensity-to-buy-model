"""Simulated price test: how much take-up falls when the price rises.

The tariff never moved in the bank's history, so its models cannot say how buyers
respond to price. The buy model has a premium-to-income feature, but that mixes
price with income and age, and it implies a response about half the true one.
Before it prices by segment, the bank runs a test for three months: the top
TEST_SIZE leads of the ML grid each month get an SMS offer of the standard plan at
a price drawn at random from TEST_LOADINGS. SMS keeps the test cheap enough to be
large. Because the price is random, the fall in take-up across prices measures the
price response directly. Fit by maximum likelihood on the test's outcomes:

    logit P(buy) = logit(p_buy) + a - e * log(loading)

e goes into the economics (price_response) for the LP.

Simulated: outcomes are drawn from the answer key (ptb.bandit.env.conversion), where
each customer's response is the generator's price coefficient times their hidden
price sensitivity, which is higher for lower incomes and for healthier customers.
The test measures the average; the LP uses it for every segment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ptb.bandit.channel import CHANNEL_COST, CHANNELS, channel_lifts
from ptb.bandit.env import build_episodes, conversion
from ptb.data.generator import GeneratorConfig
from ptb.features import FeatureSet
from ptb.packages import Economics
from ptb.pipeline.run import PipelineConfig, run_month
from ptb.segment import fit_segments

TEST_LOADINGS = Economics().loadings   # every price the LP may set
TEST_MONTHS = (8, 9, 10)   # Sep to Nov 2024, the three months before the pipeline starts
TEST_SIZE = 5_000          # SMS offers a month
TEST_CHANNEL = "SMS"


@dataclass(frozen=True)
class PriceTest:
    elasticity: float          # e: take-up log-odds lost per log of price
    se: float                  # its standard error
    offers: int
    sales: int
    cost: float                # THB spent on the offers
    by_loading: pd.DataFrame   # offers, sales, bought rate and the fit's rate per test price
    true_elasticity: float     # answer key: mean response of the tested leads (for checking only)

    def apply(self, econ: Economics) -> Economics:
        return replace(econ, price_response=self.elasticity)


def price_test_leads(fs: FeatureSet, purchases: pd.DataFrame, months=TEST_MONTHS, size: int = TEST_SIZE,
                     cfg: PipelineConfig | None = None) -> pd.DataFrame:
    """The top `size` leads of the ML grid (standard plan at list) in each test month."""
    cfg = replace(cfg or PipelineConfig(), capacity=size)
    segmenter, _ = fit_segments(fs, months[0])
    return pd.concat([run_month(fs, purchases, T, segmenter, cfg).baselines["ML grid"] for T in months],
                     ignore_index=True)


def run_price_test(bank, leads: pd.DataFrame, econ: Economics, loadings=TEST_LOADINGS,
                   seed: int = 0) -> PriceTest:
    """Offer each lead the standard plan at a random price and fit the price response."""
    rng = np.random.default_rng(seed)
    ep = build_episodes(bank, leads, econ)
    ep = replace(ep, lift=channel_lifts(ep.lead)[:, CHANNELS.index(TEST_CHANNEL)])
    n = len(ep.p3)
    load = rng.choice(np.asarray(loadings, dtype=float), n)
    test = replace(ep, loading=ep.loading * load[:, None], premium=ep.premium * load[:, None])
    bought = (rng.random(n) < conversion(test, 0, econ)).astype(float)

    p = np.clip(leads.p_buy.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    offset = np.log(p / (1 - p))
    X = np.column_stack([np.ones(n), np.log(load)])
    beta, se = _logit(X, bought, offset)

    fitted = 1 / (1 + np.exp(-(offset + X @ beta)))
    by_loading = (pd.DataFrame({"loading": load, "bought": bought, "fitted": fitted})
                  .groupby("loading").agg(offers=("bought", "size"), sales=("bought", "sum"),
                                          bought_rate=("bought", "mean"), fitted_rate=("fitted", "mean"))
                  .reset_index())
    true = GeneratorConfig().price_effect * ep.price_sens
    return PriceTest(elasticity=float(-beta[1]), se=float(se[1]), offers=n, sales=int(bought.sum()),
                     cost=n * CHANNEL_COST[TEST_CHANNEL], by_loading=by_loading, true_elasticity=float(true.mean()))


def _logit(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression with an offset, by Newton's method. Returns (coefficients, standard errors)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(offset + X @ beta)))
        hess = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hess, X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta, np.sqrt(np.diag(np.linalg.inv(hess)))
