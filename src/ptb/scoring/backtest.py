"""Rolling out-of-time backtest for both models.

At the end of each scoring month T the bank knows outcomes only up to T, so a
model may train on rows whose 3-month target window has closed: months up to
T-3. The backtest refits every month under that rule, scores month T and grades
against the three months that followed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ptb.features import FeatureSet, TARGET_HORIZON
from ptb.scoring.buy import BuyModel
from ptb.scoring.claims import CLAIM_KINDS, TARGETS, PurePremiumModel
from ptb.scoring.metrics import buy_metrics, claim_metrics


@dataclass
class BacktestConfig:
    first_month: int = 11          # first scoring month, as an index (11 = Dec 2024)
    last_month: int | None = None  # default: the last month with a complete target
    min_history: int = 6           # train only on rows with at least 6 months of history


def month_index(panel: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    months = pd.DatetimeIndex(np.sort(panel.month.unique()))
    return months, np.searchsorted(months.values, panel.month.values)


def train_mask(t_idx: np.ndarray, T: int, min_history: int = 6) -> np.ndarray:
    return (t_idx >= min_history - 1) & (t_idx <= T - TARGET_HORIZON)


def scoring_months(panel: pd.DataFrame, cfg: BacktestConfig) -> list[int]:
    months, _ = month_index(panel)
    last = cfg.last_month if cfg.last_month is not None else len(months) - 1 - TARGET_HORIZON
    return list(range(cfg.first_month, last + 1))


def seasonal_factor(fs: FeatureSet, model: BuyModel, T: int) -> float:
    """Actual over predicted buyers for the same three months a year earlier (customers
    scored at T-12, already graded at T). Buying follows the tax season, which a model
    trained on a sliding window gets wrong by up to 40%; this puts the level back.
    Returns 1 when there is no year of history yet."""
    p = fs.panel
    _, t_idx = month_index(p)
    rows = fs.buy_rows.to_numpy() & (t_idx == T - 12) & p.target_complete.to_numpy()
    if T < 12 or not rows.any():
        return 1.0
    pred = model.predict(p.loc[rows, fs.buy_features]).sum()
    return float(np.clip(p.loc[rows, "buy_next3"].sum() / pred, 0.5, 2.0))


def backtest_buy(fs: FeatureSet, models: dict[str, Callable[[], BuyModel]] | None = None,
                 cfg: BacktestConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (metrics per month and model, predictions)."""
    cfg = cfg or BacktestConfig()
    models = models or {"logit": lambda: BuyModel("logit"), "gbm": lambda: BuyModel("gbm")}
    p = fs.panel
    months, t_idx = month_index(p)
    rows = fs.buy_rows.to_numpy()
    feats = fs.buy_features
    metrics, preds = [], []
    for T in scoring_months(p, cfg):
        tr = rows & train_mask(t_idx, T, cfg.min_history)
        te = rows & (t_idx == T)
        y_te = p.loc[te, "buy_next3"].to_numpy()
        for name, make in models.items():
            model = make().fit(p.loc[tr, feats], p.loc[tr, "buy_next3"].to_numpy(), p.loc[tr, "month"])
            prob = model.predict(p.loc[te, feats])
            factor = seasonal_factor(fs, model, T)
            metrics.append({"month": months[T], "model": name, "train_rows": int(tr.sum()),
                            "test_rows": int(te.sum()), "buyers": int(y_te.sum()), **buy_metrics(y_te, prob),
                            "seasonal_factor": factor, "ae_seasonal": float(y_te.sum() / (prob.sum() * factor))})
            preds.append(pd.DataFrame({"customer_id": p.loc[te, "customer_id"].to_numpy(), "month": months[T],
                                       "model": name, "p_buy": prob, "p_buy_cal": np.clip(prob * factor, 0, 1),
                                       "bought": y_te}))
    return pd.DataFrame(metrics), pd.concat(preds, ignore_index=True)


def backtest_claims(fs: FeatureSet, models: dict[str, Callable[[], PurePremiumModel]] | None = None,
                    cfg: BacktestConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (metrics per month and model, predictions)."""
    cfg = cfg or BacktestConfig()
    models = models or {k: (lambda k=k: PurePremiumModel(k)) for k in CLAIM_KINDS}
    p = fs.panel
    months, t_idx = month_index(p)
    rows = fs.claim_rows.to_numpy() & (p.exposure_next3.fillna(0).to_numpy() > 0)
    feats = fs.claim_features
    metrics, preds = [], []
    for T in scoring_months(p, cfg):
        tr = rows & train_mask(t_idx, T, cfg.min_history)
        te = rows & (t_idx == T)
        paid = p.loc[te, "claim_paid_next3"].to_numpy()
        expo = p.loc[te, "exposure_next3"].to_numpy()
        for name, make in models.items():
            model = make().fit(p.loc[tr, feats], p.loc[tr, TARGETS], p.loc[tr, "month"])
            pp = model.predict(p.loc[te, feats])
            metrics.append({"month": months[T], "model": name, "train_rows": int(tr.sum()),
                            "test_rows": int(te.sum()), **claim_metrics(paid, expo, pp)})
            preds.append(pd.DataFrame({"customer_id": p.loc[te, "customer_id"].to_numpy(), "month": months[T],
                                       "model": name, "pure_premium": pp, "exposure": expo, "paid": paid}))
    return pd.DataFrame(metrics), pd.concat(preds, ignore_index=True)
