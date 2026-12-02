"""Rolling backtest and month-end scoring.

At the end of each scoring month T the bank knows revenue only up to T, so a
model may train on rows whose 3-month target window has closed: months up to
T-3. The backtest refits every month under that rule, scores month T, applies
each trend adjustment, and grades against the revenue that followed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ptb.features import FeatureSet
from ptb.features.panel import TARGET_HORIZON
from ptb.scoring.adjust import METHODS, monthly_revenue, trend_factor
from ptb.scoring.metrics import score_metrics
from ptb.scoring.model import DEFAULT_POWER, TweedieModel

LINES = ("insurance", "investment")


@dataclass
class BacktestConfig:
    first_month: int = 11          # first scoring month, as an index (11 = Dec 2024)
    last_month: int | None = None  # default: the last month with a complete target
    min_history: int = 6           # train only on rows with at least 6 months of history
    kind: str = "glm"
    power: float = DEFAULT_POWER
    methods: tuple[str, ...] = METHODS
    shrink: float = 0.5            # factor ** shrink; below 1 damps month-to-month noise
    model_params: dict = field(default_factory=dict)


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    factors: pd.DataFrame
    config: BacktestConfig

    def summary(self) -> pd.DataFrame:
        """Metrics averaged over scoring months, with deviance change against no adjustment."""
        s = self.metrics.groupby(["line", "method"], sort=False)[
            ["ae_ratio", "capture_10", "capture_20", "gini", "deviance"]].mean()
        base = s.xs("none", level="method").deviance
        s["deviance_vs_none"] = s.deviance / base.reindex(s.index.get_level_values("line")).to_numpy() - 1
        s["ae_error"] = (self.metrics.assign(err=(self.metrics.ae_ratio - 1).abs())
                         .groupby(["line", "method"], sort=False).err.mean())
        return s.reset_index()


def _month_index(panel: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    months = pd.DatetimeIndex(np.sort(panel.month.unique()))
    return months, np.searchsorted(months.values, panel.month.values)


def fit_and_score(fs: FeatureSet, purchases: pd.DataFrame, T: int, *, kind: str = "glm",
                  power: float = DEFAULT_POWER, methods=METHODS, min_history: int = 6,
                  shrink: float = 1.0, model_params: dict | None = None) -> dict:
    """Train on everything known at the end of month T and score month T.

    Returns {line: {"model", "customer_id", "raw", "factors": {method: f}}}.
    """
    panel = fs.panel
    months, t_idx = _month_index(panel)
    feats = fs.feature_columns
    train = (t_idx >= min_history - 1) & (t_idx <= T - TARGET_HORIZON)
    if not train.any():
        raise ValueError(f"no complete training rows before month {T}")
    score, lag = t_idx == T, t_idx == T - TARGET_HORIZON
    known = purchases[purchases.purchase_date < months[T] + pd.offsets.MonthBegin(1)]
    out = {}
    for line in LINES:
        model = TweedieModel(kind, power, **(model_params or {})).fit(
            panel.loc[train, feats], panel.loc[train, f"rev_{line}_next3"].to_numpy())
        raw = model.predict(panel.loc[score, feats])
        raw_lag = model.predict(panel.loc[lag, feats])
        rev = monthly_revenue(known, months, line)
        factors = {m: trend_factor(m, revenue=rev, t=T, pred_total_now=raw.sum(),
                                   pred_total_lag3=raw_lag.sum()) ** shrink for m in methods}
        out[line] = {"model": model, "customer_id": panel.loc[score, "customer_id"].to_numpy(),
                     "raw": raw, "factors": factors}
    return out


def run_backtest(fs: FeatureSet, purchases: pd.DataFrame, config: BacktestConfig | None = None) -> BacktestResult:
    cfg = config or BacktestConfig()
    panel = fs.panel
    months, t_idx = _month_index(panel)
    last = cfg.last_month if cfg.last_month is not None else len(months) - 1 - TARGET_HORIZON
    preds, metrics, factors = [], [], []
    for T in range(cfg.first_month, last + 1):
        scored = fit_and_score(fs, purchases, T, kind=cfg.kind, power=cfg.power, methods=cfg.methods,
                               min_history=cfg.min_history, shrink=cfg.shrink,
                               model_params=cfg.model_params)
        rows = panel.loc[t_idx == T]
        totals = {m: 0.0 for m in cfg.methods}
        actual_total = np.zeros(len(rows))
        for line, s in scored.items():
            actual = rows[f"rev_{line}_next3"].to_numpy()
            actual_total = actual_total + actual
            for method, f in s["factors"].items():
                pred = s["raw"] * f
                totals[method] = totals[method] + pred
                metrics.append({"month": months[T], "line": line, "method": method, "factor": f,
                                **score_metrics(actual, pred, cfg.power)})
                factors.append({"month": months[T], "line": line, "method": method, "factor": f})
                preds.append(pd.DataFrame({"customer_id": s["customer_id"], "month": months[T],
                                           "line": line, "method": method, "pred": pred, "actual": actual}))
        for method, pred in totals.items():
            metrics.append({"month": months[T], "line": "total", "method": method, "factor": np.nan,
                            **score_metrics(actual_total, pred, cfg.power)})
    return BacktestResult(
        predictions=pd.concat(preds, ignore_index=True),
        metrics=pd.DataFrame(metrics),
        factors=pd.DataFrame(factors),
        config=cfg,
    )
