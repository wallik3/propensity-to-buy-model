"""Metrics: ranking (capture, Gini, AUC), calibration (A/E) and fit (deviance, Brier)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, mean_tweedie_deviance, roc_auc_score


def capture(actual: np.ndarray, score: np.ndarray, frac: float) -> float:
    """Share of the actual total (buyers, or claims paid) in the top `frac` of rows by score."""
    actual = np.asarray(actual, dtype=float)
    total = actual.sum()
    if total <= 0:
        return np.nan
    k = int(np.ceil(frac * len(actual)))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(actual[top].sum() / total)


def _gini(actual: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-np.asarray(score), kind="stable")
    a = np.asarray(actual, dtype=float)[order]
    cum = np.cumsum(a) / a.sum()
    n = len(a)
    return float(cum.sum() / n - (n + 1) / (2 * n))


def normalized_gini(actual: np.ndarray, score: np.ndarray) -> float:
    """Gini of the score's curve relative to a perfect ranking: 1 is perfect, 0 is random."""
    if np.asarray(actual).sum() <= 0:
        return np.nan
    return _gini(actual, score) / _gini(actual, actual)


def ae_ratio(actual: np.ndarray, pred: np.ndarray) -> float:
    """Actual over expected. 1.0 means the predicted total was right."""
    return float(np.sum(actual) / np.sum(pred))


def buy_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    return {
        "auc": float(roc_auc_score(y, p)),
        "capture_10": capture(y, p, 0.10),
        "capture_30": capture(y, p, 0.30),
        "ae_ratio": ae_ratio(y, p),
        "brier": float(brier_score_loss(y, p)),
    }


def claim_metrics(paid: np.ndarray, exposure: np.ndarray, pp: np.ndarray, power: float = 1.5) -> dict:
    """paid: claims in the window; exposure: months of cover; pp: predicted claims per month."""
    pred = pp * exposure
    return {
        "gini": normalized_gini(paid, pred),
        "capture_10": capture(paid, pred, 0.10),
        "capture_20": capture(paid, pred, 0.20),
        "ae_ratio": ae_ratio(paid, pred),
        "deviance": float(mean_tweedie_deviance(paid / exposure, np.maximum(pp, 1e-9),
                                                sample_weight=exposure, power=power)),
        "decile_error": decile_error(paid, pred),
    }


def decile_error(paid: np.ndarray, pred: np.ndarray, k: int = 10) -> float:
    """Average |actual / expected - 1| over k bands of equal predicted claims, ordered by
    prediction: 0 when the model is right at every level of risk, not just on average."""
    order = np.argsort(pred, kind="stable")
    cum = np.cumsum(pred[order])
    band = np.minimum((cum / cum[-1] * k).astype(int), k - 1)
    a = np.bincount(band, paid[order], minlength=k)
    e = np.bincount(band, pred[order], minlength=k)
    return float(np.mean(np.abs(a / np.maximum(e, 1e-9) - 1)))
