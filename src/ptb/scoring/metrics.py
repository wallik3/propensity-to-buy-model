"""Metrics for revenue scores: ranking (capture, Gini), calibration (A/E) and fit (deviance)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_tweedie_deviance


def capture(actual: np.ndarray, score: np.ndarray, frac: float) -> float:
    """Share of actual revenue earned by the top `frac` of customers ranked by score."""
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
    """Gini of the score's revenue curve relative to a perfect ranking: 1 is perfect, 0 is random."""
    if np.asarray(actual).sum() <= 0:
        return np.nan
    return _gini(actual, score) / _gini(actual, actual)


def ae_ratio(actual: np.ndarray, pred: np.ndarray) -> float:
    """Actual over expected. 1.0 means the predicted total was right."""
    return float(np.sum(actual) / np.sum(pred))


def tweedie_deviance(actual: np.ndarray, pred: np.ndarray, power: float) -> float:
    return float(mean_tweedie_deviance(actual, np.maximum(pred, 1e-9), power=power))


def score_metrics(actual: np.ndarray, pred: np.ndarray, power: float) -> dict:
    return {
        "ae_ratio": ae_ratio(actual, pred),
        "capture_10": capture(actual, pred, 0.10),
        "capture_20": capture(actual, pred, 0.20),
        "gini": normalized_gini(actual, pred),
        "deviance": tweedie_deviance(actual, pred, power),
    }
