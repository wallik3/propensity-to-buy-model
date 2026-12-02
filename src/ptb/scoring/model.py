"""Tweedie revenue models: a GLM (the classic choice) and a gradient-boosted version."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ptb.features import CATEGORICAL_COLUMNS

DEFAULT_POWER = 1.5  # between Poisson (1) and gamma (2): many zeros, skewed positives


class TweedieModel:
    """Predicts expected revenue (zeros included) from the feature panel.

    kind="glm": log-link Tweedie GLM on log-scaled, standardised numerics and one-hot categoricals.
    kind="gbm": LightGBM with the Tweedie objective and native categoricals.

    Tweedie fits with power > 1 do not keep predicted totals equal to actual totals, and the
    boosted model can be off by 2x or more on its own training data. After fitting, a single
    balance factor rescales predictions so the training totals match. Ranking is unchanged.
    """

    def __init__(self, kind: str = "glm", power: float = DEFAULT_POWER, **params):
        if kind not in ("glm", "gbm"):
            raise ValueError("kind must be 'glm' or 'gbm'")
        self.kind, self.power, self.params = kind, power, params

    def _split(self, X: pd.DataFrame) -> tuple[list[str], list[str]]:
        cats = [c for c in X.columns if c in CATEGORICAL_COLUMNS]
        return cats, [c for c in X.columns if c not in cats]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TweedieModel":
        self.columns_ = list(X.columns)
        self.cats_, self.nums_ = self._split(X)
        if self.kind == "glm":
            num = X[self.nums_].to_numpy(dtype=float)
            self.log_cols_ = num.max(axis=0) > 100  # amounts: income, cover, balances
            self.scaler_ = StandardScaler().fit(self._num(num))
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                          sparse_output=False).fit(X[self.cats_])
            params = {"alpha": 0.01, "solver": "newton-cholesky", "max_iter": 300} | self.params
            self.model_ = TweedieRegressor(power=self.power, link="log", **params)
            self.model_.fit(self._glm_matrix(X), y)
        else:
            self.categories_ = {c: pd.Categorical(X[c]).categories for c in self.cats_}
            params = {
                "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 7,
                "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1, "random_state": 0,
            } | self.params
            self.model_ = LGBMRegressor(objective="tweedie", tweedie_variance_power=self.power, **params)
            self.model_.fit(self._gbm_frame(X), y)
        self.balance_ = 1.0
        self.balance_ = float(np.sum(y) / np.sum(self.predict(X)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_]
        if self.kind == "glm":
            raw = self.model_.predict(self._glm_matrix(X))
        else:
            raw = self.model_.predict(self._gbm_frame(X))
        return raw * self.balance_

    def _num(self, num: np.ndarray) -> np.ndarray:
        num = num.copy()
        num[:, self.log_cols_] = np.log1p(np.clip(num[:, self.log_cols_], 0, None))
        return num

    def _glm_matrix(self, X: pd.DataFrame) -> np.ndarray:
        num = self.scaler_.transform(self._num(X[self.nums_].to_numpy(dtype=float)))
        return np.hstack([num, self.encoder_.transform(X[self.cats_])])

    def _gbm_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c], categories=cats)
        return X
