"""Design matrix for the GLMs: log-scaled, standardised numerics and one-hot categoricals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ptb.features import CATEGORICAL_COLUMNS

# Rating factors with a handful of levels, coded as categories rather than numbers.
AS_CATEGORY = ["coverage_limit", "deductible"]


class GLMDesign:
    def fit(self, X: pd.DataFrame) -> "GLMDesign":
        self.columns_ = list(X.columns)
        self.cats_ = [c for c in X.columns if c in CATEGORICAL_COLUMNS or c in AS_CATEGORY]
        self.nums_ = [c for c in X.columns if c not in self.cats_]
        num = X[self.nums_].to_numpy(dtype=float)
        self.log_cols_ = num.max(axis=0) > 100  # amounts: income, balances, bills
        self.scaler_ = StandardScaler().fit(self._num(num))
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                      sparse_output=False).fit(self._cat(X))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_]
        num = self.scaler_.transform(self._num(X[self.nums_].to_numpy(dtype=float)))
        return np.hstack([num, self.encoder_.transform(self._cat(X))])

    def feature_names(self) -> list[str]:
        return self.nums_ + list(self.encoder_.get_feature_names_out(self.cats_))

    def _num(self, num: np.ndarray) -> np.ndarray:
        num = num.copy()
        num[:, self.log_cols_] = np.log1p(np.clip(num[:, self.log_cols_], 0, None))
        return num

    def _cat(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.cats_].astype(str)


def gbm_frame(X: pd.DataFrame, categories: dict[str, pd.Index] | None = None) -> tuple[pd.DataFrame, dict]:
    """LightGBM input with pandas categoricals; pass the training categories when predicting."""
    X = X.copy()
    cats = categories or {c: pd.Categorical(X[c]).categories for c in X.columns if c in CATEGORICAL_COLUMNS}
    for c, levels in cats.items():
        X[c] = pd.Categorical(X[c], categories=levels)
    return X, cats
