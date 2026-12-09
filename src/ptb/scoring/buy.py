"""Buy propensity: the chance a customer without a policy buys one in the next 3 months."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from ptb.scoring.design import GLMDesign, gbm_frame

BUY_KINDS = ("logit", "gbm")
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.5)   # inverse ridge strength for the logit
VALIDATION_MONTHS = 3


class BuyModel:
    """kind="logit": logistic regression on the GLM design matrix.
    kind="gbm": LightGBM classifier with native categoricals."""

    def __init__(self, kind: str = "logit", **params):
        if kind not in BUY_KINDS:
            raise ValueError(f"kind must be one of {BUY_KINDS}")
        self.kind, self.params = kind, params

    def fit(self, X: pd.DataFrame, y: np.ndarray, month=None) -> "BuyModel":
        """With the rows' months (logit only), the ridge strength is chosen first: fit on all
        but the last VALIDATION_MONTHS months, keep the C with the lowest log loss on those,
        refit on everything (with too few months to hold any out, the default C is kept).
        Strong shrinkage matters here: a lightly penalised logit ranks
        as well but is overconfident out of time (its top scores come true less often)."""
        self.columns_ = list(X.columns)
        y = np.asarray(y, dtype=int)
        if self.kind == "logit":
            self.design_ = GLMDesign().fit(X)
            D = self.design_.transform(X)
            params = {"C": 0.003, "max_iter": 2000} | self.params
            if month is not None and "C" not in self.params and len(np.unique(month)) > VALIDATION_MONTHS:
                month = np.asarray(month)
                val = month >= np.sort(np.unique(month))[-VALIDATION_MONTHS]
                losses = {c: log_loss(y[val], LogisticRegression(**(params | {"C": c})).fit(D[~val], y[~val])
                                      .predict_proba(D[val])[:, 1], labels=[0, 1]) for c in C_GRID}
                params["C"] = min(losses, key=losses.get)
            self.C_ = params["C"]
            self.model_ = LogisticRegression(**params).fit(D, y)
        else:
            Xg, self.categories_ = gbm_frame(X)
            params = {
                "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
                "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1, "random_state": 0,
            } | self.params
            self.model_ = LGBMClassifier(**params).fit(Xg, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_]
        if self.kind == "logit":
            return self.model_.predict_proba(self.design_.transform(X))[:, 1]
        return self.model_.predict_proba(gbm_frame(X, self.categories_)[0])[:, 1]

    def coefficients(self) -> pd.Series:
        """Standardised logistic coefficients (logit only), largest effect first."""
        coef = pd.Series(self.model_.coef_[0], index=self.design_.feature_names())
        return coef.reindex(coef.abs().sort_values(ascending=False).index)
