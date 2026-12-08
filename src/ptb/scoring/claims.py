"""Pure premium: expected claims paid per month of cover.

Pure premium = claim frequency x claim severity. Two ways to model it:

tweedie   one Tweedie GLM (log link) on claims per month of cover, weighted by
          months of cover. Power between 1 (Poisson) and 2 (gamma) handles the
          mass of zeros and the long right tail in one model.
poisson   the same GLM with power 1.
freqsev   separate models per benefit, the classic actuarial split:
          inpatient frequency (Poisson, months of cover as weight) x inpatient
          severity (gamma, number of claims as weight), plus the same pair for
          outpatient claims on policies with the OPD rider. The deductible and
          the limit are not learned as coefficients: they enter as fixed offsets
          from the distribution of hospital bills (a layer curve), because a few
          hundred claims are too few to learn them reliably. A deductible removes
          the bills below it (frequency) and the first part of the rest
          (severity); a limit caps the largest bills (severity).
gbm       LightGBM with the Tweedie objective, for comparison.

Every kind is rescaled after fitting so predicted claims match actual claims on
the training rows (the "balance" factor). Ranking is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor

from ptb.data.products import REFERENCE_PACKAGE
from ptb.scoring.design import GLMDesign, gbm_frame

CLAIM_KINDS = ("tweedie", "poisson", "freqsev", "gbm")
DEFAULT_POWER = 1.5
GLM_PARAMS = {"alpha": 0.01, "solver": "newton-cholesky", "max_iter": 300}
TARGETS = ["exposure_next3", "claim_paid_next3", "ipd_count_next3", "ipd_paid_next3",
           "opd_count_next3", "opd_paid_next3"]


def _glm(cls, X: np.ndarray, y: np.ndarray, w: np.ndarray, **kw):
    return cls(**(GLM_PARAMS | kw)).fit(X, y, sample_weight=w)


class LayerCurve:
    """Expected payment per hospital bill for a deductible and limit, from bills on
    policies without a deductible (so the small bills are all there)."""

    def __init__(self, bills: np.ndarray):
        self.x = np.sort(np.asarray(bills, dtype=float))
        ref_lim, ref_ded = REFERENCE_PACKAGE[0], REFERENCE_PACKAGE[1]
        self.ref_sev = self._layer_mean(ref_ded, ref_lim) / self._exceed(ref_ded)

    def _exceed(self, d: float) -> float:
        return float((self.x > d).mean())

    def _layer_mean(self, d: float, lim: float) -> float:
        return float(np.clip(self.x - d, 0, lim).mean())

    def factors(self, deductible: np.ndarray, limit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(frequency factor, severity factor) per row, relative to the reference plan."""
        keys = pd.DataFrame({"d": np.asarray(deductible, dtype=float), "l": np.asarray(limit, dtype=float)})
        table = {
            (d, lim): (self._exceed(d), self._layer_mean(d, lim) / max(self._exceed(d), 1e-9) / self.ref_sev)
            for d, lim in keys.drop_duplicates().itertuples(index=False)
        }
        f = np.array([table[(d, lim)] for d, lim in keys.itertuples(index=False)])
        return f[:, 0], f[:, 1]


def layer_curve(fs, T: int) -> LayerCurve:
    """Layer curve from inpatient bills known at the end of month T."""
    months = np.sort(fs.panel.month.unique())
    b = fs.ipd_bills
    b = b[(b.month <= months[T]) & (b.deductible == 0)]
    return LayerCurve(b.billed.to_numpy())


class PurePremiumModel:
    def __init__(self, kind: str = "tweedie", power: float = DEFAULT_POWER, **params):
        if kind not in CLAIM_KINDS:
            raise ValueError(f"kind must be one of {CLAIM_KINDS}")
        self.kind, self.power, self.params = kind, power, params

    def fit(self, X: pd.DataFrame, targets: pd.DataFrame, layers: LayerCurve | None = None) -> "PurePremiumModel":
        """X: features; targets: the TARGETS columns for the same rows (exposure > 0);
        layers: the layer curve (freqsev only)."""
        self.columns_ = list(X.columns)
        expo = targets.exposure_next3.to_numpy(dtype=float)
        paid = targets.claim_paid_next3.to_numpy(dtype=float)
        if self.kind in ("tweedie", "poisson"):
            self.design_ = GLMDesign().fit(X)
            power = 1.0 if self.kind == "poisson" else self.power
            self.model_ = _glm(TweedieRegressor, self.design_.transform(X), paid / expo, expo,
                               power=power, link="log", **self.params)
        elif self.kind == "freqsev":
            if layers is None:
                raise ValueError("freqsev needs a layer curve")
            self.layers_ = layers
            # the OPD rider stays a risk factor: customers who choose it also claim more
            # inpatient (adverse selection), which the layer curve cannot know
            self.risk_cols_ = [c for c in X.columns if c not in ("deductible", "coverage_limit")]
            self.design_ = GLMDesign().fit(X[self.risk_cols_])
            D = self.design_.transform(X[self.risk_cols_])
            ff, sf = layers.factors(X.deductible, X.coverage_limit)
            n_ipd = targets.ipd_count_next3.to_numpy(dtype=float)
            n_opd = targets.opd_count_next3.to_numpy(dtype=float)
            has_opd = X.opd_rider.to_numpy() > 0
            # offsets: Poisson with y / o and weight w * o; gamma with y / o (scale-free deviance)
            self.ipd_freq_ = _glm(PoissonRegressor, D, n_ipd / (expo * ff), expo * ff)
            sel = n_ipd > 0
            sev = targets.ipd_paid_next3.to_numpy()[sel] / n_ipd[sel]
            self.ipd_sev_ = _glm(GammaRegressor, D[sel], sev / sf[sel], n_ipd[sel])
            self.opd_freq_ = _glm(PoissonRegressor, D[has_opd], n_opd[has_opd] / expo[has_opd], expo[has_opd])
            sel = n_opd > 0
            self.opd_sev_ = _glm(GammaRegressor, D[sel], targets.opd_paid_next3.to_numpy()[sel] / n_opd[sel], n_opd[sel])
        else:
            Xg, self.categories_ = gbm_frame(X)
            params = {
                "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 7,
                "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1, "random_state": 0,
            } | self.params
            self.model_ = LGBMRegressor(objective="tweedie", tweedie_variance_power=self.power, **params)
            self.model_.fit(Xg, paid / expo, sample_weight=expo)
        self.balance_ = 1.0
        self.balance_ = float(paid.sum() / (self.predict(X) * expo).sum())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Expected claims paid per month of cover."""
        return self.predict_parts(X).sum(axis=1).to_numpy() if self.kind == "freqsev" else self._raw(X) * self.balance_

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_]
        if self.kind in ("tweedie", "poisson"):
            return self.model_.predict(self.design_.transform(X))
        if self.kind == "gbm":
            return self.model_.predict(gbm_frame(X, self.categories_)[0])
        raise ValueError("use predict_parts for freqsev")

    def predict_parts(self, X: pd.DataFrame) -> pd.DataFrame:
        """freqsev only: pure premium per benefit (inpatient, outpatient), per month of cover."""
        if self.kind != "freqsev":
            raise ValueError("parts exist for freqsev only")
        fs = self.frequency_severity(X)
        b = getattr(self, "balance_", 1.0)
        return pd.DataFrame({
            "ipd": fs.ipd_claims_per_year / 12 * fs.ipd_avg_claim * b,
            "opd": fs.opd_claims_per_year / 12 * fs.opd_avg_claim * b,
        }, index=X.index)

    def frequency_severity(self, X: pd.DataFrame) -> pd.DataFrame:
        """freqsev only: per row, claims per year and average claim per benefit, on the
        row's own package."""
        X = X[self.columns_]
        D = self.design_.transform(X[self.risk_cols_])
        ff, sf = self.layers_.factors(X.deductible, X.coverage_limit)
        opd = X.opd_rider.to_numpy() > 0
        return pd.DataFrame({
            "ipd_claims_per_year": 12 * self.ipd_freq_.predict(D) * ff,
            "ipd_avg_claim": self.ipd_sev_.predict(D) * sf,
            "opd_claims_per_year": np.where(opd, 12 * self.opd_freq_.predict(D), 0.0),
            "opd_avg_claim": self.opd_sev_.predict(D),
        }, index=X.index)
