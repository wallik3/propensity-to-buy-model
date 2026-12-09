"""Pure premium: expected claims paid per month of cover.

Claims come per benefit: inpatient (every policy) and outpatient (policies with the
OPD rider). The package enters every model the same way. The copay is a contract
term, so it is an offset: a policy with a 30% copay is paid 70% of each bill. The
limit gets one coefficient on log(limit), because a higher plan's bills run higher
(better room, more covered items) roughly as a power of the limit.

tweedie   one Tweedie GLM (log link) per benefit on claims per month of cover,
          weighted by months of cover. A power between 1 (Poisson) and 2 (gamma)
          handles the mass of zeros and the long right tail in one model.
poisson   the same GLMs with power 1.
freqsev   the classic actuarial split per benefit: frequency (Poisson, months of
          cover as weight) x severity (gamma, number of claims as weight).
hurdle    chance of any claim (logistic) x average claims when there are some (gamma).
ols       linear regression on claims per month of cover.
logols    linear regression on log(1 + claims per month), transformed back.
gbm       LightGBM with the Tweedie objective on all claims, for comparison.

Every kind is rescaled after fitting so predicted claims match actual claims on the
training rows (the "balance" factor). Ranking is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import GammaRegressor, LinearRegression, LogisticRegression, PoissonRegressor, TweedieRegressor
from sklearn.metrics import mean_tweedie_deviance

from ptb.scoring.design import GLMDesign, gbm_frame

CLAIM_KINDS = ("tweedie", "poisson", "freqsev", "hurdle", "ols", "logols", "gbm")
IPD_POWER = 1.6     # chosen by profile likelihood in the backtest (docs/SCORING.md)
OPD_POWER = 1.3
GLM_PARAMS = {"alpha": 0.01, "solver": "newton-cholesky", "max_iter": 300}
ALPHA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
VALIDATION_MONTHS = 3
TARGETS = ["exposure_next3", "claim_paid_next3", "ipd_count_next3", "ipd_paid_next3",
           "opd_count_next3", "opd_paid_next3"]
PACKAGE_COLS = ("copay", "coverage_limit")


def _glm(cls, X: np.ndarray, y: np.ndarray, w: np.ndarray, month=None, **kw):
    """Fit a GLM. With the rows' months, first choose the ridge penalty: fit on all but the
    last VALIDATION_MONTHS months, keep the penalty with the lowest deviance on those, refit
    on everything. Each GLM gets its own penalty: the right one depends on the scale of its
    target (counts, bill sizes, amounts) and on how many rows it has. With too few months
    to hold any out, the default penalty is kept."""
    if month is None or len(np.unique(month)) <= VALIDATION_MONTHS:
        return cls(**(GLM_PARAMS | kw)).fit(X, y, sample_weight=w)
    month = np.asarray(month)
    val = month >= np.sort(np.unique(month))[-VALIDATION_MONTHS]
    power = {PoissonRegressor: 1.0, GammaRegressor: 2.0}.get(cls, kw.get("power", 0.0))
    best, best_dev = GLM_PARAMS["alpha"], np.inf
    for a in ALPHA_GRID:
        m = cls(**(GLM_PARAMS | kw | {"alpha": a})).fit(X[~val], y[~val], sample_weight=w[~val])
        dev = mean_tweedie_deviance(y[val], np.maximum(m.predict(X[val]), 1e-12), sample_weight=w[val], power=power)
        if dev < best_dev:
            best, best_dev = a, dev
    return cls(**(GLM_PARAMS | kw | {"alpha": best})).fit(X, y, sample_weight=w)


def risk_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Rating factors for the GLMs: everything but the copay, with the limit as log(limit / 1M)."""
    R = X.drop(columns=[c for c in PACKAGE_COLS if c in X.columns])
    R["log_limit"] = np.log(X.coverage_limit.to_numpy(dtype=float).clip(1) / 1_000_000)
    return R


def tweedie_loglik(y: np.ndarray, mu: np.ndarray, phi: np.ndarray | float, power: float, terms: int = 150) -> float:
    """Log-likelihood of Tweedie data (compound Poisson-gamma, 1 < power < 2): exact for
    zeros, a series over the number of claims for the rest (Dunn and Smyth)."""
    from scipy.special import gammaln, logsumexp

    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    phi = np.broadcast_to(np.asarray(phi, dtype=float), y.shape)
    lam = mu ** (2 - power) / (phi * (2 - power))
    shape = (2 - power) / (power - 1)
    scale = phi * (power - 1) * mu ** (power - 1)
    ll = -lam.sum()
    pos = y > 0
    if pos.any():
        j = np.arange(1, terms + 1)[None, :]
        yp, lp, sp = y[pos, None], lam[pos, None], scale[pos, None]
        t = (j * np.log(lp) - gammaln(j + 1) + (j * shape - 1) * np.log(yp) - yp / sp
             - gammaln(j * shape) - j * shape * np.log(sp))
        ll += logsumexp(t, axis=1).sum()
    return float(ll)


def tweedie_profile(X: pd.DataFrame, targets: pd.DataFrame, powers, benefit: str = "ipd") -> pd.Series:
    """Profile log-likelihood of the Tweedie power on one benefit: for each power, fit the
    GLM, then the dispersion that maximises the likelihood of each row's claims over its
    months of cover. The power with the highest value is the one the data support."""
    from scipy.optimize import minimize_scalar

    expo = targets.exposure_next3.to_numpy(dtype=float)
    if benefit == "ipd":
        rows = np.ones(len(X), dtype=bool)
        y = targets.ipd_paid_next3.to_numpy(dtype=float) / (1 - X.copay.to_numpy(dtype=float))
    else:
        rows = X.opd_rider.to_numpy() > 0
        y = targets.opd_paid_next3.to_numpy(dtype=float)
    R = risk_frame(X[rows])
    D = GLMDesign().fit(R).transform(R)
    y, e = y[rows], expo[rows]
    out = {}
    for p in powers:
        mu = _glm(TweedieRegressor, D, y / e, e, power=p, link="log").predict(D) * e
        # a sum over e months of a Tweedie(mu, phi) month is Tweedie(e mu, e^(1-p) phi)
        f = lambda lphi: -tweedie_loglik(y, mu, np.exp(lphi) * e ** (1 - p), p)  # noqa: E731
        best = minimize_scalar(f, bounds=(-5, 15), method="bounded")
        out[round(float(p), 3)] = -float(best.fun)
    return pd.Series(out, name="loglik")


class PurePremiumModel:
    def __init__(self, kind: str = "tweedie", ipd_power: float = IPD_POWER, opd_power: float = OPD_POWER, **params):
        if kind not in CLAIM_KINDS:
            raise ValueError(f"kind must be one of {CLAIM_KINDS}")
        self.kind, self.ipd_power, self.opd_power, self.params = kind, ipd_power, opd_power, params

    def fit(self, X: pd.DataFrame, targets: pd.DataFrame, month=None) -> "PurePremiumModel":
        """X: features, including the package columns; targets: the TARGETS columns for the
        same rows (exposure > 0); month: each row's month, to choose each GLM's penalty on
        the latest months (otherwise a fixed penalty)."""
        mo = None if month is None else np.asarray(month)
        sub = (lambda r: None) if mo is None else (lambda r: mo[r])  # noqa: E731
        self.columns_ = list(X.columns)
        expo = targets.exposure_next3.to_numpy(dtype=float)
        paid = targets.claim_paid_next3.to_numpy(dtype=float)
        keep = 1 - X.copay.to_numpy(dtype=float)
        has_opd = X.opd_rider.to_numpy() > 0
        ipd = targets.ipd_paid_next3.to_numpy(dtype=float) / keep      # bills before the copay
        opd = targets.opd_paid_next3.to_numpy(dtype=float)
        n_ipd = targets.ipd_count_next3.to_numpy(dtype=float)
        n_opd = targets.opd_count_next3.to_numpy(dtype=float)
        if self.kind in ("tweedie", "poisson", "freqsev"):
            R = risk_frame(X)
            self.design_ = GLMDesign().fit(R)
            D = self.design_.transform(R)
            if self.kind == "freqsev":
                self.parts_ = {}
                for name, rows, y, n in (("ipd", np.ones(len(X), dtype=bool), ipd, n_ipd), ("opd", has_opd, opd, n_opd)):
                    freq = _glm(PoissonRegressor, D[rows], n[rows] / expo[rows], expo[rows], sub(rows))
                    pos = rows & (n > 0)
                    sev = _glm(GammaRegressor, D[pos], y[pos] / n[pos], n[pos], sub(pos))
                    self.parts_[name] = (freq, sev)
            else:
                pw = (1.0, 1.0) if self.kind == "poisson" else (self.ipd_power, self.opd_power)
                self.parts_ = {
                    "ipd": _glm(TweedieRegressor, D, ipd / expo, expo, mo, power=pw[0], link="log"),
                    "opd": _glm(TweedieRegressor, D[has_opd], opd[has_opd] / expo[has_opd], expo[has_opd],
                                sub(has_opd), power=pw[1], link="log"),
                }
        elif self.kind == "hurdle":
            self.design_ = GLMDesign().fit(X)
            D = self.design_.transform(X)
            any_claim = paid > 0
            self.any_ = LogisticRegression(C=1.0, max_iter=2000).fit(D, any_claim)
            self.pos_ = _glm(GammaRegressor, D[any_claim], paid[any_claim] / expo[any_claim], expo[any_claim],
                             sub(any_claim))
        elif self.kind in ("ols", "logols"):
            self.design_ = GLMDesign().fit(X)
            D = self.design_.transform(X)
            y = paid / expo if self.kind == "ols" else np.log1p(paid / expo)
            self.model_ = LinearRegression().fit(D, y, sample_weight=expo)
        else:
            Xg, self.categories_ = gbm_frame(X)
            params = {
                "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 7,
                "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1, "random_state": 0,
            } | self.params
            self.model_ = LGBMRegressor(objective="tweedie", tweedie_variance_power=self.ipd_power, **params)
            self.model_.fit(Xg, paid / expo, sample_weight=expo)
        self.balance_ = 1.0
        self.balance_ = float(paid.sum() / (self.predict(X) * expo).sum())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Expected claims paid per month of cover, on each row's own package."""
        X = X[self.columns_]
        if self.kind in ("tweedie", "poisson", "freqsev"):
            out = self.predict_parts(X).sum(axis=1).to_numpy()
        elif self.kind == "hurdle":
            D = self.design_.transform(X)
            out = self.any_.predict_proba(D)[:, 1] * self.pos_.predict(D) * self.balance_
        elif self.kind == "ols":
            out = np.clip(self.model_.predict(self.design_.transform(X)), 0, None) * self.balance_
        elif self.kind == "logols":
            out = np.expm1(self.model_.predict(self.design_.transform(X))) * self.balance_
        else:
            out = self.model_.predict(gbm_frame(X, self.categories_)[0]) * self.balance_
        return out

    def predict_parts(self, X: pd.DataFrame) -> pd.DataFrame:
        """GLM kinds: pure premium per benefit (inpatient, outpatient), per month of cover."""
        if self.kind not in ("tweedie", "poisson", "freqsev"):
            raise ValueError("parts exist for the per-benefit GLMs only")
        X = X[self.columns_]
        D = self.design_.transform(risk_frame(X))
        keep = 1 - X.copay.to_numpy(dtype=float)
        opd = X.opd_rider.to_numpy() > 0
        if self.kind == "freqsev":
            mu = {k: f.predict(D) * s.predict(D) for k, (f, s) in self.parts_.items()}
        else:
            mu = {k: m.predict(D) for k, m in self.parts_.items()}
        return pd.DataFrame({"ipd": mu["ipd"] * keep * self.balance_,
                             "opd": np.where(opd, mu["opd"], 0.0) * self.balance_}, index=X.index)

    def frequency_severity(self, X: pd.DataFrame) -> pd.DataFrame:
        """freqsev only: per row, claims per year and average claim per benefit, on the
        row's own package."""
        if self.kind != "freqsev":
            raise ValueError("frequency and severity exist for freqsev only")
        X = X[self.columns_]
        D = self.design_.transform(risk_frame(X))
        keep = 1 - X.copay.to_numpy(dtype=float)
        opd = X.opd_rider.to_numpy() > 0
        (fi, si), (fo, so) = self.parts_["ipd"], self.parts_["opd"]
        return pd.DataFrame({
            "ipd_claims_per_year": 12 * fi.predict(D),
            "ipd_avg_claim": si.predict(D) * keep,
            "opd_claims_per_year": np.where(opd, 12 * fo.predict(D), 0.0),
            "opd_avg_claim": so.predict(D),
        }, index=X.index)
