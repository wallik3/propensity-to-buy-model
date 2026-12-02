"""Peer groups: customers clustered by life stage and finances.

A customer's life cover is compared with others in the same group, as a
multiple of annual income, so an RM can say "people like you usually hold 6x
their income in cover".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

NUMERIC = ["age", "log_income", "n_dependents", "married", "has_mortgage", "log_mortgage", "log_deposit"]
OCCUPATIONS = ["salaried", "self_employed", "business_owner", "retired"]


def profile_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Clustering inputs from panel rows (one month)."""
    f = pd.DataFrame(index=rows.index)
    f["age"] = rows.age
    f["log_income"] = np.log1p(rows.income_est)
    f["n_dependents"] = rows.n_dependents
    f["married"] = rows.married
    f["has_mortgage"] = rows.has_mortgage
    f["log_mortgage"] = np.log1p(rows.mortgage_balance)
    f["log_deposit"] = np.log1p(rows.deposit_start)
    for o in OCCUPATIONS:
        f[f"occ_{o}"] = (rows.occupation == o).astype(float) * 0.7  # weaker than life stage
    return f


def cover_ratio(rows: pd.DataFrame) -> pd.Series:
    """Life cover the bank can see (in-house plus detected elsewhere) in years of income."""
    return (rows.life_sa_inhouse + rows.ext_cover_est) / (rows.income_est * 12)


def _name(c: pd.Series) -> str:
    age = "Young" if c.age < 33 else "Mid-career" if c.age < 48 else "Pre-retirement" if c.age < 60 else "Retired"
    if c.occ_retired > 0.35 and c.age >= 55:
        age = "Retired"
    family = "family" if c.n_dependents >= 1.2 else "couple" if c.married >= 0.5 else "single"
    income = np.expm1(c.log_income)
    band = "high income" if income >= 45_000 else "middle income" if income >= 22_000 else "modest income"
    extras = []
    if c.has_mortgage >= 0.5:
        extras.append("mortgage")
    if c.occ_business_owner > 0.3 or c.occ_self_employed > 0.35:
        extras.append("self-employed")
    return f"{age} {family}, {band}" + (f", {', '.join(extras)}" if extras else "")


@dataclass
class PeerModel:
    k: int = 8   # silhouette is flat from 6 to 12 (about 0.25); 8 scores best
    seed: int = 0

    def fit(self, rows: pd.DataFrame) -> "PeerModel":
        X = profile_frame(rows)
        self.columns_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X[NUMERIC])
        Z = self._z(X)
        self.km_ = KMeans(self.k, n_init=10, random_state=self.seed).fit(Z)
        self.silhouette_ = float(silhouette_score(Z, self.km_.labels_, sample_size=min(3000, len(Z)), random_state=0))
        labels = self.km_.labels_
        ratio = cover_ratio(rows).to_numpy()
        self.groups_ = pd.DataFrame({"group": labels, "ratio": ratio}).groupby("group").ratio.agg(
            size="size", median="median", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
        centers = pd.DataFrame(self.scaler_.inverse_transform(self.km_.cluster_centers_[:, :len(NUMERIC)]), columns=NUMERIC)
        occ = pd.DataFrame(self.km_.cluster_centers_[:, len(NUMERIC):], columns=[c for c in self.columns_ if c.startswith("occ_")])
        centers = pd.concat([centers, occ], axis=1)
        names = centers.apply(_name, axis=1)
        dupes = names.duplicated(keep=False)
        names[dupes] = names[dupes] + " (" + (names[dupes].groupby(names[dupes]).cumcount() + 1).astype(str) + ")"
        self.groups_["name"] = names.to_numpy()
        self.groups_["mean_age"] = centers.age.round(0).to_numpy()
        self.groups_["mean_income"] = np.expm1(centers.log_income).round(-2).to_numpy()
        self._ratios = {g: np.sort(ratio[labels == g]) for g in range(self.k)}
        return self

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns_]
        return np.hstack([self.scaler_.transform(X[NUMERIC]), X.drop(columns=NUMERIC).to_numpy()])

    def assign(self, rows: pd.DataFrame) -> np.ndarray:
        return self.km_.predict(self._z(profile_frame(rows)))

    def benchmark(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Peer group, cover ratio, and the customer's percentile within the group."""
        g = self.assign(rows)
        ratio = cover_ratio(rows).to_numpy()
        pct = np.array([np.searchsorted(self._ratios[gi], r, side="right") / len(self._ratios[gi])
                        for gi, r in zip(g, ratio)])
        info = self.groups_.loc[g]
        return pd.DataFrame({
            "group": g, "group_name": info.name.to_numpy(), "group_size": info["size"].to_numpy(),
            "cover_ratio": ratio, "peer_median": info["median"].to_numpy(),
            "peer_p75": info.p75.to_numpy(), "peer_percentile": pct,
        }, index=rows.index)


def choose_k(rows: pd.DataFrame, ks=range(6, 15, 2), seed: int = 0) -> pd.DataFrame:
    """Silhouette score for each k, to pick the number of peer groups."""
    return pd.DataFrame([{"k": k, "silhouette": PeerModel(k, seed).fit(rows).silhouette_} for k in ks])
