"""Segments: two customer attributes that best separate buyers, crossed with risk level.

1. Rank candidate attributes by information value (IV) on "bought in the next
   3 months", using optbinning's BinningProcess (optimal bins per attribute),
   with a chi-square test of independence on the same bins.
2. Keep the top two raw attributes that are not strongly correlated with each
   other. Engineered ratios built from other candidates (premium_to_income is
   the reference premium, set by age, over income) are listed for reference
   but not chosen: their parts are on the list already.
3. Bin the pair jointly with OptimalBinning2D: rectangles on the attribute
   plane with clearly different bought rates. These are the behaviour bins.
4. Cross the behaviour bins with the risk level from the pure premium model.

All fitting uses rows known at the end of month T (targets closed by T).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from ptb.features import FeatureSet
from ptb.scoring.backtest import month_index, train_mask
from ptb.scoring.tiers import RISK_LEVELS

CANDIDATES = [
    "age", "income_est", "n_dependents", "married", "occupation", "region", "gender",
    "digital_active", "tenure_months", "deposit_start", "has_mortgage", "ext_cover_flag",
    "spend_ratio_3m", "income_cv_6m", "self_transfer_rate_12m", "med_opd_n_12m", "med_ipd_n_12m",
    "premium_to_income",
]
CATEGORICAL = ["occupation", "region", "gender"]
ENGINEERED = {"premium_to_income": ("age", "income_est")}
LABELS = {"age": "age", "income_est": "income"}


def _quiet():
    warnings.filterwarnings("ignore")


def segment_training_rows(fs: FeatureSet, T: int, min_history: int = 6) -> pd.DataFrame:
    p = fs.panel
    _, t_idx = month_index(p)
    return p[fs.buy_rows.to_numpy() & train_mask(t_idx, T, min_history)]


def rank_attributes(fs: FeatureSet, T: int, candidates: list[str] = CANDIDATES) -> pd.DataFrame:
    """IV, chi-square statistic and p-value per candidate, strongest first."""
    from optbinning import BinningProcess
    _quiet()
    d = segment_training_rows(fs, T)
    y = d.buy_next3.astype(int).to_numpy()
    cats = [c for c in candidates if c in CATEGORICAL]
    bp = BinningProcess(candidates, categorical_variables=cats, max_n_bins=5, min_bin_size=0.05)
    bp.fit(d[candidates], y)
    s = bp.summary().set_index("name")
    idx = bp.transform(d[candidates], metric="indices")
    rows = []
    for c in candidates:
        table = pd.crosstab(idx[c], y)
        chi2, pval, dof, _ = chi2_contingency(table) if table.shape[0] > 1 else (0.0, 1.0, 0, None)
        rows.append({"attribute": c, "iv": float(s.loc[c, "iv"]), "n_bins": int(s.loc[c, "n_bins"]),
                     "chi2": float(chi2), "dof": int(dof), "p_value": float(pval),
                     "engineered": c in ENGINEERED})
    return pd.DataFrame(rows).sort_values("iv", ascending=False, ignore_index=True)


def choose_attributes(ranking: pd.DataFrame, fs: FeatureSet, T: int, k: int = 2,
                      max_corr: float = 0.5) -> list[str]:
    """Top-k numeric raw attributes by IV whose pairwise |Spearman| stays below max_corr."""
    d = segment_training_rows(fs, T)
    chosen: list[str] = []
    for a in ranking.attribute:
        if a in ENGINEERED or a in CATEGORICAL:
            continue
        if all(abs(d[a].corr(d[b], method="spearman")) < max_corr for b in chosen):
            chosen.append(a)
        if len(chosen) == k:
            break
    return chosen


@dataclass
class Segmenter:
    """Behaviour bins from OptimalBinning2D on two attributes, crossed with risk level."""

    x: str
    y: str
    max_bins: int = 6
    min_bin_size: float = 0.08
    table_: pd.DataFrame = field(default=None, repr=False)

    def fit(self, fs: FeatureSet, T: int) -> "Segmenter":
        from optbinning import OptimalBinning2D
        _quiet()
        d = segment_training_rows(fs, T)
        y = d.buy_next3.astype(int).to_numpy()
        self.ob_ = OptimalBinning2D(name_x=self.x, name_y=self.y, max_n_bins=self.max_bins,
                                    min_bin_size=self.min_bin_size)
        self.ob_.fit(d[self.x].to_numpy(dtype=float), d[self.y].to_numpy(dtype=float), y)
        bt = self.ob_.binning_table.build()
        bt = bt[~bt["Bin x"].isin(["Special", "Missing"]) & (bt.index != "Totals")].copy()
        idx = self.bins(d)
        rate = pd.Series(y).groupby(idx).mean()
        self.order_ = rate.sort_values(ascending=False).index.to_numpy()  # B1 = highest bought rate
        self.code_ = {raw: i + 1 for i, raw in enumerate(self.order_)}
        rows = []
        for raw in self.order_:
            r = bt.iloc[int(raw)]
            rows.append({"bin": f"B{self.code_[raw]}", f"{LABELS.get(self.x, self.x)}_range": r["Bin x"],
                         f"{LABELS.get(self.y, self.y)}_range": r["Bin y"], "train_rows": int(r["Count"]),
                         "bought_rate": float(r["Event rate"]), "iv": float(r["IV"])})
        self.table_ = pd.DataFrame(rows)
        self.iv_ = float(self.table_.iv.sum())
        return self

    def bins(self, df: pd.DataFrame) -> np.ndarray:
        """Raw optbinning bin index per row."""
        _quiet()
        return self.ob_.transform(df[self.x].to_numpy(dtype=float), df[self.y].to_numpy(dtype=float),
                                  metric="indices").astype(int)

    def behaviour_bin(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([f"B{self.code_.get(i, len(self.code_))}" for i in self.bins(df)])

    @property
    def bin_names(self) -> list[str]:
        return list(self.table_.bin)

    @property
    def segment_names(self) -> list[str]:
        return [f"{b}-{r}" for b in self.bin_names for r in RISK_LEVELS]

    def assign(self, scores: pd.DataFrame, panel_T: pd.DataFrame) -> pd.Series:
        """Segment label per scored customer: behaviour bin and risk level, e.g. "B2-standard"."""
        feats = panel_T.set_index("customer_id").loc[scores.customer_id, [self.x, self.y]]
        b = self.behaviour_bin(feats.reset_index(drop=True))
        return pd.Series([f"{bb}-{r}" for bb, r in zip(b, scores.risk_level)], index=scores.index)


def fit_segments(fs: FeatureSet, T: int) -> tuple[Segmenter, pd.DataFrame]:
    """Rank attributes, choose two, and fit the 2D bins. Returns (segmenter, ranking)."""
    ranking = rank_attributes(fs, T)
    x, y = choose_attributes(ranking, fs, T)
    return Segmenter(x, y).fit(fs, T), ranking


def segment_profile(scores: pd.DataFrame, panel_T: pd.DataFrame) -> pd.DataFrame:
    """Per segment, among customers without a policy: size, mean buy chance, pure premium,
    income and age. scores must carry a `segment` column."""
    e = scores[scores.eligible_buy].merge(panel_T[["customer_id", "income_est", "age"]], on="customer_id")
    g = e.groupby("segment").agg(
        prospects=("customer_id", "size"), p_buy=("p_buy", "mean"), pp_ref=("pp_ref", "mean"),
        income=("income_est", "median"), age=("age", "median"))
    return g.reset_index()
