"""Backtest both scoring models and score the latest month.

python -m ptb.scoring --data data/synthetic --out data/scoring
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ptb.data import SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.scoring import backtest_buy, backtest_claims, score_month


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/scoring")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    data = Path(args.data)
    if (data / "customers.csv.gz").exists():
        bank = SyntheticBank.load(data)
    else:
        bank = generate()
        bank.save(data)
    fs = build_features_from_bank(bank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with pd.option_context("display.width", 140, "display.precision", 3):
        t0 = time.perf_counter()
        mb, _ = backtest_buy(fs)
        mb.to_csv(out / "backtest_buy.csv", index=False)
        print(f"Buy model backtest, {mb.month.nunique()} scoring months ({time.perf_counter() - t0:.0f}s)\n",
              mb.groupby("model")[["auc", "capture_10", "capture_30", "ae_ratio", "brier"]].mean().to_string())
        t0 = time.perf_counter()
        mc, _ = backtest_claims(fs)
        mc.to_csv(out / "backtest_claims.csv", index=False)
        print(f"\nPure premium backtest ({time.perf_counter() - t0:.0f}s)\n",
              mc.groupby("model")[["gini", "capture_10", "capture_20", "ae_ratio", "deviance"]].mean().to_string())

        latest = len(np.unique(fs.panel.month)) - 1
        scores = score_month(fs, latest)
        scores.to_csv(out / "scores_latest.csv.gz", index=False)
        print(f"\nScored {scores.month.iloc[0]:%b %Y}: {len(scores):,} customers -> {out / 'scores_latest.csv.gz'}")
        e = scores[scores.eligible_buy]
        print(pd.crosstab(e.temperature, e.buy_tier).reindex(["hot", "warm", "cold"]).to_string())
        print(scores.groupby("risk_level").pp_ref.agg(["size", "mean"]).to_string())


if __name__ == "__main__":
    main()
