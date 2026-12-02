"""Backtest the Tweedie lead score and score the latest month.

python -m ptb.scoring --data data/synthetic --out data/scoring [--compare-gbm]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, run_backtest, score_month


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/scoring")
    parser.add_argument("--compare-gbm", action="store_true", help="also backtest the boosted model")
    args = parser.parse_args()

    data = Path(args.data)
    if (data / "customers.csv.gz").exists():
        bank = SyntheticBank.load(data)
    else:
        bank = generate(GeneratorConfig())
        bank.save(data)
    fs = build_features_from_bank(bank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cols = ["line", "method", "ae_ratio", "ae_error", "capture_10", "capture_20", "gini", "deviance_vs_none"]
    with pd.option_context("display.width", 140, "display.precision", 3):
        for kind in ["glm", "gbm"] if args.compare_gbm else ["glm"]:
            t0 = time.perf_counter()
            res = run_backtest(fs, bank.purchases, BacktestConfig(kind=kind))
            res.metrics.to_csv(out / f"backtest_{kind}.csv", index=False)
            print(f"\n{kind.upper()} backtest, {res.metrics.month.nunique()} scoring months "
                  f"({time.perf_counter() - t0:.0f}s)\n", res.summary()[cols].to_string(index=False))

        latest = len(np.unique(fs.panel.month)) - 1
        scores = score_month(fs, bank.purchases, latest)
        scores.to_csv(out / "scores_latest.csv.gz", index=False)
        print(f"\nScored {scores.month.iloc[0]:%b %Y}: {len(scores):,} customers -> {out / 'scores_latest.csv.gz'}")
        print(scores.head(10)[["customer_id", "exp_rev_insurance", "exp_rev_investment", "best_product",
                               "rank", "hot_lead_trigger"]].to_string(index=False))


if __name__ == "__main__":
    main()
