"""Run the monthly lead journey and compare strategies.

python -m ptb.pipeline --data data/synthetic --out data/pipeline
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from ptb.advisory import Advisor
from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import build_inputs, compare, funnel, journey_log, rm_worklist, run_strategies, stages
from ptb.scoring import BacktestConfig, run_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/pipeline")
    args = parser.parse_args()

    data = Path(args.data)
    bank = SyntheticBank.load(data) if (data / "customers.csv.gz").exists() else generate(GeneratorConfig())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("seasonal",)))
    journeys = run_strategies(build_inputs(fs, bank, bt.predictions[["customer_id", "month", "line", "pred"]]))
    journeys.to_csv(out / "journeys.csv.gz", index=False)
    journey_log(journeys).to_csv(out / "journey_log.csv.gz", index=False)
    print(f"{journeys.month.nunique()} months x {journeys.customer_id.nunique():,} customers ({time.perf_counter() - t0:.0f}s)")

    with pd.option_context("display.width", 150, "display.precision", 1):
        print("\nStrategies (expected, over all months)\n", compare(journeys).to_string(index=False))
        print("\nFull pipeline: stages\n", stages(journeys))
        print("\nFull pipeline: value by route\n", funnel(journeys).to_string(index=False))
        last = journeys.month.max()
        wl = rm_worklist(journeys, last, advisor=Advisor(fs, month=last))
        wl.to_csv(out / "rm_worklist_latest.csv", index=False)
        print(f"\nRM worklist for {last:%b %Y}: {len(wl)} calls across {wl.branch_id.nunique()} branches\n",
              wl.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
