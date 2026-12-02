"""Simulate follow-up strategies for investment leads and run bandit policies on them.

python -m ptb.bandit --data data/synthetic --out data/bandit
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from ptb.bandit import (ResponseModel, SimConfig, arm_table, build_episodes, final_choices, learning_curve,
                        run, sensitivity, summarize)
from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.scoring import BacktestConfig, run_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/bandit")
    parser.add_argument("--months", type=int, default=36, help="length of the simulated stream")
    parser.add_argument("--leads", type=int, default=2000, help="leads per month")
    args = parser.parse_args()

    data = Path(args.data)
    if (data / "customers.csv.gz").exists():
        bank = SyntheticBank.load(data)
    else:
        bank = generate(GeneratorConfig())
        bank.save(data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    fs = build_features_from_bank(bank)
    bt = run_backtest(fs, bank.purchases, BacktestConfig(methods=("seasonal",)))
    pred = bt.predictions[bt.predictions.line == "investment"][["customer_id", "month", "pred"]]
    ep = build_episodes(fs, bank, pred)
    rm = ResponseModel()
    print(f"{len(ep):,} lead-months from the backtest scores ({time.perf_counter() - t0:.0f}s)")

    with pd.option_context("display.width", 140, "display.precision", 3):
        table = arm_table(ep, rm)
        table.to_csv(out / "arm_table.csv", index=False)
        print("\nExpected result per lead, by arm (THB)\n", table.to_string(index=False))

        hist = run(ep, rm, SimConfig(n_batches=args.months, batch_size=args.leads))
        hist.to_csv(out / "history.csv.gz", index=False)
        learning_curve(hist).to_csv(out / "learning_curve.csv", index=False)
        print(f"\nPolicies over {args.months} months, {args.leads:,} leads a month\n",
              summarize(hist).to_string(index=False))
        print("\nWhere each learning policy sends leads, last 6 months\n",
              final_choices(hist).loc[["Thompson, safe start", "Thompson sampling", "UCB"]].to_string())

        sens = sensitivity(ep)
        sens.to_csv(out / "sensitivity.csv", index=False)
        print("\nBest arm per tier across assumptions\n",
              sens.groupby(["high", "medium", "low"]).size().rename("settings").reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
