"""Run steps 2-4 every month and grade the result with the answer key.

python -m ptb.pipeline --data data/synthetic --out data/pipeline
"""

import argparse
import math
import time
import warnings
from pathlib import Path

import pandas as pd

from ptb.bandit import SimConfig, arm_table, final_choices, run_many, sensitivity, summarize
from ptb.data import SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import (
    PipelineConfig, break_even_lift, campaign_value, lift_sensitivity, run_pipeline, with_pricing,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/pipeline")
    parser.add_argument("--runs", type=int, default=20, help="bandit simulations to average")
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
    cfg = PipelineConfig()
    econ = cfg.econ

    with pd.option_context("display.width", 160, "display.precision", 3, "display.max_columns", 20):
        t0 = time.perf_counter()
        segmenter, ranking, results = run_pipeline(fs, bank.purchases, cfg)
        print(f"Pipeline, {len(results)} months ({time.perf_counter() - t0:.0f}s)\n")
        ranking.to_csv(out / "attribute_ranking.csv", index=False)
        print("Attributes by information value\n", ranking.head(8).to_string(index=False), "\n")
        print(f"Segments: bins on {segmenter.x} x {segmenter.y}, crossed with risk level\n",
              segmenter.table_.to_string(), "\n")

        plans = pd.concat([r.plan.assign(month=r.month) for r in results], ignore_index=True)
        plans.to_csv(out / "package_plans.csv", index=False)
        print(f"Package plan, {results[-1].month:%b %Y}\n", results[-1].plan.to_string(index=False), "\n")
        leads = pd.concat([r.leads for r in results], ignore_index=True)
        leads.to_csv(out / "contact_lists.csv.gz", index=False)
        print("Offers by segment\n", leads.segment.value_counts().to_string(), "\n")

        table, episodes = campaign_value(bank, results, econ)
        ep = episodes["pipeline, list price"]
        arms = arm_table(ep, econ)
        arms.to_csv(out / "price_arms.csv", index=False)
        print("Value per offer by segment and price (answer key)\n",
              arms.pivot(index="segment", columns="arm", values="true")[["-10%", "list", "+10%", "+20%"]].round(0)
              .to_string(), "\n")

        t0 = time.perf_counter()
        history = run_many(ep, econ, SimConfig(), n_runs=args.runs)
        summary = summarize(history)
        summary.to_csv(out / "bandit_summary.csv", index=False)
        print(f"Pricing bandit, {args.runs} simulated 36-month runs ({time.perf_counter() - t0:.0f}s)\n",
              summary.to_string(index=False), "\n")
        fc = final_choices(history)
        print("Shared-curve Thompson, share of offers per price in the last 6 months\n",
              fc.loc["Thompson, shared price curve"].round(2).to_string(), "\n")
        sens = sensitivity(ep, econ)
        sens.to_csv(out / "price_sensitivity.csv", index=False)
        print("Best price per segment as customers' price response changes\n", sens.to_string(index=False), "\n")

        money = with_pricing(table, summary, {"pipeline, bandit price": "Thompson, shared price curve",
                                              "pipeline, best price (oracle)": "oracle (knows the best price)"})
        money.to_csv(out / "money.csv", index=False)
        print("Money, graded with the answer key (THB)\n", money.round(3).to_string(index=False), "\n")
        lifts = lift_sensitivity(episodes, econ)
        lifts.to_csv(out / "lift_sensitivity.csv", index=False)
        print("Incremental value per offer by true offer lift\n",
              lifts.pivot(index="odds_multiplier", columns="strategy", values="incremental_per_offer").round(1)
              .to_string(), "\n")
        for name, e in episodes.items():
            print(f"break-even odds multiplier, {name}: {math.exp(break_even_lift(e, econ)):.2f}")


if __name__ == "__main__":
    main()
