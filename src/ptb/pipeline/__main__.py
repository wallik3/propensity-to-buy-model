"""Run steps 2-4 every month and grade the result with the answer key.

python -m ptb.pipeline --data data/synthetic --out data/pipeline
"""

import argparse
import math
import time
import warnings
from pathlib import Path

import pandas as pd

from ptb.bandit import (
    SimConfig, arm_table, break_even_elasticity, final_choices, run_many, summarize, with_price_sensitivity,
)
from ptb.data import SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import (
    PipelineConfig, break_even_lift, campaign_value, lift_sensitivity, run_pipeline, with_bandit,
)


BEST = "oracle (knows the best package)"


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

        seconds = pd.concat([r.second.assign(month=r.month) for r in results], ignore_index=True)
        seconds.to_csv(out / "runner_up_plans.csv", index=False)
        print(f"Runner-up packages, {results[-1].month:%b %Y}\n", results[-1].second.to_string(index=False), "\n")

        table, episodes = campaign_value(bank, results, econ)
        ep = episodes["pipeline"]
        policies = {"pipeline, bandit": "Thompson sampling", "pipeline, best package (oracle)": BEST}
        for label, e in (("base", ep), ("price-sensitive mock-up", with_price_sensitivity(ep))):
            arms = arm_table(e, econ)
            arms.to_csv(out / f"package_arms_{label.split()[0]}.csv", index=False)
            print(f"[{label}] Optimal vs runner-up per segment (answer key)\n",
                  arms[["segment", "arm", "package", "loading", "conv", "true", "best_true"]].round(3)
                  .to_string(index=False), "\n")
            t0 = time.perf_counter()
            history = run_many(e, econ, SimConfig(), n_runs=args.runs)
            summary = summarize(history)
            summary.to_csv(out / f"bandit_summary_{label.split()[0]}.csv", index=False)
            print(f"[{label}] Package bandit, {args.runs} simulated 36-month runs "
                  f"({time.perf_counter() - t0:.0f}s)\n", summary.round(3).to_string(index=False), "\n")
            print(f"[{label}] Thompson, share of offers per arm in the last 6 months\n",
                  final_choices(history).loc["Thompson sampling"].round(2).to_string(), "\n")
            if label == "base":
                money = with_bandit(table, summary, policies)
        print("Price elasticity at which the runner-up would win\n",
              break_even_elasticity(ep, econ).to_string(), "\n")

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
