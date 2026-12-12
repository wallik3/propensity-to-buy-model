"""Run the price test, the monthly pipeline and the channel bandit, and grade before
against after.

python -m ptb.pipeline --data data/synthetic --out data/pipeline

The last month's models are saved as .pkl files in <out>/models (or --models).
"""

import argparse
import time
import warnings
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ptb.bandit import (
    CHANNEL_LIFT, channel_allocation, channel_beliefs, channel_choices, channel_learning_curve, channel_monthly,
    channel_table,
)
from ptb.data import SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.pipeline import (
    TEST_CHANNEL, TEST_SIZE, PipelineConfig, before_after, campaign_value, price_test_leads, run_pipeline,
    run_price_test, save_models,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--out", default="data/pipeline")
    parser.add_argument("--runs", type=int, default=20, help="bandit simulations to average")
    parser.add_argument("--models", default=None, help="folder for the .pkl models (default: <out>/models)")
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

    with pd.option_context("display.width", 160, "display.precision", 3, "display.max_columns", 20):
        test = run_price_test(bank, price_test_leads(fs, bank.purchases, cfg=cfg), cfg.econ)
        test.by_loading.to_csv(out / "price_test.csv", index=False)
        print(f"Price test (simulated): {test.offers:,} {TEST_CHANNEL} offers ({TEST_SIZE:,} a month) at random prices, "
              f"{test.sales} sales, cost {test.cost:,.0f} THB")
        print(test.by_loading.round(4).to_string(index=False))
        print(f"Price response: {test.elasticity:.2f} (s.e. {test.se:.2f}) take-up log-odds per log of price; "
              f"answer key mean over tested leads {test.true_elasticity:.2f}\n")
        cfg = replace(cfg, econ=test.apply(cfg.econ))
        econ = cfg.econ

        t0 = time.perf_counter()
        segmenter, ranking, results = run_pipeline(fs, bank.purchases, cfg)
        print(f"Pipeline, {len(results)} months ({time.perf_counter() - t0:.0f}s)\n")
        saved = save_models(args.models or out / "models", results[-1], segmenter)
        print(f"Models fit at {results[-1].month:%b %Y} saved to {saved}/ (buy, claims, segmenter .pkl)\n")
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
        table.to_csv(out / "strategies_by_call.csv", index=False)
        print("Contact lists, every lead called (answer key)\n", table.round(3).to_string(index=False), "\n")

        print("Channel effects (mock-up, log-odds):", CHANNEL_LIFT, "\n")
        cells = channel_table(episodes["pipeline"], econ)
        cells.to_csv(out / "channel_cells.csv", index=False)
        print("Bought rate by cell and channel, after (answer key)\n", cells.round(4).to_string(index=False), "\n")
        t0 = time.perf_counter()
        steps, history = before_after(episodes, econ, n_runs=args.runs)
        steps.to_csv(out / "before_after.csv", index=False)
        print(f"Before and after, {args.runs} simulated 36-month runs, graded on the last 3 months, on contact lists "
              f"held out from learning ({time.perf_counter() - t0:.0f}s)\n", steps.round(4).to_string(index=False), "\n")
        h = history["pipeline"]
        print("Thompson, share of offers per channel in the test months\n",
              channel_choices(h).round(2).to_string(), "\n")
        monthly = channel_monthly(h)
        monthly.to_csv(out / "channel_monthly.csv", index=False)
        curve = channel_learning_curve(h)
        curve.to_csv(out / "channel_learning_curve.csv", index=False)
        first_test = int(h[h.test].batch.min())
        for name, fn in (("channel_allocation", channel_allocation),
                         ("channel_beliefs", lambda x: channel_beliefs(x, first_test))):
            pd.concat([fn(hist).assign(strategy=k) for k, hist in history.items()], ignore_index=True).to_csv(
                out / f"{name}.csv", index=False)
        th = curve[curve.policy == "Thompson sampling"].groupby("batch").share_at_best.mean()
        print("Thompson, share of offers on the best channel by month:",
              {m: round(th.iloc[m], 2) for m in (0, 5, 11, 23, 35)})


if __name__ == "__main__":
    main()
