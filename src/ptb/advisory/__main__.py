"""RM advisory: peer groups, coverage gap and budget-fit bundles.

python -m ptb.advisory --data data/synthetic [--month 2025-06] [--customer C0004880] [--budget 20000]
Serve it: uvicorn ptb.advisory.api:app
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ptb.advisory import Advisor
from ptb.advisory.evaluate import budget_check, latency, peer_benchmark_check, recommendation_check
from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.features import build_features_from_bank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--month", default="2025-06", help="advice date (month-end data); default Jun 2025")
    parser.add_argument("--customer", default="C0004880")
    parser.add_argument("--budget", type=float, default=None, help="extra bundle at this annual budget, THB")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    data = Path(args.data)
    bank = SyntheticBank.load(data) if (data / "customers.csv.gz").exists() else generate(GeneratorConfig())
    fs = build_features_from_bank(bank)
    t0 = time.perf_counter()
    adv = Advisor(fs, month=pd.Timestamp(args.month + "-01"))
    print(f"Advisor ready for {adv.month:%b %Y} in {time.perf_counter() - t0:.2f}s "
          f"({len(adv.rows):,} customers, {adv.peers.k} peer groups, silhouette {adv.peers.silhouette_:.2f})")
    with pd.option_context("display.width", 140, "display.precision", 2):
        print("\nPeer groups (life cover in years of income)\n",
              adv.peers.groups_[["name", "size", "mean_age", "mean_income", "p25", "median", "p75"]].to_string())

    print(f"\nAdvice for {args.customer}\n", json.dumps(adv.advise(args.customer, budget=args.budget), indent=2, default=float))
    if args.no_report:
        return
    print("\nGrading")
    print(f"  peer percentile vs true coverage gap (Spearman): {peer_benchmark_check(adv, bank):.2f}")
    print("  recommendations vs later purchases:", recommendation_check(adv, bank.purchases))
    print("  budgets:", budget_check(adv))
    print("  response time:", {k: round(v, 1) for k, v in latency(adv).items()})


if __name__ == "__main__":
    main()
