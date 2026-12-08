"""Build the customer x month feature table: python -m ptb.features --data data/synthetic --out data/features"""

import argparse
import time
from pathlib import Path

import pandas as pd

from ptb.data import GeneratorConfig, SyntheticBank, generate
from ptb.features import build_features_from_bank
from ptb.features.evaluate import feature_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--customers", type=int, default=20_000, help="only used when generating")
    parser.add_argument("--out", default="data/features")
    parser.add_argument("--no-report", action="store_true", help="skip grading against the answer key")
    args = parser.parse_args()

    data = Path(args.data)
    if (data / "customers.csv.gz").exists():
        bank = SyntheticBank.load(data)
    else:
        bank = generate(GeneratorConfig(n_customers=args.customers))
        bank.save(data)

    t0 = time.perf_counter()
    fs = build_features_from_bank(bank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fs.panel.to_csv(out / "panel.csv.gz", index=False)
    fs.triggers.to_csv(out / "triggers.csv.gz", index=False)
    p = fs.panel
    print(f"built in {time.perf_counter() - t0:.1f}s -> {out}")
    print(f"  panel     {len(p):>9,} rows")
    print(f"  buy rows  {int(p.eligible_buy.sum()):>9,} ({len(fs.buy_features)} features)")
    print(f"  claim rows{int(p.holder.sum()):>9,} ({len(fs.claim_features)} features)")
    print(f"  triggers  {len(fs.triggers):>9,} rows")
    if args.no_report:
        return

    rep = feature_report(fs, bank)
    with pd.option_context("display.width", 140, "display.precision", 3):
        print("\nTrigger detection\n", rep["triggers"].to_string(index=False))
        print("\nTrigger lift (bought in next 3 months, by months since reported)\n",
              rep["trigger_lift"].to_string(index=False))
        print("\nTemperature\n", rep["temperature"].to_string(index=False))
        print("\nMedical activity vs hidden health risk\n", rep["health_signal"].to_string(index=False))
        print("\nAdverse selection (mean hidden health risk)", {k: round(v, 3) for k, v in rep["adverse_selection"].items()})
        print("\nStrongest buy features (AUC)\n", rep["top_features"].to_string(index=False))


if __name__ == "__main__":
    main()
