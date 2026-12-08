"""Generate a synthetic bank dataset: python -m ptb.data --customers 20000 --out data/synthetic"""

import argparse
import time

from ptb.data.generator import GeneratorConfig, generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=20_000)
    parser.add_argument("--months", type=int, default=24)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/synthetic")
    args = parser.parse_args()

    t0 = time.perf_counter()
    bank = generate(GeneratorConfig(
        n_customers=args.customers, n_months=args.months, start=args.start, seed=args.seed
    ))
    out = bank.save(args.out)
    print(f"generated in {time.perf_counter() - t0:.1f}s -> {out}")
    for name, df in bank.tables().items():
        print(f"  {name:<16} {len(df):>10,} rows")


if __name__ == "__main__":
    main()
