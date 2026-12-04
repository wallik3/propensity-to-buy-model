"""Build the dashboard store, then start the app.

python -m ptb.dashboard --data data/synthetic --db data/dashboard.duckdb
streamlit run src/ptb/dashboard/app.py
"""

import argparse
from pathlib import Path

from ptb.dashboard.store import DEFAULT_DB, build_store
from ptb.data import GeneratorConfig, SyntheticBank, generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic", help="dataset folder; generated if missing")
    parser.add_argument("--db", default=DEFAULT_DB)
    args = parser.parse_args()
    data = Path(args.data)
    if (data / "customers.csv.gz").exists():
        bank = SyntheticBank.load(data)
    else:
        bank = generate(GeneratorConfig())
        bank.save(data)
    build_store(bank, args.db)
    print("Start the app with: streamlit run src/ptb/dashboard/app.py")


if __name__ == "__main__":
    main()
