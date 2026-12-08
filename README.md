# propensity-to-buy-model

> **Rebuild in progress (health insurance only).** The stack is being rebuilt around one
> product: health insurance. Done so far: synthetic data with claims and buy/no-buy history,
> the feature panel, hot/warm/cold triggers, the buy propensity model and the pure premium
> (frequency x severity) model. Segments, the package LP and the pricing bandit come next.
> The sections below still describe the earlier mutual fund version and will be rewritten.

An open rebuild of a bank's insurance and investment propensity stack, running
on synthetic data: revenue-based lead scoring, trigger features from
transactions, bandit-driven retargeting and a real-time coverage advisor for
relationship managers. See [docs/BRIEF.md](docs/BRIEF.md) for the plan and
status.

## Quickstart

```bash
pip install -e ".[dev,api,dashboard]"
python -m ptb.data --customers 5000 --out data/synthetic   # ~20 s, ~21 MB
python -m ptb.features --data data/synthetic --out data/features  # ~3 s plus grading report
python -m ptb.scoring --data data/synthetic --out data/scoring     # ~15 s backtest + latest scores
python -m ptb.bandit --data data/synthetic --out data/bandit       # ~25 s follow-up simulation
python -m ptb.advisory --data data/synthetic --customer C0004880   # RM advice for one customer
uvicorn ptb.advisory.api:app                                        # the same as an HTTP API
python -m ptb.pipeline --data data/synthetic --out data/pipeline   # ~20 s monthly lead journey
python -m ptb.dashboard && streamlit run src/ptb/dashboard/app.py  # dashboard (needs the [dashboard] extra)
pytest
```

```python
from ptb.data import GeneratorConfig, generate

bank = generate(GeneratorConfig(n_customers=5000, n_months=24))
bank.transactions.head()
```

## Notebooks

One notebook per step, each generating its own data (seed 42) and running in
under a minute from the `notebooks/` folder:

1. [01_synthetic_data](notebooks/01_synthetic_data.ipynb): the simulated bank, observable tables vs the answer key
2. [02_features_and_triggers](notebooks/02_features_and_triggers.ipynb): one combined feature row, trigger detection, lift, feature power and the coverage gap
3. [03_revenue_scoring](notebooks/03_revenue_scoring.ipynb): Tweedie GLM vs LightGBM, rolling backtest, trend adjustment, candidate models and the Tweedie power (Poisson to 1.9)
4. [04_choose_actions](notebooks/04_choose_actions.ipynb): expected-value routing, journey paths, the follow-up bandit and its sensitivity
5. [05_build_advice](notebooks/05_build_advice.ipynb): peer groups, the MILP behind the three bundles, and grading

## Synthetic data (`ptb.data`)

A month-by-month simulation of a retail bank's customers. Life events shift a
customer's state and briefly raise their propensity to buy. Purchases depend on
observable traits, hidden traits, the life-cover gap, recent triggers and a
market trend (year-end tax season, plus an investment-market shock in month
15). The behaviour a model should pick up only shows in the raw transactions.

**Tables a model may use**

| Table | Grain | Notes |
|---|---|---|
| `customers` | customer | Profile at the start of the window: age, occupation, declared income, dependents, branch, deposits, mortgage |
| `holdings` | policy / fund | In-house insurance and fund holdings, both pre-existing (`source=initial`) and bought in the window |
| `transactions` | transaction | `txn_code`, `direction`, `counterparty_type`, `counterparty_name`. Shows payroll and bonuses, self-transfers, transfers to brokers and fund houses, premiums to other insurers, maturity payouts |
| `purchases` | purchase | Target events with `revenue`: commission on first-year premium for insurance, 2% fee on the amount invested |

**Ground truth (for evaluation only)**

| Table | What it holds |
|---|---|
| `life_events` | The true trigger events: bonus, salary raise, marriage, new child, policy maturity |
| `customer_latent` | Hidden risk appetite, savings propensity, life cover held at other insurers, random effects |
| `truth_monthly` | Per customer-month state, coverage need and gap, trigger boosts, true purchase probabilities |
| `market` | True monthly trend per product line |

Signals the generator plants for later components to recover:

- Purchase rates jump in the month of a trigger and fade within 1-2 months.
- Self-transfer frequency tracks savings propensity, and transfers to brokers or
  fund houses track risk appetite.
- About 75% of outside life cover is visible through premium payments to other
  insurers; the rest is paid from other banks.
- Revenue is zero for most customer-months and right-skewed when positive,
  which is the shape Tweedie regression is built for.

## Features and triggers (`ptb.features`)

A customer x month table of 52 as-of features, with revenue over the next
3 months as the target, plus detectors for bonuses, salary raises and policy
maturities. Tests check that no feature uses future data. Details and grading
results are in [docs/FEATURES.md](docs/FEATURES.md).

## Lead scoring (`ptb.scoring`)

A Tweedie GLM per product line predicts expected revenue over the next 3
months, rescaled to the recent market level by a seasonal time-series
adjustment. A rolling backtest refits each month using only what was known at
the time. The top 10% of customers capture 34% of next-3-month insurance
revenue and 57% of investment revenue. Details are in
[docs/SCORING.md](docs/SCORING.md).

## Follow-up bandit (`ptb.bandit`)

Simulates three follow-ups for investment leads (contact now, wait for a
trigger, no action) under a stated response model, and runs bandit policies
that learn the best one per potential tier. Waiting for a trigger wins for
high-potential leads, and a Thompson sampling policy with a safe cold start
learns that at low cost. Details and the sensitivity to the assumptions are in
[docs/BANDIT.md](docs/BANDIT.md).

## RM advisory engine (`ptb.advisory`)

For one customer: their peer group and how their life cover compares, the
cover they need, and three budget-fit bundles (5%, 10% and 15% of income)
from a mixed-integer linear program, with talking points for the RM. Full
advice takes about 20 ms. Details are in [docs/ADVISORY.md](docs/ADVISORY.md).

## Lead journey pipeline (`ptb.pipeline`)

The monthly flow that ties it together: hot leads are acted on in the trigger
month, every other lead gets an ad, an RM call or nothing by expected value,
clicks route to an RM or retargeting, and each stage is logged. RMs get a
capped call list with suggested bundles. Against doing nothing it gains 39k
THB net over 10 months, where ads to everyone lose 79k. Details are in
[docs/PIPELINE.md](docs/PIPELINE.md).

## Dashboard (`ptb.dashboard`)

A Streamlit app on a DuckDB store, with three pages: an Overview for managers,
Campaigns for campaign staff (with audience export), and an RM worklist with
live advice and call outcomes saved back to the store. Details and screenshots
are in [docs/DASHBOARD.md](docs/DASHBOARD.md).

