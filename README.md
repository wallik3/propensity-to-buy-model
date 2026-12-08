# propensity-to-buy-model

A bank that sells health insurance has to decide every month who to contact, which
package to offer them, and how much to charge customers who are likely to claim more. This repository builds that flow end to end
on simulated data: a synthetic bank with 20,000 customers, 24 months of transactions,
policies and claims, and an answer key that says what really drove each purchase and
each claim. The design comes from my own experience with this kind of system plus a lot
of what the data science community has shared. No real customer data is used anywhere,
and every number below comes from running the code in this repository.

## The flow

| Step | Question | Method | Output |
|---|---|---|---|
| 0 | What data would the bank have? | Monthly simulation with hidden health risk and life events | Customers, policies, claims, transactions, plus the answer key |
| 1 | Who will buy, and what will they cost? | Logistic regression for buying; frequency x severity GLMs for claims | Buy tier (high / medium / low), temperature (hot / warm / cold), risk level (preferred / standard / substandard) |
| 2 | Which groups behave differently? | optbinning: information value to pick two attributes, 2D optimal bins, crossed with risk level | 18 segments |
| 3 | Which package for each segment, at what loading? | Mixed-integer program (HiGHS), solved twice | Best package and runner-up per segment, each at list, +10% or +20%, or none |
| 4 | Does the best package really sell best? | Thompson sampling per segment, LP package against runner-up | The package each segment is offered |

## What came out

- The buy model finds 38% of next-quarter buyers in its top 10% of scores (AUC 0.77),
  tested month by month out of time. Hot leads buy at 3.4 times the average rate.
- The claims models all rank risk about equally (normalized Gini 0.42 to 0.43).
  Frequency x severity is kept because it prices deductibles and limits the right
  way round. The top 20% by predicted risk claim 5.8 times as much per month of cover
  as the bottom 40%.
- Hot leads are riskier: 46% of them are substandard, against 18% of cold leads. The
  same hospital bill that makes someone want cover also predicts their claims.
- The two attributes that best separate buyers are income and age. The LP offers
  the 3M plan to the highest-income bin, the 1M plan to the middle, the 500k plan to
  low-risk lower-middle income, and nothing to the other 12 segments. Most of those lose
  money on every package; the healthier customers in the oldest bin would make money but
  cannot afford the premium.
- Risky segments are charged more instead of dropped: each package gets the lowest
  loading (list, +10% or +20%) that keeps its expected loss ratio within 65%. Loadings
  let B2-standard and B1-substandard in one and two months earlier than list prices
  alone would.
- The bandit tests the LP's package against the runner-up. In the base simulation the
  LP package wins in all four segments that have a runner-up, and Thompson sampling
  confirms it within about a year at a cost of 17 THB per offer. In a mock-up where
  preferred segments are much more price sensitive, it moves B1-preferred to the
  cheaper 1M plan (91% of offers by the end) and gains 9 THB per offer.
- Graded on true claims and true buying, net of the purchases these customers would
  have made anyway, the full flow loses 14 THB per offer, against 90 for a mass
  campaign and 110 for the buy model alone. Whether any campaign pays depends on how
  much an offer really moves people, which only a holdout group can measure: the flow
  breaks even when an offer multiplies the odds of buying by 1.53, the buy model alone
  needs 2.1 and mass marketing 3.0.

## Quickstart

```bash
pip install -e ".[dev]"
python -m ptb.data --out data/synthetic                              # generate and save (about a minute)
python -m ptb.features --data data/synthetic --out data/features     # feature panel plus a grading report
python -m ptb.scoring --data data/synthetic --out data/scoring       # backtests and the latest scores
python -m ptb.pipeline --data data/synthetic --out data/pipeline     # segments, LP, bandit, money
pytest                                                               # 42 tests, about a minute
```

```python
from ptb.data import generate
from ptb.features import build_features_from_bank
from ptb.pipeline import run_pipeline

bank = generate()                      # 20,000 customers, about 10 seconds
fs = build_features_from_bank(bank)
segmenter, ranking, months = run_pipeline(fs, bank.purchases)
months[-1].plan                        # package per segment, last scoring month
```

## Notebooks

Each one generates its own data (seed 42) and runs from the `notebooks/` folder
(`pip install -e ".[notebooks]"`):

1. [01_synthetic_data](notebooks/01_synthetic_data.ipynb): the product, policies and claims, hidden health and adverse selection
2. [02_features_and_triggers](notebooks/02_features_and_triggers.ipynb): the panel, trigger detection, lift and the hot / warm / cold rule
3. [03_scoring](notebooks/03_scoring.ipynb): buy model and pure premium backtests, tiers, the 3 x 3 grid, risk levels
4. [04_segments](notebooks/04_segments.ipynb): attribute ranking, the 2D bins and the 18 segments
5. [05_packages](notebooks/05_packages.ipynb): appeal, the LP, what the constraints do, the contact list
6. [06_pricing_and_value](notebooks/06_pricing_and_value.ipynb): the package bandit, the price-sensitive mock-up, and the money

## Code

```
src/ptb/
  data/       generator, product catalog and tariff, answer-key helpers (truth.py)
  features/   customer x month panel, triggers, temperature, grading against the answer key
  scoring/    buy model, pure premium models, backtests, tiers and risk levels
  segment/    attribute ranking and 2D behaviour bins (optbinning)
  packages/   economics, package appeal, risk loading, the package LP and its runner-up
  bandit/     offer-response simulator, package policies, simulation, price-sensitivity mock-up
  pipeline/   the monthly flow and its grading
```

## The synthetic bank

One product line, health insurance, in 16 packages: annual limit 500k, 1M, 3M or 5M THB,
with or without a 20,000 THB deductible, with or without an outpatient (OPD) rider. The
list price depends on age and package only.

| A model may use | Grain | Notes |
|---|---|---|
| `customers` | customer | Profile at the start: age, occupation, declared income, dependents, region, deposits |
| `holdings` | policy | Policies held at the start or bought in the window, package, premium, cover dates, lapses |
| `purchases` | purchase | The buy target |
| `claims` | claim | Inpatient and outpatient claims, billed and paid |
| `transactions` | transaction | About 12 per customer per month, including hospital and clinic card payments |

| Answer key, for grading only | Grain | Notes |
|---|---|---|
| `life_events` | event | Bonus, salary raise, job change, medical bill, marriage, new child |
| `customer_latent` | customer | Hidden health risk, price sensitivity, group cover |
| `truth_monthly` | customer x month | True chance of buying, true expected claims on the reference plan |
| `market` | month | Seasonal buying trend and claim season |

Hidden health risk drives hospital stays and clinic visits for everyone, and it also
raises the chance of buying (adverse selection): holders average 1.155 against 0.999
for all customers. Policies lapse, the annual limit resets each January, and buying
peaks before the year-end tax deadline.

## Assumptions to know about

- Nothing in the data measures the effect of an offer. The bank assumes an offer
  multiplies the odds of buying by about 1.5, and the answer key uses the same. The
  pipeline reports how the result changes if that is wrong.
- The bank never ran price tests. Its LP assumes a loading lowers the log-odds of buying
  by 1.0 per log of price; the answer key uses the simulator's own price coefficient.
- The per-segment price sensitivities in the bandit mock-up are set by hand to show
  what the bandit does when the LP is wrong. They are not estimated from anything.
- In a real market loadings go through the insurer's underwriting rules and filed
  rates.

## Docs

[BRIEF](docs/BRIEF.md) · [FEATURES](docs/FEATURES.md) · [SCORING](docs/SCORING.md) ·
[SEGMENTS](docs/SEGMENTS.md) · [PACKAGES](docs/PACKAGES.md) · [BANDIT](docs/BANDIT.md) ·
[PIPELINE](docs/PIPELINE.md)

An earlier version of this repository covered mutual funds and life insurance advice.
It is in the git history up to commit `ea3e03d`.
