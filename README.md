# propensity-to-buy-model

A bank that sells health insurance has to decide every month who to contact, how to
reach them, which package to offer, and how much to charge customers who are likely to
claim more. This repository builds that flow end to end on simulated data: a synthetic bank with 20,000 customers, 24 months of transactions,
policies and claims, and an answer key that says what really drove each purchase and
each claim. The design comes from my own experience with this kind of system plus a lot
of what the data science community has shared. No real customer data is used anywhere,
and every number below comes from running the code in this repository.

## The flow

Two topics, each with a solution on top, and a before-and-after comparison.

| Topic | Question | Method | Output |
|---|---|---|---|
| 1. Propensity to buy | Who will buy? | Calibrated logistic regression on 44 bank features, plus temperature rules on life events | 3 x 3 grid: buy tier (high / medium / low) x temperature (hot / warm / cold) |
| Solution | How do we reach them? | Thompson sampling per grid cell over agent call, SMS and app push | The channel for each lead |
| 2. Claim risk | What will they cost? | Tweedie GLM per benefit | Pure premium and risk level (preferred / standard / substandard) |
| Solution | What package and price per segment? | optbinning segments, a simulated price test, then an LP over 18 segments x 16 packages x 10 prices | Package and price per segment, or none |
| Result | Did it help? | 36 simulated months, graded on the last 3 with true buying and claims | Bought rate and margin per offer, before and after |

## What came out

- The buy model's out-of-time AUC is 0.76, and its top 10% holds 32% of next quarter's
  buyers. Calibrated, it predicts 1.37% against 1.24% bought; the bottom nine deciles
  land within 0.2 points. Hot and high-tier leads buy at 7.3%, 5.9 times the average.
- The channel bandit learns on the earlier contact lists and is graded on the last 3
  months, on lists it never saw. There it lifts the bought rate on the ML grid's leads
  from 3.84% (agent calls only) to 5.24%, close to the 5.30% of an oracle. Always using
  app push, which reaches only the 88% of leads who use the app, gets 5.02%; the bandit
  is ahead in all 20 runs, mostly by calling hot high-tier leads. Margin per offer is
  level with app push (460 against 462 THB).
- A Tweedie GLM per benefit ranks claims best of seven candidates (Gini 0.379, against
  0.372 for frequency x severity and 0.325 for LightGBM), and a profile likelihood
  recovers the simulated Tweedie powers (1.6 inpatient, 1.3 outpatient). The claims are
  built as Tweedie, which suits it. Substandard customers claim 5.2 times as much per
  month of cover as preferred ones, and 39% of hot leads are substandard against 18% of
  cold ones.
- A simulated price test (15,000 SMS offers at random prices) measures a price response
  of 1.36 (s.e. 0.13; the simulator's own value is 1.60). At list price the 1M plan's
  expected loss ratio runs from 27% to 110% across segments. The LP keeps every offered
  segment between 45% and 65%: in September 2025 the top bin pays 0.8, 1.1 and 1.5 times list by
  risk level, and 11 of 18 segments get an offer.
- Before (temperature rules, agent calls, one plan at list): 1.82% bought, 32 THB margin
  per offer. After (ML grid, channel bandit, LP pricing): 4.35% bought, 647 THB per offer.
  Net of purchases these customers would have made anyway, before loses 52 THB per offer
  and after gains 99.

## Quickstart

```bash
pip install -e ".[dev]"
python -m ptb.data --out data/synthetic                              # generate and save (about a minute)
python -m ptb.features --data data/synthetic --out data/features     # feature panel plus a grading report
python -m ptb.scoring --data data/synthetic --out data/scoring       # backtests and the latest scores
python -m ptb.pipeline --data data/synthetic --out data/pipeline     # price test, LP, channel bandit, before/after
pytest                                                               # 52 tests, about four minutes
```

The pipeline also saves the models behind its last contact list (September 2025) as `.pkl` files
in `<out>/models`: the buy model, the claim model and the segmenter, with a `manifest.json` of the
feature columns, seasonal factor, risk cut points and library versions. A copy from the default run is in
[models/](models/):

```python
from ptb.pipeline import load_models
m = load_models("models")              # {"buy", "claims", "segmenter", "manifest"}
p_buy = m["buy"].predict(X[m["manifest"]["buy_features"]]) * m["manifest"]["seasonal_factor"]   # X: one month of the feature panel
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
3. [03_scoring](notebooks/03_scoring.ipynb): buy model backtest and calibration, the 3 x 3 grid, which feature groups the score needs, seven pure premium models, the Tweedie power, risk levels, and the leads the rules called (the "before" list) by tier, temperature, driver and risk level
4. [04_segments](notebooks/04_segments.ipynb): attribute ranking, the 2D bins and the 18 segments
5. [05_pricing_lp](notebooks/05_pricing_lp.ipynb): the price test, the list tariff against risk, the LP's package and price per segment, where its price sits in the allowed range, the contact list
6. [06_channel_bandit_and_value](notebooks/06_channel_bandit_and_value.ipynb): the channel bandit and what it learns per cell, before against after, and the package bandit as an extra

## Code

```
src/ptb/
  data/       generator, product catalog and tariff, answer-key helpers (truth.py)
  features/   customer x month panel, triggers, temperature, grading against the answer key
  scoring/    buy model, pure premium models, backtests, feature-group importance, tiers and risk levels
  segment/    attribute ranking and 2D behaviour bins (optbinning)
  packages/   economics, package appeal, the package-and-price LP and its runner-up
  bandit/     offer-response simulator, channel bandit, package bandit (extra)
  pipeline/   the price test, the monthly flow, before against after, model export (.pkl)
```

## The synthetic bank

One product line, health insurance, in 16 packages: annual limit 500k, 1M, 3M or 5M THB,
with or without a 30% copay, with or without an outpatient (OPD) rider. The list price
depends on age and package only. Each month's hospital bills, and each month's clinic
bills, are Tweedie variables: a Poisson number of visits, each a gamma bill (power 1.6
for inpatient, 1.3 for outpatient).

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

- Nothing in the data measures the effect of an offer or of a channel. The LP assumes an
  offer multiplies the odds of buying by about 1.5; the channel effects in the answer key
  are a mock-up set by hand.
- The price response comes from a simulated price test. It measured 1.36; the simulator's
  own value is 1.60, about two standard errors away.
- The loss ratio band (45% to 65%), the 5% affordability cap and the 60% portfolio cap are
  business choices, set before the price test.
- Every contract runs a quarter and renews, and the price can be reset on claims at each
  renewal. That is why the claims target looks 3 months ahead, one contract term. The
  margin counts 3 years of renewals (12 contracts) at the offered price; repricing at
  renewal is not simulated. Premiums are quoted per year.
- In a real market prices go through the insurer's underwriting rules and filed rates.

## Docs

[BRIEF](docs/BRIEF.md) · [FEATURES](docs/FEATURES.md) · [SCORING](docs/SCORING.md) ·
[SEGMENTS](docs/SEGMENTS.md) · [PACKAGES](docs/PACKAGES.md) · [BANDIT](docs/BANDIT.md) ·
[PIPELINE](docs/PIPELINE.md)

An earlier version of this repository covered mutual funds and life insurance advice.
It is in the git history up to commit `ea3e03d`.
