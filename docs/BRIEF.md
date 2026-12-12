# Brief

## Goal

Rebuild, on simulated data, the monthly decision a bank makes when it sells health
insurance to its own customers: who to contact and how, which package to offer, and how
much to charge customers who are likely to claim more. Each step should be checkable
against an answer key, so the simulator records
what really drove every purchase and every claim. The design draws on experience with
this kind of system and on methods the data science community has shared. No real
data, and no real bank's code, is used.

## The flow

| # | Step | Method | Output | Code |
|---|---|---|---|---|
| 0 | Data | Monthly simulation: hidden health risk, life events, purchases, Tweedie claims, lapses | Observable tables plus the answer key | `ptb.data` |
| 0 | Features | Customer x month panel, triggers read from transactions | Buy rows and claim rows with 3-month targets | `ptb.features` |
| 1 | Propensity to buy | Calibrated logistic regression, plus temperature rules | 3 x 3 grid: buy tier x temperature | `ptb.scoring` |
| 1 | Solution: channel bandit | Thompson sampling per grid cell over call, SMS and app push | The channel for each lead | `ptb.bandit` |
| 2 | Claim risk | Tweedie GLM per benefit | Pure premium, risk level | `ptb.scoring` |
| 2 | Segments | optbinning IV ranking, 2D optimal bins, crossed with risk level | 18 segments | `ptb.segment` |
| 2 | Solution: risk-based pricing | Simulated price test, then an LP over 18 segments x 16 packages x 10 prices | Package and price per segment, or none | `ptb.pipeline.pricing`, `ptb.packages` |
| | Before and after | The monthly flow, graded on true buying and claims | Bought rate and margin per offer at each step | `ptb.pipeline` |

## Decisions

- One product line. Health insurance with 16 packages (limit x copay x OPD rider) and a
  tariff on age and package only, so the risk the tariff misses is visible.
- Two targets, two models. A buy model for customers without a policy and a pure
  premium model (expected claims per month of cover) for holders. Their labels have
  different names on purpose: buy tier is high / medium / low, risk level is
  preferred / standard / substandard.
- Temperature from measured lift. A trigger makes a customer hot or warm for as long
  as its lift on buying stays high, which differs by trigger (`docs/FEATURES.md`).
- Logistic regression over LightGBM for buying, calibrated: ridge penalty chosen on the
  last 3 training months, and a seasonal factor for the tax-season peak
  (`docs/SCORING.md`).
- Claims are simulated as exact Tweedie variables (inpatient power 1.6, outpatient
  1.3), and a Tweedie GLM per benefit is kept: it ranks claims best of seven candidates
  (Gini 0.379 against 0.372 for frequency x severity) with half the models, and a
  profile likelihood recovers the simulated powers (`docs/SCORING.md`).
- Segments from statistics. Information value picks income and age; an engineered
  ratio that ranks first is excluded because it is built from those two
  (`docs/SEGMENTS.md`).
- The price response comes from a simulated price test (15,000 SMS offers at random
  prices), not a guess. The LP sets one package and one price per segment, with each
  segment's expected loss ratio between 45% and 65% (chosen before the test), premium at
  most 5% of income, and a 60% portfolio loss ratio (`docs/PACKAGES.md`).
- The channel bandit learns per grid cell, from sales only. Channel effects are a
  mock-up set by hand, since the simulated bank never tested channels (`docs/BANDIT.md`).
- Before and after are graded on the answer key, with margin per offer and incremental
  margin net of purchases that would have happened anyway (`docs/PIPELINE.md`).

## Status

Built, tested (52 tests) and documented in six notebooks. An earlier version of this
repository covered mutual funds, follow-up timing and life insurance advice; it is in the
git history up to `ea3e03d`.

## Open questions

- The effect of an offer and of each channel is assumed. It decides whether a campaign
  pays and needs a holdout group to measure.
- The price test measured 1.36 against the simulator's 1.60. A real bank would repeat it.
- Hot leads come with higher risk. Targeting them sells more policies and also buys
  more claims; the LP prices that in through the risk level, but only on average per
  segment.
