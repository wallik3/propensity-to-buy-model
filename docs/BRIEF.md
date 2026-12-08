# Brief

## Goal

Rebuild, on simulated data, the monthly decision a bank makes when it sells health
insurance to its own customers: who to contact, which package to offer, and how much
more to charge customers who are likely to claim more. Each step should be checkable against an answer key, so the simulator records
what really drove every purchase and every claim. The design draws on experience with
this kind of system and on methods the data science community has shared. No real
data, and no real bank's code, is used.

## The flow

| # | Step | Method | Output | Code |
|---|---|---|---|---|
| 0 | Data | Monthly simulation: hidden health risk, life events, purchases, claims, lapses | Observable tables plus the answer key | `ptb.data` |
| 0 | Features | Customer x month panel, triggers read from transactions | Buy rows and claim rows with 3-month targets | `ptb.features` |
| 1 | Scoring | Logistic regression (buy); Poisson x gamma GLMs per benefit (claims) | Buy tier, temperature, risk level | `ptb.scoring` |
| 2 | Segments | optbinning IV ranking, 2D optimal bins, crossed with risk level | 18 segments | `ptb.segment` |
| 3 | Packages | Mixed-integer program over 18 segments x 16 packages x risk loading, solved twice | Best package and runner-up per segment, or none | `ptb.packages` |
| 4 | Package test | Thompson sampling per segment, LP package against runner-up | The package each segment is offered | `ptb.bandit` |
| | Monthly run and grading | Steps 1 to 4 each month, graded on true claims and buying | Contact list and its value | `ptb.pipeline` |

## Decisions

- One product line. Health insurance with 16 packages (limit x deductible x OPD rider)
  and a tariff on age and package only, so the risk the tariff misses is visible.
- Two targets, two models. A buy model for customers without a policy and a pure
  premium model (expected claims per month of cover) for holders. Their labels have
  different names on purpose: buy tier is high / medium / low, risk level is
  preferred / standard / substandard.
- Temperature from measured lift. A trigger makes a customer hot or warm for as long
  as its lift on buying stays high, which differs by trigger (`docs/FEATURES.md`).
- Logistic regression over LightGBM for buying (AUC 0.766 vs 0.761, better top-decile
  capture). Frequency x severity over a single Tweedie GLM for claims: the same ranking
  power, but deductibles and limits enter through a layer curve from the bill
  distribution, so package prices move the right way (`docs/SCORING.md`).
- Segments from statistics. Information value picks income and age; an engineered
  ratio that ranks first is excluded because it is built from those two
  (`docs/SEGMENTS.md`).
- The LP maximises expected margin over the policy's years minus the cost of offers,
  with a 65% loss ratio cap per segment, premium at most 5% of income, and a 60%
  portfolio loss ratio. A risky segment gets the lowest loading (list, +10%, +20%)
  that meets the cap instead of being dropped (`docs/PACKAGES.md`).
- The bandit checks the LP per segment, not per person: it tests the LP's package
  against the runner-up on expected margin and reports the bought rate alongside. In
  the base simulation the LP is right everywhere; a hand-set price-sensitivity mock-up
  shows the bandit switching a segment when it is not (`docs/BANDIT.md`).
- Value is graded as incremental: an offer replaces the purchase a customer would have
  made anyway (`docs/PIPELINE.md`).

## Status

Steps 0 to 4, the monthly pipeline and its grading are built, tested (42 tests) and
documented in six notebooks. An earlier version of this repository covered mutual funds,
follow-up timing and life insurance advice; it is in the git history up to `ea3e03d`.

## Open questions

- The effect of an offer is assumed (odds x1.5). It decides whether any campaign pays
  and needs a holdout group to measure.
- The cost model misses part of the adverse selection in the riskiest segment, so its
  booked margins look better than the true ones.
- Hot leads come with higher risk. Targeting them sells more policies and also buys
  more claims; the LP prices that in through the risk level, but only on average per
  segment.
