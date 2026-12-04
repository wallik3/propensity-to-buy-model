# Brief: rebuilding the propensity-to-buy stack

## Goal

An open-source rebuild of a bank's insurance and investment propensity system,
running on synthetic data (the original data and code are proprietary). It
should score leads by expected revenue, turn scores into campaigns, choose the
best follow-up action, and give relationship managers (RMs) coverage advice in
under a second.

## Source description

1. A real-time personalized life insurance advisory system for RMs: clustering
   to benchmark a customer's coverage against peers, and linear optimization to
   recommend the optimal coverage amount and budget-friendly product bundles in
   under a second.
2. A revenue-focused lead generation framework using Tweedie regression, with
   time-series models that adjust predictions to recent trends.
3. A marketing pipeline that tracks the lead journey, turns predictions into
   targeted ad campaigns, and routes engaged customers to branch staff for
   follow-up or to ad retargeting.
4. Dynamic retargeting for investment products using multi-armed bandits to
   choose a follow-up strategy (immediate, trigger-based, or no action). The
   original finding: waiting for a trigger works best for high-potential leads.
5. Predictive features and triggers from transactions and policy holdings, such
   as self-transfers and external investment activity.
6. Maintenance of an in-house AutoML platform for fast model prototyping.

## Components

| # | Component | Core technique | Output |
|---|---|---|---|
| 0 | Synthetic data generator | Agent-style monthly simulation | Customers, holdings, transactions, life events, purchases, plus ground truth |
| 1 | Feature and trigger extraction | Rules and aggregates over transactions and holdings | Behavioral features and dated trigger events |
| 2 | Revenue-focused lead scoring | Tweedie GLM / GBM, time-series adjustment | Expected revenue per customer, corrected for recent trend |
| 3 | Lead journey pipeline | Event-driven state machine | scored -> ad audience -> engaged -> branch follow-up or retarget |
| 4 | Investment retargeting | Multi-armed bandit (Thompson sampling per segment) | Best follow-up action per lead |
| 5 | RM advisory engine | Clustering + linear programming | Peer coverage gap, coverage amount, cheapest bundle in budget, < 1 s |
| 6 | AutoML harness | Train / evaluate / register loop | Quick prototyping for the models above (optional, small) |

## Decisions

- Stack: Python with numpy, pandas, scikit-learn, LightGBM, statsmodels, scipy;
  FastAPI for the advisory API later.
- Lead score: a Tweedie GLM per product line, adjusted to the recent market
  level by a seasonal forecast at half strength. It beat gradient boosting on
  every line (`docs/SCORING.md`).
- Follow-up for investment leads: Thompson sampling with a safe cold start.
  Under the default response model it learns to wait for a trigger for
  high-potential leads and do nothing for the rest (`docs/BANDIT.md`).
- RM advice: k-means peer groups for benchmarking, an income-replacement need,
  and nested MILP bundles at 5%, 10% and 15% of income, in about 20 ms
  (`docs/ADVISORY.md`).
- Lead journey: hot leads are acted on in the trigger month; everything else is
  routed by expected value (ad, RM call or nothing). Triggered leads get their
  trigger's product unless the score expects 2x more from the other (then
  both); salary-raise leads are warm, ads only (`docs/PIPELINE.md`).
- Build order: 0 data -> 1 features -> 2 scoring -> 4 bandit -> 5 advisory ->
  3 pipeline -> 6 AutoML.
- The generator plants the signals the original system relied on (triggers,
  self-transfers, external investment, coverage gaps, market trend shifts) so
  each component has something real to recover, and it keeps ground truth
  separate from what a model is allowed to see.
- Triggers bypass the monthly score: a live trigger flags the customer as a hot
  lead for immediate follow-up, because the effect fades within 1-2 months
  (`docs/FEATURES.md`).

## Status

- [x] 0. Synthetic data generator (`ptb.data`)
- [x] 1. Features and triggers (`ptb.features`, see `docs/FEATURES.md`)
- [x] 2. Tweedie scoring + time-series adjustment (`ptb.scoring`, see `docs/SCORING.md`)
- [x] 4. Bandit retargeting simulation (`ptb.bandit`, see `docs/BANDIT.md`)
- [x] 5. Advisory engine + API (`ptb.advisory`, see `docs/ADVISORY.md`)
- [x] 3. Lead journey pipeline (`ptb.pipeline`, see `docs/PIPELINE.md`)
- [x] Dashboard for managers, campaign staff and RMs (`ptb.dashboard`, see `docs/DASHBOARD.md`)
- [ ] 6. AutoML harness
