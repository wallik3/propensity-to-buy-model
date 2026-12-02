# Lead scoring (`ptb.scoring`)

Predicts each customer's expected revenue over the next 3 months, separately
for insurance and investment, with a Tweedie model. A time-series adjustment
then rescales each product line to the recent market level.

```bash
python -m ptb.scoring --data data/synthetic --out data/scoring [--compare-gbm]
```

This runs the rolling backtest, prints the results, and scores the latest month
into `scores_latest.csv.gz`. For each customer, that file holds the expected
revenue per product, the best product, a rank and decile, and the hot-lead
flags.

## How it works

**Model.** A log-link Tweedie GLM, power 1.5, built for revenue that is zero
for most customers and skewed when positive. Amount features are log-scaled
and standardised; occupation, region and branch are one-hot encoded. One model
per product line.

**Balance correction.** Tweedie fits don't keep predicted totals equal to
actual totals. The boosted model was off by 2x on its own training data. After
fitting, one factor rescales predictions so the training totals match. Ranking
is unchanged.

**No look-ahead.** At the end of month T, revenue is known only up to T, so
the model trains on rows whose 3-month target window has closed (months up to
T-3). The backtest refits every month from Dec 2024 to Sep 2025 (10 scoring
months) and grades each against the revenue that followed. A test confirms
that changing anything after T leaves the scores unchanged.

**Time-series adjustment.** One factor per product line multiplies every
customer's prediction. It fixes the line's total without changing the ranking
within the line, but it does change the ranking across lines and the best
product.

| Method | Forecast for months T+1..T+3 |
|---|---|
| `none` | No adjustment |
| `recent_ae` | Actual / predicted for the latest closed window |
| `ets` | Damped-trend exponential smoothing on monthly revenue |
| `seasonal` | The same 3 months last year x year-over-year growth over the last 3 months (from month 14; `recent_ae` before that) |

The factor is applied at half strength (`factor ** 0.5`), which damps
month-to-month noise.

**Default: GLM + `seasonal` at half strength.**

## Results

**GLM vs gradient boosting** (default run, average over 10 scoring months)

| Line | Model | Gini | Top 10% capture | Top 20% capture |
|---|---|---|---|---|
| Insurance | GLM | 0.45 | 34% | 52% |
| Insurance | LightGBM | 0.41 | 28% | 47% |
| Investment | GLM | 0.66 | 57% | 71% |
| Investment | LightGBM | 0.55 | 40% | 58% |
| Total | GLM | 0.50 | 38% | 55% |
| Total | LightGBM | 0.45 | 33% | 51% |

"Top 10% capture" is the share of next-3-month revenue earned by the 10% of
customers the model ranks highest; a random list gets 10%. The GLM wins on
every line. With about a year of training data and few buyers per month, the
boosted model has too little to learn from. Across four random datasets, the
GLM's Gini ranges 0.40-0.47 for insurance and 0.55-0.66 for investment.

**Time-series adjustment** (calibration error = average |actual / predicted - 1|
over scoring months; mean of four random datasets)

| Method | Insurance, full | Insurance, half | Investment, full | Investment, half |
|---|---|---|---|---|
| none | 26% | 26% | 41% | 41% |
| recent_ae | 33% | 28% | 55% | 41% |
| ets | 35% | 27% | 51% | 36% |
| **seasonal** | 32% | **24%** | 43% | **34%** |
| Noise floor | 15% | | 15% | |

The noise floor is the error of a perfect model that knows each customer's
true buying chance: purchases are random, so totals still miss by about 15%.

What this shows:

- **The adjustment helps, but modestly.** At half strength the seasonal method
  cuts investment calibration error from 41% to 34% and Tweedie deviance by
  about 1%. Insurance barely moves, because it was already close.
- **At full strength every method makes things worse** on average. Monthly
  revenue is noisy (a few large purchases swing it), so the factor chases
  noise.
- **Forecasting purchase counts instead of revenue didn't help** (investment
  38% vs 34%).
- **The gap is mostly unforecastable.** The investment model overpredicts from
  Jan 2025: the year-end tax peak inflates its training data, and then the
  April 2025 market drop arrives with no warning in the history. A seasonal
  forecast needs at least a year of history before it can help, which leaves
  only 7 of the 10 scoring months.

The original description says the time-series adjustment "significantly
improved overall accuracy". Here the gain is real but small. More history
(three or more years, for a proper seasonal model) or external market signals
(fund flows, an index) would be the way to get more.

## Using the scores

`score_month(fs, purchases, T)` returns one row per customer, ranked by total
expected revenue, with `best_product` and the hot-lead flags. Hot leads are
handled separately (see `docs/FEATURES.md`): a hot lead's offer comes from its
trigger, which may differ from `best_product`.
