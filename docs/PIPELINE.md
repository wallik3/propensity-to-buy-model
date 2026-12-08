# Monthly pipeline and what it is worth

Code: `src/ptb/pipeline/`. Notebook: `06_pricing_and_value`.
Run: `python -m ptb.pipeline --data data/synthetic --out data/pipeline`.

## Each month

At the end of month T, using only data known by then:

1. Refit both models and score every customer: buy chance, buy tier, temperature,
   pure premium on the reference package, risk level.
2. Assign segments (behaviour bins fitted once at Dec 2024, crossed with this month's
   risk level).
3. Solve the package LP.
4. Build the contact list: prospects in segments with a package, in grid order,
   positive expected value, up to 1,500.
5. Price each segment's package with the bandit.

The backtest runs this for Dec 2024 to Sep 2025 (10 months, about 30 seconds).

## Grading

Every strategy makes 1,500 offers a month for 10 months, and every offer is graded on
the answer key: the true chance the customer buys the offered package at the offered
price, the true expected claims on it, and the margin they would have brought by buying
on their own. Incremental value subtracts that last part: an offer replaces the
purchase that would have happened anyway.

- mass: random prospects, offered the 1M plan at list price
- buy model only: the top buy scores, offered the 1M plan at list price
- pipeline: grid order within LP segments, each with its LP package

| Strategy | Expected sales | True loss ratio | True value (THB) | Incremental (THB) | Incremental per offer |
|---|---|---|---|---|---|
| mass | 165 | 0.49 | 0.05M | -1.35M | -90 |
| buy model only | 576 | 0.54 | 2.68M | -1.65M | -110 |
| pipeline, list price | 580 | 0.38 | 7.03M | -0.25M | -17 |
| pipeline, bandit price | 470 | | 7.76M | 0.47M | +31 |
| pipeline, best price | 446 | | 7.84M | 0.56M | +37 |

The bandit rows include its learning and come from the 36-month simulation scaled to the
same 15,000 offers.

The buy model alone sells as many policies as the pipeline, at a worse loss ratio and
mostly to people who would have bought anyway, so it adds less than nothing. The
pipeline's segments and packages more than double the true value of the same number of
offers, and pricing turns it positive.

## The main unknown: the effect of an offer

The bank assumes an offer multiplies the odds of buying by about 1.5, and the answer key
uses the same, because nothing in the synthetic data measures it. Incremental value per
offer if the true effect differs, with the contact lists unchanged:

| Odds multiplier | mass | buy model only | pipeline, list price |
|---|---|---|---|
| 1.0 (no effect) | -123 | -198 | -191 |
| 1.5 (assumed) | -90 | -110 | -17 |
| 2.0 | -57 | -21 | 158 |
| 2.7 | -14 | 92 | 378 |
| 4.1 | 64 | 290 | 759 |

Break-even: 1.54 for the pipeline, 2.1 for the buy model alone, 3.0 for mass marketing.
With no real effect every campaign loses money, and the pipeline loses about as much as
the buy model alone, because both contact people who were going to buy. A real bank
would measure the effect with a holdout group before trusting any of these numbers. If
it turns out small, the contact list should move toward people an offer actually
persuades (uplift modelling), not just people likely to buy.
