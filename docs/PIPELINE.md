# Monthly pipeline, before and after

Code: `src/ptb/pipeline/`. Notebook: `06_channel_bandit_and_value`.
Run: `python -m ptb.pipeline --data data/synthetic --out data/pipeline`.

## Once, before pricing

The price test (`docs/PACKAGES.md`): September to November 2024, 5,000 SMS offers a month
at random prices, to measure the price response the LP uses (1.36).

## Each month

At the end of month T, using only data known by then:

1. Refit both models and score every customer: calibrated buy chance, buy tier,
   temperature, pure premium on the reference package, risk level.
2. Assign segments (behaviour bins fitted once at Dec 2024, crossed with this month's
   risk level).
3. Solve the LP for each segment's package and price, within the loss ratio band (and
   once more for each segment's runner-up).
4. Build the contact list: prospects in segments with an offer, in grid order, positive
   expected margin, up to 1,500.
5. Reach each lead through the channel the bandit picks for its grid cell.

The backtest runs this for Dec 2024 to Sep 2025 (10 months).

## Before against after

The same 36 simulated months of 1,500 offers, adding one change at a time, graded on
the last 3 months: the channel bandit learns on the earlier monthly contact lists, and
the last 3 use lists held out from learning. Every offer is graded on the answer key: the true chance the customer buys the offered package at the
offered price through the chosen channel, and their true expected claims. Margin is the
true margin over 3 years of quarterly renewals at the offered price (premium after 25% expenses, minus true expected claims)
minus the contact cost, averaged over 20 runs. Incremental margin subtracts what the same
customers would have brought by buying on their own, since an offer replaces that
purchase.

| Step | Bought rate | Margin per offer (THB) | Incremental per offer (THB) |
|---|---|---|---|
| Before: temperature rules, agent call, standard plan at list | 1.82% | 32 | -52 |
| + ML score: leads in 3 x 3 grid order | 3.84% | 238 | -204 |
| + channel bandit | 5.24% | 460 | 18 |
| + LP risk-based pricing (after) | 4.35% | 647 | 99 |
| LP pricing, agent call only | 3.27% | 400 | -147 |
| After, best channel known up front | 4.44% | 665 | 118 |

From before to after, the bought rate goes from 1.82% to 4.35% and the margin per offer
from 32 to 647 THB. Pricing gives back part of the bandit's gain in bought rate: segments that lose
money get no offer, so the list reaches further down the grid (26% of the pipeline's
offers are medium-tier cold leads), and prices go up more often than down. Each sale then
earns much more: 15,178 THB of premium a year against 11,282 on the ML grid's list, at a
true loss ratio of 0.37 against 0.50.

Net of the purchases these customers would have made anyway, the ML score alone loses
more than the temperature rules: it finds people who were going to buy and calls each one
at 100 THB. The cheaper channels and the LP's prices turn the campaign positive, at 99
THB per offer. Knowing the best channel up front would add 18 THB more.

## Every lead called

Each strategy's 10 monthly lists (15,000 offers), every lead called and offered its own
package and price:

| Strategy | Expected sales | Premium per sale | True loss ratio | True margin (THB) | Incremental (THB) |
|---|---|---|---|---|---|
| rules only | 262 | 12,275 | 0.53 | 0.58M | -0.80M |
| ML grid | 502 | 11,282 | 0.50 | 2.80M | -2.52M |
| pipeline | 370 | 15,178 | 0.37 | 4.98M | -2.09M |

By call alone, no list pays for itself once the purchases that would have happened anyway
are taken out.

## The main unknowns

- The effect of an offer. The LP's take-up estimate assumes an offer multiplies the odds
  of buying by about 1.5, and the channel effects in the answer key are a mock-up set by
  hand. Nothing in the
  synthetic data measures them; a real bank would use a holdout group. If they are small,
  the contact list should move toward people an offer actually persuades (uplift
  modelling), not just people likely to buy.
- The price response. The test measured 1.36 against the simulator's 1.60. A bank would
  repeat the test from time to time, since price sensitivity moves with the market.
