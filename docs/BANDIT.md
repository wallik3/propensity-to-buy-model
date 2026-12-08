# Package bandit

Code: `src/ptb/bandit/`. Notebook: `06_pricing_and_value`.

The LP gives each segment its best package and a runner-up, each with its risk loading
(`docs/PACKAGES.md`). Both rest on the bank's own estimate of how many prospects would
take each package. The bandit checks that estimate with real offers: per segment it
splits offers between the two packages, watches which sells more margin, and moves
offers to the winner. It chooses per segment and never looks at a customer's own
features. The objective is expected margin; bought rate is reported alongside.

Four segments have a runner-up in September 2025: B1-preferred, B1-standard,
B1-substandard and B2-preferred. In B2-standard and B3-preferred every other package
loses money, so there is nothing to test and the bandit always offers the LP package.

## The simulated response

The synthetic bank never ran offer tests, so the response comes from the simulator
(the answer key):

    P(buy within 3 months) = appeal x sigmoid(logit(p3) + 0.4 - price term)

p3 is the customer's true chance of buying in the next 3 months without an offer and
appeal how much they want the offered package compared with their favourite, from the
simulator's own package choice rule. The 0.4 is the assumed effect of an offer (odds
x1.5). In the base case the price term is `1.5 x s x log(loading)`: s is the
customer's hidden price sensitivity and 1.5 the price coefficient that shapes buying in
the generated data.

The bank sees whether each customer bought, three months later, and books the margin
with its own cost model. Policies are graded on the true margin, with each customer's
true expected claims.

## Policies

| Policy | How it chooses |
|---|---|
| Thompson sampling | Beta posterior on take-up per segment and package (prior 5%, worth 10 offers, the same for both); draws a take-up for each, multiplies by the booked margin per sale, offers the higher |
| A/B test | Equal random split between the two packages, never adapts |
| Always LP optimal | The status quo |
| Always runner-up | For comparison |
| Oracle | The true best package per segment; an upper bound |

36 months of 1,500 offers a month (the pipeline's contact lists, cycled), results known
3 months after each offer, averaged over 20 runs. All policies face the same customers
making the same decisions.

## Base case: the LP was right

True value per offer (THB) and bought rate:

| Segment | Optimal | Runner-up | Bought rate | Value per offer |
|---|---|---|---|---|
| B1-preferred | 3M | 1M | 4.0% vs 3.5% | 641 vs 427 |
| B1-standard | 3M | 1M | 3.6% vs 2.5% | 538 vs 237 |
| B1-substandard | 3M, +3% average loading | 5M, +6% | 2.4% vs 1.1% | 60 vs 15 |
| B2-preferred | 1M | 500k | 4.6% vs 1.8% | 433 vs 57 |

| Policy | True value per offer | vs always LP optimal | Bought rate | Offers on the best package |
|---|---|---|---|---|
| Oracle | 456 | 0 | 3.7% | 100% |
| Always LP optimal | 456 | 0 | 3.7% | 100% |
| Thompson sampling | 439 | -17 | 3.7% | 92% |
| A/B test | 345 | -111 | 3.3% | 58% |
| Always runner-up | 233 | -223 | 2.7% | 16% |

The LP's package wins in every segment, on margin and on bought rate. The bank's take-up
estimate is too high overall (6.5% against a true 4.0% for B1-preferred) but too high by
about the same for both packages, so it ranks them right. Thompson sampling puts 59% of
offers on the LP package in the first month, 87% by month 6, 97% by month 12 and 99% at
the end. Confirming the LP costs 17 THB per offer over the three years (3.7%). Starting
Thompson from the bank's own take-up estimate instead of 5% for both changes little
(-15 instead of -17). The LP package also stays best if customers react more strongly to
the risk loading (price coefficient up to 3.0) or the offer effect is larger (odds x2.7).

## Mock-up: segments that differ in price sensitivity

To see the bandit change a decision, a mock-up gives each segment its own price
elasticity of take-up: the percentage take-up falls for a 1% higher premium. The levels
are set by hand, not estimated from anything:

| Risk level | Elasticity | Story |
|---|---|---|
| preferred | 4.0 | healthy, can shop around or go without |
| standard | 2.0 | |
| substandard | 0.5 | needs the cover |

The price term becomes `elasticity x log(premium / list premium of the optimal package)`.
Within a segment each customer's elasticity scales with their hidden price sensitivity.
Take-up for the LP package at list is unchanged; a cheaper runner-up sells more and a
dearer one less. The bank's models and the LP know none of this (`with_price_sensitivity`
in `ptb.bandit`).

| Segment | Optimal | Runner-up | Bought rate | Value per offer |
|---|---|---|---|---|
| B1-preferred | 3M | 1M | 4.0% vs 5.4% | 641 vs 736 |
| B1-standard | 3M | 1M | 3.6% vs 3.1% | 538 vs 316 |
| B1-substandard | 3M | 5M | 2.4% vs 1.2% | 65 vs 29 |
| B2-preferred | 1M | 500k | 4.6% vs 3.2% | 433 vs 195 |

| Policy | True value per offer | vs always LP optimal | Bought rate | Offers on the best package |
|---|---|---|---|---|
| Oracle | 481 | +25 | 4.2% | 100% |
| Thompson sampling | 465 | +9 | 4.0% | 89% |
| Always LP optimal | 456 | 0 | 3.8% | 75% |
| A/B test | 409 | -47 | 3.7% | 58% |
| Always runner-up | 363 | -93 | 3.7% | 41% |

In B1-preferred the cheaper 1M plan now sells 35% more than 3M and brings more margin,
and in the last 6 months Thompson sampling makes 91% of that segment's offers with it.
The other segments stay on the LP package (98% to 100% of offers). Thompson gains 9 THB
per offer over always offering the LP package, about a third of what the oracle gains:
the two packages differ by 95 THB per offer in a segment where 4 or 5 in 100 offers sell,
so it takes months of results to tell them apart.

How price sensitive a segment would need to be for its runner-up to win:

| Segment | Elasticity at which the runner-up wins |
|---|---|
| B1-preferred | 3.0 |
| B1-standard | 5.9 |
| B2-preferred | 8.0 |
| B1-substandard | never: its runner-up costs more and appeals less |

The premiums of neighbouring packages are close (3M costs about 12% more than 1M in
B1), so price alone moves few decisions. What separates the packages is how much each
segment wants them, and the bank estimates that well from past purchases.
